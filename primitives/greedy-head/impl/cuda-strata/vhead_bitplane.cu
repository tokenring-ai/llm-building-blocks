// vhead_bitplane.cu - Clean-room MIT exact 2-stage bit-plane LM head (Q8_0, Q6_K, Q4_K, Q5_K).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// From Strata (https://github.com/Niko1221/Strata), engine/src/kernels/cuda/vhead_bitplane.cu at 464a7bde8c67. Changed for
// llm-building-blocks: no HIP branch, environment switches, card profiles or report of non-finite logits, and no other files needed; stage 1 is right
// for more than 4 tokens when the number of 16-row tiles is not a multiple of 4 (see has_tile); stage 2 has a bound for each row, and a
// warp for each tile that takes all tokens at once; the exact product of a row was written for this repository.
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 (sm_80+) and group-wise Cauchy-Schwarz interval
// bounds on exact 4-bit bit-plane decompositions (ALL types packed as 4-bit nibbles -> 254 MiB for 248K x 2048):
//   - Q8_0 (int8 w in [-128..127]): w = 16 * hi4 + 8 + lo_c, hi4 = w >> 4 in [-8..7], lo_c = (w & 15) - 8 in [-8..7].
//   - Q6_K (int6 q in [-32..31]):   32-elem block quantized to centered 4-bit hi4 in [-8..7] with per-32 fp16 scale d32
//                                   (zero offset term, 1 FMA/MMA, full-rate m16n8k32, 254 MiB hi_tiled + 32 MiB d_tiled).
//   - Q4_K / Q5_K:                  32-elem block packed as hi4 in [-8..7] with d_tiled + m_tiled combined offset.
//
// Overflow-free 2-stage tile-bound architecture (zero candidate list, zero atomic contention):
//   - Stage 1 streams ONLY the coalesced 4-bit hi_tiled plane (~half bandwidth) using INT8 Tensor Cores (m16n8k32)
//     across all T = 1..16 tokens simultaneously, computing exact 8-group Cauchy-Schwarz per-tile upper bounds
//     `tile_hi[tile][t] = max_{r in tile} (approx(r, t) + sum_g rho_sb[r][g] * ||x_t[g]||_2)` and tracking the top-1
//     approximate row `d_seed_best[t]` per token.
//   - Seed pass (1 warp/token, ~1.5 us) evaluates the exact dot product of `d_seed_best[t]` and raises `d_max_lo[t]`
//     to `max(d_max_lo[t], exact(seed_row))`, eliminating the winner's `-rad` penalty and cutting the pruning margin 2x.
//   - Stage 2 has a warp for each tile. It compares `tile_hi[tile][t]` and then `row_hi[row][t]` with `d_max_lo[t]` for all
//     tokens at once, unpacks a row that any token needs once, and computes its exact dot product with each of those tokens.
//     An order-preserving 64-bit atomicMax reduces them (lowest row index wins ties). So the worst case, when bounds
//     rule out little, costs about as much as reading the matrix once more.
#include "vhead_bitplane.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>

namespace strata::kernels {

struct BitplaneHeadHandle {
    int type = 0;            // 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
    static constexpr int kMaxT = 16;
    static constexpr int kRhoGroups = 8;
    const void* raw_w = nullptr;
    uint2* hi_tiled = nullptr;      // ALL types: uint2[n_tiles * nb32 * 32] (4-bit nibbles, m16n8k32, 254 MiB @ 248K x 2048)
    uint16_t* d_tiled = nullptr;    // ALL types: uint16_t[n_tiles * nb32 * 16] (31.8 MiB @ 248K x 2048)
    uint16_t* m_tiled = nullptr;    // Q4_K/Q5_K only: uint16_t[n_tiles * nb32 * 16] combined offset
    uint16_t* rho_sb = nullptr;     // uint16_t[n_out * kRhoGroups] fp16 rounded UP exact per-group residual L2 norm (3.8 MiB)
    float* d_x_norm_sb = nullptr;   // [16][kRhoGroups] per-group L2 norms
    float* d_x_sum = nullptr;       // [16][nb32]
    int32_t* d_max_lo = nullptr;    // [16] ordered-int32 for atomicMax
    float* d_tile_hi = nullptr;     // [n_tiles][T] upper bounds, the largest of each tile
    float* d_row_hi = nullptr;      // [n_out][T] upper bounds
    unsigned long long* d_seed_best = nullptr; // [16] packed (ordered_u32(approx) << 32) | (~row)
    unsigned long long* d_best = nullptr;      // [16] packed (ordered_u32(exact_val) << 32) | (~row)
    size_t total_bytes = 0;
};

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr float kBoundSafety = 1.005f;
constexpr int kRhoGroups = BitplaneHeadHandle::kRhoGroups;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_VHEAD_SM80 1
#else
#define STRATA_VHEAD_SM80 0
#endif

// Exact for |x| <= 2^22 and faster than the conversion instruction on some cards (from Strata's blackwell_sm120_common.cuh).
__device__ __forceinline__ float i32_to_f32_fast(int32_t x) { return __int_as_float(x + 0x4B400000) - 12582912.0f; }

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    const int32_t i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __int_as_float(o >= 0 ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    return (uint32_t) float_to_ordered(f) ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return ((unsigned long long) float_to_u32_ordered(val) << 32) | (unsigned long long) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ void atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, float_to_ordered(val));
}

// Scales beyond float16 are cut to its range; what that leaves out is counted in the residual norm like any other error.
constexpr float kHalfMax = 65504.0f;
__device__ __forceinline__ __half to_half(double v) { return __float2half_rn(fmaxf(-kHalfMax, fminf((float) v, kHalfMax))); }

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

__device__ __forceinline__ float half_bits(uint32_t bits) { return __half2float(__ushort_as_half((uint16_t) bits)); }

__device__ __forceinline__ float sum_lanes(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

#if STRATA_VHEAD_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- Load-time lossless tiled repack kernels (ALL types -> 4-bit uint2 hi_tiled + 8-group fp16 rho_sb) ----

__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__global__ void repack_q8_0_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nb * 34u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (v0) {
                const uint8_t* blk = src0 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p00 = pack_q8_hi4(qs, tig * 4);
                p01 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq0 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + g] = 0;
            }
            if (v1) {
                const uint8_t* blk = src1 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p10 = pack_q8_hi4(qs, tig * 4);
                p11 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq1 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__device__ __forceinline__ int decode_q6k_elem(const uint8_t* blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = blk + 64 * n;
    const uint8_t* qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return (int) (low4 | (hi2 << 4)) - 32;
}

// Q6_K -> 4-bit nibble uint2 hi_tiled (254 MiB) + per-32 fp16 d_tiled (31.8 MiB) for full-rate m16n8k32!
// Zero offset term (centered round-to-nearest hi4 in [-8..7]) with exact FP64 per-group L2 residual norm.
__global__ void repack_q6_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * 210u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                float w0[4] = {0.f, 0.f, 0.f, 0.f};
                float w1[4] = {0.f, 0.f, 0.f, 0.f};
                float mn = 0.0f, mx = 0.0f;
                if (valid) {
                    const uint8_t* blk = rsrc + (size_t) sb * 210u;
                    const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
                    const int8_t sc0 = reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                    const int8_t sc1 = reinterpret_cast<const int8_t*>(blk + 192)[sub1];
                    const float ds0 = d_all * (float) sc0;
                    const float ds1 = d_all * (float) sc1;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w0[j] = ds0 * (float) decode_q6k_elem(blk, sub0, tig * 4 + j);
                        w1[j] = ds1 * (float) decode_q6k_elem(blk, sub1, tig * 4 + j);
                        mn = fminf(mn, fminf(w0[j], w1[j]));
                        mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                    }
                }
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (!valid) {
                    if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    plo = 0;
                    phi = 0;
                    return;
                }
                const float d32 = fminf(fmaxf(-mn / 8.0f, mx / 7.0f), kHalfMax);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint16_t o0 = 0, o1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    o0 |= (uint16_t) ((q0 & 0xF) << (4 * j));
                    o1 |= (uint16_t) ((q1 & 0xF) << (4 * j));
                    const double e0 = (double) w0[j] - (double) d_q * (double) q0;
                    const double e1 = (double) w1[j] - (double) d_q * (double) q1;
                    esq += e0 * e0 + e1 * e1;
                }
                plo = o0;
                phi = o1;
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

// Scale and minimum of sub-block `sub` of a Q4_K or Q5_K block (as ggml's get_scale_min_k4; MIT, notice in LICENSE).
__device__ __forceinline__ void get_scale_min_k4_u8(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
        m = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
    }
}

template <bool IS_Q5K>
__global__ void repack_q45_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                          uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                                          uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * kBlkBytes;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int sub = b & 7;
            const int pair = sub >> 1;
            const int sh = 4 * (sub & 1);
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                if (!valid) {
                    if (tig == 0) {
                        d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                        m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    }
                    return;
                }
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
                uint8_t sc_u, mn_u;
                get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = to_half(d_eff);
                const __half m_h = to_half(off_eff);
                const double d_q = (double) __half2float(d_h);
                const double off_q = (double) __half2float(m_h);
                if (tig == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack4 = [&](int base_k) -> uint16_t {
                    uint16_t out_p = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            esq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            esq += e * e;
                        }
                    }
                    return out_p;
                };
                plo = pack4(tig * 4);
                phi = pack4(16 + tig * 4);
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__global__ void vhead_prep_kernel(const Q81Block* __restrict__ xq, int n_in, int T,
                                  float* __restrict__ x_norm_sb,
                                  float* __restrict__ x_sum, int32_t* __restrict__ d_max_lo,
                                  unsigned long long* __restrict__ d_seed_best,
                                  unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int nb32 = n_in >> 5;
    const int bpg = nb32 / kRhoGroups;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    if (tid == 0) {
        d_max_lo[t] = float_to_ordered(-1e30f);
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }

    __shared__ double s_grp[kRhoGroups];
    if (tid < kRhoGroups) s_grp[tid] = 0.0;
    __syncthreads();

    for (int b = tid; b < nb32; b += blockDim.x) {
        const float dx = __low2float(xt[b].ds);
        const int8_t* q = xt[b].qs;
        int s = 0, q_sq = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int v = (int) q[j];
            s += v;
            q_sq += v * v;
        }
        x_sum[(size_t) t * nb32 + b] = (float) s * dx;
        const int grp = b / bpg;
        atomicAdd(&s_grp[grp], (double) dx * (double) dx * (double) q_sq);
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int g = 0; g < kRhoGroups; ++g) {
            x_norm_sb[(size_t) t * kRhoGroups + g] = (float) sqrt(s_grp[g]);
        }
    }
}

// ---- Stage 1 Screen: High-occupancy K-chunked INT8 m16n8k32 streaming over 4-bit hi_tiled ----
// MODE: 0 = Q8_0 (k32 + 8*x_sum), 1 = Q6_K (k32, zero-offset!), 2 = Q4_K / Q5_K (k32 + m_tiled * x_sum).
template <int MODE, int MAX_NTILES>
__global__ void __launch_bounds__(128) vhead_stage1_tc_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const uint16_t* __restrict__ m_tiled,
    const uint16_t* __restrict__ rho_sb, const Q81Block* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi, float* __restrict__ d_row_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_VHEAD_SM80
    constexpr bool IS_Q6K = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    // The last block may have warps without a tile. They must stay: their threads copy a part of the tokens to shared memory
    // for the whole block. They read the last tile and write nothing.
    const bool has_tile = tile < n_tiles;
    const size_t src_tile = (size_t) (has_tile ? tile : n_tiles - 1);

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[IS_Q6K ? 1 : (MAX_T * 8)];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];

    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = t < T ? x_norm_sb[(size_t) t * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint2* hi2_base = hi_tiled + src_tile * nb32 * 32u + lane;
    const uint16_t* dt_base = d_tiled + src_tile * nb32 * 16u;
    const uint16_t* mt_base = HAS_OFF ? (m_tiled + src_tile * nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[idx] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[idx] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(src32[0], src32[1], src32[2], src32[3]);
                dst4[1] = make_uint4(src32[4], src32[5], src32[6], src32[7]);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
            const uint32_t a0 = unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
            const uint32_t a1 = unpack_s4x4((uint16_t) (pk.x >> 16));
            const uint32_t a2 = unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
            const uint32_t a3 = unpack_s4x4((uint16_t) (pk.y >> 16));
            const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
            const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
            const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
            float off0 = 0.0f, off1 = 0.0f;
            if constexpr (HAS_OFF) {
                const uint16_t* mb = mt_base + (size_t) (k_blk0 + b) * 16u;
                off0 = __half2float(__ushort_as_half(__ldg(mb + g)));
                off1 = __half2float(__ushort_as_half(__ldg(mb + 8 + g)));
            }

#pragma unroll
            for (int nt = 0; nt < MAX_NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float f0 = i32_to_f32_fast(d[0]);
                const float f1 = i32_to_f32_fast(d[1]);
                const float f2 = i32_to_f32_fast(d[2]);
                const float f3 = i32_to_f32_fast(d[3]);
                if constexpr (IS_Q6K) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, acc[nt][3]);
                } else if constexpr (HAS_OFF) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, fmaf(off0, s_xsum[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, fmaf(off0, s_xsum[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, fmaf(off1, s_xsum[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, fmaf(off1, s_xsum[t1 * 8 + b], acc[nt][3]));
                } else {
                    acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], f0, s_xsum[t0 * 8 + b]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], f1, s_xsum[t1 * 8 + b]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], f2, s_xsum[t0 * 8 + b]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], f3, s_xsum[t1 * 8 + b]), acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // Load 8 fp16 per-group residual norms in a single 16B coalesced transaction per row!
    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r0 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r1 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = tc < T;
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float rad0 = 0.0f, rad1 = 0.0f;
            if (active) {
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[tc][gg];
                    rad0 = fmaf(r0_g[gg], xn, rad0);
                    rad1 = fmaf(r1_g[gg], xn, rad1);
                }
                // Guard FP32 accumulation differences across all 4 quant formats
                rad0 += 1e-3f * fabsf(ap0) + 1e-4f;
                rad1 += 1e-3f * fabsf(ap1) + 1e-4f;
                if (!(rad0 <= 1e30f)) rad0 = 1e30f;  // an infinite norm, also times zero: the row stays
                if (!(rad1 <= 1e30f)) rad1 = 1e30f;
            }
            const float lo0 = (active && v0) ? (ap0 - rad0) : -1e30f;
            const float hi0 = (active && v0) ? (ap0 + rad0) : -1e38f;
            const float lo1 = (active && v1) ? (ap1 - rad1) : -1e30f;
            const float hi1 = (active && v1) ? (ap1 + rad1) : -1e38f;

            if (active && v0) d_row_hi[(size_t) r0 * T + tc] = hi0;
            if (active && v1) d_row_hi[(size_t) r1 * T + tc] = hi1;
            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);

            const float my_ap0 = (active && v0) ? ap0 : -1e38f;
            const float my_ap1 = (active && v1) ? ap1 : -1e38f;
            float best_ap = (my_ap1 > my_ap0) ? my_ap1 : my_ap0;
            int32_t best_r = (my_ap1 > my_ap0) ? r1 : r0;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
                const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
                const int32_t o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
            if (active && has_tile && g == 0) {
                d_tile_hi[(size_t) tile * T + tc] = tile_hi;
                if (tile_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tc))) {
                    atomic_max_float(d_max_lo + tc, tile_lo);
                }
                const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tc)) {
                    atomicMax(d_seed_best + tc, seed_cand);
                }
            }
        }
    }
#else
    (void) hi_tiled; (void) d_tiled; (void) m_tiled; (void) rho_sb; (void) xq; (void) x_norm_sb; (void) x_sum;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_row_hi; (void) d_seed_best;
#endif
}

// ---- Exact products ----

// 32 columns of a row: their codes as signed bytes, and what turns sums of products into the row's value.
template <int TYPE>
struct Piece {
    uint32_t w[8];
    float scale[2];  // Q6_K has one for each 16 columns, the others use the first
    float minus;     // Q4_K, Q5_K: times the sum of the columns
};

struct Words {
    uint32_t w[8];
};

// 32 bytes at an even address, from the 9 aligned words around them. Each of those has bytes of the 32 or of the scale before them.
__device__ __forceinline__ Words words_at(const uint8_t* p) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~(uintptr_t) 3);
    const uint32_t shift = (uint32_t) (reinterpret_cast<uintptr_t>(p) & 2) * 8;
    uint32_t v[9];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = a[j];
    v[8] = shift ? a[8] : 0u;
    Words r;
#pragma unroll
    for (int j = 0; j < 8; ++j) r.w[j] = __funnelshift_rc(v[j], v[j + 1], shift);
    return r;
}
__device__ __forceinline__ uint32_t half_word(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }

template <int TYPE>
__device__ __forceinline__ size_t row_bytes(int n_in) {
    if constexpr (TYPE == kTypeQ8_0) return (size_t) (n_in >> 5) * 34u;
    return (size_t) (n_in >> 8) * (TYPE == kTypeQ6_K ? 210u : TYPE == kTypeQ5_K ? 176u : 144u);
}

template <int TYPE>
__device__ __forceinline__ Piece<TYPE> read_piece(const uint8_t* rsrc, int b) {
    Piece<TYPE> p;
    p.minus = 0.0f;
    if constexpr (TYPE == kTypeQ8_0) {
        const uint8_t* blk = rsrc + (size_t) b * 34u;
        const Words v = words_at(blk + 2);
        p.scale[0] = p.scale[1] = half_bits(half_word(blk));
#pragma unroll
        for (int j = 0; j < 8; ++j) p.w[j] = v.w[j];
    } else if constexpr (TYPE == kTypeQ6_K) {
        const uint8_t* blk = rsrc + (size_t) (b >> 3) * 210u;
        const int half = (b >> 2) & 1, quarter = b & 3;  // of 128 and of 32 columns
        const Words lo = words_at(blk + 64 * half + 32 * (quarter & 1)), hi = words_at(blk + 128 + 32 * half);
        const uint32_t sc = half_word(blk + 192 + 2 * (b & 7));
        const float d_all = half_bits(half_word(blk + 208));
        p.scale[0] = d_all * (float) (int8_t) sc;
        p.scale[1] = d_all * (float) (int8_t) (sc >> 8);
        const int lo_sh = 4 * (quarter >> 1), hi_sh = 2 * quarter;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t q = ((lo.w[j] >> lo_sh) & 0x0F0F0F0Fu) | (((hi.w[j] >> hi_sh) & 0x03030303u) << 4);
            p.w[j] = (q + 0x60606060u) ^ 0x80808080u;  // q - 32 in every byte
        }
    } else {
        constexpr bool IS_Q5K = TYPE == kTypeQ5_K;
        const uint8_t* blk = rsrc + (size_t) (b >> 3) * (IS_Q5K ? 176u : 144u);
        const int sub = b & 7, sh = 4 * (sub & 1);
        uint8_t sc_u, mn_u;
        get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
        p.scale[0] = p.scale[1] = half_bits(half_word(blk)) * (float) sc_u;
        p.minus = half_bits(half_word(blk + 2)) * (float) mn_u;
        const Words lo = words_at(blk + (IS_Q5K ? 48 : 16) + 32 * (sub >> 1));
#pragma unroll
        for (int j = 0; j < 8; ++j) p.w[j] = (lo.w[j] >> sh) & 0x0F0F0F0Fu;
        if constexpr (IS_Q5K) {
            const Words hi = words_at(blk + 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) p.w[j] |= ((hi.w[j] >> sub) & 0x01010101u) << 4;
        }
    }
    return p;
}

// sum + (these 32 columns of the row) * (the token's)
template <int TYPE>
__device__ __forceinline__ float add_piece(const Piece<TYPE>& p, const Q81Block& x, float x_sum, float sum) {
    const Words v = *reinterpret_cast<const Words*>(x.qs);
    const float dx = __low2float(x.ds);
    int dot0 = 0, dot1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dot0 = __dp4a((int) p.w[j], (int) v.w[j], dot0);
        dot1 = __dp4a((int) p.w[4 + j], (int) v.w[4 + j], dot1);
    }
    if constexpr (TYPE == kTypeQ6_K) {
        return fmaf(dx, fmaf(p.scale[0], (float) dot0, p.scale[1] * (float) dot1), sum);
    } else {
        sum = fmaf(p.scale[0] * dx, (float) (dot0 + dot1), sum);
        if constexpr (TYPE != kTypeQ8_0) sum = fmaf(-p.minus, x_sum, sum);
        return sum;
    }
}

template <int TYPE>
__device__ __forceinline__ float exact_row(const uint8_t* __restrict__ raw_w, int row, const Q81Block* __restrict__ xt,
                                           const float* __restrict__ x_sum, int n_in, int lane) {
    const uint8_t* rsrc = raw_w + (size_t) row * row_bytes<TYPE>(n_in);
    float sum = 0.0f;
    for (int b = lane; b < (n_in >> 5); b += 32) sum = add_piece(read_piece<TYPE>(rsrc, b), xt[b], x_sum[b], sum);
    return sum_lanes(sum);
}

// The seed: one warp for each token.
template <int TYPE>
__global__ void __launch_bounds__(32) vhead_eval_seed_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, const float* __restrict__ x_sum, int n_in, int n_out,
    const unsigned long long* __restrict__ d_seed_best,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const unsigned long long seed_pk = d_seed_best[t];
    if (seed_pk == 0ull) return;
    const int row = (int) (0xFFFFFFFFu - (uint32_t) (seed_pk & 0xFFFFFFFFull));
    if (row < 0 || row >= n_out) return;
    const int nb32 = n_in >> 5;
    const float val = exact_row<TYPE>(raw_w, row, xq + (size_t) t * nb32, x_sum + (size_t) t * nb32, n_in, lane);
    if (lane == 0 && isfinite(val)) {
        atomic_max_float(d_max_lo + t, val);
        atomicMax(d_best + t, pack_val_row(val, row));
    }
}

// ---- Stage 2: a warp for each tile, with all tokens that need the tile ----
// A row that several tokens need is read and unpacked once. Lane t looks after token t.
template <int TYPE>
__global__ void __launch_bounds__(128) vhead_stage2_tiles_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, const float* __restrict__ x_sum, int n_in, int n_out, int n_tiles,
    int T, const int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi, const float* __restrict__ d_row_hi,
    unsigned long long* __restrict__ d_best) {
    const int tile = (int) blockIdx.x * 4 + (int) (threadIdx.x >> 5);
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int nb32 = n_in >> 5;
    const bool token = lane < T;
    const float final_lo = token ? ordered_to_float(d_max_lo[lane]) : 0.0f;
    // !(<): a bound that is not a number keeps the row
    if (!__any_sync(0xffffffffu, token && !(d_tile_hi[(size_t) tile * T + lane] < final_lo))) return;

    unsigned long long best = 0ull;
    const int r_end = min(tile * 16 + 16, n_out);
    for (int row = tile * 16; row < r_end; ++row) {
        const uint32_t wanted = __ballot_sync(0xffffffffu, token && !(d_row_hi[(size_t) row * T + lane] < final_lo));
        if (wanted == 0u) continue;
        const uint8_t* rsrc = raw_w + (size_t) row * row_bytes<TYPE>(n_in);
        float sum[BitplaneHeadHandle::kMaxT];
#pragma unroll
        for (int t = 0; t < BitplaneHeadHandle::kMaxT; ++t) sum[t] = 0.0f;
        for (int b = lane; b < nb32; b += 32) {
            const Piece<TYPE> p = read_piece<TYPE>(rsrc, b);
#pragma unroll
            for (int t = 0; t < BitplaneHeadHandle::kMaxT; ++t)
                if (wanted >> t & 1u) sum[t] = add_piece(p, xq[(size_t) t * nb32 + b], x_sum[(size_t) t * nb32 + b], sum[t]);
        }
#pragma unroll
        for (int t = 0; t < BitplaneHeadHandle::kMaxT; ++t) {
            if (!(wanted >> t & 1u)) continue;
            const float val = sum_lanes(sum[t]);
            if (lane == t) best = max(best, pack_val_row(val, row));
        }
    }
    if (best != 0ull) atomicMax(d_best + lane, best);
}

__global__ void vhead_extract_tokens_kernel(const unsigned long long* __restrict__ d_best, int T,
                                            int32_t* __restrict__ out_tokens) {
    const int t = (int) threadIdx.x;
    if (t < T) out_tokens[t] = (int32_t) (0xFFFFFFFFu - (uint32_t) (d_best[t] & 0xFFFFFFFFull));
}

template <int TYPE>
void launch_argmax(BitplaneHeadHandle* h, const Q81Block* xq, int T, int32_t* out_tokens, cudaStream_t s) {
    constexpr int MODE = TYPE == kTypeQ8_0 ? 0 : TYPE == kTypeQ6_K ? 1 : 2;
    const auto* raw_w = static_cast<const uint8_t*>(h->raw_w);
    const unsigned grid = (unsigned) ((h->n_tiles + 3) / 4);
    vhead_prep_kernel<<<(unsigned) T, 128, 0, s>>>(xq, h->n_in, T, h->d_x_norm_sb,
                                                   h->d_x_sum, h->d_max_lo, h->d_seed_best, h->d_best);
    const auto stage1 = [&](auto kernel) {
        kernel<<<grid, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                    h->d_max_lo, h->d_tile_hi, h->d_row_hi, h->d_seed_best);
    };
    if (T <= 8) stage1(vhead_stage1_tc_kernel<MODE, 1>);
    else stage1(vhead_stage1_tc_kernel<MODE, 2>);
    vhead_eval_seed_kernel<TYPE><<<(unsigned) T, 32, 0, s>>>(raw_w, xq, h->d_x_sum, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
    vhead_stage2_tiles_kernel<TYPE><<<grid, 128, 0, s>>>(raw_w, xq, h->d_x_sum, h->n_in, h->n_out, h->n_tiles, T, h->d_max_lo,
                                                         h->d_tile_hi, h->d_row_hi, h->d_best);
    vhead_extract_tokens_kernel<<<1, 32, 0, s>>>(h->d_best, T, out_tokens);
}

int current_cc() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void) cudaGetLastError(); return 0; }
    int mj = 0, mn = 0;
    if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return mj * 10 + mn;
}

}  // namespace

bool vhead_bitplane_supported() {
    return current_cc() >= 80;
}

BitplaneHeadHandle* vhead_bitplane_create(int ggml_type, const void* d_weights, int n_in, int n_out) {
    if (!vhead_bitplane_supported() || d_weights == nullptr || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0)
        return nullptr;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ4_K && ggml_type != kTypeQ5_K && ggml_type != kTypeQ6_K)
        return nullptr;

    auto* h = new (std::nothrow) BitplaneHeadHandle();
    if (h == nullptr) return nullptr;
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = (n_out + 15) >> 4;
    h->nb32 = n_in >> 5;
    h->raw_w = d_weights;

    const bool has_off = (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K);
    const size_t hi_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    const size_t rho_bytes = (size_t) n_out * (size_t) kRhoGroups * sizeof(uint16_t);
    const size_t scratch_xnorm_sb = (size_t) BitplaneHeadHandle::kMaxT * (size_t) kRhoGroups * sizeof(float);
    const size_t scratch_xsum = (size_t) BitplaneHeadHandle::kMaxT * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_maxlo = (size_t) BitplaneHeadHandle::kMaxT * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) BitplaneHeadHandle::kMaxT * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_rowhi = (size_t) BitplaneHeadHandle::kMaxT * (size_t) n_out * sizeof(float);
    const size_t scratch_seed = (size_t) BitplaneHeadHandle::kMaxT * sizeof(unsigned long long);
    const size_t scratch_best = (size_t) BitplaneHeadHandle::kMaxT * sizeof(unsigned long long);

    bool ok = cudaMalloc(&h->hi_tiled, hi_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_tiled, d_bytes) == cudaSuccess &&
              (!has_off || cudaMalloc(&h->m_tiled, m_bytes) == cudaSuccess) &&
              cudaMalloc(&h->rho_sb, rho_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_x_norm_sb, scratch_xnorm_sb) == cudaSuccess &&
              cudaMalloc(&h->d_x_sum, scratch_xsum) == cudaSuccess &&
              cudaMalloc(&h->d_max_lo, scratch_maxlo) == cudaSuccess &&
              cudaMalloc(&h->d_tile_hi, scratch_tilehi) == cudaSuccess &&
              cudaMalloc(&h->d_row_hi, scratch_rowhi) == cudaSuccess &&
              cudaMalloc(&h->d_seed_best, scratch_seed) == cudaSuccess &&
              cudaMalloc(&h->d_best, scratch_best) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    h->total_bytes = hi_bytes + d_bytes + m_bytes + rho_bytes + scratch_xnorm_sb +
                     scratch_xsum + scratch_maxlo + scratch_tilehi + scratch_rowhi + scratch_seed + scratch_best;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ4_K) {
        repack_q45_k_tiled_kernel<false><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                        h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ5_K) {
        repack_q45_k_tiled_kernel<true><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                       h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else {
        repack_q6_k_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    return h;
}

void vhead_bitplane_destroy(BitplaneHeadHandle* h) {
    if (h == nullptr) return;
    if (h->hi_tiled) cudaFree(h->hi_tiled);
    if (h->d_tiled) cudaFree(h->d_tiled);
    if (h->m_tiled) cudaFree(h->m_tiled);
    if (h->rho_sb) cudaFree(h->rho_sb);
    if (h->d_x_norm_sb) cudaFree(h->d_x_norm_sb);
    if (h->d_x_sum) cudaFree(h->d_x_sum);
    if (h->d_max_lo) cudaFree(h->d_max_lo);
    if (h->d_tile_hi) cudaFree(h->d_tile_hi);
    if (h->d_row_hi) cudaFree(h->d_row_hi);
    if (h->d_seed_best) cudaFree(h->d_seed_best);
    if (h->d_best) cudaFree(h->d_best);
    delete h;
}

size_t vhead_bitplane_bytes(const BitplaneHeadHandle* h) {
    return h ? h->total_bytes : 0;
}

bool vhead_bitplane_argmax(BitplaneHeadHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream) {
    if (h == nullptr || x_q8_1 == nullptr || out_tokens == nullptr || T < 1)
        return false;
    if (T > BitplaneHeadHandle::kMaxT) {
        const size_t row_bytes = (size_t) (h->n_in >> 5) * sizeof(Q81Block);
        const auto* xb = reinterpret_cast<const uint8_t*>(x_q8_1);
        for (int t0 = 0; t0 < T; t0 += BitplaneHeadHandle::kMaxT) {
            const int nt = (T - t0 > BitplaneHeadHandle::kMaxT) ? BitplaneHeadHandle::kMaxT : (T - t0);
            if (!vhead_bitplane_argmax(h, xb + (size_t) t0 * row_bytes, nt, out_tokens + t0, stream))
                return false;
        }
        return true;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    if (h->type == kTypeQ8_0) launch_argmax<kTypeQ8_0>(h, xq, T, out_tokens, s);
    else if (h->type == kTypeQ4_K) launch_argmax<kTypeQ4_K>(h, xq, T, out_tokens, s);
    else if (h->type == kTypeQ5_K) launch_argmax<kTypeQ5_K>(h, xq, T, out_tokens, s);
    else launch_argmax<kTypeQ6_K>(h, xq, T, out_tokens, s);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
