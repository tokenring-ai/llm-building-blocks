// vhead_bitplane.hip - exact 2-stage bit-plane LM head (Q8_0, Q6_K, Q4_K, Q5_K) for RDNA3 and RDNA4, 32-lane waves.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67: engine/src/kernels/cuda/vhead_bitplane_r9700.cuh (the 4-bit
// copy and stage 1) and the HIP branches of engine/src/kernels/cuda/vhead_bitplane.cu (the rest). impl.json says what was changed.
// get_scale_min_k4_u8 follows ggml (MIT, notice in LICENSE).
//
//   - The 4-bit copy: each 32 columns of a row become codes of -8 to 7 with a float16 scale (Q4_K and Q5_K: and an offset).
//     For each eighth of the columns the L2 norm of what the copy leaves out is kept, rounded up.
//   - Stage 1 multiplies the whole copy by all tokens with WMMA. By Cauchy-Schwarz a row's exact product differs from this one by
//     at most the sum over the eighths of (norm left out) * (norm of the token). It writes the upper bound of each row and tile of 16
//     rows, raises the lower bound on the winner, and notes the row with the largest approximate product.
//   - The seed: that row's exact product is a better lower bound.
//   - Stage 2 computes the exact products of the rows whose upper bound reaches the lower bound, a wave for each tile with up to 16
//     tokens at once. The lowest row of equal ones wins.
#include "vhead_bitplane.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace strata::kernels {

struct BitplaneHeadHandle {
    int type = 0;            // 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
    static constexpr int kMaxT = 64;
    static constexpr int kRhoGroups = 8;
    const void* raw_w = nullptr;
    uint2* hi_tiled = nullptr;      // [n_tiles * nb32 * 32] 4-bit codes, a wave's lanes side by side
    uint16_t* d_tiled = nullptr;    // [n_tiles * nb32 * 16] float16 scales
    uint16_t* m_tiled = nullptr;    // Q4_K/Q5_K only: [n_tiles * nb32 * 16] float16 offsets
    uint16_t* rho_sb = nullptr;     // [n_out * kRhoGroups] float16, rounded up: L2 norm of what the copy leaves out
    float* d_x_norm_sb = nullptr;   // [kMaxT][kRhoGroups] L2 norms of the tokens
    float* d_x_sum = nullptr;       // [kMaxT][nb32] sums of the tokens' columns
    int32_t* d_max_lo = nullptr;    // [kMaxT] lower bound on the winner, as an ordered integer
    float* d_tile_hi = nullptr;     // [n_tiles][T] upper bounds, the largest of each tile
    float* d_row_hi = nullptr;      // [n_out][T] upper bounds
    unsigned long long* d_seed_best = nullptr; // [kMaxT] (ordered approximate product << 32) | ~row
    unsigned long long* d_best = nullptr;      // [kMaxT] (ordered exact product << 32) | ~row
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
    _Float16 ds[2];
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

struct Half8 {  // loaded at once, 16 bytes
    _Float16 v[8];
} __attribute__((aligned(16)));

__device__ __forceinline__ float half_bits(uint32_t bits) { return (float) __builtin_bit_cast(_Float16, (uint16_t) bits); }

__device__ __forceinline__ int dp4a(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, (int) a, true, (int) b, c, false);
}

// Keeps the compiler from moving loads behind this point.
__device__ __forceinline__ void loaded(uint2& x) { asm volatile("" : "+v"(x.x), "+v"(x.y)); }
__device__ __forceinline__ void loaded(Half8& x) {
    uint4 u = __builtin_bit_cast(uint4, x);
    asm volatile("" : "+v"(u.x), "+v"(u.y), "+v"(u.z), "+v"(u.w));
    x = __builtin_bit_cast(Half8, u);
}

// The value of lane (this ^ O). HIP's own shuffles go through the LDS.
template <int O, class T>
__device__ __forceinline__ T lane_xor(T x) {
    if constexpr (sizeof(T) == 8) {
        uint2 u = __builtin_bit_cast(uint2, x);
        u.x = lane_xor<O>(u.x);
        u.y = lane_xor<O>(u.y);
        return __builtin_bit_cast(T, u);
    } else {
        const unsigned u = __builtin_bit_cast(unsigned, x);
        unsigned r;
        if constexpr (O == 1) {
            r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
        } else if constexpr (O == 2) {
            r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
        } else if constexpr (O == 4) {
            r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
        } else if constexpr (O == 8) {
            r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
        } else {
            static_assert(O == 16, "a wave has 32 lanes");
            r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
        }
        return __builtin_bit_cast(T, r);
    }
}

__device__ __forceinline__ float sum_lanes(float x) {
    x += lane_xor<16>(x);
    x += lane_xor<8>(x);
    x += lane_xor<4>(x);
    x += lane_xor<2>(x);
    return x + lane_xor<1>(x);
}

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    const int32_t i = __builtin_bit_cast(int32_t, f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __builtin_bit_cast(float, o >= 0 ? o : (o ^ 0x7fffffff));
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
__device__ __forceinline__ _Float16 to_half(double v) { return (_Float16) fmaxf(-kHalfMax, fminf((float) v, kHalfMax)); }

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __builtin_bit_cast(uint16_t, (_Float16) v);
    if (half_bits(h) < v && h < 0x7BFFu) ++h;
    return h;
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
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

// Scale and minimum of sub-block `sub` of a Q4_K or Q5_K block (as ggml's get_scale_min_k4).
__device__ __forceinline__ void get_scale_min_k4_u8(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
        m = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
    }
}

// ---- The 4-bit copy ----
// The early returns are safe here: a wave does its own tile and shares nothing with the others of its block.
// Lane (hi, l16) owns row = tile * 16 + l16:
//   pk.x = 8 4-bit nibbles for k = 8*hi .. 8*hi+7
//   pk.y = 8 4-bit nibbles for k = 16 + 8*hi .. 16 + 8*hi+7
__global__ void repack_q8_0_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                       uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                       int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r   = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint32_t px = 0u, py = 0u;
            if (valid) {
                const uint8_t* blk = rsrc + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const uint16_t p0 = pack_q8_hi4(qs, 8 * hi + 0);
                const uint16_t p1 = pack_q8_hi4(qs, 8 * hi + 4);
                const uint16_t p2 = pack_q8_hi4(qs, 16 + 8 * hi + 0);
                const uint16_t p3 = pack_q8_hi4(qs, 16 + 8 * hi + 4);
                px = (uint32_t) p0 | ((uint32_t) p1 << 16);
                py = (uint32_t) p2 | ((uint32_t) p3 << 16);
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = d_bits;
                const float d = half_bits(d_bits);
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c0 = ((int) qs[8 * hi + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + 8 * hi + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq += (double) d * (double) d * (double) lsq;
            } else if (hi == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += lane_xor<16>(err_sq);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq) * kBoundSafety);
        }
    }
}
__global__ void repack_q6_k_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                       uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                       int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    const int r   = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            float w0[8], w1[8];
            float mn = 0.0f, mx = 0.0f;
            if (valid) {
                const uint8_t* blk = rsrc + (size_t) sb * 210u;
                const float d_all = half_bits((uint16_t) blk[208] | ((uint16_t) blk[209] << 8));
                const float ds0 = d_all * (float) reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                const float ds1 = d_all * (float) reinterpret_cast<const int8_t*>(blk + 192)[sub1];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w0[j] = ds0 * (float) decode_q6k_elem(blk, sub0, 8 * hi + j);
                    w1[j] = ds1 * (float) decode_q6k_elem(blk, sub1, 8 * hi + j);
                    mn = fminf(mn, fminf(w0[j], w1[j]));
                    mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) { w0[j] = 0.0f; w1[j] = 0.0f; }
            }
            mn = fminf(mn, lane_xor<16>(mn));
            mx = fmaxf(mx, lane_xor<16>(mx));
            uint32_t px = 0u, py = 0u;
            if (!valid) {
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
            } else {
                const float d32 = fminf(fmaxf(-mn / 8.0f, mx / 7.0f), kHalfMax);
                const _Float16 d_h = (_Float16) (d32);
                const float d_q = (float) (d_h);
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = __builtin_bit_cast(uint16_t, d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, (int) rintf(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, (int) rintf(w1[j] * inv_d))) : 0;
                    px |= (uint32_t) (q0 & 0xF) << (4 * j);
                    py |= (uint32_t) (q1 & 0xF) << (4 * j);
                    const double e0 = (double) w0[j] - (double) d_q * (double) q0;
                    const double e1 = (double) w1[j] - (double) d_q * (double) q1;
                    err_sq += e0 * e0 + e1 * e1;
                }
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += lane_xor<16>(err_sq);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq) * kBoundSafety);
        }
    }
}
template <bool IS_Q5K>
__global__ void repack_q45_k_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                        uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                                        uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint32_t px = 0u, py = 0u;
            if (!valid) {
                if (hi == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
                    m_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
                }
            } else {
                const int sb = b >> 3;
                const int sub = b & 7;
                const int pair = sub >> 1;
                const int sh = 4 * (sub & 1);
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = half_bits((uint16_t) blk[0] | ((uint16_t) blk[1] << 8));
                const float m_all = half_bits((uint16_t) blk[2] | ((uint16_t) blk[3] << 8));
                uint8_t sc_u, mn_u;
                get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const _Float16 d_h = to_half(d_eff);
                const _Float16 m_h = to_half(off_eff);
                const double d_q = (double) (float) (d_h);
                const double off_q = (double) (float) (m_h);
                if (hi == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + l16] = __builtin_bit_cast(uint16_t, d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + l16] = __builtin_bit_cast(uint16_t, m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack8 = [&](int base_k) -> uint32_t {
                    uint32_t out_p = 0u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint32_t) (hi4 & 0xF) << (4 * j);
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            err_sq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint32_t) (hi4 & 0xF) << (4 * j);
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            err_sq += e * e;
                        }
                    }
                    return out_p;
                };
                px = pack8(8 * hi);
                py = pack8(16 + 8 * hi);
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += lane_xor<16>(err_sq);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq) * kBoundSafety);
        }
    }
}

// ---- Stage 0: norms and sums of the tokens ----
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
        const float dx = (float) xt[b].ds[0];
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

// ---- Stage 1 ----

#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_VHEAD_GFX12 1
#define STRATA_VHEAD_WMMA 1
using vhr_i8x8_t  = int __attribute__((ext_vector_type(2)));
using vhr_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ vhr_i32x8_t vhr_wmma_s8(vhr_i8x8_t a, vhr_i8x8_t b, vhr_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
      defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_VHEAD_GFX12 0
#define STRATA_VHEAD_WMMA 1
using vhr_i8x16_t = int __attribute__((ext_vector_type(4)));
using vhr_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ vhr_i32x8_t vhr_wmma_s8_g11(vhr_i8x16_t a, vhr_i8x16_t b, vhr_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#else
#define STRATA_VHEAD_GFX12 0
#define STRATA_VHEAD_WMMA 0
#endif

// MTILE=1 (T<=16), MTILE=2 (T<=32), MTILE=4 (T<=64 single-pass!).
// MODE: 0 = Q8_0, 1 = Q6_K, 2 = Q4_K/Q5_K
template <int MODE, int MTILE = 1>
__global__ void __launch_bounds__(128) vhead_stage1_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled,
    const uint16_t* __restrict__ m_tiled, const uint16_t* __restrict__ rho_sb,
    const Q81Block* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi, float* __restrict__ d_row_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_VHEAD_WMMA
    constexpr bool IS_Q6K  = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int kActPad  = 272;  // 256 bytes and 16 more, so that neighbouring tokens lie in different LDS banks; reads are of 16 bytes
    constexpr int kRows    = MTILE * 16;
    constexpr int kHalves  = STRATA_VHEAD_GFX12 ? 1 : 2;  // of a tile's 16 scales, those a lane needs

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int tile = (int) blockIdx.x * 4 + warp;
    const int n_tiles = (n_out + 15) >> 4;
    const int nb32 = n_in >> 5;

    __shared__ __align__(16) int8_t s_xq[kRows][kActPad];
    __shared__ float s_dx[kRows][8];
    __shared__ float s_xsum[IS_Q6K ? 1 : kRows][8];
    __shared__ float s_xnorm[kRows][kRhoGroups];

    for (int i = tid; i < kRows * kRhoGroups; i += 128) {
        const int t = i / kRhoGroups;
        const int g = i - t * kRhoGroups;
        s_xnorm[t][g] = (t < T) ? x_norm_sb[(size_t) t * kRhoGroups + g] : 0.0f;
    }

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    const bool tile_ok = (tile < n_tiles);
    const uint2* hi2_base = tile_ok ? (hi_tiled + (size_t) tile * (size_t) nb32 * 32u + lane) : nullptr;
    const uint16_t* dt_base = tile_ok ? (d_tiled + (size_t) tile * (size_t) nb32 * 16u) : nullptr;
    const uint16_t* mt_base = (HAS_OFF && tile_ok) ? (m_tiled + (size_t) tile * (size_t) nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < kRows * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[t][b * 32]);
            if (t < T) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = (float) blk.ds[0];
                s_dx[t][b] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[t][b] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[t][b] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(s32[0], s32[1]);
                dst2[1] = make_uint2(s32[2], s32[3]);
                dst2[2] = make_uint2(s32[4], s32[5]);
                dst2[3] = make_uint2(s32[6], s32[7]);
            } else {
                s_dx[t][b] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[t][b] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (tile_ok) {
            // All of the chunk's loads first: they overlap, where the compiler would wait for each before the next.
            uint2 codes[8];
            Half8 scales[8][kHalves], offsets[8][kHalves];
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                codes[b] = hi2_base[(size_t) (k_blk0 + b) * 32u];
#pragma unroll
                for (int i = 0; i < kHalves; ++i) {
                    const size_t at = (size_t) (k_blk0 + b) * 16u + 8 * (STRATA_VHEAD_GFX12 ? hi : i);
                    scales[b][i] = *reinterpret_cast<const Half8*>(dt_base + at);
                    if constexpr (HAS_OFF) offsets[b][i] = *reinterpret_cast<const Half8*>(mt_base + at);
                }
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                loaded(codes[b]);
#pragma unroll
                for (int i = 0; i < kHalves; ++i) {
                    loaded(scales[b][i]);
                    if constexpr (HAS_OFF) loaded(offsets[b][i]);
                }
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint2 pk = codes[b];
#if STRATA_VHEAD_GFX12
                const vhr_i8x8_t a0 = {(int) unpack_s4x4((uint16_t) (pk.x & 0xFFFFu)),
                                       (int) unpack_s4x4((uint16_t) (pk.x >> 16))};
                const vhr_i8x8_t a1 = {(int) unpack_s4x4((uint16_t) (pk.y & 0xFFFFu)),
                                       (int) unpack_s4x4((uint16_t) (pk.y >> 16))};

#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 b0v = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 8 * hi]);
                    const int2 b1v = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + 8 * hi]);
                    vhr_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = vhr_wmma_s8(a0, vhr_i8x8_t{b0v.x, b0v.y}, d);
                    d = vhr_wmma_s8(a1, vhr_i8x8_t{b1v.x, b1v.y}, d);
                    const float dx = s_dx[tk][b];
                    const float xs = IS_Q6K ? 0.0f : s_xsum[tk][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float dw = (float) scales[b][0].v[k], fv = static_cast<float>(d[k]);
                        if constexpr (IS_Q6K) {
                            acc[mt][k] = fmaf(dw * dx, fv, acc[mt][k]);
                        } else if constexpr (HAS_OFF) {
                            acc[mt][k] = fmaf(dw * dx, fv, fmaf((float) offsets[b][0].v[k], xs, acc[mt][k]));
                        } else {
                            acc[mt][k] = fmaf(dw, fmaf(dx, fv, xs), acc[mt][k]);
                        }
                    }
                }
#else
                const int px0 = (int) unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
                const int px1 = (int) unpack_s4x4((uint16_t) (pk.x >> 16));
                const int py0 = (int) unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
                const int py1 = (int) unpack_s4x4((uint16_t) (pk.y >> 16));
                const int ox0 = lane_xor<16>(px0);
                const int ox1 = lane_xor<16>(px1);
                const int oy0 = lane_xor<16>(py0);
                const int oy1 = lane_xor<16>(py1);
                const vhr_i8x16_t a0 = { hi == 0 ? px0 : ox0, hi == 0 ? px1 : ox1,
                                         hi == 0 ? ox0 : px0, hi == 0 ? ox1 : px1 };
                const vhr_i8x16_t a1 = { hi == 0 ? py0 : oy0, hi == 0 ? py1 : oy1,
                                         hi == 0 ? oy0 : py0, hi == 0 ? oy1 : py1 };

                float dw_r[8], ov_r[8];  // of the 8 rows whose sums this lane gets
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int at = 2 * (k & 3);
                    dw_r[k] = (float) (hi == 0 ? scales[b][k >> 2].v[at] : scales[b][k >> 2].v[at + 1]);
                    if constexpr (HAS_OFF) ov_r[k] = (float) (hi == 0 ? offsets[b][k >> 2].v[at] : offsets[b][k >> 2].v[at + 1]);
                }

#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int4 b0v = *reinterpret_cast<const int4*>(&s_xq[tk][b * 32 + 0]);
                    const int4 b1v = *reinterpret_cast<const int4*>(&s_xq[tk][b * 32 + 16]);
                    vhr_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = vhr_wmma_s8_g11(a0, vhr_i8x16_t{b0v.x, b0v.y, b0v.z, b0v.w}, d);
                    d = vhr_wmma_s8_g11(a1, vhr_i8x16_t{b1v.x, b1v.y, b1v.z, b1v.w}, d);
                    const float dx = s_dx[tk][b];
                    const float xs = IS_Q6K ? 0.0f : s_xsum[tk][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float fv = static_cast<float>(d[k]);
                        if constexpr (IS_Q6K) {
                            acc[mt][k] = fmaf(dw_r[k] * dx, fv, acc[mt][k]);
                        } else if constexpr (HAS_OFF) {
                            acc[mt][k] = fmaf(dw_r[k] * dx, fv, fmaf(ov_r[k], xs, acc[mt][k]));
                        } else {
                            acc[mt][k] = fmaf(dw_r[k], fmaf(dx, fv, xs), acc[mt][k]);
                        }
                    }
                }
#endif
            }
        }
        __syncthreads();
    }

    if (!tile_ok) return;  // only now: until here the wave filled its part of the LDS for the others

    float best_hi[MTILE], best_lo[MTILE], best_ap[MTILE];
    int   best_r[MTILE];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        best_hi[mt] = -1.0e30f;
        best_lo[mt] = -1.0e30f;
        best_ap[mt] = -1.0e30f;
        best_r[mt]  = n_out - 1;
    }

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = tile * 16 + (STRATA_VHEAD_GFX12 ? (8 * hi + k) : (2 * k + hi));
        if (r < n_out) {
            const Half8 rpk = *reinterpret_cast<const Half8*>(rho_sb + (size_t) r * kRhoGroups);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < T) {
                    float rad = 0.0f;
#pragma unroll
                    for (int j = 0; j < kRhoGroups; ++j) rad = fmaf((float) rpk.v[j], s_xnorm[tk][j], rad);
                    const float ap = acc[mt][k];
                    rad += 1e-3f * fabsf(ap) + 1e-4f;  // for the rounding of the sums
                    if (!(rad <= 1e30f)) rad = 1e30f;   // an infinite norm, also times zero: the row stays
                    const float hi_v = ap + rad;
                    const float lo_v = ap - rad;
                    d_row_hi[(size_t) r * T + tk] = hi_v;
                    if (hi_v > best_hi[mt]) best_hi[mt] = hi_v;
                    if (lo_v > best_lo[mt]) best_lo[mt] = lo_v;
                    if (ap > best_ap[mt] || (ap == best_ap[mt] && r < best_r[mt])) {
                        best_ap[mt] = ap;
                        best_r[mt] = r;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        const float o_hi = lane_xor<16>(best_hi[mt]);
        const float o_lo = lane_xor<16>(best_lo[mt]);
        const float o_ap = lane_xor<16>(best_ap[mt]);
        const int   o_r  = lane_xor<16>(best_r[mt]);
        if (o_hi > best_hi[mt]) best_hi[mt] = o_hi;
        if (o_lo > best_lo[mt]) best_lo[mt] = o_lo;
        if (o_ap > best_ap[mt] || (o_ap == best_ap[mt] && o_r < best_r[mt])) { best_ap[mt] = o_ap; best_r[mt] = o_r; }

        if (hi == 0 && tk < T) {
            d_tile_hi[(size_t) tile * T + tk] = best_hi[mt];
            if (best_lo[mt] > -1.0e29f) atomic_max_float(d_max_lo + tk, best_lo[mt]);
            if (best_ap[mt] > -1.0e29f) atomicMax(d_seed_best + tk, pack_val_row(best_ap[mt], best_r[mt]));
        }
    }
#else
    (void) hi_tiled; (void) d_tiled; (void) m_tiled; (void) rho_sb; (void) xq;
    (void) x_norm_sb; (void) x_sum; (void) n_in; (void) n_out; (void) T;
    (void) d_max_lo; (void) d_tile_hi; (void) d_row_hi; (void) d_seed_best;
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

struct Words {  // at an even address
    uint32_t w[8];
} __attribute__((packed, aligned(2)));

__device__ __forceinline__ Words words_at(const uint8_t* p) { return *reinterpret_cast<const Words*>(p); }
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
    const float dx = (float) x.ds[0];
    int dot0 = 0, dot1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dot0 = dp4a(p.w[j], v.w[j], dot0);
        dot1 = dp4a(p.w[4 + j], v.w[4 + j], dot1);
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

// The seed: one wave for each token.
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

// ---- Stage 2: a wave for each tile, with up to NT tokens that need the tile ----
// A row that several tokens need is read and unpacked once. Lane t looks after token t0 + t.
template <int TYPE, int NT>
__global__ void __launch_bounds__(128) vhead_stage2_tiles_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, const float* __restrict__ x_sum, int n_in, int n_out, int n_tiles,
    int T, const int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi, const float* __restrict__ d_row_hi,
    unsigned long long* __restrict__ d_best) {
    static_assert(NT <= 32, "a lane for each token");
    const int tile = (int) blockIdx.x * 4 + (int) (threadIdx.x >> 5);
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int nb32 = n_in >> 5;
    const int t0 = (int) blockIdx.y * NT;
    const bool token = lane < NT && t0 + lane < T;
    const float final_lo = token ? ordered_to_float(d_max_lo[t0 + lane]) : 0.0f;
    // !(<): a bound that is not a number keeps the row
    if (__builtin_amdgcn_ballot_w32(token && !(d_tile_hi[(size_t) tile * T + t0 + lane] < final_lo)) == 0u) return;

    unsigned long long best = 0ull;
    const int r_end = min(tile * 16 + 16, n_out);
    for (int row = tile * 16; row < r_end; ++row) {
        const uint32_t wanted = __builtin_amdgcn_ballot_w32(token && !(d_row_hi[(size_t) row * T + t0 + lane] < final_lo));
        if (wanted == 0u) continue;
        const uint8_t* rsrc = raw_w + (size_t) row * row_bytes<TYPE>(n_in);
        float sum[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) sum[t] = 0.0f;
        for (int b = lane; b < nb32; b += 32) {
            const Piece<TYPE> p = read_piece<TYPE>(rsrc, b);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const size_t at = (size_t) (t0 + t) * nb32 + b;
                if (wanted >> t & 1u) sum[t] = add_piece(p, xq[at], x_sum[at], sum[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (!(wanted >> t & 1u)) continue;
            const float val = sum_lanes(sum[t]);
            if (lane == t) best = max(best, pack_val_row(val, row));
        }
    }
    if (best != 0ull) atomicMax(d_best + t0 + lane, best);
}

__global__ void vhead_extract_tokens_kernel(const unsigned long long* __restrict__ d_best, int T,
                                            int32_t* __restrict__ out_tokens) {
    const int t = (int) threadIdx.x;
    if (t < T) out_tokens[t] = (int32_t) (0xFFFFFFFFu - (uint32_t) (d_best[t] & 0xFFFFFFFFull));
}

template <int TYPE>
void launch_argmax(BitplaneHeadHandle* h, const Q81Block* xq, int T, int32_t* out_tokens, hipStream_t s) {
    constexpr int MODE = TYPE == kTypeQ8_0 ? 0 : TYPE == kTypeQ6_K ? 1 : 2;
    const auto* raw_w = static_cast<const uint8_t*>(h->raw_w);
    vhead_prep_kernel<<<(unsigned) T, 128, 0, s>>>(xq, h->n_in, T, h->d_x_norm_sb,
                                                   h->d_x_sum, h->d_max_lo, h->d_seed_best, h->d_best);
    const auto stage1 = [&](auto kernel) {
        kernel<<<(unsigned) ((h->n_tiles + 3) / 4), 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq, h->d_x_norm_sb,
                                                                 h->d_x_sum, h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_row_hi, h->d_seed_best);
    };
    if (T <= 16) stage1(vhead_stage1_kernel<MODE, 1>);
    else if (T <= 32) stage1(vhead_stage1_kernel<MODE, 2>);
    else stage1(vhead_stage1_kernel<MODE, 4>);
    vhead_eval_seed_kernel<TYPE><<<(unsigned) T, 32, 0, s>>>(raw_w, xq, h->d_x_sum, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
    const auto stage2 = [&](auto kernel, unsigned tokens) {
        kernel<<<dim3((unsigned) ((h->n_tiles + 3) / 4), (T + tokens - 1) / tokens), 128, 0, s>>>(
            raw_w, xq, h->d_x_sum, h->n_in, h->n_out, h->n_tiles, T, h->d_max_lo, h->d_tile_hi, h->d_row_hi, h->d_best);
    };
    if (T <= 4) stage2(vhead_stage2_tiles_kernel<TYPE, 4>, 4);
    else stage2(vhead_stage2_tiles_kernel<TYPE, 16>, 16);
    vhead_extract_tokens_kernel<<<1, BitplaneHeadHandle::kMaxT, 0, s>>>(h->d_best, T, out_tokens);
}

}  // namespace

bool vhead_bitplane_supported() {
    int dev = 0;
    hipDeviceProp_t p;
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) return false;
    const char* cards[] = {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201"};
    for (const char* name : cards)
        if (!std::strcmp(p.gcnArchName, name)) return true;  // a card with features in its name (":sramecc+") is none of these
    return false;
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

    bool ok = hipMalloc(&h->hi_tiled, hi_bytes) == hipSuccess &&
              hipMalloc(&h->d_tiled, d_bytes) == hipSuccess &&
              (!has_off || hipMalloc(&h->m_tiled, m_bytes) == hipSuccess) &&
              hipMalloc(&h->rho_sb, rho_bytes) == hipSuccess &&
              hipMalloc(&h->d_x_norm_sb, scratch_xnorm_sb) == hipSuccess &&
              hipMalloc(&h->d_x_sum, scratch_xsum) == hipSuccess &&
              hipMalloc(&h->d_max_lo, scratch_maxlo) == hipSuccess &&
              hipMalloc(&h->d_tile_hi, scratch_tilehi) == hipSuccess &&
              hipMalloc(&h->d_row_hi, scratch_rowhi) == hipSuccess &&
              hipMalloc(&h->d_seed_best, scratch_seed) == hipSuccess &&
              hipMalloc(&h->d_best, scratch_best) == hipSuccess;
    if (!ok) {
        (void) hipGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    h->total_bytes = hi_bytes + d_bytes + m_bytes + rho_bytes + scratch_xnorm_sb +
                     scratch_xsum + scratch_maxlo + scratch_tilehi + scratch_rowhi + scratch_seed + scratch_best;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ4_K) {
        repack_q45_k_kernel<false><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                        h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ5_K) {
        repack_q45_k_kernel<true><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                       h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else {
        repack_q6_k_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    }
    if (hipDeviceSynchronize() != hipSuccess) {
        (void) hipGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    return h;
}

void vhead_bitplane_destroy(BitplaneHeadHandle* h) {
    if (h == nullptr) return;
    (void) hipFree(h->hi_tiled);
    (void) hipFree(h->d_tiled);
    (void) hipFree(h->m_tiled);
    (void) hipFree(h->rho_sb);
    (void) hipFree(h->d_x_norm_sb);
    (void) hipFree(h->d_x_sum);
    (void) hipFree(h->d_max_lo);
    (void) hipFree(h->d_tile_hi);
    (void) hipFree(h->d_row_hi);
    (void) hipFree(h->d_seed_best);
    (void) hipFree(h->d_best);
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
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    (void) hipGetLastError();
    if (h->type == kTypeQ8_0) launch_argmax<kTypeQ8_0>(h, xq, T, out_tokens, s);
    else if (h->type == kTypeQ4_K) launch_argmax<kTypeQ4_K>(h, xq, T, out_tokens, s);
    else if (h->type == kTypeQ5_K) launch_argmax<kTypeQ5_K>(h, xq, T, out_tokens, s);
    else launch_argmax<kTypeQ6_K>(h, xq, T, out_tokens, s);
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::kernels
