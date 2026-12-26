// Mixture-of-experts with NVFP4 weights and activations rounded to NVFP4, on Blackwell's 4-bit tensor cores.
// LOSSY: not the operation `experts` of SPEC.md but an approximation of it; experts_fp4.h says what is rounded.
//
// From Strata (https://github.com/Niko1221/Strata at 464a7bde8c67caf98a65a971fa8bc9856720941c,
// engine/src/prefill/moe_fp4_tc.cu), changed as impl.json says.
//
// MIT License. Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Mark Dierolf (the plan of a batch, the launches and the packing). Full text: LICENSE.
#include "experts_fp4.h"

#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include "picks.cuh"

namespace {

using namespace moe_tr;

constexpr int AB = 80;           // bytes of 64 activations: 32 of codes, 4 scales, a float32 for all, 40 unused
constexpr int K_STEP = 64;
constexpr int BS_NVFP4 = 36;     // bytes of 64 weights: 4 scales, 32 of codes
constexpr int NT = 512;          // 16 warps: wf in 0..3 (64 weight rows each), wn in 0..3 (16 picks each)
constexpr int TR = ITEM;         // picks of a tile
constexpr int WR = 256;          // weight rows of a tile: of gate and up 128 each
constexpr int W_STRIDE = 48;     // 32 bytes of codes and 16 unused, against bank conflicts
constexpr int A_STRIDE = 48;
static_assert(TR == 64, "as the kernel is laid out");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300
#define STRATA_FP4 1

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp16_async(void* dst_smem, const void* src_glob) {
    const uint32_t d = smem_u32(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src_glob));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n"); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p)); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                   uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// v rounded to E4M3 without a sign, its code and its value.
__device__ __forceinline__ uint8_t encode_ue4m3(float x, float& decoded_scale) {
    if (!(x > 0.0f)) {
        decoded_scale = 0.0f;
        return 0;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded_scale = (float) fp8;
    return fp8.__x;
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float v_lo, float v_hi) {
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
}

__device__ __forceinline__ float reciprocal(float v) { return v > 0.0f ? 1.0f / v : 0.0f; }
#endif

// x [blocks * 64] -> [blocks][AB]. 16 columns share an E4M3 scale and 64 a float32, their largest magnitude / 2688. A NaN or an
// infinity makes that float32 a NaN, and with it the results.
__global__ void __launch_bounds__(256) round_activations(const float* __restrict__ x, size_t blocks, uint8_t* __restrict__ xa) {
    WAIT_FOR_PREVIOUS();
#if defined(STRATA_FP4)
    const size_t w = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, sub = lane >> 3, j = lane & 7;
    if (w >= blocks) return;  // whole warps
    const float v0 = x[w * 64 + 16 * sub + j], v1 = x[w * 64 + 16 * sub + 8 + j];
    const bool bad = __any_sync(0xffffffffu, !isfinite(v0) || !isfinite(v1));
    float am_sub = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));
    float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 8));
    am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 16));
    const float g = am_64 * (1.0f / (6.0f * 448.0f));
    float s = 0.0f;
    const uint8_t code = encode_ue4m3(g > 0.0f ? am_sub / (g * 6.0f) : 0.0f, s);
    const float inv = reciprocal(g * s);
    uint8_t* out = xa + w * AB;
    out[lane] = pack_e2m1x2(v0 * inv, v1 * inv);
    if (j == 0) out[32 + sub] = code;
    if (lane == 0) *reinterpret_cast<float*>(out + 36) = bad ? NAN : g;
#endif
}

// The weights as the products read them: 64 columns together, the four scales first, then the codes with column j + 8 of each
// 16 in the upper half of column j's byte. [experts][gate, up, down][rows][columns / 64][36].
__global__ void pack(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int n, size_t per_expert, int which, uint8_t* __restrict__ out) {
    WAIT_FOR_PREVIOUS();
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * per_expert) return;
    uint8_t* o = out + (i / per_expert * 3 * per_expert + which * per_expert + i % per_expert) * BS_NVFP4;
    for (int s = 0; s < 4; ++s) o[s] = scales[i * 4 + s];
    for (int s = 0; s < 4; ++s)
        for (int j = 0; j < 8; ++j) {
            const uint8_t low = codes[i * 32 + s * 8 + j / 2], high = codes[i * 32 + s * 8 + 4 + j / 2];
            const int shift = 4 * (j & 1);
            o[4 + s * 8 + j] = uint8_t((low >> shift & 15) | (high >> shift & 15) << 4);
        }
}

__global__ void reciprocals(const float* __restrict__ gate, const float* __restrict__ up, const float* __restrict__ down, int n, float4* __restrict__ out) {
    WAIT_FOR_PREVIOUS();
    const int e = threadIdx.x + blockIdx.x * blockDim.x;
    if (e < n) out[e] = make_float4(1.0f / gate[e], 1.0f / up[e], 1.0f / down[e], 0.0f);
}

// gate and up with the activation (GU), or down. The blocks of 512 threads walk over the tiles until none is left.
//   - 512 threads (16 warps): wf = warp >> 2 (0..3: 64 weight rows each = 256 rows), wn = warp & 3 (0..3: 16 routed rows each = 64 rows).
template <bool GU>
__global__ void __launch_bounds__(NT, 1) products(const uint8_t* __restrict__ blocks, const float4* __restrict__ globals, int h, int ffn, int k,
                                                 const int* __restrict__ sorted, const Item* __restrict__ items, const int* __restrict__ total,
                                                 const uint8_t* __restrict__ act, uint8_t* __restrict__ out, float* __restrict__ dm) {
    WAIT_FOR_PREVIOUS();
#if defined(STRATA_FP4)
    const int rows_n = GU ? 2 * ffn : h, columns = GU ? h : ffn;
    const int NS = columns / K_STEP, NFB = rows_n / WR;
    const size_t ACT_ROW_BYTES = size_t(NS) * AB, H_ROW_BYTES = size_t(ffn / K_STEP) * AB, row_bytes = size_t(NS) * BS_NVFP4;
    const size_t gate_bytes = size_t(ffn) * (h / K_STEP) * BS_NVFP4;  // of gate, and of up and down as well

    __shared__ alignas(16) uint8_t s_wqs[2][WR * W_STRIDE]; // 2 * 12,288 = 24,576 B
    __shared__ alignas(16) uint8_t s_aqs[2][TR * A_STRIDE]; // 2 *  3,072 =  6,144 B
    __shared__ uint32_t s_wsc[2][WR];                       // 2 *  1,024 =  2,048 B
    __shared__ uint32_t s_asc[2][TR];                       // 2 *    256 =    512 B
    __shared__ float s_agb[2][TR];                          // 2 *    256 =    512 B
    __shared__ int32_t s_row[TR];                           //                 256 B
    __shared__ float s_am32[4][TR];                         //               1,024 B (total 35,072 B)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf = warp >> 2;          // 0..3: 64 weight rows per wf (256 weight rows/CTA)
    const int wn = warp & 3;           // 0..3: 16 routed rows per wn
    const int nb0 = 16 * wn;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;

    const int rl = tid >> 3;           // 0..63: row offset within 64-row quarter
    const int lc = tid & 7;            // 0..7: 8 consecutive lanes load 32 contiguous bytes of qs!

    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * W_STRIDE + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * A_STRIDE + 16 * (lm & 1);

    const int nwork = *total * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const Item it = items[w / NFB];
        const int fb = w % NFB, row0 = it.first, nrows = it.count;
        const uint8_t* const blob = blocks + 3 * gate_bytes * it.expert;
        const int rbase = fb * WR;

        const float s_gate = globals[it.expert].x, s_up = globals[it.expert].y, s_down = globals[it.expert].z;

        // Precompute the 4 row pointers owned by lane-group `rl` (rows rl, rl+64, rl+128, rl+192).
        auto row_ptr = [&](int row) -> const uint8_t* {
            if constexpr (GU) {
                return blob + ((row & 8) ? gate_bytes : 0) +
                       (size_t) (fb * (WR / 2) + 8 * (row >> 4) + (row & 7)) * row_bytes;
            } else {
                return blob + 2 * gate_bytes + (size_t) (rbase + row) * row_bytes;
            }
        };
        const uint8_t* const wr0 = row_ptr(rl);
        const uint8_t* const wr1 = row_ptr(rl + 64);
        const uint8_t* const wr2 = row_ptr(rl + 128);
        const uint8_t* const wr3 = row_ptr(rl + 192);
        if (lc == 0) {
            pf_l2(wr0); pf_l2(wr1); pf_l2(wr2); pf_l2(wr3);
            if (NS > 3) {
                pf_l2(wr0 + 3 * BS_NVFP4); pf_l2(wr1 + 3 * BS_NVFP4);
                pf_l2(wr2 + 3 * BS_NVFP4); pf_l2(wr3 + 3 * BS_NVFP4);
            }
        }

        __syncthreads();
        if (tid < TR) {
            s_row[tid] = tid < nrows ? (GU ? sorted[row0 + tid] / k : (row0 + tid)) : -1;
            if (tid >= nrows) {
                s_asc[0][tid] = 0u; s_asc[1][tid] = 0u;
                s_agb[0][tid] = 0.0f; s_agb[1][tid] = 0.0f;
                uint4* z0 = (uint4*) (s_aqs[0] + tid * A_STRIDE);
                uint4* z1 = (uint4*) (s_aqs[1] + tid * A_STRIDE);
                z0[0] = make_uint4(0u, 0u, 0u, 0u); z0[1] = make_uint4(0u, 0u, 0u, 0u);
                z1[0] = make_uint4(0u, 0u, 0u, 0u); z1[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        auto issue_act = [&](int st, int buf) {
            if (tid < 2 * TR) {
                const int r = tid >> 1;
                const int h = tid & 1;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) s_row[r] * ACT_ROW_BYTES + (size_t) st * AB;
                    cp16_async(s_aqs[buf] + r * A_STRIDE + 16 * h, ap + 16 * h);
                }
            } else if (tid < 3 * TR) {
                const int r = tid - 2 * TR;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) s_row[r] * ACT_ROW_BYTES + (size_t) st * AB;
                    const uint2 meta = *(const uint2*) (ap + 32);
                    s_asc[buf][r] = meta.x;
                    s_agb[buf][r] = __uint_as_float(meta.y);
                }
            }
            cp_commit();
        };

        auto load_w_regs = [&](int st, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t& wsc) {
            const size_t sb = (size_t) st * BS_NVFP4;
            const size_t qo = sb + 4 + (size_t) lc * 4;
            q0 = *reinterpret_cast<const uint32_t*>(wr0 + qo);
            q1 = *reinterpret_cast<const uint32_t*>(wr1 + qo);
            q2 = *reinterpret_cast<const uint32_t*>(wr2 + qo);
            q3 = *reinterpret_cast<const uint32_t*>(wr3 + qo);
            if (lc == 0) wsc = *reinterpret_cast<const uint32_t*>(wr0 + sb);
            else if (lc == 1) wsc = *reinterpret_cast<const uint32_t*>(wr1 + sb);
            else if (lc == 2) wsc = *reinterpret_cast<const uint32_t*>(wr2 + sb);
            else if (lc == 3) wsc = *reinterpret_cast<const uint32_t*>(wr3 + sb);
            else wsc = 0u;
        };

        auto store_w_smem = [&](int buf, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t wsc) {
            *(uint32_t*) (s_wqs[buf] + (rl + 0) * W_STRIDE + lc * 4) = q0;
            *(uint32_t*) (s_wqs[buf] + (rl + 64) * W_STRIDE + lc * 4) = q1;
            *(uint32_t*) (s_wqs[buf] + (rl + 128) * W_STRIDE + lc * 4) = q2;
            *(uint32_t*) (s_wqs[buf] + (rl + 192) * W_STRIDE + lc * 4) = q3;
            if (lc < 4) s_wsc[buf][lc * 64 + rl] = wsc;
        };

        // Stage 0 prologue.
        uint32_t wq0 = 0u, wq1 = 0u, wq2 = 0u, wq3 = 0u, wsc = 0u;
        issue_act(0, 0);
        load_w_regs(0, wq0, wq1, wq2, wq3, wsc);
        store_w_smem(0, wq0, wq1, wq2, wq3, wsc);

        float acc[4][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        for (int st = 0; st < NS; ++st) {
            const int buf = st & 1;
            const int nxt = buf ^ 1;
            cp_wait0();
            __syncthreads();

            // Issue stage st+1 async activation DMA + non-blocking global weight loads into registers BEFORE MMA!
            if (st + 1 < NS) {
                issue_act(st + 1, nxt);
                load_w_regs(st + 1, wq0, wq1, wq2, wq3, wsc);
                if (lc == 0 && ((st & 3) == 0) && st + 4 < NS) {
                    const size_t pf = (size_t) (st + 4) * BS_NVFP4;
                    pf_l2(wr0 + pf); pf_l2(wr1 + pf); pf_l2(wr2 + pf); pf_l2(wr3 + pf);
                }
            }

            if (on0) {
                uint32_t bq[4];
                ldsm4(bq, s_aqs[buf] + b_off);
                const uint32_t sfb0 = s_asc[buf][nb0 + g];
                const uint32_t sfb1 = on1 ? s_asc[buf][nb0 + 8 + g] : 0u;
                const float gb00 = s_agb[buf][nb0 + 2 * tig + 0];
                const float gb01 = s_agb[buf][nb0 + 2 * tig + 1];
                const float gb10 = on1 ? s_agb[buf][nb0 + 8 + 2 * tig + 0] : 0.0f;
                const float gb11 = on1 ? s_agb[buf][nb0 + 8 + 2 * tig + 1] : 0.0f;

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    ldsm4(a, s_wqs[buf] + a_off + 16 * i * W_STRIDE);
                    const uint32_t sfa = s_wsc[buf][64 * wf + 16 * i + tidx_a];

                    float d0[4] = {};
                    mma_nvfp4_m16n8k64(d0, a, bq[0], bq[1], sfa, sfb0);
                    acc[i][0][0] = fmaf(d0[0], gb00, acc[i][0][0]);
                    acc[i][0][1] = fmaf(d0[1], gb01, acc[i][0][1]);
                    acc[i][0][2] = fmaf(d0[2], gb00, acc[i][0][2]);
                    acc[i][0][3] = fmaf(d0[3], gb01, acc[i][0][3]);

                    if (on1) {
                        float d1[4] = {};
                        mma_nvfp4_m16n8k64(d1, a, bq[2], bq[3], sfa, sfb1);
                        acc[i][1][0] = fmaf(d1[0], gb10, acc[i][1][0]);
                        acc[i][1][1] = fmaf(d1[1], gb11, acc[i][1][1]);
                        acc[i][1][2] = fmaf(d1[2], gb10, acc[i][1][2]);
                        acc[i][1][3] = fmaf(d1[3], gb11, acc[i][1][3]);
                    }
                }
            }

            // Store prefetched stage st+1 weights into `nxt` smem AFTER MMA finishes reading `buf`!
            if (st + 1 < NS) {
                store_w_smem(nxt, wq0, wq1, wq2, wq3, wsc);
            }
        }

        if constexpr (GU) {
            float h_val[2][2][4] = {};
            float am_sub0[2][2] = {}, am_sub1[2][2] = {};
            if (on0) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gt = acc[i][n][c] * s_gate;
                            const float up = acc[i][n][2 + c] * s_up;
                            const float hv = (gt / (1.0f + __expf(-gt))) * up;
                            h_val[n][c][i] = hv;
                        }
                        float a0 = fmaxf(fabsf(h_val[n][c][0]), fabsf(h_val[n][c][1]));
                        float a1 = fmaxf(fabsf(h_val[n][c][2]), fabsf(h_val[n][c][3]));
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) {
                            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                        }
                        am_sub0[n][c] = a0;
                        am_sub1[n][c] = a1;
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (g == 0 && r < TR) s_am32[wf][r] = fmaxf(a0, a1);
                    }
                }
            }
            __syncthreads();
            if (on0) {
                const int wf_pair = wf >> 1;
                const int wf_half = wf & 1;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float am_64 = fmaxf(s_am32[2 * wf_pair + 0][r], s_am32[2 * wf_pair + 1][r]);
                            const float g_blk = am_64 * (1.0f / (6.0f * 448.0f));
                            float s0 = 0.0f, s1 = 0.0f;
                            const uint8_t d0 = encode_ue4m3(g_blk > 0.0f ? am_sub0[n][c] / (g_blk * 6.0f) : 0.0f, s0);
                            const uint8_t d1 = encode_ue4m3(g_blk > 0.0f ? am_sub1[n][c] / (g_blk * 6.0f) : 0.0f, s1);
                            const float inv0 = reciprocal(g_blk * s0), inv1 = reciprocal(g_blk * s1);
                            const float q00 = h_val[n][c][0] * inv0, q01 = h_val[n][c][1] * inv0;
                            const float q10 = h_val[n][c][2] * inv1, q11 = h_val[n][c][3] * inv1;

                            uint8_t* dst_slot = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) (2 * fb + wf_pair) * AB;
                            dst_slot[16 * wf_half + 0 + g] = pack_e2m1x2(q00, q01);
                            dst_slot[16 * wf_half + 8 + g] = pack_e2m1x2(q10, q11);
                            if (g == 0) {
                                dst_slot[32 + 2 * wf_half + 0] = d0;
                                dst_slot[32 + 2 * wf_half + 1] = d1;
                                if (wf_half == 0) *(float*) (dst_slot + 36) = g_blk;
                            }
                        }
                    }
                }
            }
        } else if (on0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) {
                            dm[(size_t) sorted[row0 + r] * h + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] =
                                acc[i][n][q] * s_down;
                        }
                    }
                }
            }
        }
    }
#endif
}

// ---- Launching ----

struct Scratch {
    int *sorted, *total;
    Item* items;
    uint8_t *x, *f;
    float* out;
    size_t bytes;
};
Scratch carve(void* p, int n, int k, int h, int ffn, int m) {
    Pieces s{reinterpret_cast<uintptr_t>(p)};
    const size_t picks = size_t(m) * k;
    Scratch z;
    z.sorted = s.take<int>(picks);
    z.total = s.take<int>(1);
    z.items = s.take<Item>(picks / ITEM + n);
    z.x = s.take<uint8_t>(size_t(m) * (h / 64) * AB);
    z.f = s.take<uint8_t>(picks * (ffn / 64) * AB);
    z.out = s.take<float>(picks * h);
    z.bytes = s.used;
    return z;
}

size_t weight_bytes(int n, int h, int ffn) { return (3 * size_t(n) * ffn * (h / 64) * BS_NVFP4 + 255) / 256 * 256; }

Card checked(int n, int h, int ffn) {
    const Card c = card();
    if (c.major != 12) throw std::runtime_error("needs compute capability 12.x: no other card has this product");
    if (n < 1 || n > MAX_EXPERTS) throw std::runtime_error("1 to 512 experts");
    if (h < 1 || ffn < 1 || h % 256 || ffn % 128) throw std::runtime_error("h must be a multiple of 256 and ffn of 128");
    return c;
}

}  // namespace

const char* moe_strata_fp4_error() { return error_text; }

size_t moe_strata_fp4_packed_bytes(int n, int h, int ffn) { return weight_bytes(n, h, ffn) + n * sizeof(float4); }
size_t moe_strata_fp4_scratch_bytes(int n, int k, int h, int ffn, int m) { return carve(nullptr, n, k, h, ffn, m).bytes; }

int moe_strata_fp4_pack(const uint8_t* const w[3], const uint8_t* const scale[3], const float* const global[3], int n, int h, int ffn,
                        void* packed, cudaStream_t stream) {
    return guarded([&] {
        const Card c = checked(n, h, ffn);
        const size_t per_expert = size_t(ffn) * (h / 64);
        uint8_t* const blocks = static_cast<uint8_t*>(packed);
        for (int i = 0; i < 3; ++i)
            launch(c, pack, dim3(unsigned((n * per_expert + 255) / 256)), 256, 0, stream, w[i], scale[i], n, per_expert, i, blocks);
        launch(c, reciprocals, dim3((n + 255) / 256), 256, 0, stream, global[0], global[1], global[2], n,
               reinterpret_cast<float4*>(blocks + weight_bytes(n, h, ffn)));
    });
}

int moe_strata_fp4_experts(const void* packed, int n, int h, int ffn, const int* idx, const float* weight, int k, const float* x, int m,
                           float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const Card c = checked(n, h, ffn);
        if (m < 1 || k < 1 || m > 65535 || size_t(m) * k > 0x7fffffff / 2) throw std::runtime_error("1 to 65,535 tokens");
        const Scratch z = carve(scratch, n, k, h, ffn, m);
        const uint8_t* const blocks = static_cast<const uint8_t*>(packed);
        const float4* const globals = reinterpret_cast<const float4*>(blocks + weight_bytes(n, h, ffn));
        const int picks = m * k, tiles = picks / ITEM + (picks < n ? picks : n);
        const size_t slots = size_t(m) * (h / 64);
        const auto grid = [&](int across) {  // about as many blocks as the card holds at once
            const size_t work = size_t(tiles) * across;
            return dim3(unsigned(work < size_t(2 * c.sms) ? work : size_t(2 * c.sms)));
        };
        launch(c, round_activations, dim3(unsigned((slots + 7) / 8)), 256, 0, stream, x, slots, z.x);
        launch(c, make_plan, dim3(1), 512, 0, stream, idx, picks, n, z.sorted, z.items, z.total);
        launch(c, products<true>, grid(2 * ffn / WR), NT, 0, stream, blocks, globals, h, ffn, k, z.sorted, z.items, z.total, z.x, z.f, nullptr);
        launch(c, products<false>, grid(h / WR), NT, 0, stream, blocks, globals, h, ffn, k, z.sorted, z.items, z.total, z.f, nullptr, z.out);
        launch(c, combine, dim3(m, h / 256), 256, 0, stream, z.out, idx, weight, n, k, y, h);
    });
}
