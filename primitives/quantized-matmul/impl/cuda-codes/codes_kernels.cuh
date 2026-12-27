// The kernels: `q8_gemv` for a few tokens, `codes_mma_i8` and `codes_mma_f16` for more. `codes_launch.cuh` chooses among them.
// Derived in part from ggml (MIT, Copyright (c) 2023-2026 The ggml authors): see LICENSE.
#pragma once
#include "codes_decode.cuh"

#include <algorithm>
#include <cmath>

// Kernels launched with programmatic dependent launch may start while the kernel before them still runs. Each waits for it before
// it reads what that one wrote, and lets the kernel after it start.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define CODES_WAIT()                                                    \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#define CODES_EARLY()                                                   \
    do {                                                                \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
    } while (0)
#else
#define CODES_WAIT() \
    do {             \
    } while (0)
#define CODES_EARLY() CODES_WAIT()
#endif

namespace gguf_codes {

__device__ __forceinline__ int sum16(int v) {
#pragma unroll
    for (int off = 8; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// x [m][K] f32 -> Q8In (a warp a 32-column block, a value a lane; grid (blocks / 8, m)).
// `q8_gemv` over these rows follows at once and brings its weight rows toward L2 while it waits, so it is let in before
// this kernel's own wait.
static __global__ void __launch_bounds__(256) q8_quantize(const float* __restrict__ x, int K, int8_t* __restrict__ q, float* __restrict__ d,
                                                   float* __restrict__ s, size_t plane) {
    CODES_EARLY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp, nb = K / 32, row = blockIdx.y;
    if (b >= nb) return;
    const size_t at = size_t(row) * K + size_t(b) * 32 + lane;
    const float v = x[at];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = amax / 127.f;
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    const int q1 = max(-127, min(127, __float2int_rn(v * inv)));
    const int q2 = max(-128, min(127, __float2int_rn(fmaf(-float(q1), scale, v) * (256.f * inv))));
    q[at] = int8_t(q1);
    q[plane + at] = int8_t(q2);
    const int s12 = sum16(q1 * 256 + q2);
    if (lane == 0) d[size_t(row) * nb + b] = scale;
    if ((lane & 15) == 0) s[size_t(row) * (K / 16) + 2 * b + (lane >> 4)] = scale * (float(s12) * (1.f / 256.f));
}
// y[i] = sum_{s=0..splits-1} part[s * n + i], in split order.
static __global__ void sum_splits(
    const float* __restrict__ part, int splits, size_t n, float* __restrict__ y) {
    CODES_WAIT();
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
         i += size_t(gridDim.x) * blockDim.x) {
        float v = part[i];
        for (int s = 1; s < splits; s++) v += part[s * n + i];
        y[i] = v;
    }
}

// The integer rows: L lanes an output, OPB outputs a thread block, up to R tokens a pass, for which the codes are decoded once.
// P2: with the activations' second digit.
template <int F, int R, int L, int OPB, bool P2>
__global__ void __launch_bounds__(L * OPB, L * OPB == 256 && R <= 2 ? 4 : 1) q8_gemv(const uint8_t* __restrict__ W, int nout, int K, Q8In x, int m,
                                                                                     float* __restrict__ y) {
    __shared__ Tab<F> tab;
    tab_load<F>(tab);
    const int lane = threadIdx.x % L;
    const int o = int(blockIdx.x) * OPB + threadIdx.x / L;
    // the output's row into L2 (weights, written long before) while the previous kernel drains
    if (o < nout) {
        const size_t rb = Super<F>::row(K);
        for (size_t at = size_t(lane) * 128; at < rb; at += size_t(L) * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(W + size_t(o) * rb + at));
    }
    CODES_WAIT();
    if constexpr (!std::is_empty_v<Tab<F>>) {
        __syncthreads();
    }
    const int row0 = blockIdx.y * R;
    const int rows = min(R, m - row0);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    if constexpr (LaneBlock<F>::value) {
        // a lane a whole 32-column block (the 16-column units would load its bytes twice)
        if (o < nout) {
            uint32_t tv[4] = {0, 0, 0, 0};
            if constexpr (F == F_IQ4NL || F == F_IQ4XS) {
#pragma unroll
                for (int i = 0; i < 4; i++) tv[i] = reinterpret_cast<const uint32_t*>(tab.v)[i];
            }
            const int nb = K / 32;
            const uint8_t* __restrict__ Wr = W + size_t(o) * Super<F>::row(K);
            auto step = [&](const int q[8], float s, float s1, float of, int b) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (r < rows) {
                        const size_t xr = size_t(row0 + r), xa = xr * K + size_t(b) * 32;
                        const int4* x1 = reinterpret_cast<const int4*>(x.q + xa);
                        const float xd = x.d[xr * (K / 32) + b] * (1.f / 256.f);
                        int d0 = dot16(q, x1[0]) * 256, d1 = dot16(q + 4, x1[1]) * 256;
                        if constexpr (P2) {
                            const int4* x2 = reinterpret_cast<const int4*>(x.q + x.plane + xa);
                            d0 += dot16(q, x2[0]);
                            d1 += dot16(q + 4, x2[1]);
                        }
                        // IQ1_M: a scale a 16-column half
                        float v = F == F_IQ1M ? xd * fmaf(s, float(d0), s1 * float(d1)) : s * xd * float(d0 + d1);
                        if constexpr (Legacy<F>::min) {
                            v = fmaf(of, q8_offset_sum<P2>(x, xa, x1[0]) + q8_offset_sum<P2>(x, xa + 16, x1[1]), v);
                        }
                        acc[r] += v;
                    }
                }
            };
            constexpr int U = 2;
            int b = lane;
            for (; b + (U - 1) * L < nb; b += U * L) {
                int q[U][8];
                float sc[U], sc1[U], of[U];
#pragma unroll
                for (int k = 0; k < U; k++) lane_block<F>(Wr, b + k * L, tv, tab, q[k], sc[k], sc1[k], of[k]);
#pragma unroll
                for (int k = 0; k < U; k++) step(q[k], sc[k], sc1[k], of[k], b + k * L);
            }
            for (; b < nb; b += L) {
                int q[8];
                float sc, sc1, of;
                lane_block<F>(Wr, b, tv, tab, q, sc, sc1, of);
                step(q, sc, sc1, of, b);
            }
        }
    } else if constexpr (LaneIq3<F>::value) {
        if (o < nout) {
            const int nb = K / 32;
            const uint8_t* __restrict__ Wr = W + size_t(o) * Super<F>::row(K);
            struct RawIq3 {
                uint32_t qs0, qs1, sg, meta;
            };
            auto load_raw = [&](int b, RawIq3& raw) {
                const int ib = b & 7;
                if constexpr (F == F_IQ3S) {
                    const uint8_t* sb = Wr + size_t(b >> 3) * 110;
                    const unsigned d_bits = __ldg(reinterpret_cast<const unsigned short*>(sb));
                    const unsigned sc_byte = __ldg(sb + 106 + (ib >> 1));
                    const unsigned hi = __ldg(sb + 66 + ib);
                    const uint8_t* qsp = sb + 2 + 8 * ib;
                    const uint32_t* qsa = reinterpret_cast<const uint32_t*>(reinterpret_cast<size_t>(qsp) & ~size_t(3));
                    const bool qodd = (reinterpret_cast<size_t>(qsp) & 2) != 0;
                    const uint32_t w0 = __ldg(qsa), w1 = __ldg(qsa + 1), w2 = qodd ? __ldg(qsa + 2) : 0u;
                    raw.qs0 = qodd ? __funnelshift_r(w0, w1, 16) : w0;
                    raw.qs1 = qodd ? __funnelshift_r(w1, w2, 16) : w1;
                    const uint8_t* sgp = sb + 74 + 4 * ib;
                    const uint32_t* sga = reinterpret_cast<const uint32_t*>(reinterpret_cast<size_t>(sgp) & ~size_t(3));
                    const uint32_t sg0 = __ldg(sga);
                    raw.sg = qodd ? __funnelshift_r(sg0, __ldg(sga + 1), 16) : sg0;
                    raw.meta = d_bits | (sc_byte << 16) | (hi << 24);
                } else {
                    const uint8_t* sb = Wr + size_t(b >> 3) * 98;
                    const unsigned d_bits = __ldg(reinterpret_cast<const unsigned short*>(sb));
                    const uint8_t* qsp = sb + 2 + 8 * ib;
                    const uint32_t* qsa = reinterpret_cast<const uint32_t*>(reinterpret_cast<size_t>(qsp) & ~size_t(3));
                    const bool qodd = (reinterpret_cast<size_t>(qsp) & 2) != 0;
                    const uint32_t w0 = __ldg(qsa), w1 = __ldg(qsa + 1), w2 = qodd ? __ldg(qsa + 2) : 0u;
                    raw.qs0 = qodd ? __funnelshift_r(w0, w1, 16) : w0;
                    raw.qs1 = qodd ? __funnelshift_r(w1, w2, 16) : w1;
                    const uint8_t* auxp = sb + 66 + 4 * ib;
                    raw.sg = qodd ? (unsigned(__ldg(reinterpret_cast<const unsigned short*>(auxp))) |
                                     (unsigned(__ldg(reinterpret_cast<const unsigned short*>(auxp + 2))) << 16))
                                  : __ldg(reinterpret_cast<const uint32_t*>(auxp));
                    raw.meta = d_bits;
                }
            };
            auto eval_raw = [&](const RawIq3& raw, int b) {
                const int ib = b & 7;
                float s;
                if constexpr (F == F_IQ3S) {
                    const unsigned d_bits = raw.meta & 0xffffu;
                    const unsigned sc_byte = (raw.meta >> 16) & 0xffu;
                    s = __half2float(__ushort_as_half((unsigned short)d_bits)) * float(1 + 2 * ((sc_byte >> (4 * (ib & 1))) & 15));
                } else {
                    s = __half2float(__ushort_as_half((unsigned short)raw.meta)) * (0.5f + float(raw.sg >> 28)) * 0.5f;
                }
                const uint32_t qsw[2] = {raw.qs0, raw.qs1};
                const unsigned hi = raw.meta >> 24;
                if constexpr (R == 1) {
                    const size_t xr = size_t(row0), xa = xr * K + size_t(b) * 32;
                    const int4* x1p = reinterpret_cast<const int4*>(x.q + xa);
                    const int4 x1a = __ldg(x1p), x1b = __ldg(x1p + 1);
                    const int xw1[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
                    int xw2[8];
                    if constexpr (P2) {
                        const int4* x2p = reinterpret_cast<const int4*>(x.q + x.plane + xa);
                        const int4 x2a = __ldg(x2p), x2b = __ldg(x2p + 1);
                        xw2[0] = x2a.x; xw2[1] = x2a.y; xw2[2] = x2a.z; xw2[3] = x2a.w;
                        xw2[4] = x2b.x; xw2[5] = x2b.y; xw2[6] = x2b.z; xw2[7] = x2b.w;
                    }
                    int d1 = 0, d2 = 0;
#pragma unroll
                    for (int l = 0; l < 4; l++) {
                        const uint32_t qq = qsw[l >> 1] >> (16 * (l & 1));
                        int q0, q1;
                        if constexpr (F == F_IQ3S) {
                            const uint32_t s8 = raw.sg >> (8 * l);
                            q0 = signed4(tab.grid[(qq & 255u) | ((hi << (8 - 2 * l)) & 256u)], s8);
                            q1 = signed4(tab.grid[((qq >> 8) & 255u) | ((hi << (7 - 2 * l)) & 256u)], s8 >> 4);
                        } else {
                            const uint32_t s8 = tab.signs[(raw.sg >> (7 * l)) & 127u];
                            q0 = signed4(tab.grid[qq & 255u], s8);
                            q1 = signed4(tab.grid[(qq >> 8) & 255u], s8 >> 4);
                        }
                        d1 = __dp4a(q0, xw1[2 * l], d1);
                        d1 = __dp4a(q1, xw1[2 * l + 1], d1);
                        if constexpr (P2) {
                            d2 = __dp4a(q0, xw2[2 * l], d2);
                            d2 = __dp4a(q1, xw2[2 * l + 1], d2);
                        }
                    }
                    const float xd = __ldg(x.d + xr * (K / 32) + b);
                    acc[0] += P2 ? (s * (xd * (1.f / 256.f)) * float(d1 * 256 + d2)) : (s * xd * float(d1));
                } else {
                    int q[8];
#pragma unroll
                    for (int l = 0; l < 4; l++) {
                        const uint32_t qq = qsw[l >> 1] >> (16 * (l & 1));
                        if constexpr (F == F_IQ3S) {
                            const uint32_t s8 = raw.sg >> (8 * l);
                            q[2 * l] = signed4(tab.grid[(qq & 255u) | ((hi << (8 - 2 * l)) & 256u)], s8);
                            q[2 * l + 1] = signed4(tab.grid[((qq >> 8) & 255u) | ((hi << (7 - 2 * l)) & 256u)], s8 >> 4);
                        } else {
                            const uint32_t s8 = tab.signs[(raw.sg >> (7 * l)) & 127u];
                            q[2 * l] = signed4(tab.grid[qq & 255u], s8);
                            q[2 * l + 1] = signed4(tab.grid[(qq >> 8) & 255u], s8 >> 4);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        if (r < rows) {
                            const size_t xr = size_t(row0 + r), xa = xr * K + size_t(b) * 32;
                            const int4* x1 = reinterpret_cast<const int4*>(x.q + xa);
                            const float xd = x.d[xr * (K / 32) + b];
                            const int d1 = dot16(q, x1[0]) + dot16(q + 4, x1[1]);
                            if constexpr (P2) {
                                const int4* x2 = reinterpret_cast<const int4*>(x.q + x.plane + xa);
                                const int d2 = dot16(q, x2[0]) + dot16(q + 4, x2[1]);
                                acc[r] += s * (xd * (1.f / 256.f)) * float(d1 * 256 + d2);
                            } else {
                                acc[r] += s * xd * float(d1);
                            }
                        }
                    }
                }
            };
            constexpr int U = 2;
            int b = lane;
            for (; b + (U - 1) * L < nb; b += U * L) {
                RawIq3 raw[U];
#pragma unroll
                for (int k = 0; k < U; k++) load_raw(b + k * L, raw[k]);
#pragma unroll
                for (int k = 0; k < U; k++) eval_raw(raw[k], b + k * L);
            }
            for (; b < nb; b += L) {
                RawIq3 raw;
                load_raw(b, raw);
                eval_raw(raw, b);
            }
        }
    } else if constexpr (KQ<F>::any) {
        if (o < nout) {
            constexpr int NU = KChunk<F>::units;
            const int nc = K / KChunk<F>::cols;
            const uint8_t* __restrict__ Wr = W + size_t(o) * Super<F>::row(K);
            auto step = [&](const int q[NU][4], const float* sc, const float* of, const int* col) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (r < rows) {
                        const size_t xr = size_t(row0 + r);
                        float v = 0.f;
#pragma unroll
                        for (int u = 0; u < NU; u++) {
                            const size_t xa = xr * K + size_t(col[u]);
                            const int4 x1 = *reinterpret_cast<const int4*>(x.q + xa);
                            const float xd = x.d[xr * (K / 32) + (col[u] >> 5)] * (1.f / 256.f);
                            v = fmaf(sc[u] * xd, float(q8_dot<P2>(q[u], x1, x.q + x.plane + xa)), v);
                            if constexpr (KQ<F>::min) {
                                v = fmaf(of[u], q8_offset_sum<P2>(x, xa, x1), v);
                            }
                        }
                        acc[r] += v;
                    }
                }
            };
            constexpr int U = 2;
            int t = lane;
            for (; t + (U - 1) * L < nc; t += U * L) {
                int q[U][NU][4];
                float sc[U][NU], of[U][NU];
                int col[U][NU];
#pragma unroll
                for (int k = 0; k < U; k++) kq_chunk<F>(Wr, t + k * L, q[k], sc[k], of[k], col[k]);
#pragma unroll
                for (int k = 0; k < U; k++) step(q[k], sc[k], of[k], col[k]);
            }
            for (; t < nc; t += L) {
                int q[NU][4];
                float sc[NU], of[NU];
                int col[NU];
                kq_chunk<F>(Wr, t, q, sc, of, col);
                step(q, sc, of, col);
            }
        }
    } else if (o < nout) {
        const int units = K / 16;
        constexpr int U = 4;
        auto step = [&](const int q[4], float s, float of, int u) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (r < rows) {
                    const size_t xr = size_t(row0 + r), xa = xr * K + size_t(u) * 16;
                    const int4 x1 = *reinterpret_cast<const int4*>(x.q + xa);
                    float v = s * (x.d[xr * (K / 32) + (u >> 1)] * (1.f / 256.f)) * float(q8_dot<P2>(q, x1, x.q + x.plane + xa));
                    if constexpr (Q8Fmt<F>::offset) {
                        v = fmaf(of, q8_offset_sum<P2>(x, xa, x1), v);
                    }
                    acc[r] += v;
                }
            }
        };
        int u = lane;
        for (; u + (U - 1) * L < units; u += U * L) {
            int q[U][4];
            float s[U], of[U];
#pragma unroll
            for (int k = 0; k < U; k++) codes16<F>(W, K, o, (u + k * L) * 16, q[k], s[k], of[k], tab);
#pragma unroll
            for (int k = 0; k < U; k++) step(q[k], s[k], of[k], u + k * L);
        }
        for (; u < units; u += L) {
            int q[4];
            float s, of;
            codes16<F>(W, K, o, u * 16, q, s, of, tab);
            step(q, s, of, u);
        }
    }
    constexpr int SUB = L < 32 ? L : 32;
#pragma unroll
    for (int r = 0; r < R; r++)
        for (int off = SUB / 2; off; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off, SUB);
    if constexpr (L > 32) {
        constexpr int NW = L / 32;
        __shared__ float part[OPB][NW][R];
        if (lane % 32 == 0)
#pragma unroll
            for (int r = 0; r < R; r++) part[threadIdx.x / L][lane / 32][r] = acc[r];
        __syncthreads();
        if (lane < R && o < nout && lane < rows) {
            float v = part[threadIdx.x / L][0][lane];
#pragma unroll
            for (int i = 1; i < NW; i++) v += part[threadIdx.x / L][i][lane];
            y[size_t(row0 + lane) * nout + o] = v;
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; r++)
            if (lane == 0 && o < nout && r < rows) y[size_t(row0 + r) * nout + o] = acc[r];
    }
}

// The tiles' activations: x [m][K] f32 -> f16 rows scaled by a power of two so a row's absmax is in
// [2^13, 2^14) (no overflow, the rows' small values clear of f16's subnormals); `rs` [m] the scales
// back (grid m). The `tiles` counts of stream-K at `flags` become zero.
static __global__ void __launch_bounds__(256) f16_rows(const float* __restrict__ x, int K, __half* __restrict__ xh, float* __restrict__ rs,
                                                               int* __restrict__ flags, int tiles) {
    CODES_WAIT();
    __shared__ float red[8];
    const int row = blockIdx.x;
    for (int i = row * 256 + threadIdx.x; i < tiles; i += gridDim.x * 256) flags[i] = 0;
    const float* xr = x + size_t(row) * K;
    float amax = 0.f;
    for (int c = threadIdx.x * 4; c < K; c += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < 8; i++) amax = fmaxf(amax, red[i]);
    int e = 0;
    if (amax > 0.f && amax <= 3.0e38f) {
        frexpf(amax, &e);
        e -= 14;
    }
    const float inv = ldexpf(1.f, -e);
    for (int c = threadIdx.x * 4; c < K; c += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + c);
        const __half2 lo = __floats2half2_rn(v.x * inv, v.y * inv), hi = __floats2half2_rn(v.z * inv, v.w * inv);
        uint2 pk;
        pk.x = *reinterpret_cast<const unsigned*>(&lo);
        pk.y = *reinterpret_cast<const unsigned*>(&hi);
        *reinterpret_cast<uint2*>(xh + size_t(row) * K + c) = pk;
    }
    if (threadIdx.x == 0) rs[row] = ldexpf(1.f, e);
}

__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

constexpr int H_LD = 40;  // halves a shared-memory row (32 + 8: conflict-free ldmatrix)


// The prompt-sized projection on the f16 tensor cores (m16n8k16, f32 accumulation): WM x WN warps,
// each MI m16 tiles of rows by NI n8 tiles of outputs; the activations are `f16_rows`, the codes are
// decoded to f16 weights (s * q + o) in shared memory, once a 32-column step for all the tile's rows.
// Two steps are staged: the next step's activations and code bytes load before the current step
// multiplies, and are decoded and stored after. blockIdx.z is the column split (`ksplit` steps a
// split; `part` [split][m][nout] when there are several, else `y`).
// The staged formats (32-column blocks: Q4_0 .. Q5_1, IQ4_NL, Q8_0) sit in shared memory one block a
// padded slot, the header just before byte 16 so the codes start 16-byte aligned: a unit's codes load
// as one 16-byte word.
template <int F> struct StageLay {
    static constexpr int bytes = Super<F>::bytes;
    static constexpr int codes = F == F_Q4_1 ? 4 : F == F_Q5_0 ? 6 : F == F_Q5_1 ? 8 : 2;  // the codes' offset in the block
    static constexpr int pad = 16 - codes;                                                 // bytes before the block in its slot
    static constexpr int slot = F == F_Q8_0 ? 48 : 32;
};
// `raw16`'s words of the unit at column c from a block's padded slot p.
template <int F>
__device__ __forceinline__ void raw16_slot(const uint8_t* p, int c, Raw16& R) {
    if constexpr (F == F_Q8_0) {
        const uint4 q = *reinterpret_cast<const uint4*>(p + 16 + 16 * ((c & 31) >> 4));
        R.w[0] = q.x; R.w[1] = q.y; R.w[2] = q.z; R.w[3] = q.w;
        R.w[4] = *reinterpret_cast<const unsigned short*>(p + 14);
    } else {
        const uint4 q = *reinterpret_cast<const uint4*>(p + 16);
        R.w[0] = q.x; R.w[1] = q.y; R.w[2] = q.z; R.w[3] = q.w;
        if constexpr (F == F_Q4_1) {
            R.w[4] = *reinterpret_cast<const unsigned*>(p + 12);
        } else if constexpr (F == F_Q5_1) {
            R.w[4] = *reinterpret_cast<const unsigned*>(p + 8);
        } else {
            R.w[4] = *reinterpret_cast<const unsigned short*>(p + (F == F_Q5_0 ? 10 : 14));
        }
        R.w[5] = Legacy<F>::five ? *reinterpret_cast<const unsigned*>(p + 12) : 0u;
    }
}

// Stream-K (`on`): the grid's blocks share the tiles' steps, `per` (tile, step) units a block in
// tile-major order. A tile split between blocks is finished by the last of them to arrive: each
// writes its partial sums to `ws` (two slots a block: the tile its range starts inside, the tile its
// range ends inside; its threads' accumulators) and counts itself on the tile's `flags` entry; the
// block that completes the count adds the others' partials to its own, writes the tile and resets
// the count. Nothing waits on another block.
struct StreamK {
    float* ws;
    int* flags;
    int per, tiles_n, tiles, on;
};
// Direct f16 decode for IQ3_S, IQ3_XXS, and IQ4_XS in `codes_mma_f16`:
// - IQ3_S / IQ3_XXS: convert positive 4-byte grid entries directly to half2 (1024 + g - 1024),
//   negate via sign-bit XOR (0x8000 / 0x80000000), and scale with __hmul2 — eliminating signed4,
//   spread4, ^0x80808080, and zero-offset FMA while keeping 32-bit LDS.32 from Tab<F>.
// - IQ4_XS: each half-thread loads 8 bytes of qs (1x LDG.64, halving qs loads vs 16-col reload)
//   and decodes both low and high nibbles with register-only __byte_perm (zero LDS bank conflicts)
//   from pre-biased IQ4NL codes held in 4 registers outside the K-loop.
__device__ __forceinline__ void iq3_grid4_to_h2(unsigned g, unsigned sg4, __half2 s2, __half2 base1024, uint32_t& out0, uint32_t& out1) {
    const unsigned b0 = __byte_perm(g, 0x64646464u, 0x4140);
    const unsigned b1 = __byte_perm(g, 0x64646464u, 0x4342);
    const __half2 c0 = __hsub2(*reinterpret_cast<const __half2*>(&b0), base1024);
    const __half2 c1 = __hsub2(*reinterpret_cast<const __half2*>(&b1), base1024);
    const uint32_t x0 = (*reinterpret_cast<const uint32_t*>(&c0)) ^ (((sg4 << 15) & 0x8000u) | ((sg4 << 30) & 0x80000000u));
    const uint32_t x1 = (*reinterpret_cast<const uint32_t*>(&c1)) ^ (((sg4 << 13) & 0x8000u) | ((sg4 << 28) & 0x80000000u));
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0), s2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1), s2);
    out0 = *reinterpret_cast<const uint32_t*>(&h0);
    out1 = *reinterpret_cast<const uint32_t*>(&h1);
}
__device__ __forceinline__ void iq4_word_to_h2(uint32_t q4, uint4 tv_u8, __half2 s2, __half2 base1152, uint32_t& lo0, uint32_t& lo1, uint32_t& hi0, uint32_t& hi1) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0 = __byte_perm(tv_u8.x, tv_u8.y, q4), h0 = __byte_perm(tv_u8.z, tv_u8.w, q4);
    const uint32_t t0 = __byte_perm(l0, h0, sel);
    const uint32_t l1 = __byte_perm(tv_u8.x, tv_u8.y, q4 >> 16), h1 = __byte_perm(tv_u8.z, tv_u8.w, q4 >> 16);
    const uint32_t t1 = __byte_perm(l1, h1, sel >> 16);
    const uint32_t ulo = __byte_perm(t0, t1, 0x6420);
    const uint32_t uhi = __byte_perm(t0, t1, 0x7531);
    auto conv = [&](uint32_t u, uint32_t& o0, uint32_t& o1) {
        const unsigned b0 = __byte_perm(u, 0x64646464u, 0x4140);
        const unsigned b1 = __byte_perm(u, 0x64646464u, 0x4342);
        const __half2 v0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b0), base1152), s2);
        const __half2 v1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b1), base1152), s2);
        o0 = *reinterpret_cast<const uint32_t*>(&v0);
        o1 = *reinterpret_cast<const uint32_t*>(&v1);
    };
    conv(ulo, lo0, lo1);
    conv(uhi, hi0, hi1);
}

template <int F, int WM, int WN, int MI, int NI, bool SK>
__global__ void __launch_bounds__(WM * WN * 32) codes_mma_f16(const uint8_t* __restrict__ W, int nout, int K, const __half* __restrict__ xh,
                                                             const float* __restrict__ rs, int m, float* __restrict__ y, int ksplit,
                                                             float* __restrict__ part, StreamK sk) {
    constexpr int BM = 16 * MI * WM, BN = 8 * NI * WN, NT = WM * WN * 32;
    constexpr int AL = (BM * 4 + NT - 1) / NT, BL = (BN * 2 + NT - 1) / NT, PF = 4;
    static_assert(NI % 2 == 0, "n8 tiles in pairs");
    // the formats of `Direct` read their units from global memory; the others' blocks are staged in shared memory with
    // coalesced loads, one step ahead, and the units decode from there
    constexpr bool DIRECT = direct_tiles<F, WM * WN * 32>();
    constexpr bool STAGE = !DIRECT;
    constexpr int SUPER = Super<F>::cols, SPG = SUPER / 32, SB = Super<F>::bytes;
    constexpr int GW = BN * SB / 2, PW = (GW + SPG - 1) / SPG, SL = (PW + NT - 1) / NT;  // u16 a group, a part, a thread
    static_assert(!STAGE || SPG == 1, "the staged formats have 32-column blocks");
    constexpr int SLOT = STAGE ? StageLay<F>::slot : 2, GWS = BN * SLOT / 2;               // a slot's bytes, u16 a staged group
    __shared__ Tab<F> tab;
    // small tiles in static shared memory; tiles past 32 KiB, and with staged blocks, dynamic
    extern __shared__ __align__(16) unsigned char codes_smem[];
    constexpr bool DYN = STAGE || sizeof(__half) * 2 * (BM + BN) * H_LD > 32768;
    __shared__ __align__(16) __half tiles_static[DYN ? 8 : 2 * (BM + BN) * H_LD];
    unsigned char* tiles = DYN ? codes_smem : reinterpret_cast<unsigned char*>(tiles_static);
    auto& xs = *reinterpret_cast<__half (*)[2][BM][H_LD]>(tiles);
    auto& ws = *reinterpret_cast<__half (*)[2][BN][H_LD]>(tiles + sizeof(__half) * 2 * BM * H_LD);
    uint16_t* sbuf = reinterpret_cast<uint16_t*>(codes_smem + sizeof(__half) * 2 * (BM + BN) * H_LD);  // [2][GWS]
    tab_load<F>(tab);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    const int wm = warp % WM, wn = warp / WM;
    int row0 = blockIdx.y * BM;
    int out0 = blockIdx.x * BN;
    const int nsteps = K / 32;
    int k_begin = blockIdx.z * ksplit, k_end = min(nsteps, k_begin + ksplit);
    // stream-K: this block's units [su, su_end); the tile and steps of unit su
    long su = 0, su_end = 0;
    auto sk_tile = [&]() {
        const int t = int(su / nsteps);
        out0 = (t % sk.tiles_n) * BN;
        row0 = (t / sk.tiles_n) * BM;
        k_begin = int(su - long(t) * nsteps);
        k_end = int(min(su_end, long(t + 1) * nsteps) - long(t) * nsteps);
    };
    if (SK && sk.on) {
        su = long(blockIdx.x) * sk.per;
        su_end = min(long(sk.tiles) * nsteps, su + sk.per);
        if (su >= su_end) return;
        sk_tile();
    }
    // Before the previous kernel's results are needed: the weights (written long before) of this
    // block's first steps into L2 while that kernel drains, under programmatic dependent launch
#pragma unroll
    for (int i = 0; i < BL; i++) {
        const int n = (tid + i * NT) >> 1, h = (tid + i * NT) & 1;
        if (tid + i * NT < BN * 2 && out0 + n < nout)
            for (int kp = k_begin; kp < min(k_end, k_begin + PF); kp++) {
                if constexpr (DIRECT) {
                    if ((kp * 32) % Super<F>::cols == 0) gprefetch<F>(W, K, out0 + n, kp * 32 + h * 16);
                } else {
                    prefetch16<F>(W, K, out0 + n, kp * 32 + h * 16);
                }
            }
    }
    CODES_WAIT();
    for (;;) {
    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NI; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    // a row's bytes are its own: adjacent threads take the two halves of an output
    auto unit = [&](int e, int& n, int& h) {
        n = e >> 1;
        h = e & 1;
    };
    uint4 ra[AL];
    Raw16 rr[BL];
    RawG<F> rg[DIRECT ? BL : 1];
    uint16_t st[STAGE ? SL : 1];
    const size_t row_bytes = STAGE ? (size_t(K) / SUPER) * SB : 0;
    // IQ4_XS codebook biased by +128 (^0x80) held in 4 registers across the K-loop (zero LDS per step).
    uint4 iq4_tv_u8 = make_uint4(0, 0, 0, 0);
    if constexpr (F == F_IQ4XS) {
        __syncthreads();
        const uint4 tv = *reinterpret_cast<const uint4*>(tab.v);
        iq4_tv_u8 = make_uint4(tv.x ^ 0x80808080u, tv.y ^ 0x80808080u, tv.z ^ 0x80808080u, tv.w ^ 0x80808080u);
    }
    // part `part` of group `group` (relative to k_begin) into registers, and into its buffer
    auto stage_load = [&](int group, int part) {
        if constexpr (STAGE) {
            const int kb0 = k_begin + group * SPG;
#pragma unroll
            for (int i = 0; i < SL; i++) {
                const int e = part * PW + tid + i * NT;
                st[i] = 0;
                if (kb0 < k_end && tid + i * NT < PW && e < GW) {
                    const int n = e / (SB / 2), off = e % (SB / 2);
                    const int row = min(out0 + n, nout - 1);
                    st[i] = *reinterpret_cast<const uint16_t*>(W + size_t(row) * row_bytes + size_t(kb0 / SPG) * SB + 2 * off);
                }
            }
        }
    };
    auto stage_store = [&](int group, int part) {
        if constexpr (STAGE) {
            uint16_t* dst = sbuf + (group & 1) * GWS;
#pragma unroll
            for (int i = 0; i < SL; i++) {
                const int e = part * PW + tid + i * NT;
                if (tid + i * NT < PW && e < GW) dst[(e / (SB / 2)) * (SLOT / 2) + StageLay<F>::pad / 2 + e % (SB / 2)] = st[i];
            }
        }
    };
    // at step kb the part of the group after next's chunk t = kb - k_begin + 1 (group t / SPG + 1)
    auto stage_at = [&](int kb, bool store_it) {
        const int t = kb - k_begin + 1;
        if (store_it) stage_store(t / SPG + 1, t % SPG);
        else stage_load(t / SPG + 1, t % SPG);
    };
    auto fetch = [&](int kb) {
#pragma unroll
        for (int i = 0; i < AL; i++) {
            const int e = tid + i * NT, r = e >> 2, grow = row0 + r;
            ra[i] = make_uint4(0, 0, 0, 0);
            if (e < BM * 4 && grow < m) ra[i] = *reinterpret_cast<const uint4*>(xh + size_t(row0 + r) * K + kb * 32 + (e & 3) * 8);
        }
#pragma unroll
        for (int i = 0; i < BL; i++) {
            int n, h;
            unit(tid + i * NT, n, h);
            if constexpr (DIRECT) {
                if (tid + i * NT < BN * 2 && out0 + n < nout) {
                    if constexpr (F == F_IQ4XS) {
                        const uint8_t* b = gblock<F_IQ4XS>(W, K, out0 + n, kb * 32);
                        const int ib = kb & 7;
                        const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(b));
                        const uint2 v = __ldg(reinterpret_cast<const uint2*>(b + 8 + 16 * ib + 8 * h));
                        rg[i].w[0] = hdr.x; rg[i].w[1] = hdr.y; rg[i].w[2] = v.x; rg[i].w[3] = v.y;
                    } else if constexpr (F == F_IQ3S) {
                        const uint8_t* b = gblock<F_IQ3S>(W, K, out0 + n, kb * 32);
                        const int ib = kb & 7;
                        rg[i].w[0] = __ldg(reinterpret_cast<const unsigned short*>(b));
                        rg[i].w[1] = __ldg(reinterpret_cast<const unsigned short*>(b + 2 + 8 * ib + 4 * h));
                        rg[i].w[2] = __ldg(reinterpret_cast<const unsigned short*>(b + 4 + 8 * ib + 4 * h));
                        rg[i].w[3] = __ldg(b + 66 + ib);
                        rg[i].w[4] = __ldg(reinterpret_cast<const unsigned short*>(b + 74 + 4 * ib + 2 * h));
                        rg[i].w[5] = __ldg(b + 106 + (ib >> 1));
                    } else if constexpr (F == F_IQ3XXS) {
                        const uint8_t* b = gblock<F_IQ3XXS>(W, K, out0 + n, kb * 32);
                        const int ib = kb & 7;
                        rg[i].w[0] = __ldg(reinterpret_cast<const unsigned short*>(b));
                        rg[i].w[1] = __ldg(reinterpret_cast<const unsigned short*>(b + 2 + 8 * ib + 4 * h));
                        rg[i].w[2] = __ldg(reinterpret_cast<const unsigned short*>(b + 4 + 8 * ib + 4 * h));
                        rg[i].w[3] = __ldg(reinterpret_cast<const unsigned short*>(b + 66 + 4 * ib));
                        rg[i].w[4] = __ldg(reinterpret_cast<const unsigned short*>(b + 68 + 4 * ib));
                    } else {
                        graw<F>(W, K, out0 + n, kb * 32 + h * 16, rg[i]);
                    }
                    const int kp = kb + PF;
                    if (kp < k_end && (kp * 32) % Super<F>::cols == 0 && (h == 0 || !(F == F_IQ4XS || F == F_IQ3S || F == F_IQ3XXS)))
                        gprefetch<F>(W, K, out0 + n, kp * 32 + h * 16);
                }
            } else if constexpr (!STAGE) {
                if (tid + i * NT < BN * 2 && out0 + n < nout) {
                    raw16<F>(W, K, out0 + n, kb * 32 + h * 16, rr[i]);
                    // the step PF ahead into L2
                    const int kp = kb + PF;
                    if (kp < k_end) prefetch16<F>(W, K, out0 + n, kp * 32 + h * 16);
                }
            }
        }
    };
    auto store = [&](int buf, int kb) {
#pragma unroll
        for (int i = 0; i < AL; i++) {
            const int e = tid + i * NT;
            if (e < BM * 4) *reinterpret_cast<uint4*>(&xs[buf][e >> 2][(e & 3) * 8]) = ra[i];
        }
#pragma unroll
        for (int i = 0; i < BL; i++) {
            int n, h;
            unit(tid + i * NT, n, h);
            if (tid + i * NT >= BN * 2) continue;
            uint32_t hw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (F == F_IQ4XS) {
                uint4 vlo = make_uint4(0, 0, 0, 0), vhi = make_uint4(0, 0, 0, 0);
                if (out0 + n < nout) {
                    const int ib = kb & 7;
                    const int ls = int(((rg[i].w[1] >> (4 * ib)) & 15u) | (((rg[i].w[0] >> (16 + 2 * ib)) & 3u) << 4));
                    const __half2 s2 = __float2half2_rn(__half2float(__ushort_as_half((unsigned short)(rg[i].w[0] & 0xffffu))) * float(ls - 32));
                    const __half2 base1152 = __float2half2_rn(1152.f);
                    iq4_word_to_h2(rg[i].w[2], iq4_tv_u8, s2, base1152, vlo.x, vlo.y, vhi.x, vhi.y);
                    iq4_word_to_h2(rg[i].w[3], iq4_tv_u8, s2, base1152, vlo.z, vlo.w, vhi.z, vhi.w);
                }
                *reinterpret_cast<uint4*>(&ws[buf][n][8 * h]) = vlo;
                *reinterpret_cast<uint4*>(&ws[buf][n][16 + 8 * h]) = vhi;
                continue;
            } else if constexpr (F == F_IQ3S || F == F_IQ3XXS) {
                if (out0 + n < nout) {
                    const int ib = kb & 7;
                    const float d = __half2float(__ushort_as_half((unsigned short)rg[i].w[0]));
                    const __half2 base1024 = __float2half2_rn(1024.f);
                    if constexpr (F == F_IQ3S) {
                        const __half2 s2 = __float2half2_rn(d * float(1 + 2 * ((rg[i].w[5] >> (4 * (ib & 1))) & 15)));
                        const unsigned hi = rg[i].w[3];
#pragma unroll
                        for (int lr = 0; lr < 2; lr++) {
                            const int l = 2 * h + lr;
                            const unsigned qq = rg[i].w[1 + lr];
                            const unsigned sg = rg[i].w[4] >> (8 * lr);
                            iq3_grid4_to_h2(tab.grid[(qq & 255u) | ((hi << (8 - 2 * l)) & 256u)], sg, s2, base1024, hw[4 * lr], hw[4 * lr + 1]);
                            iq3_grid4_to_h2(tab.grid[((qq >> 8) & 255u) | ((hi << (7 - 2 * l)) & 256u)], sg >> 4, s2, base1024, hw[4 * lr + 2], hw[4 * lr + 3]);
                        }
                    } else {
                        const unsigned aux = rg[i].w[3] | (rg[i].w[4] << 16);
                        const __half2 s2 = __float2half2_rn(d * (0.5f + float(aux >> 28)) * 0.5f);
#pragma unroll
                        for (int lr = 0; lr < 2; lr++) {
                            const int l = 2 * h + lr;
                            const unsigned qq = rg[i].w[1 + lr];
                            const unsigned sg = tab.signs[(aux >> (7 * l)) & 127u];
                            iq3_grid4_to_h2(tab.grid[qq & 255u], sg, s2, base1024, hw[4 * lr], hw[4 * lr + 1]);
                            iq3_grid4_to_h2(tab.grid[(qq >> 8) & 255u], sg >> 4, s2, base1024, hw[4 * lr + 2], hw[4 * lr + 3]);
                        }
                    }
                }
            } else {
                if constexpr (STAGE) {
                    // the unit's bytes from its group's staged rows
                    if (out0 + n < nout)
                        raw16_slot<F>(reinterpret_cast<const uint8_t*>(sbuf + (((kb - k_begin) / SPG) & 1) * GWS) + n * SLOT, h * 16, rr[i]);
                } else if constexpr (DIRECT) {
                    if (out0 + n < nout) gassemble<F>(rg[i].w, W, K, out0 + n, kb * 32 + h * 16, rr[i]);
                }
                if (out0 + n < nout) {
                    unsigned u[4];
                    __half2 s2, o2, base;
                    codes_half<F>(rr[i], kb * 32 + h * 16, u, s2, o2, base, tab);
                    // a code byte b as the half 1024 + b (bits 0x64bb), its code exact after the
                    // subtraction; w = s * code + o in one half2 FMA (one rounding)
#pragma unroll
                    for (int t = 0; t < 8; t++) {
                        const unsigned bits = __byte_perm(u[t >> 1], 0x64646464u, (t & 1) ? 0x4342 : 0x4140);
                        const __half2 c = __hsub2(*reinterpret_cast<const __half2*>(&bits), base);
                        const __half2 v = __hfma2(c, s2, o2);
                        hw[t] = *reinterpret_cast<const uint32_t*>(&v);
                    }
                }
            }
            *reinterpret_cast<uint4*>(&ws[buf][n][h * 16]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            *reinterpret_cast<uint4*>(&ws[buf][n][h * 16 + 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
        }
    };
    __syncthreads();  // the tables
    if constexpr (STAGE) {
        // group 0 whole and the first part of group 1, then their stores before the first decode
        for (int part = 0; part < SPG; part++) {
            stage_load(0, part);
            stage_store(0, part);
        }
        stage_load(1, 0);
        stage_store(1, 0);
        __syncthreads();
    }
    auto products = [&](int buf) {
        uint32_t a[MI][2][4];
#pragma unroll
        for (int mi = 0; mi < MI; mi++)
#pragma unroll
            for (int kc = 0; kc < 2; kc++) ldsm_x4(a[mi][kc], &xs[buf][wm * MI * 16 + mi * 16 + (lane & 15)][kc * 16 + (lane >> 4) * 8]);
#pragma unroll
        for (int nj = 0; nj < NI; nj += 2) {
            uint32_t b[2][4];
#pragma unroll
            for (int kc = 0; kc < 2; kc++) ldsm_x4(b[kc], &ws[buf][wn * NI * 8 + nj * 8 + (lane & 7) + (lane >> 4) * 8][kc * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int mi = 0; mi < MI; mi++) {
                // Tensor cores cut off digits where they align a product with the sum, always towards zero. In one long sum that adds
                // up, most where all products have one sign (3.9e-5 for 8192 columns): so each step's 32 columns are a sum of their own.
                float u[4] = {0.f, 0.f, 0.f, 0.f}, v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kc = 0; kc < 2; kc++) {
                    mma_f16(u, a[mi][kc], b[kc][0], b[kc][1]);
                    mma_f16(v, a[mi][kc], b[kc][2], b[kc][3]);
                }
#pragma unroll
                for (int e = 0; e < 4; e++) acc[mi][nj][e] += u[e], acc[mi][nj + 1][e] += v[e];
            }
        }
    };
    {
        if (k_begin < k_end) {
            fetch(k_begin);
            store(0, k_begin);
        }
        __syncthreads();
        for (int kb = k_begin; kb < k_end; kb++) {
            const int buf = (kb - k_begin) & 1;
            if (kb + 1 < k_end) fetch(kb + 1);
            if constexpr (STAGE) {
                stage_at(kb, false);
            }
            products(buf);
            if constexpr (STAGE) {
                stage_at(kb, true);
            }
            if (kb + 1 < k_end) store(buf ^ 1, kb + 1);
            __syncthreads();
        }
    }
    bool write = true;
    if (SK && sk.on && !(k_begin == 0 && k_end == nsteps)) {
        constexpr int NA = MI * NI * 4;
        __shared__ int sk_last;
        const int t = int(su / nsteps);
        // slot 0: the tile this block's range starts inside; 1: the one it ends inside
        auto slot = [&](int c, int sl) { return sk.ws + (size_t(c) * 2 + sl) * NA * NT; };
        float* wp = slot(blockIdx.x, k_begin != 0 ? 0 : 1);
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NI; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) __stcg(wp + size_t((i * NI + j) * 4 + e) * NT + tid, acc[i][j][e]);
        __threadfence();
        __syncthreads();
        const long t0 = long(t) * nsteps, t1 = t0 + nsteps;
        const int c0 = int(t0 / sk.per), c1 = int((t1 - 1) / sk.per);
        if (tid == 0) {
            const int prev = atomicAdd(sk.flags + t, 1);
            sk_last = prev == c1 - c0;
            if (sk_last) {
                __threadfence();
                sk.flags[t] = 0;
            }
        }
        __syncthreads();
        write = sk_last != 0;
        if (write) {
            // every block's partials in block order (its own read back too): the same sums whichever
            // block arrives last, so a repeated call is bit-equal
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NI; j++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
            for (int c = c0; c <= c1; c++) {
                // block c's slot for tile t: 0 when its range starts inside the tile
                const float* rp = slot(c, long(c) * sk.per > t0 ? 0 : 1);
#pragma unroll
                for (int i = 0; i < MI; i++)
#pragma unroll
                    for (int j = 0; j < NI; j++)
#pragma unroll
                        for (int e = 0; e < 4; e++) acc[i][j][e] += __ldcg(rp + size_t((i * NI + j) * 4 + e) * NT + tid);
            }
        }
    }
    float* out = !SK && gridDim.z > 1 ? part + size_t(blockIdx.z) * m * nout : y;
    if (write)
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            const int tr = wm * MI * 16 + mi * 16 + g + hr * 8;
            if (row0 + tr >= m) continue;
            const float sr = rs[row0 + tr];
            const size_t orow = size_t(row0 + tr);
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                const int n = out0 + wn * NI * 8 + ni * 8 + qd * 2;
                if (n < nout) out[orow * nout + n] = acc[mi][ni][hr * 2] * sr;
                if (n + 1 < nout) out[orow * nout + n + 1] = acc[mi][ni][hr * 2 + 1] * sr;
            }
        }
    if (!SK || !sk.on) break;
    su += k_end - k_begin;
    if (su >= su_end) break;
    sk_tile();
    __syncthreads();  // every thread is done with the buffers and barriers before the next tile
    }
}

// The int8 tensor-core tiles (llama.cpp's MMQ form): the activations are the first int8 level of
// `q8_quantize` (q1 at absmax / 127 per 32 columns, d its scale; the 16-column sums of q1
// for the offset formats), the weights each unit's signed codes as decoded for the dp4a rows,
// stored as int8 in shared memory. A 32-column step is one m16n8k32 product (or two m16n8k16 for a
// format with a scale every 16 columns) into int32, scaled into the f32 accumulators by the row's d
// and the unit's s, plus o times the activations' sum for a format with an offset. The tile and its
// pipeline are the f16 tiles' (`codes_mma_f16`): the next step's activations and code bytes load
// before the current step multiplies; a ggml format's bytes load directly (`graw`) or as `raw16`.
__device__ __forceinline__ void mma_s8_k32(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8_k16(int* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// The int8 tiles' shared memory, in the dynamic allocation: 128-row tiles take 54 KiB, past the
// 48 KiB a kernel may declare statically on every target but the arch-specific ones.
template <int F, int WM, int WN, int MI, int NI>
struct I8Smem {
    static constexpr int KS = 2, LD = KS * 32 + 16, BM = 16 * MI * WM, BN = 8 * NI * WN;
    static constexpr bool OFF = Q8Fmt<F>::offset;
    Tab<F> tab;
    __align__(16) uint8_t xs[2][BM][LD];
    __align__(16) uint8_t ws[2][BN][LD];
    float xd[2][KS][BM], xsum[2][OFF ? 2 * KS : 1][OFF ? BM : 1];
    float wsc[2][2 * KS][BN], wof[2][OFF ? 2 * KS : 1][OFF ? BN : 1];
};

template <int F, int WM, int WN, int MI, int NI>
__global__ void __launch_bounds__(WM * WN * 32) codes_mma_i8(const uint8_t* __restrict__ W, int nout, int K, Q8In x, int m, float* __restrict__ y,
                                                            int ksplit, float* __restrict__ part) {
    CODES_WAIT();
    // KS 32-column blocks a stage: the loads, decode and barrier of a stage are shared by KS blocks'
    // products
    constexpr int KS = 2, LD = KS * 32 + 16;
    constexpr int BM = 16 * MI * WM, BN = 8 * NI * WN, NT = WM * WN * 32;
    constexpr int AL = (BM * 2 * KS + NT - 1) / NT, BL = (BN * 2 * KS + NT - 1) / NT, PF = 4;
    constexpr bool S16 = Q8Fmt<F>::s16, OFF = Q8Fmt<F>::offset;
    constexpr bool DIRECT = Direct<F>::value;
    static_assert(NI % 2 == 0, "n8 tiles in pairs");
    using Smem = I8Smem<F, WM, WN, MI, NI>;
    static_assert(Smem::KS == KS && Smem::LD == LD && Smem::BM == BM && Smem::BN == BN && Smem::OFF == OFF, "int8 tile shared layout");
    extern __shared__ __align__(16) unsigned char codes_smem[];
    Smem& sm = *reinterpret_cast<Smem*>(codes_smem);
    auto& tab = sm.tab;
    auto& xs = sm.xs;
    auto& ws = sm.ws;
    auto& xd = sm.xd;
    auto& xsum = sm.xsum;
    auto& wsc = sm.wsc;
    auto& wof = sm.wof;
    tab_load<F>(tab);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    const int wm = warp % WM, wn = warp / WM;
    const int row0 = blockIdx.y * BM, out0 = blockIdx.x * BN;
    // stages of KS blocks (ksplit and the split starts are multiples of KS; K of 32 KS)
    const int nst = K / (32 * KS), s_begin = blockIdx.z * (ksplit / KS), s_end = min(nst, s_begin + ksplit / KS);
    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NI; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    // unit e: output n, its 16-column unit u of the stage
    auto unit = [&](int e, int& n, int& u) {
        n = e / (2 * KS);
        u = e % (2 * KS);
    };
    uint4 ra[AL];
    float rd[KS], rsum[2 * KS];
    Raw16 rr[BL];
    RawG<F> rg[DIRECT ? BL : 1];
    auto fetch = [&](int st) {
        const int c0 = st * KS * 32;
#pragma unroll
        for (int i = 0; i < AL; i++) {
            const int e = tid + i * NT, r = e / (2 * KS), grow = row0 + r;
            ra[i] = make_uint4(0, 0, 0, 0);
            if (e < BM * 2 * KS && grow < m) ra[i] = *reinterpret_cast<const uint4*>(x.q + size_t(grow) * K + c0 + (e % (2 * KS)) * 16);
        }
        if (tid < BM) {
            const int grow = row0 + tid;
#pragma unroll
            for (int k = 0; k < KS; k++) rd[k] = grow < m ? x.d[size_t(grow) * (K / 32) + c0 / 32 + k] : 0.f;
            if constexpr (OFF) {
#pragma unroll
                for (int k = 0; k < 2 * KS; k++) {
                    const size_t at = size_t(grow) * K + c0 + size_t(k) * 16;
                    rsum[k] = grow < m ? q8_offset_sum<false>(x, at, *reinterpret_cast<const int4*>(x.q + at)) : 0.f;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < BL; i++) {
            int n, u;
            unit(tid + i * NT, n, u);
            if (tid + i * NT < BN * 2 * KS && out0 + n < nout) {
                const int c = c0 + u * 16, cp = c + PF * 32;
                if constexpr (DIRECT) {
                    graw<F>(W, K, out0 + n, c, rg[i]);
                    if (cp < K && cp % Super<F>::cols == 0) gprefetch<F>(W, K, out0 + n, cp);
                } else {
                    raw16<F>(W, K, out0 + n, c, rr[i]);
                    if (cp < K) prefetch16<F>(W, K, out0 + n, cp);
                }
            }
        }
    };
    auto store = [&](int buf, int st) {
        const int c0 = st * KS * 32;
#pragma unroll
        for (int i = 0; i < AL; i++) {
            const int e = tid + i * NT;
            if (e < BM * 2 * KS) *reinterpret_cast<uint4*>(&xs[buf][e / (2 * KS)][(e % (2 * KS)) * 16]) = ra[i];
        }
        if (tid < BM) {
#pragma unroll
            for (int k = 0; k < KS; k++) xd[buf][k][tid] = rd[k];
            if constexpr (OFF) {
#pragma unroll
                for (int k = 0; k < 2 * KS; k++) xsum[buf][k][tid] = rsum[k];
            }
        }
#pragma unroll
        for (int i = 0; i < BL; i++) {
            int n, u;
            unit(tid + i * NT, n, u);
            if (tid + i * NT >= BN * 2 * KS) continue;
            int q[4] = {0, 0, 0, 0};
            float sc = 0.f, of = 0.f;
            if (out0 + n < nout) {
                if constexpr (DIRECT) {
                    gassemble<F>(rg[i].w, W, K, out0 + n, c0 + u * 16, rr[i]);
                }
                decode16<F>(rr[i], c0 + u * 16, q, sc, of, tab);
            }
            *reinterpret_cast<uint4*>(&ws[buf][n][u * 16]) = make_uint4(q[0], q[1], q[2], q[3]);
            wsc[buf][u][n] = sc;
            if constexpr (OFF) {
                wof[buf][u][n] = of;
            }
        }
    };
    __syncthreads();  // the tables
    if (s_begin < s_end) {
        fetch(s_begin);
        store(0, s_begin);
    }
    __syncthreads();
    for (int st = s_begin; st < s_end; st++) {
        const int buf = (st - s_begin) & 1;
        if (st + 1 < s_end) fetch(st + 1);
#pragma unroll
        for (int k = 0; k < KS; k++) {
            uint32_t a[MI][4];
            float d[MI][2];
#pragma unroll
            for (int mi = 0; mi < MI; mi++) {
                const int r0 = wm * MI * 16 + mi * 16 + g;
                ldsm_x4(a[mi], &xs[buf][wm * MI * 16 + mi * 16 + (lane & 15)][k * 32 + (lane >> 4) * 16]);
                d[mi][0] = xd[buf][k][r0];
                d[mi][1] = xd[buf][k][r0 + 8];
            }
#pragma unroll
            for (int nj = 0; nj < NI; nj += 2) {
                uint32_t b[4];
                ldsm_x4(b, &ws[buf][wn * NI * 8 + nj * 8 + (lane & 7) + (lane >> 4) * 8][k * 32 + ((lane >> 3) & 1) * 16]);
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    const int n0 = wn * NI * 8 + (nj + t) * 8 + qd * 2;
                    const float s00 = wsc[buf][2 * k][n0], s01 = wsc[buf][2 * k][n0 + 1];
                    const float s10 = S16 ? wsc[buf][2 * k + 1][n0] : 0.f, s11 = S16 ? wsc[buf][2 * k + 1][n0 + 1] : 0.f;
#pragma unroll
                    for (int mi = 0; mi < MI; mi++) {
                        float* c = acc[mi][nj + t];
                        if constexpr (S16) {
                            int u0[4] = {0, 0, 0, 0}, u1[4] = {0, 0, 0, 0};
                            mma_s8_k16(u0, a[mi][0], a[mi][1], b[2 * t]);
                            mma_s8_k16(u1, a[mi][2], a[mi][3], b[2 * t + 1]);
                            c[0] = fmaf(d[mi][0], fmaf(s00, float(u0[0]), s10 * float(u1[0])), c[0]);
                            c[1] = fmaf(d[mi][0], fmaf(s01, float(u0[1]), s11 * float(u1[1])), c[1]);
                            c[2] = fmaf(d[mi][1], fmaf(s00, float(u0[2]), s10 * float(u1[2])), c[2]);
                            c[3] = fmaf(d[mi][1], fmaf(s01, float(u0[3]), s11 * float(u1[3])), c[3]);
                        } else {
                            int u[4] = {0, 0, 0, 0};
                            mma_s8_k32(u, a[mi], b[2 * t], b[2 * t + 1]);
                            c[0] = fmaf(d[mi][0] * s00, float(u[0]), c[0]);
                            c[1] = fmaf(d[mi][0] * s01, float(u[1]), c[1]);
                            c[2] = fmaf(d[mi][1] * s00, float(u[2]), c[2]);
                            c[3] = fmaf(d[mi][1] * s01, float(u[3]), c[3]);
                        }
                    }
                    if constexpr (OFF) {
                        const float o00 = wof[buf][2 * k][n0], o01 = wof[buf][2 * k][n0 + 1];
                        const float o10 = wof[buf][2 * k + 1][n0], o11 = wof[buf][2 * k + 1][n0 + 1];
#pragma unroll
                        for (int mi = 0; mi < MI; mi++) {
                            const int r0 = wm * MI * 16 + mi * 16 + g;
                            float* c = acc[mi][nj + t];
                            const float x00 = xsum[buf][2 * k][r0], x01 = xsum[buf][2 * k + 1][r0];
                            const float x10 = xsum[buf][2 * k][r0 + 8], x11 = xsum[buf][2 * k + 1][r0 + 8];
                            c[0] = fmaf(o00, x00, fmaf(o10, x01, c[0]));
                            c[1] = fmaf(o01, x00, fmaf(o11, x01, c[1]));
                            c[2] = fmaf(o00, x10, fmaf(o10, x11, c[2]));
                            c[3] = fmaf(o01, x10, fmaf(o11, x11, c[3]));
                        }
                    }
                }
            }
        }
        if (st + 1 < s_end) store(buf ^ 1, st + 1);
        __syncthreads();
    }
    float* out = gridDim.z > 1 ? part + size_t(blockIdx.z) * m * nout : y;
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            const int r = row0 + wm * MI * 16 + mi * 16 + g + hr * 8;
            if (r >= m) continue;
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                const int n = out0 + wn * NI * 8 + ni * 8 + qd * 2;
                if (n < nout) out[size_t(r) * nout + n] = acc[mi][ni][hr * 2];
                if (n + 1 < nout) out[size_t(r) * nout + n + 1] = acc[mi][ni][hr * 2 + 1];
            }
        }
}
// The f16 tiles' dynamic shared memory: activations and weights, double-buffered, and two
// staged groups of ggml rows.
template <int F, int BM, int BN, int NT = (BM >= 256 ? 512 : 256)>
constexpr size_t codes_mma_smem() {
    constexpr bool stage = !direct_tiles<F, NT>();
    constexpr size_t tiles = sizeof(__half) * 2 * (BM + BN) * H_LD;
    return stage ? tiles + 2 * size_t(BN) * StageLay<F>::slot : tiles > 32768 ? tiles : 0;
}
}  // namespace gguf_codes
