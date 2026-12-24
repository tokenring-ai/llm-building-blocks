// Products in float32 fused multiply-adds: a warp to a row of W, or to four rows and 16 tokens, or tiles of 64 x 64.
#include "dense_matmul_kernels.cuh"

#include <algorithm>

namespace dense_matmul_cuda {
namespace {

// ---- Sums in float32 ----

__device__ __forceinline__ float2 two(uint32_t v, int type) {
    if (type == DM_F16) return __half22float2(*reinterpret_cast<const __half2*>(&v));
    return {__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)};
}

// N columns from `at` on of a row of W as float32, N 4 or 8. WHOLE: k is a multiple of 8, so rows start on a 16-byte boundary
// and there are N left. Otherwise one by one, zeros after the last.
template <int TYPE, int N, bool WHOLE>
__device__ __forceinline__ void load(const void* W, size_t row, int k, int at, float* w) {
    if constexpr (WHOLE) {
        if constexpr (TYPE == DM_F32) {
            UNROLL for (int i = 0; i < N; i += 4) {
                const float4 v = *(const float4*)((const float*)W + row * k + at + i);
                w[i] = v.x, w[i + 1] = v.y, w[i + 2] = v.z, w[i + 3] = v.w;
            }
        } else {
            uint32_t v[N / 2];
            if constexpr (N == 8) {
                const uint4 a = *(const uint4*)((const uint16_t*)W + row * k + at);
                v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
            } else {
                const uint2 a = *(const uint2*)((const uint16_t*)W + row * k + at);
                v[0] = a.x, v[1] = a.y;
            }
            UNROLL for (int i = 0; i < N / 2; ++i) {
                const float2 f = two(v[i], TYPE);
                w[2 * i] = f.x, w[2 * i + 1] = f.y;
            }
        }
    } else {
        UNROLL for (int i = 0; i < N; ++i) {
            w[i] = 0.f;
            if (at + i < k) {
                if constexpr (TYPE == DM_F32) {
                    w[i] = ((const float*)W)[row * k + at + i];
                } else {
                    w[i] = two(((const uint16_t*)W)[row * k + at + i], TYPE).x;
                }
            }
        }
    }
}

// N activations; ROUND: as bfloat16.
template <int N, bool WHOLE, bool ROUND>
__device__ __forceinline__ void load_x(const float* x, size_t token, int k, int at, float* v) {
    if constexpr (WHOLE) {
        UNROLL for (int i = 0; i < N; i += 4) {
            const float4 a = __ldg((const float4*)(x + token * k + at + i));
            v[i] = a.x, v[i + 1] = a.y, v[i + 2] = a.z, v[i + 3] = a.w;
        }
    } else {
        UNROLL for (int i = 0; i < N; ++i) v[i] = at + i < k ? x[token * k + at + i] : 0.f;
    }
    if constexpr (ROUND) {
        UNROLL for (int i = 0; i < N; i += 2) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(v[i], v[i + 1]);
            const float2 f = two(*reinterpret_cast<const uint32_t*>(&h), DM_BF16);
            v[i] = f.x, v[i + 1] = f.y;
        }
    }
}

__device__ __forceinline__ float dot8(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6] + a[7] * b[7];
}
__device__ __forceinline__ float dot4(const float* a, const float* b) { return (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3]); }

// Few tokens: a warp a row of W, a lane 8 columns, AHEAD loads in flight.
constexpr int FEW_WARPS = 4;

template <int TYPE, int M, int AHEAD, bool WHOLE, bool ROUND>
__global__ void __launch_bounds__(FEW_WARPS * 32) few(const void* __restrict__ W, int n, int k, const float* __restrict__ x, int m, float* __restrict__ y,
                                                      size_t ldy) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * FEW_WARPS + (threadIdx.x >> 5);
    if (r >= n) return;
    // W does not depend on the kernel before this one: bring its first part to the L2 cache before waiting
    UNROLL for (int u = 0; u < AHEAD; ++u) {
        const int at = lane * 8 + 256 * u;
        if (at < k) asm volatile("prefetch.global.L2 [%0];" ::"l"((const char*)W + (size_t(r) * k + at) * (TYPE == DM_F32 ? 4 : 2)));
    }
    PDL_WAIT();
    float sum[M];
    UNROLL for (int t = 0; t < M; ++t) sum[t] = 0.f;
    for (int c = lane * 8; c < k; c += 256 * AHEAD) {
        float w[AHEAD][8];
        UNROLL for (int u = 0; u < AHEAD; ++u)
            if (c + 256 * u < k) load<TYPE, 8, WHOLE>(W, r, k, c + 256 * u, w[u]);
        UNROLL for (int u = 0; u < AHEAD; ++u) {
            if (c + 256 * u < k) {
                UNROLL for (int t = 0; t < M; ++t) {
                    if (t < m) {
                        float v[8];
                        load_x<8, WHOLE, ROUND>(x, t, k, c + 256 * u, v);
                        sum[t] += dot8(w[u], v);
                    }
                }
            }
        }
    }
    UNROLL for (int t = 0; t < M; ++t)
        UNROLL for (int o = 16; o; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
    if (lane == 0) {
        UNROLL for (int t = 0; t < M; ++t)
            if (t < m) y[t * ldy + r] = sum[t];
    }
}

// More: a warp ROWS rows of W and TOKENS tokens, so that a load of activations serves the rows and one of weights the tokens.
constexpr int SOME_WARPS = 4, ROWS = 4, TOKENS = 16;

template <int TYPE, bool WHOLE, bool ROUND>
__global__ void __launch_bounds__(SOME_WARPS * 32) some(const void* __restrict__ W, int n, int k, const float* __restrict__ x, int m, float* __restrict__ y,
                                                      size_t ldy) {
    PDL_WAIT();
    constexpr int COLS = TYPE == DM_F32 ? 4 : 8, IN_FLIGHT = TYPE == DM_F32 ? 1 : 2;
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * SOME_WARPS + (threadIdx.x >> 5)) * ROWS, t0 = blockIdx.y * TOKENS;
    if (r0 >= n) return;
    const int tokens = min(TOKENS, m - t0);
    float sum[ROWS][TOKENS];
    UNROLL for (int i = 0; i < ROWS; ++i)
        UNROLL for (int t = 0; t < TOKENS; ++t) sum[i][t] = 0.f;
    for (int c = lane * COLS; c < k; c += 32 * COLS * IN_FLIGHT) {
        float w[IN_FLIGHT][ROWS][COLS];
        UNROLL for (int u = 0; u < IN_FLIGHT; ++u) {
            if (c + 32 * COLS * u < k)
                UNROLL for (int i = 0; i < ROWS; ++i) load<TYPE, COLS, WHOLE>(W, min(r0 + i, n - 1), k, c + 32 * COLS * u, w[u][i]);
        }
        UNROLL for (int u = 0; u < IN_FLIGHT; ++u) {
            if (c + 32 * COLS * u < k) {
                UNROLL for (int t = 0; t < TOKENS; ++t) {
                    if (t < tokens) {
                        float v[COLS];
                        load_x<COLS, WHOLE, ROUND>(x, t0 + t, k, c + 32 * COLS * u, v);
                        UNROLL for (int i = 0; i < ROWS; ++i) {
                            sum[i][t] += COLS == 4 ? dot4(w[u][i], v) : dot8(w[u][i], v);
                        }
                    }
                }
            }
        }
    }
    UNROLL for (int i = 0; i < ROWS; ++i)
        UNROLL for (int t = 0; t < TOKENS; ++t)
            UNROLL for (int o = 16; o; o >>= 1) sum[i][t] += __shfl_xor_sync(0xffffffffu, sum[i][t], o);
    if (lane == 0) {
        UNROLL for (int i = 0; i < ROWS; ++i)
            UNROLL for (int t = 0; t < TOKENS; ++t)
                if (t < tokens && r0 + i < n) y[(t0 + t) * ldy + r0 + i] = sum[i][t];
    }
}

// Many: 64 rows of W times 64 tokens a block, 16 columns at a time through shared memory, 4 x 4 sums a thread.
constexpr int SIDE = 64, STEP = 16, FRESH = 128;

template <int TYPE, bool WHOLE, bool ROUND>
__global__ void __launch_bounds__(256) square(const void* __restrict__ W, int n, int k, const float* __restrict__ x, int m, float* __restrict__ y,
                                                      size_t ldy) {
    PDL_WAIT();
    __shared__ float Ws[STEP][SIDE + 4], Xs[STEP][SIDE + 4];
    const int r0 = blockIdx.x * SIDE, t0 = blockIdx.y * SIDE, th = threadIdx.x;
    const int row = th >> 2, col = (th & 3) * 4;  // that this thread loads four columns of
    const int wr = th & 15, wt = th >> 4;         // the sums it has: rows 4 wr.., tokens 4 wt..
    float sum[4][4], part[4][4];
    UNROLL for (int i = 0; i < 4; ++i)
        UNROLL for (int j = 0; j < 4; ++j) sum[i][j] = part[i][j] = 0.f;
    float a[4], b[4];  // this thread's columns of the next step, on their way while the one before is computed
    const auto fetch = [&](int c) {
        UNROLL for (int j = 0; j < 4; ++j) a[j] = b[j] = 0.f;
        if (c + col < k) {
            if (r0 + row < n) load<TYPE, 4, WHOLE>(W, r0 + row, k, c + col, a);
            if (t0 + row < m) load_x<4, WHOLE, ROUND>(x, t0 + row, k, c + col, b);
        }
    };
    fetch(0);
    for (int c = 0; c < k; c += STEP) {
        UNROLL for (int j = 0; j < 4; ++j) Ws[col + j][row] = a[j], Xs[col + j][row] = b[j];
        __syncthreads();
        fetch(c + STEP);
        UNROLL for (int s = 0; s < STEP; ++s) {
            const float4 p = *(const float4*)&Ws[s][wr * 4], q = *(const float4*)&Xs[s][wt * 4];
            const float pv[4] = {p.x, p.y, p.z, p.w}, qv[4] = {q.x, q.y, q.z, q.w};
            UNROLL for (int i = 0; i < 4; ++i)
                UNROLL for (int j = 0; j < 4; ++j) part[i][j] += pv[i] * qv[j];
        }
        if ((c + STEP) % FRESH == 0) {  // a sum over all columns would lose digits
            UNROLL for (int i = 0; i < 4; ++i)
                UNROLL for (int j = 0; j < 4; ++j) sum[i][j] += part[i][j], part[i][j] = 0.f;
        }
        __syncthreads();
    }
    UNROLL for (int j = 0; j < 4; ++j) {
        const int t = t0 + wt * 4 + j;
        if (t < m) {
            UNROLL for (int i = 0; i < 4; ++i) {
                const int r = r0 + wr * 4 + i;
                if (r < n) y[t * ldy + r] = sum[i][j] + part[i][j];
            }
        }
    }
}

template <int TYPE, bool WHOLE, bool ROUND>
void run_f32(const dm_matrix& w, const float* x, int m, float* y, size_t ldy, cudaStream_t s) {
    const auto go = [&](auto* kernel, dim3 grid, int threads) { launch(kernel, grid, threads, 0, s, w.W, w.n, w.k, x, m, y, ldy); };
    if (m <= 16) {
        const dim3 grid(up(w.n, FEW_WARPS));
        constexpr bool F32 = TYPE == DM_F32;
        // the loads in flight: more only make the L2 cache slower, and where that begins was measured
        if (m == 1) go(few<TYPE, 1, F32 ? 8 : 6, WHOLE, ROUND>, grid, FEW_WARPS * 32);
        else if (m <= 4) go(few<TYPE, 4, F32 ? 3 : 6, WHOLE, ROUND>, grid, FEW_WARPS * 32);
        else if (m <= 8) go(few<TYPE, 8, 3, WHOLE, ROUND>, grid, FEW_WARPS * 32);
        else go(few<TYPE, 16, F32 ? 6 : 3, WHOLE, ROUND>, grid, FEW_WARPS * 32);
    } else if (w.n <= 64 || m <= (w.n < 4096 ? TYPE == DM_F32 ? 64 : 96 : TYPE == DM_F32 ? 32 : 64)) {
        go(some<TYPE, WHOLE, ROUND>, dim3(up(w.n, ROWS * SOME_WARPS), up(m, TOKENS)), SOME_WARPS * 32);
    } else {
        go(square<TYPE, WHOLE, ROUND>, dim3(up(w.n, SIDE), up(m, SIDE)), 256);
    }
}

template <int TYPE, bool ROUND>
void run_type(const dm_matrix& w, const float* x, int m, float* y, size_t ldy, cudaStream_t s) {
    if (w.k % 8 == 0) run_f32<TYPE, true, ROUND>(w, x, m, y, ldy, s);
    else run_f32<TYPE, false, ROUND>(w, x, m, y, ldy, s);
}

// ---- Activations as bfloat16, up to 8 tokens ----

// c + a b for the two pairs of bfloat16 in a and b, the lower first; each a fused multiply-add in float32.
__device__ __forceinline__ float fma2(uint32_t a, uint32_t b, float c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float d;
    asm("{\n"
        ".reg .b16 a0, a1, b0, b1;\n"
        "mov.b32 {a0, a1}, %1;\n"
        "mov.b32 {b0, b1}, %2;\n"
        "fma.rn.f32.bf16 %0, a0, b0, %3;\n"
        "fma.rn.f32.bf16 %0, a1, b1, %0;\n"
        "}\n"
        : "=f"(d) : "r"(a), "r"(b), "f"(c));
    return d;
#else
    c = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), c);
    return fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), c);
#endif
}

// 8 or 16 weights, loaded without keeping them in the L1 cache, or so that they leave it first (EVICT).
template <int COLS, bool EVICT>
struct Weights {
    uint32_t v[COLS / 2];
    __device__ __forceinline__ void load(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        constexpr bool AT_ONCE = COLS == 16;
#else
        constexpr bool AT_ONCE = false;
#endif
        if constexpr (AT_ONCE) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            unsigned long long a, b, c, d;
            asm volatile("ld.global.nc.L1::no_allocate.v4.u64 {%0,%1,%2,%3}, [%4];" : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(p));
            v[0] = uint32_t(a), v[1] = uint32_t(a >> 32), v[2] = uint32_t(b), v[3] = uint32_t(b >> 32);
            v[4] = uint32_t(c), v[5] = uint32_t(c >> 32), v[6] = uint32_t(d), v[7] = uint32_t(d >> 32);
#endif
        } else {
            UNROLL for (int i = 0; i < COLS / 8; ++i) {
                uint4 a;
                if constexpr (EVICT) {
                    a = __ldcs((const uint4*)p + i);
                } else {
                    asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"((const uint4*)p + i));
                }
                v[4 * i] = a.x, v[4 * i + 1] = a.y, v[4 * i + 2] = a.z, v[4 * i + 3] = a.w;
            }
        }
    }
};

// ROWS_T rows of W to a thread, LANES lanes to a row, and the columns shared out among SPLIT warps. AHEAD_T loads of
// COLS columns in flight for each row. A row's sum is the same whatever m is.
template <int M, int ROWS_T, int AHEAD_T, int WARPS, int SPLIT, int LANES, int COLS, bool EVICT>
__global__ void __launch_bounds__(WARPS * 32) rounded(const uint16_t* __restrict__ W, int n, int k, const float* __restrict__ x,
                                                      int m, float* __restrict__ y, size_t ldy) {
    constexpr int ROWS_W = 32 / LANES * ROWS_T, WARPS_R = WARPS / SPLIT;  // rows of a warp; warps with rows of their own
    __shared__ float parts[M][WARPS][ROWS_W];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int split = warp / WARPS_R, li = lane % LANES, group = lane / LANES;
    const int loads = k / COLS, per = (loads + SPLIT - 1) / SPLIT, end = min(loads, (split + 1) * per);
    const int block_row = blockIdx.x * WARPS_R * ROWS_W, r0 = block_row + warp % WARPS_R * ROWS_W + group * ROWS_T;
    PDL_WAIT();
    float sum[ROWS_T][M];
    UNROLL for (int r = 0; r < ROWS_T; ++r)
        UNROLL for (int t = 0; t < M; ++t) sum[r][t] = 0.f;
    if (r0 < n) {
        for (int c = split * per + li; c < end; c += LANES * AHEAD_T) {
            Weights<COLS, EVICT> w[AHEAD_T][ROWS_T];
            UNROLL for (int p = 0; p < AHEAD_T; ++p) {
                const int u = c + LANES * p;
                if (u < end) {
                    UNROLL for (int r = 0; r < ROWS_T; ++r)
                        if (r0 + r < n) w[p][r].load(W + size_t(r0 + r) * k + size_t(u) * COLS);
                }
            }
            UNROLL for (int p = 0; p < AHEAD_T; ++p) {
                const int u = c + LANES * p;
                if (u >= end) break;
                UNROLL for (int t = 0; t < M; ++t) {
                    if (M == 1 || t < m) {
                        uint32_t v[COLS / 2];
                        UNROLL for (int q = 0; q < COLS / 4; ++q) {
                            const float4 a = __ldg((const float4*)(x + size_t(t) * k + size_t(u) * COLS) + q);
                            const __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
                            v[2 * q] = *reinterpret_cast<const uint32_t*>(&lo), v[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&hi);
                        }
                        UNROLL for (int r = 0; r < ROWS_T; ++r) {
                            if (r0 + r < n) {
                                UNROLL for (int q = 0; q < COLS / 2; ++q) sum[r][t] = fma2(w[p][r].v[q], v[q], sum[r][t]);
                            }
                        }
                    }
                }
            }
        }
    }
    UNROLL for (int r = 0; r < ROWS_T; ++r)
        UNROLL for (int t = 0; t < M; ++t)
            if (M == 1 || t < m) {
                UNROLL for (int d = LANES / 2; d; d >>= 1) sum[r][t] += __shfl_xor_sync(0xffffffffu, sum[r][t], d);
            }
    if (li == 0) {
        UNROLL for (int r = 0; r < ROWS_T; ++r)
            UNROLL for (int t = 0; t < M; ++t)
                if ((M == 1 || t < m) && r0 + r < n) {
                    if constexpr (SPLIT == 1) {
                        y[t * ldy + r0 + r] = sum[r][t];
                    } else {
                        parts[t][warp][group * ROWS_T + r] = sum[r][t];
                    }
                }
    }
    if constexpr (SPLIT > 1) {
        __syncthreads();
        const int r = block_row + warp * ROWS_W + lane;
        if (warp < WARPS_R && lane < ROWS_W && r < n) {
            UNROLL for (int t = 0; t < M; ++t)
                if (M == 1 || t < m) {
                    float v = 0.f;
                    for (int i = 0; i < SPLIT; ++i) v += parts[t][i * WARPS_R + warp][lane];
                    y[t * ldy + r] = v;
                }
        }
    }
}

template <int ROWS_T, int AHEAD_T, int WARPS, int SPLIT, int LANES, int COLS, bool EVICT = false>
void run_rounded(const dm_matrix& w, const float* x, int m, float* y, size_t ldy, cudaStream_t s) {
    const auto go = [&](auto* kernel) {
        launch(kernel, dim3(up(w.n, WARPS / SPLIT * (32 / LANES) * ROWS_T)), WARPS * 32, 0, s, (const uint16_t*)w.W, w.n, w.k, x, m, y, ldy);
    };
    if (m == 1) go(rounded<1, ROWS_T, AHEAD_T, WARPS, SPLIT, LANES, COLS, EVICT>);
    else if (m <= 4) go(rounded<4, ROWS_T, AHEAD_T, WARPS, SPLIT, LANES, COLS, EVICT>);
    else go(rounded<8, ROWS_T, AHEAD_T, WARPS, SPLIT, LANES, COLS, EVICT>);
}

}  // namespace

void rows_f32(const dm_matrix& w, const float* x, int m, bool rounded, float* y, size_t ldy, cudaStream_t s) {
    if (w.type == DM_F32) run_type<DM_F32, false>(w, x, m, y, ldy, s);
    else if (w.type == DM_F16) run_type<DM_F16, false>(w, x, m, y, ldy, s);
    else if (!rounded) run_type<DM_BF16, false>(w, x, m, y, ldy, s);
    else run_type<DM_BF16, true>(w, x, m, y, ldy, s);
}

void rows_bf16(const dm_matrix& w, const float* x, int m, float* y, size_t ldy, cudaStream_t s) {
    const int n = w.n, k = w.k;
    const bool by16 = k % 16 == 0;
    if (n >= 131072) run_rounded<1, 4, 8, 2, 8, 8, true>(w, x, m, y, ldy, s);  // an output head
    else if (n <= 384 && k >= 4096) run_rounded<1, 4, 8, 8, 32, 8>(w, x, m, y, ldy, s);
    else if (n <= 384) run_rounded<1, 4, 4, 4, 32, 8>(w, x, m, y, ldy, s);
    else if (k < 2048 && n >= 2048 && by16) run_rounded<2, 2, 4, 1, 32, 16>(w, x, m, y, ldy, s);
    else if (k < 2048) run_rounded<2, 4, 4, 2, 32, 8>(w, x, m, y, ldy, s);
    else if (n < 2048 && by16) run_rounded<1, 4, 8, 8, 32, 16>(w, x, m, y, ldy, s);
    else if (n < 2048) run_rounded<1, 4, 4, 4, 32, 8>(w, x, m, y, ldy, s);
    else if (k < 4096 && by16) run_rounded<2, 2, 4, 4, 32, 16>(w, x, m, y, ldy, s);
    else if (k >= 4096 && n <= 3072) run_rounded<2, 2, 8, 8, 32, 8>(w, x, m, y, ldy, s);
    else run_rounded<1, 4, 4, 4, 32, 8>(w, x, m, y, ldy, s);
}

}  // namespace dense_matmul_cuda
