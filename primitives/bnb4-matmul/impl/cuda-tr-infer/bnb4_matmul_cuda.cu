// See bnb4_matmul_cuda.h.
#include "bnb4_matmul_cuda.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

// Kernels launched with programmatic dependent launch may start while the kernel before them still runs. Each waits for it
// before it reads what that one wrote, and lets the kernel after it start.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define WAIT()                                                          \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define WAIT() \
    do {       \
    } while (0)
#endif

#define DEVICE __device__ __forceinline__
#define UNROLL _Pragma("unroll")

namespace bnb4_matmul {
namespace {

// One matrix, as the kernels take it.
struct Matrix {
    const float *table, *scales;
    const uint8_t* codes;
    int n, k, blocks, shift;  // k / block; block = 1 << shift
};

// Of row r in the block of column c.
DEVICE float scale_of(const Matrix& w, int r, int c) {
    return __ldg(w.scales + (size_t(r >> 4) * w.blocks + (c >> w.shift)) * 16 + (r & 15));
}
// The codes of row r from column c on, two a byte, the first of two columns in the high half.
DEVICE const uint8_t* codes_of(const Matrix& w, int r, int c) {
    return w.codes + (size_t(r >> 4) * (w.k >> 5) + (c >> 5)) * STEP_BYTES + (r & 15) * 16 + ((c & 31) >> 1);
}
DEVICE uint2 codes_16(const Matrix& w, int r, int c) { return __ldg(reinterpret_cast<const uint2*>(codes_of(w, r, c))); }
// The code of column i of 16.
DEVICE int code(uint2 v, int i) { return (i < 8 ? v.x : v.y) >> (4 * ((i & 7) ^ 1)) & 15; }

constexpr size_t aligned_256(size_t n) { return (n + 255) / 256 * 256; }

// float16 rows, each scaled by a power of two so that its largest value is in [2^13, 2^14); `back` holds the powers.
__global__ void __launch_bounds__(256) round_f16(const float* __restrict__ x, int k, __half* __restrict__ out, float* __restrict__ back) {
    WAIT();
    __shared__ float peaks[8];
    const int t = blockIdx.x;
    const float* row = x + size_t(t) * k;
    float peak = 0.f;
    for (int c = threadIdx.x * 4; c < k; c += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(row + c);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    UNROLL for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    if ((threadIdx.x & 31) == 0) peaks[threadIdx.x >> 5] = peak;
    __syncthreads();
    peak = peaks[0];
    UNROLL for (int i = 1; i < 8; ++i) peak = fmaxf(peak, peaks[i]);
    int e = 0;
    if (peak > 0.f && peak <= 3.0e38f) {
        frexpf(peak, &e);
        e -= 14;
    }
    const float by = ldexpf(1.f, -e);
    for (int c = threadIdx.x * 4; c < k; c += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(row + c);
        auto* to = reinterpret_cast<__half2*>(out + size_t(t) * k + c);
        to[0] = __floats2half2_rn(v.x * by, v.y * by);
        to[1] = __floats2half2_rn(v.z * by, v.w * by);
    }
    if (threadIdx.x == 0) back[t] = ldexpf(1.f, e);
}

// ---- A few tokens: a block a strip, W warps over its columns, up to MM tokens a pass

DEVICE float dot_4(const float* w, float4 x) { return w[0] * x.x + w[1] * x.y + w[2] * x.z + w[3] * x.w; }

// Adds the warps' sums and writes the strip's outputs.
template <int MM, int W>
DEVICE void write_strip(const float (&part)[W][MM][16], int strip, int n, int m, float* y) {
    for (int i = threadIdx.x; i < MM * 16; i += W * 32) {
        const int t = i >> 4, r = strip * 16 + (i & 15);
        if (t >= m || r >= n) continue;
        float v = part[0][t][i & 15];
        UNROLL for (int warp = 1; warp < W; ++warp) v += part[warp][t][i & 15];
        y[size_t(t) * n + r] = v;
    }
}

// The product in float32. U loads of codes in flight a lane. For one token a lane reads 32 columns at a time, else 16.
template <int MM, int W, int U>
__global__ void __launch_bounds__(W * 32) few_f32(Matrix w, const float* __restrict__ x, int m, float* __restrict__ y) {
    constexpr bool WHOLE = MM == 1;
    constexpr int HALVES = WHOLE ? 2 : 1, STEPS = WHOLE ? 2 : 1;  // of 16 columns a load; 32-column steps a warp takes at once
    __shared__ float table[16], part[W][MM][16];
    if (threadIdx.x < 16) table[threadIdx.x] = w.table[threadIdx.x];
    __syncthreads();
    WAIT();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = WHOLE ? lane & 15 : lane >> 1, sub = WHOLE ? lane >> 4 : lane & 1;
    const int r = blockIdx.x * 16 + row, steps = w.k >> 5, rounds = (steps + STEPS - 1) / STEPS;
    const auto step_at = [&](int i) { return WHOLE ? i * STEPS + sub : i; };
    float total[MM];
    UNROLL for (int t = 0; t < MM; ++t) total[t] = 0.f;
    for (int i0 = warp; i0 < rounds; i0 += W * U) {
        uint2 raw[U][HALVES];
        float scale[U];
        UNROLL for (int u = 0; u < U; ++u) {
            const int step = step_at(i0 + u * W);
            if (step >= steps) continue;
            if constexpr (WHOLE) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(codes_of(w, r, step * 32)));
                raw[u][0] = make_uint2(v.x, v.y), raw[u][1] = make_uint2(v.z, v.w);
            } else {
                raw[u][0] = codes_16(w, r, step * 32 + sub * 16);
            }
            scale[u] = scale_of(w, r, step * 32);
        }
        UNROLL for (int u = 0; u < U; ++u) {
            const int step = step_at(i0 + u * W);
            if (i0 + u * W >= rounds) break;
            if (WHOLE && step >= steps) continue;
            UNROLL for (int h = 0; h < HALVES; ++h) {
                const int c = step * 32 + (WHOLE ? h : sub) * 16;
                float v[16];
                UNROLL for (int i = 0; i < 16; ++i) v[i] = table[code(raw[u][h], i)];
                UNROLL for (int t = 0; t < MM; ++t) {
                    if (t >= m) continue;
                    const auto* a = reinterpret_cast<const float4*>(x + size_t(t) * w.k + c);
                    const float4 a0 = __ldg(a), a1 = __ldg(a + 1), a2 = __ldg(a + 2), a3 = __ldg(a + 3);
                    total[t] += ((dot_4(v, a0) + dot_4(v + 4, a1)) + (dot_4(v + 8, a2) + dot_4(v + 12, a3))) * scale[u];
                }
            }
        }
    }
    UNROLL for (int t = 0; t < MM; ++t) {
        total[t] += __shfl_xor_sync(0xffffffffu, total[t], WHOLE ? 16 : 1);
        if (sub == 0) part[warp][t][row] = total[t];
    }
    __syncthreads();
    write_strip<MM, W>(part, blockIdx.x, w.n, m, y);
}

// ---- Batches on the tensor cores

DEVICE void load_4(uint32_t* r, const void* shared) {
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE void product_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

constexpr int PITCH = 40;  // numbers a row of 32 in shared memory: loads of eight rows then meet no bank twice

template <int WM, int WN, int MI, int NI>
constexpr size_t f16_shared = sizeof(__half) * 2 * (16 * MI * WM + 8 * NI * WN) * PITCH;

// WM x WN warps, each MI tiles of 16 tokens by NI tiles of 8 outputs; 32 columns a stage, two stages in turn: the next one's
// activations and codes are loaded while this one is multiplied. blockIdx.z is the split of the columns, `split` steps of 32
// each; with several, their sums go to part [split][m][n].
template <int WM, int WN, int MI, int NI>
__global__ void __launch_bounds__(WM * WN * 32) tile_f16(Matrix w, const __half* __restrict__ x, const float* __restrict__ back, int m,
                                                        float* __restrict__ y, int split, float* __restrict__ part) {
    __shared__ float table[16];
    constexpr int BM = 16 * MI * WM, BN = 8 * NI * WN, THREADS = WM * WN * 32;
    constexpr int LOADS_X = (BM * 4 + THREADS - 1) / THREADS, LOADS_W = (BN * 2 + THREADS - 1) / THREADS;
    static_assert(NI % 2 == 0, "tiles of 8 outputs are loaded in pairs");
    extern __shared__ __align__(16) unsigned char shared[];
    auto& xs = *reinterpret_cast<__half(*)[2][BM][PITCH]>(shared);
    auto& ws = *reinterpret_cast<__half(*)[2][BN][PITCH]>(shared + sizeof(xs));
    if (threadIdx.x < 16) table[threadIdx.x] = w.table[threadIdx.x];
    __syncthreads();
    WAIT();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const int t0 = blockIdx.y * BM, r0 = blockIdx.x * BN;
    const int first = blockIdx.z * split, last = min(w.k / 32, first + split);
    float sum[MI][NI][4];
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int j = 0; j < NI; ++j)
            UNROLL for (int q = 0; q < 4; ++q) sum[i][j][q] = 0.f;
    uint4 a[LOADS_X];
    uint2 codes[LOADS_W];
    float scale[LOADS_W];
    const auto fetch = [&](int step) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS, t = t0 + (u >> 2);
            a[i] = make_uint4(0, 0, 0, 0);
            if (u < BM * 4 && t < m) a[i] = __ldg(reinterpret_cast<const uint4*>(x + size_t(t) * w.k + step * 32 + (u & 3) * 8));
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS, r = r0 + (u >> 1), c = step * 32 + (u & 1) * 16;
            codes[i] = make_uint2(0, 0), scale[i] = 0.f;
            if (u < BN * 2 && r < w.n) {
                codes[i] = codes_16(w, r, c);
                scale[i] = scale_of(w, r, c);
            }
        }
    };
    const auto store = [&](int stage) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS;
            if (u < BM * 4) *reinterpret_cast<uint4*>(&xs[stage][u >> 2][(u & 3) * 8]) = a[i];
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS;
            if (u >= BN * 2) continue;
            uint32_t v[8];
            UNROLL for (int c = 0; c < 8; ++c) {
                const __half2 h = __floats2half2_rn(table[code(codes[i], 2 * c)] * scale[i], table[code(codes[i], 2 * c + 1)] * scale[i]);
                v[c] = *reinterpret_cast<const uint32_t*>(&h);
            }
            auto* to = reinterpret_cast<uint4*>(&ws[stage][u >> 1][(u & 1) * 16]);
            to[0] = make_uint4(v[0], v[1], v[2], v[3]);
            to[1] = make_uint4(v[4], v[5], v[6], v[7]);
        }
    };
    if (first < last) {
        fetch(first);
        store(0);
    }
    __syncthreads();
    for (int step = first; step < last; ++step) {
        const int stage = (step - first) & 1;
        if (step + 1 < last) fetch(step + 1);
        UNROLL for (int kc = 0; kc < 32; kc += 16) {
            uint32_t fa[MI][4];
            UNROLL for (int i = 0; i < MI; ++i) load_4(fa[i], &xs[stage][(wm * MI + i) * 16 + (lane & 15)][kc + (lane >> 4) * 8]);
            UNROLL for (int j = 0; j < NI; j += 2) {
                uint32_t fb[4];
                load_4(fb, &ws[stage][(wn * NI + j) * 8 + (lane & 7) + (lane >> 4) * 8][kc + (lane >> 3 & 1) * 8]);
                UNROLL for (int i = 0; i < MI; ++i) {
                    product_f16(sum[i][j], fa[i], fb[0], fb[1]);
                    product_f16(sum[i][j + 1], fa[i], fb[2], fb[3]);
                }
            }
        }
        if (step + 1 < last) store(stage ^ 1);
        __syncthreads();
    }
    float* out = gridDim.z > 1 ? part + size_t(blockIdx.z) * m * w.n : y;
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int h = 0; h < 2; ++h) {
            const int t = t0 + (wm * MI + i) * 16 + (lane >> 2) + h * 8;
            if (t >= m) continue;
            const float by = back[t];
            UNROLL for (int j = 0; j < NI; ++j) {
                const int r = r0 + (wn * NI + j) * 8 + (lane & 3) * 2;
                if (r < w.n) out[size_t(t) * w.n + r] = sum[i][j][h * 2] * by;
                if (r + 1 < w.n) out[size_t(t) * w.n + r + 1] = sum[i][j][h * 2 + 1] * by;
            }
        }
}

// Three bfloat16 numbers that add up to v.
DEVICE void split_3(float v, __nv_bfloat16& high, __nv_bfloat16& middle, __nv_bfloat16& low) {
    high = __float2bfloat16_rn(v);
    const float rest = v - __bfloat162float(high);
    middle = __float2bfloat16_rn(rest);
    low = __float2bfloat16_rn(rest - __bfloat162float(middle));
}
DEVICE void product_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int BM, int BN>
struct ExactStage {
    __nv_bfloat16 x[3][BM][PITCH], w[3][BN][PITCH];  // the largest parts first
    float scale[BN];
};

// The product to float32's precision: activations and entries of the table as three bfloat16 numbers each, and of the nine products
// the six that count. Every stage of 32 columns has its own sums, for the tensor cores' additions cut digits off;
// they are multiplied by the scale and added to the total in float32. The tile is laid out as in tile_f16.
template <int WM, int WN, int MI, int NI>
__global__ void __launch_bounds__(WM * WN * 32) tile_f32(Matrix w, const float* __restrict__ x, int m, float* __restrict__ y, int split,
                                                        float* __restrict__ part) {
    constexpr int BM = 16 * MI * WM, BN = 8 * NI * WN, THREADS = WM * WN * 32;
    constexpr int LOADS_X = (BM * 4 + THREADS - 1) / THREADS, LOADS_W = (BN * 2 + THREADS - 1) / THREADS;
    static_assert(NI % 2 == 0, "tiles of 8 outputs are loaded in pairs");
    extern __shared__ __align__(16) unsigned char shared[];
    auto* stages = reinterpret_cast<ExactStage<BM, BN>*>(shared);
    __shared__ __nv_bfloat16 table[3][16];
    if (threadIdx.x < 16) split_3(w.table[threadIdx.x], table[0][threadIdx.x], table[1][threadIdx.x], table[2][threadIdx.x]);
    __syncthreads();
    WAIT();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const int t0 = blockIdx.y * BM, r0 = blockIdx.x * BN;
    const int first = blockIdx.z * split, last = min(w.k / 32, first + split);
    float total[MI][NI][4];
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int j = 0; j < NI; ++j)
            UNROLL for (int q = 0; q < 4; ++q) total[i][j][q] = 0.f;
    float4 a[LOADS_X][2];
    uint2 codes[LOADS_W];
    float scale[LOADS_W];
    const auto fetch = [&](int step) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS, t = t0 + (u >> 2);
            a[i][0] = a[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (u >= BM * 4 || t >= m) continue;
            const auto* from = reinterpret_cast<const float4*>(x + size_t(t) * w.k + step * 32 + (u & 3) * 8);
            a[i][0] = __ldg(from), a[i][1] = __ldg(from + 1);
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS, r = r0 + (u >> 1), c = step * 32 + (u & 1) * 16;
            codes[i] = make_uint2(0, 0), scale[i] = 0.f;
            if (u < BN * 2 && r < w.n) {
                codes[i] = codes_16(w, r, c);
                scale[i] = scale_of(w, r, c);
            }
        }
    };
    const auto store = [&](ExactStage<BM, BN>& to) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS;
            const float v[8] = {a[i][0].x, a[i][0].y, a[i][0].z, a[i][0].w, a[i][1].x, a[i][1].y, a[i][1].z, a[i][1].w};
            if (u >= BM * 4) continue;
            UNROLL for (int c = 0; c < 8; ++c) {
                const int at = (u & 3) * 8 + c;
                split_3(v[c], to.x[0][u >> 2][at], to.x[1][u >> 2][at], to.x[2][u >> 2][at]);
            }
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS;
            if (u >= BN * 2) continue;
            UNROLL for (int c = 0; c < 16; ++c) {
                const int at = code(codes[i], c);
                UNROLL for (int p = 0; p < 3; ++p) to.w[p][u >> 1][(u & 1) * 16 + c] = table[p][at];
            }
            if ((u & 1) == 0) to.scale[u >> 1] = scale[i];
        }
    };
    if (first < last) {
        fetch(first);
        store(stages[0]);
    }
    __syncthreads();
    for (int step = first; step < last; ++step) {
        const auto& from = stages[(step - first) & 1];
        if (step + 1 < last) fetch(step + 1);
        float sum[MI][NI][4];
        UNROLL for (int i = 0; i < MI; ++i)
            UNROLL for (int j = 0; j < NI; ++j)
                UNROLL for (int q = 0; q < 4; ++q) sum[i][j][q] = 0.f;
        UNROLL for (int p = 2; p >= 0; --p) {  // the smallest parts first
            UNROLL for (int kc = 0; kc < 32; kc += 16) {
                uint32_t fa[MI][4];
                UNROLL for (int i = 0; i < MI; ++i) load_4(fa[i], &from.x[p][(wm * MI + i) * 16 + (lane & 15)][kc + (lane >> 4) * 8]);
                UNROLL for (int o = 2 - p; o >= 0; --o) {
                    UNROLL for (int j = 0; j < NI; j += 2) {
                        uint32_t fb[4];
                        load_4(fb, &from.w[o][(wn * NI + j) * 8 + (lane & 7) + (lane >> 4) * 8][kc + (lane >> 3 & 1) * 8]);
                        UNROLL for (int i = 0; i < MI; ++i) {
                            product_bf16(sum[i][j], fa[i], fb[0], fb[1]);
                            product_bf16(sum[i][j + 1], fa[i], fb[2], fb[3]);
                        }
                    }
                }
            }
        }
        UNROLL for (int j = 0; j < NI; ++j)
            UNROLL for (int e = 0; e < 2; ++e) {
                const int r = (wn * NI + j) * 8 + (lane & 3) * 2 + e;
                const float by = from.scale[r];
                UNROLL for (int i = 0; i < MI; ++i)
                    UNROLL for (int h = 0; h < 2; ++h) total[i][j][h * 2 + e] += sum[i][j][h * 2 + e] * by;
            }
        if (step + 1 < last) store(stages[(step + 1 - first) & 1]);
        __syncthreads();
    }
    float* out = gridDim.z > 1 ? part + size_t(blockIdx.z) * m * w.n : y;
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int h = 0; h < 2; ++h) {
            const int t = t0 + (wm * MI + i) * 16 + (lane >> 2) + h * 8;
            if (t >= m) continue;
            UNROLL for (int j = 0; j < NI; ++j)
                UNROLL for (int e = 0; e < 2; ++e) {
                    const int r = r0 + (wn * NI + j) * 8 + (lane & 3) * 2 + e;
                    if (r < w.n) out[size_t(t) * w.n + r] = total[i][j][h * 2 + e];
                }
        }
}

// y = the sum of the splits, in their order.
__global__ void add_splits(const float* __restrict__ part, int splits, size_t count, float* __restrict__ y) {
    WAIT();
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        float v = part[i];
        for (int s = 1; s < splits; ++s) v += part[s * count + i];
        y[i] = v;
    }
}

// ---- Launching

constexpr int TILES_FROM = 9;  // tokens from which `mul` uses the tensor cores

struct Call {
    Matrix w;
    const float* x;
    int m;
    float* y;
    uint8_t* scratch;  // null: nothing runs, only `bytes` is set
    cudaStream_t stream;
    int sms;         // multiprocessors of the card
    bool dependent;  // whether kernels can be launched before the one ahead of them ends
    size_t bytes = 0;
    cudaError_t error = cudaSuccess;

    template <typename... KArgs, typename... Args>
    void launch(bool early, void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, Args... args) {
        if (error != cudaSuccess || !scratch) return;
        if (shared > 32 * 1024) error = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared));
        if (error != cudaSuccess) return;
        cudaLaunchConfig_t c = {};
        c.gridDim = grid;
        c.blockDim = dim3(threads);
        c.dynamicSmemBytes = shared;
        c.stream = stream;
        cudaLaunchAttribute a[1];
        a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        a[0].val.programmaticStreamSerializationAllowed = 1;
        c.attrs = a;
        c.numAttrs = early && dependent ? 1 : 0;
        error = cudaLaunchKernelEx(&c, kernel, static_cast<KArgs>(args)...);
    }
    uint8_t* take(size_t n) {  // of the scratch
        uint8_t* at = scratch + bytes;
        bytes += aligned_256(n);
        return at;
    }
    dim3 split_grid() const { return dim3(unsigned(std::min<size_t>((size_t(m) * w.n + 255) / 256, 4096))); }
};

// Up to 8 tokens. Warps a block: enough blocks times warps to keep the card's loads in flight.
template <class F>
void few(const Call& c, F run) {
    const int blocks = (c.w.n + 15) / 16;
    const dim3 grid(blocks);
    const auto warps = [&](auto tokens) {
        if (blocks >= 4 * c.sms) run(tokens, std::integral_constant<int, 4>{}, grid);
        else if (blocks >= 2 * c.sms) run(tokens, std::integral_constant<int, 8>{}, grid);
        else run(tokens, std::integral_constant<int, 16>{}, grid);
    };
    if (c.m == 1) warps(std::integral_constant<int, 1>{});
    else if (c.m <= 4) warps(std::integral_constant<int, 4>{});
    else warps(std::integral_constant<int, 8>{});
}

struct Plan {
    int tokens;  // of a tile, by 128 outputs: 64, 128 or 256
    dim3 grid;
    int split, splits;  // steps of a split of the columns, and how many
};
// Tiles of 128 tokens from 65, else of 64. Of 256 (a tile a multiprocessor) from 129 where they make one wave
// that covers at least half of the card: each weight is decoded once for twice the tokens. A grid smaller than two tiles a
// multiprocessor splits the columns, into as many parts as fill the waves best, of at least `least` steps.
// The exact tiles are of 64 tokens, up to 32 tokens of 32: their three parts of each number leave room for no more.
Plan plan(const Call& c, int steps, int least, bool exact) {
    const int across = (c.w.n + 127) / 128;
    const long wide_tiles = long(across) * ((c.m + 255) / 256);
    const bool wide = !exact && c.m >= 129 && 2 * wide_tiles >= c.sms && wide_tiles <= c.sms;
    Plan p;
    p.tokens = exact ? (c.m > 32 ? 64 : 32) : wide ? 256 : c.m > 64 ? 128 : 64;
    const int down = (c.m + p.tokens - 1) / p.tokens, tiles = across * down, slots = (wide || exact ? 1 : 2) * c.sms;
    int splits = 1;
    double best = double((tiles + slots - 1) / slots);
    for (int s = 2; tiles < slots && s <= 16 && steps / s >= least; ++s) {
        const double cost = double((long(tiles) * s + slots - 1) / slots) / s * (1.0 + 0.02 * s);
        if (cost < best) best = cost, splits = s;
    }
    p.split = (steps + splits - 1) / splits;
    p.splits = (steps + p.split - 1) / p.split;
    p.grid = dim3(across, down, p.splits);
    return p;
}

void run_few(Call& c) {
    few(c, [&](auto tokens, auto warps, dim3 grid) {
        constexpr int MM = decltype(tokens)::value, W = decltype(warps)::value;
        c.launch(true, few_f32<MM, W, MM == 1 ? 4 : 1>, grid, W * 32, 0, c.w, c.x, c.m, c.y);
    });
}

void run_tiles(Call& c, Operation op) {
    const size_t count = size_t(c.m) * c.w.n;
    const Plan p = plan(c, c.w.k / 32, 8, op == MUL);
    if (op == MUL) {
        auto* part = reinterpret_cast<float*>(c.take(p.splits > 1 ? p.splits * count * 4 : 0));
        if (p.tokens == 32) c.launch(true, tile_f32<2, 4, 1, 4>, p.grid, 256, 2 * sizeof(ExactStage<32, 128>), c.w, c.x, c.m, c.y, p.split, part);
        else c.launch(true, tile_f32<2, 4, 2, 4>, p.grid, 256, 2 * sizeof(ExactStage<64, 128>), c.w, c.x, c.m, c.y, p.split, part);
        if (p.splits > 1) c.launch(true, add_splits, c.split_grid(), 256, 0, part, p.splits, count, c.y);
        return;
    }
    auto* x = reinterpret_cast<__half*>(c.take(size_t(c.m) * c.w.k * 2));
    auto* back = reinterpret_cast<float*>(c.take(size_t(c.m) * 4));
    auto* part = reinterpret_cast<float*>(c.take(p.splits > 1 ? p.splits * count * 4 : 0));
    c.launch(true, round_f16, dim3(c.m), 256, 0, c.x, c.w.k, x, back);
    // a 256-token tile takes a whole multiprocessor: launched early, it would wait on some that the kernel before still needs
    if (p.tokens == 256) c.launch(false, tile_f16<4, 4, 4, 4>, p.grid, 512, f16_shared<4, 4, 4, 4>, c.w, x, back, c.m, c.y, p.split, part);
    else if (p.tokens == 128) c.launch(true, tile_f16<2, 4, 4, 4>, p.grid, 256, f16_shared<2, 4, 4, 4>, c.w, x, back, c.m, c.y, p.split, part);
    else c.launch(true, tile_f16<2, 4, 2, 4>, p.grid, 256, f16_shared<2, 4, 2, 4>, c.w, x, back, c.m, c.y, p.split, part);
    if (p.splits > 1) c.launch(true, add_splits, c.split_grid(), 256, 0, part, p.splits, count, c.y);
}

thread_local const char* message = "";

int fail(const char* what) {
    message = what;
    return 1;
}

// With `bytes`, only counts the scratch.
int call(Operation op, const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream, size_t* bytes) {
    if (!supported(l)) return fail("`block` must be a power of two from 32 on that divides k");
    if (m < 1 || m > 65528) return fail("1 to 65,528 tokens a call");
    if (!bytes) {
        if (!packed || !x || !y || !scratch) return fail("a null pointer");
        if ((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15) return fail("packed, x and scratch must be aligned to 16 bytes");
    }
    const Strips s(l);
    Matrix w{reinterpret_cast<const float*>(packed), reinterpret_cast<const float*>(packed + s.scales), packed + s.codes, l.n, l.k, s.blocks, 5};
    while (1 << w.shift < l.block) ++w.shift;
    Call c{w, x, m, y, bytes ? nullptr : static_cast<uint8_t*>(scratch), stream, 0, false};
    int device = 0, major = 0;
    c.error = cudaGetDevice(&device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    c.dependent = major >= 9;
    if (c.error == cudaSuccess) {
        if (op == MUL_F16 || m >= TILES_FROM) run_tiles(c, op);
        else run_few(c);
    }
    if (c.error != cudaSuccess) return fail(cudaGetErrorString(c.error));
    if (bytes) *bytes = std::max<size_t>(c.bytes, 1);
    return 0;
}

}  // namespace

const char* bnb4_matmul_error() { return message; }

size_t scratch_bytes(Operation op, const Layout& l, int m) {
    size_t bytes = 0;
    return call(op, l, nullptr, nullptr, m, nullptr, nullptr, nullptr, &bytes) ? 0 : bytes;
}
int mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(MUL, l, packed, x, m, y, scratch, stream, nullptr);
}
int mul_f16(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(MUL_F16, l, packed, x, m, y, scratch, stream, nullptr);
}

}  // namespace bnb4_matmul
