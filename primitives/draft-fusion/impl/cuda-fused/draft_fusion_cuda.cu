// See draft_fusion_cuda.h.
//
// An RMS norm multiplies a whole vector by one number, and a matrix product may be multiplied by it afterwards just as well.
// So nothing here waits for a norm: what is multiplied is x * gain, the squares of x are added up on the way, and
// 1 / rms is applied to the finished sums. Two ways:
//
// - one token with up to 4 streams: `rows`, one launch for everything, in float32. A block of threads takes 16 rows of both
//   matrices, so a weight is read once for all streams. Every block needs all of x for its
//   products anyway, and so has the sum of its squares.
// - more: `prepare` splits x * gain into two float16 and leaves the squares' sums over 256 columns; `tile`
//   multiplies 64 rows by up to 64 vectors on the tensor cores; `finish` adds up the tiles' parts, times 1 / rms.
//
// A floating-point tensor core truncates when it adds to its accumulator, and over thousands of columns that drifts.
// So each sum over SEG columns starts at zero, and they are added in float32.
#include "draft_fusion_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdexcept>
#include <string>
#include <utility>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the
// stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits for that one's writes and then lets
// the next one in. On older cards both compile to a plain launch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif
#define UNROLL _Pragma("unroll")

namespace {

enum { NVFP4 = DF_NVFP4, BF16 = DF_BF16 };
constexpr int SEG = 128;  // columns of a segment

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int attribute(cudaDeviceAttr a) {
    int dev = 0, v = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&v, a, dev), "cudaDeviceGetAttribute");
    return v;
}

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, cudaStream_t stream, Args&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = attribute(cudaDevAttrComputeCapabilityMajor) >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- Weights ----

// 16 bytes at p, those from `valid` (0, 8 or more) on as zero. ALIGNED: p is a multiple of 16, else of 8.
template <bool ALIGNED>
__device__ __forceinline__ uint4 load16(const uint8_t* p, int valid) {
    if (ALIGNED && valid >= 16) return *reinterpret_cast<const uint4*>(p);
    const uint2* q = reinterpret_cast<const uint2*>(p);
    const uint2 none = make_uint2(0, 0), a = valid >= 8 ? q[0] : none, b = valid >= 16 ? q[1] : none;
    return make_uint4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ float e4m3(uint32_t code) {
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3));
}
// The FP4 numbers in the lower two nibbles of v: moved into a float16's bits they are divided by 2^14, and 0.5 is subnormal.
__device__ __forceinline__ __half2 e2m1x2(uint32_t v) {
    const uint32_t h = (v & 0x7) << 9 | (v & 0x8) << 12 | (v & 0x70) << 21 | (v & 0x80) << 24;
    return __hmul2(*reinterpret_cast<const __half2*>(&h), __float2half2_rn(16384.f));
}
__device__ __forceinline__ uint32_t bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// ---- One token ----

constexpr int F_ROWS = 16, F_EACH = F_ROWS / 4, F_WARPS = 8, STEP = 256;  // a lane has F_EACH rows

__device__ __forceinline__ float block_sum(float v, float* shared) {
    UNROLL for (int o = 1; o < 32; o *= 2) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    UNROLL for (int i = 0; i < F_WARPS; ++i) s += shared[i];
    __syncthreads();
    return s;
}
__device__ __forceinline__ float4 times(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float squares(float4 a, float s) { return fmaf(a.w, a.w, fmaf(a.z, a.z, fmaf(a.y, a.y, fmaf(a.x, a.x, s)))); }

// n / 16 blocks; V streams or fewer. A warp takes every 8th STEP of the columns: first all its lanes copy x * gain to
// shared memory, in the order that lets every load use all of its banks; then a lane multiplies 32 columns of four rows, one after the other.
template <int F, int V, bool ALIGNED>
__global__ void __launch_bounds__(F_WARPS * 32) rows(df_args a, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    __shared__ __align__(16) float4 xs[F_WARPS][V + 1][STEP / 4];
    __shared__ float part[F_WARPS * (V + 1)][F_ROWS], shared[F_WARPS];
    const int n = a.n, k = a.k, streams = a.norm == DF_MEAN ? 1 : a.streams;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, piece = lane & 7;
    const int r0 = blockIdx.x * F_ROWS;
    const float *embed = a.embed, *hidden = a.hidden;
    const auto four = [](const float* p) { return *reinterpret_cast<const float4*>(p); };
    // 0: the embedding; 1 + v: stream v
    float sum[F_EACH][V + 1], square[V + 1];
    UNROLL for (int v = 0; v <= V; ++v) {
        square[v] = 0.f;
        UNROLL for (int q = 0; q < F_EACH; ++q) sum[q][v] = 0.f;
    }

    for (int j0 = warp * STEP; j0 < k; j0 += F_WARPS * STEP) {
        UNROLL for (int h = 0; h < 2; ++h) {
            const int e = lane + 32 * h, at = j0 + 4 * e;
            const int slot = F == NVFP4 ? e % 8 * 8 + e / 8 : (e & ~15) | (e & 1) << 3 | (e >> 1 & 7);
            UNROLL for (int v = 0; v <= V; ++v) {
                float4 x = make_float4(0.f, 0.f, 0.f, 0.f), gain = x;
                if (at < k && v <= streams) {
                    if (v == 0) {
                        x = four(embed + at), gain = four(a.enorm + at);
                    } else {
                        const int s = v - 1;
                        x = four(hidden + size_t(s) * k + at), gain = four(a.hnorm + (a.gains > 1 ? size_t(s) * k : 0) + at);
                        if (a.norm == DF_MEAN && a.streams > 1) {
                            for (int o = 1; o < a.streams; ++o) {
                                const float4 z = four(hidden + size_t(o) * k + at);
                                x.x += z.x, x.y += z.y, x.z += z.z, x.w += z.w;
                            }
                            const float by = 1.f / float(a.streams);
                            x = times(x, make_float4(by, by, by, by));
                        }
                    }
                    square[v] = squares(x, square[v]);
                }
                xs[warp][v][slot] = times(x, gain);
            }
        }
        __syncwarp();
        UNROLL for (int side = 0; side < 2; ++side) {
            const df_matrix& w = side ? a.Wh : a.We;
            const int from = side ? 1 : 0, to = side ? V : 0;
            UNROLL for (int own = 0; own < F_EACH; ++own) {
                const int r = min(r0 + (lane >> 3) + 4 * own, n - 1);
                if constexpr (F == NVFP4) {
                    const int c = j0 + 32 * piece;
                    if (c >= k) break;
                    const uint4 q = load16<ALIGNED>(static_cast<const uint8_t*>(w.W) + (size_t(r) * w.stride + c) / 2, (k - c) / 2);
                    const uint8_t* scale = w.scale + (size_t(r) * w.stride + c) / 16;
                    UNROLL for (int h = 0; h < 2; ++h) {
                        if (c + 16 * h >= k) break;
                        float b[V + 1];
                        UNROLL for (int v = from; v <= to; ++v) b[v] = 0.f;
                        UNROLL for (int i = 0; i < 4; ++i) {
                            const uint32_t codes = word(q, 2 * h + i / 2) >> (i % 2 * 16);
                            const float2 lo = __half22float2(e2m1x2(codes & 255)), hi = __half22float2(e2m1x2(codes >> 8 & 255));
                            UNROLL for (int v = from; v <= to; ++v) {
                                const float4 x = xs[warp][v][(4 * h + i) * 8 + piece];
                                b[v] = fmaf(hi.y, x.w, fmaf(hi.x, x.z, fmaf(lo.y, x.y, fmaf(lo.x, x.x, b[v]))));
                            }
                        }
                        const float by = e4m3(scale[h]);
                        UNROLL for (int v = from; v <= to; ++v) sum[own][v] = fmaf(b[v], by, sum[own][v]);
                    }
                } else {
                    UNROLL for (int i = 0; i < 4; ++i) {
                        const int c = j0 + 64 * i + 8 * piece;
                        if (c >= k) break;
                        const uint4 q = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w.W) + size_t(r) * w.stride + c);
                        UNROLL for (int v = from; v <= to; ++v)
                            UNROLL for (int h = 0; h < 2; ++h) {
                                const float4 x = xs[warp][v][16 * i + 8 * h + piece];
                                const uint32_t lo = h ? q.z : q.x, hi = h ? q.w : q.y;
                                sum[own][v] = fmaf(__uint_as_float(lo << 16), x.x, sum[own][v]);
                                sum[own][v] = fmaf(__uint_as_float(lo & 0xffff0000u), x.y, sum[own][v]);
                                sum[own][v] = fmaf(__uint_as_float(hi << 16), x.z, sum[own][v]);
                                sum[own][v] = fmaf(__uint_as_float(hi & 0xffff0000u), x.w, sum[own][v]);
                            }
                    }
                }
            }
        }
        __syncwarp();
    }
    UNROLL for (int v = 0; v <= V; ++v) {
        UNROLL for (int own = 0; own < F_EACH; ++own) {
            float q = sum[own][v];
            UNROLL for (int o = 1; o < 8; o *= 2) q += __shfl_xor_sync(0xffffffffu, q, o);
            if (piece == 0) part[warp * (V + 1) + v][(lane >> 3) + 4 * own] = q;
        }
        square[v] = block_sum(square[v], shared);
    }
    if (a.norm == DF_ALL) {
        float all = 0.f;
        UNROLL for (int v = 1; v <= V; ++v) all += square[v];
        UNROLL for (int v = 1; v <= V; ++v) square[v] = all / float(streams);
    }
    const int at = r0 + threadIdx.x;
    if (threadIdx.x >= F_ROWS || at >= n) return;
    float total[V + 1];
    UNROLL for (int v = 0; v <= V; ++v) {
        float s = 0.f;
        UNROLL for (int i = 0; i < F_WARPS; ++i) s += part[i * (V + 1) + v][threadIdx.x];
        const float global = F == NVFP4 ? (v ? a.Wh : a.We).global_scale : 1.f;
        total[v] = s / (sqrtf(square[v] / float(k) + a.eps) * global);
    }
    UNROLL for (int v = 1; v <= V; ++v) {
        if (v > streams) break;
        const float s = total[0] + total[v];
        y[size_t(v - 1) * ldy + at] = a.gate ? fmaf(a.gate[at], s, embed[at]) : s;
    }
}

// ---- Tiles ----

// The vectors to multiply: m embeddings, filled up to a multiple of 8, then the streams of all tokens. For 8 of them, a segment and
// one of its 8 products a lane finds the pieces it multiplies side by side, 8 bytes for each part.
constexpr int PRODUCTS = SEG / 16;
constexpr int PARTS = 2;  // float16 for an activation
struct Work {
    uint8_t* fragment;  // [groups of 8][segments][8 products][32 lanes][parts][8]
    float* scale;       // [groups of 8][segments][16]
    float* square;      // [vectors][k / 256]
    float* sum;         // [splits][groups of 8 * 8][n]
};
struct Sizes {
    int embeddings, hidden, groups, segments, splits;
    size_t fragment, scale, square, sum;
};

// The largest of a segment's 128 columns.
__device__ __forceinline__ float segment_max(float v) {
    __shared__ float most[8];
    UNROLL for (int o = 1; o < 32; o *= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) most[threadIdx.x >> 5] = v;
    __syncthreads();
    const float* q = most + (threadIdx.x >> 7) * 4;
    v = fmaxf(fmaxf(q[0], q[1]), fmaxf(q[2], q[3]));
    __syncthreads();
    return v;
}
// The few activations of a segment beside which the others would lose digits: two float16 have all digits of a number down to 2^-26 of the
// largest, and few far below. It shows where a huge activation meets only zeros. While more than half of those that are not 0 are less
// than 2^-20 of the largest, it is taken out with what is close to it (0 in `v` then, and `top` the largest of the others), and the tiles
// add its products in float32. Returns the smallest that was taken: all from there on were. Infinity: none.
//
// Only if no more than 8 of the 128 reach a 32nd of the largest: beside numbers that are nearly nothing the ordinary ones are no outliers.
__device__ __forceinline__ float take_large(float& v, float& top) {
    const auto small = [&] { return v != 0.f && top <= 3.4e38f && fabsf(v) < top * 0x1p-20f; };
    float from = INFINITY;
    if (!__syncthreads_or(small())) return from;
    int some = 0;
    for (bool first = true;; first = false) {
        // How many are not 0, how many of these are small, and how many near the largest: 10 bits each
        __shared__ uint32_t part[8];
        const int warp = threadIdx.x >> 5;
        const uint32_t n = __popc(__ballot_sync(0xffffffffu, v != 0.f)) | __popc(__ballot_sync(0xffffffffu, small())) << 10 |
                           __popc(__ballot_sync(0xffffffffu, fabsf(v) >= top * 0x1p-5f)) << 20;
        if ((threadIdx.x & 31) == 0) part[warp] = n;
        __syncthreads();
        const uint32_t all = part[warp & 4] + part[(warp & 4) + 1] + part[(warp & 4) + 2] + part[(warp & 4) + 3];
        if (first) some = all & 1023;
        const bool again = 2 * int(all >> 10 & 1023) > some && all >> 20 <= 8;
        if (!__syncthreads_or(again)) break;
        if (again) from = top * 0.125f;
        if (again && fabsf(v) >= from) v = 0.f;
        top = segment_max(fabsf(v));
    }
    return from;
}

// Number j < k of vector u as it is, and its gain. Vectors: the embeddings, filled up to `embeddings`, then the streams.
__device__ __forceinline__ float2 number(const df_args& a, int embeddings, int u, int j) {
    const int streams = a.norm == DF_MEAN ? 1 : a.streams, k = a.k, row = u - embeddings;
    if (u < embeddings) return u < a.m ? make_float2(a.embed[size_t(u) * k + j], a.enorm[j]) : make_float2(0.f, 0.f);
    if (row >= a.m * streams) return make_float2(0.f, 0.f);
    float v = 0.f;
    if (a.norm == DF_MEAN) {
        for (int s = 0; s < a.streams; ++s) v += a.hidden[(size_t(row) * a.streams + s) * k + j];
        v /= float(a.streams);
    } else {
        v = a.hidden[size_t(row) * k + j];
    }
    return make_float2(v, a.hnorm[(a.gains > 1 ? size_t(row % streams) * k : 0) + j]);
}

// Block (k / 256, vectors): a thread a column.
// x * gain = (a + b / 2^11) * scale, a and b float16 and scale a power of two, with the largest a of the segment at least 2^14.
__global__ void __launch_bounds__(256) prepare(df_args a, int embeddings, Work out) {
    PDL_WAIT();
    __shared__ float most[8];
    const int k = a.k, u = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, c = j % SEG;
    const float2 own = j < k ? number(a, embeddings, u, j) : make_float2(0.f, 0.f);
    float v = own.x;
    float s = v * v;
    UNROLL for (int o = 1; o < 32; o *= 2) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) most[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        s = 0.f;
        UNROLL for (int i = 0; i < 8; ++i) s += most[i];
        out.square[size_t(u) * divide_up(k, 256) + blockIdx.x] = s;
    }
    __syncthreads();

    v *= own.y;
    float top = segment_max(fabsf(v));
    const float taken = take_large(v, top);
    // in two steps, for neither power of two need be a float32
    const int e = top > 0.f && top <= 3.4e38f ? 14 - ilogbf(top) : 0;
    const float z = scalbnf(v, e);
    const float first = fabsf(z) < 0x1p-14f ? 0.f : __half2float(__float2half_rn(z));
    const uint16_t part[PARTS] = {__half_as_ushort(__float2half_rn(first)), __half_as_ushort(__float2half_rn((z - first) * 2048.f))};
    const int segments = divide_up(k, SEG);
    if (j / SEG >= segments) return;  // whole warps
    const size_t at = size_t(u / 8) * segments + j / SEG;
    const int in = c % 16, to_lane = u % 8 * 4 + in % 8 / 2;  // a lane has two of each half of the 16 columns
    uint8_t* to = out.fragment + ((at * PRODUCTS + c / 16) * 32 + to_lane) * 8 * PARTS + in / 8 * 4 + in % 2 * 2;
    UNROLL for (int p = 0; p < PARTS; ++p) reinterpret_cast<uint16_t*>(to + 8 * p)[0] = part[p];
    if (c == 0) out.scale[at * 16 + u % 8] = scalbnf(1.f, -e), out.scale[at * 16 + 8 + u % 8] = taken;
}

// c += a (16 rows) . b (8 vectors), over 16 columns. The layouts of the fragments are the PTX manual's for mma.m16n8k16.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}

// A tile takes ROWS rows and goes through the columns by segments, of which each of its 128 threads loads 64 columns of a
// row. Its four warps are ACROSS side by side, each with H times 16 rows and G times 8 vectors. Every warp reads its vectors
// itself, and that is most of the memory traffic: for many ACROSS is 4, so that a tile reads each only once.
constexpr int ROWS = 64;
struct alignas(16) Stage {
    uint8_t code[ROWS][SEG * 2 + 16];  // float16; 16 bytes more spread a load over the banks
    float scale[ROWS];                 // bfloat16 weights: what the row's are multiplied by
};

// The 64 columns a thread loads in a segment: as they lie in memory, then into shared memory.
struct Raw {
    uint4 q[8];
    uint32_t scale8;
};
template <int F, bool ALIGNED>
__device__ __forceinline__ void load(Raw& raw, const df_matrix& w, int n, int k, int r, int j) {
    const int valid = r < n ? k - j : 0;
    if constexpr (F == NVFP4) {
        const uint8_t* p = static_cast<const uint8_t*>(w.W) + (size_t(r) * w.stride + j) / 2;
        raw.q[0] = load16<ALIGNED>(p, valid / 2);
        raw.q[1] = load16<ALIGNED>(p + 16, valid / 2 - 16);
        const uint8_t* s = w.scale + (size_t(r) * w.stride + j) / 16;
        raw.scale8 = 0;
        UNROLL for (int i = 0; i < 4; ++i)
            if (16 * i < valid) raw.scale8 |= uint32_t(s[i]) << (8 * i);
    } else {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(static_cast<const uint16_t*>(w.W) + size_t(r) * w.stride + j);
        UNROLL for (int i = 0; i < 8; ++i) raw.q[i] = load16<true>(p + 16 * i, valid * 2 - 16 * i);
    }
}
// To float16. NVFP4: exactly. Bfloat16: times a power of two that brings the largest of the row's segment to at least 2^15. Weights below
// 2^-29 of that one lose bits, of which none is worth more than 2^-40 of it.
template <int F>
__device__ __forceinline__ void decode(const Raw& raw, int r, int half, Stage& s) {
    uint4* to = reinterpret_cast<uint4*>(s.code[r] + half * SEG);
    if constexpr (F == NVFP4) {
        UNROLL for (int i = 0; i < 8; ++i) {  // 8 numbers
            const uint32_t v = word(raw.q[i / 4], i % 4);
            const __half2 by = __float2half2_rn(e4m3(raw.scale8 >> (i / 2 * 8) & 255));
            const auto two = [&](int b) { return bits(__hmul2(e2m1x2(v >> (8 * b) & 255), by)); };
            to[i] = make_uint4(two(0), two(1), two(2), two(3));
        }
    } else {
        uint32_t exponent = 16u << 23;  // so that the scale and its inverse are normal numbers
        UNROLL for (int i = 0; i < 32; ++i) {
            const uint32_t v = word(raw.q[i / 4], i % 4);
            exponent = max(exponent, max(v & 0x7f800000u, v << 16 & 0x7f800000u));
        }
        exponent = max(exponent, __shfl_xor_sync(0xffffffffu, exponent, 1));  // the thread with the row's other half
        const float by = __uint_as_float((269u << 23) - exponent);             // 2^(15 - e)
        if (half == 0) s.scale[r] = __uint_as_float(exponent - (15u << 23));
        const auto two = [&](uint32_t v) { return bits(__floats2half2_rn(__uint_as_float(v << 16) * by, __uint_as_float(v & 0xffff0000u) * by)); };
        UNROLL for (int i = 0; i < 8; ++i) to[i] = make_uint4(two(raw.q[i].x), two(raw.q[i].y), two(raw.q[i].z), two(raw.q[i].w));
    }
}

// The segments of a tile, one bit each, in which activations of any of its `groups` times 8 vectors were taken out. By a loop of its own,
// for the loop over the segments has no registers to spare. part: shared memory for a word a warp.
__device__ __forceinline__ uint32_t segments_taken(const float* scale, int g0, int groups, int segments, int first, int last, uint32_t* part) {
    const int me = threadIdx.x;
    uint32_t which = 0;
    for (int i = me; i < groups * (last - first); i += 128) {
        const int seg = first + i / groups;
        const float4* from = reinterpret_cast<const float4*>(scale + (size_t(g0 + i % groups) * segments + seg) * 16 + 8);
        const float4 a = from[0], b = from[1];
        const float least = fminf(fminf(fminf(a.x, a.y), fminf(a.z, a.w)), fminf(fminf(b.x, b.y), fminf(b.z, b.w)));
        which |= uint32_t(least < INFINITY) << (seg - first) % 32;
    }
    if (!__syncthreads_or(which)) return 0;
#pragma unroll
    for (int off = 16; off; off /= 2) which |= __shfl_xor_sync(0xffffffffu, which, off);
    if ((me & 31) == 0) part[me >> 5] = which;
    __syncthreads();
    return part[0] | part[1] | part[2] | part[3];
}

// Block x: a row tile, a tile of vectors and a split of the columns, first all with the embeddings and then those with the
// streams. While a segment is multiplied, the weights of the next are on their way.
template <int F, int ACROSS, int H, int G, bool ALIGNED>
__global__ void __launch_bounds__(128) tile(df_args a, Sizes z, Work work) {
    PDL_WAIT();
    __shared__ Stage stage[2];
    constexpr int TOKENS = ACROSS * G * 8;
    static_assert(16 * H * (4 / ACROSS) == ROWS, "the warps cover the tile's rows");
    const int n = a.n, k = a.k, segments = z.segments, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int down = divide_up(n, ROWS), before = down * divide_up(z.embeddings, TOKENS) * z.splits;
    const bool side = int(blockIdx.x) >= before;
    const int job = side ? blockIdx.x - before : blockIdx.x, split = job % z.splits, at_tile = job / z.splits;
    const df_matrix& w = side ? a.Wh : a.We;
    const int r0 = at_tile % down * ROWS, rows = warp / ACROSS * 16 * H + (lane >> 2);
    const int first = segments * split / z.splits, last = segments * (split + 1) / z.splits;
    const int my_row = threadIdx.x / 2, my_half = threadIdx.x % 2;
    // groups of 8 vectors: this block's, and up to where there are some
    const int g0 = (side ? z.embeddings / 8 : 0) + at_tile / down * ACROSS * G + warp % ACROSS * G;
    const int groups = side ? z.groups : z.embeddings / 8;

    float sum[H][G][4];
    UNROLL for (int h = 0; h < H; ++h)
        UNROLL for (int g = 0; g < G; ++g)
            UNROLL for (int e = 0; e < 4; ++e) sum[h][g][e] = 0.f;

    Raw raw;
    load<F, ALIGNED>(raw, w, n, k, r0 + my_row, first * SEG + my_half * 64);
    decode<F>(raw, my_row, my_half, stage[0]);
    int now = 0;
    for (int seg = first; seg < last; ++seg, now ^= 1) {
        const bool more = seg + 1 < last;
        if (more) load<F, ALIGNED>(raw, w, n, k, r0 + my_row, (seg + 1) * SEG + my_half * 64);
        // all of the segment's activations before the barrier, so that they are waited for once
        uint2 b[PRODUCTS][G][PARTS];
        float2 by[G];
        UNROLL for (int g = 0; g < G; ++g) {
            const bool there = g0 + g < groups;
            const size_t at = size_t(min(g0 + g, groups - 1)) * segments + seg;
            UNROLL for (int i = 0; i < PRODUCTS; ++i) {
                const uint8_t* from = work.fragment + ((at * PRODUCTS + i) * 32 + lane) * 8 * PARTS;
                const uint4 v = there ? *reinterpret_cast<const uint4*>(from) : make_uint4(0, 0, 0, 0);
                b[i][g][0] = make_uint2(v.x, v.y), b[i][g][1] = make_uint2(v.z, v.w);
            }
            by[g] = reinterpret_cast<const float2*>(work.scale + at * 16)[lane & 3];
        }
        __syncthreads();
        const Stage& s = stage[now];
        // The tensor cores cut what they add to a sum off at the sum's last bit, always in one direction. So no more than four
        // products are added there, and these sums in float32.
        float c[H][G][PARTS][4];
        UNROLL for (int i = 0; i < PRODUCTS; ++i) {
            if (seg * SEG + i * 16 >= k) break;
            if (i % 4 == 0) {
                UNROLL for (int h = 0; h < H; ++h)
                    UNROLL for (int g = 0; g < G; ++g)
                        UNROLL for (int p = 0; p < PARTS; ++p)
                            UNROLL for (int e = 0; e < 4; ++e) c[h][g][p][e] = 0.f;
            }
            UNROLL for (int h = 0; h < H; ++h) {
                const int r = rows + 16 * h;
                const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                const uint32_t w4[4] = {c0[0], c1[0], c0[4], c1[4]};
                UNROLL for (int g = 0; g < G; ++g)
                    UNROLL for (int p = 0; p < PARTS; ++p) mma(c[h][g][p], w4, b[i][g][p]);
            }
            if (i % 4 != 3 && seg * SEG + (i + 1) * 16 < k) continue;
            UNROLL for (int g = 0; g < G; ++g)
                UNROLL for (int h = 0; h < H; ++h)
                    UNROLL for (int e = 0; e < 4; ++e) {
                        float v = fmaf(c[h][g][1][e], 1.f / 2048.f, c[h][g][0][e]) * (e & 1 ? by[g].y : by[g].x);
                        if constexpr (F == BF16) {
                            v *= s.scale[rows + 16 * h + (e >> 1) * 8];
                        }
                        sum[h][g][e] += v;
                    }
        }
        if (more) decode<F>(raw, my_row, my_half, stage[now ^ 1]);
    }
    // What was taken out: the segment's weights once more, and a product at a time.
    __syncthreads();
    const int g1 = g0 - warp % ACROSS * G;
    const uint32_t which = segments_taken(work.scale, g1, min(ACROSS * G, groups - g1), segments, first, last, reinterpret_cast<uint32_t*>(stage[0].code));
    _Pragma("unroll 1") for (int seg = which ? first : last; seg < last; ++seg) {
        if (!(which >> (seg - first) % 32 & 1)) continue;
        __syncthreads();
        load<F, ALIGNED>(raw, w, n, k, r0 + my_row, seg * SEG + my_half * 64);
        decode<F>(raw, my_row, my_half, stage[0]);
        __syncthreads();
        _Pragma("unroll 1") for (int e = 0; e < 2 * G; ++e) {
            const int g = g0 + e / 2, u = g * 8 + (lane & 3) * 2 + e % 2;
            const float from = g < groups ? work.scale[(size_t(g) * segments + seg) * 16 + 8 + u % 8] : INFINITY;
            if (!(from < INFINITY)) continue;
            _Pragma("unroll 1") for (int c = 0; c < min(SEG, k - seg * SEG); ++c) {
                const float2 own = number(a, z.embeddings, u, seg * SEG + c);
                const float v = own.x * own.y;
                if (!(fabsf(v) >= from)) continue;
                UNROLL for (int o = 0; o < 2 * H; ++o) {
                    float code = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(stage[0].code[rows + 8 * o])[c]));
                    if constexpr (F == BF16) {
                        code *= stage[0].scale[rows + 8 * o];
                    }
                    UNROLL for (int i = 0; i < 2 * G; ++i) {
                        float& to = sum[o / 2][i / 2][o % 2 * 2 + i % 2];
                        if (i == e) to = fmaf(code, v, to);
                    }
                }
            }
        }
    }
    float* out = work.sum + size_t(split) * z.groups * 8 * n;
    UNROLL for (int h = 0; h < H; ++h)
        UNROLL for (int e = 0; e < 4; ++e) {
            const int r = r0 + rows + 16 * h + (e >> 1) * 8;
            if (r >= n) continue;
            UNROLL for (int g = 0; g < G; ++g)
                if (g0 + g < groups) out[size_t((g0 + g) * 8 + (lane & 3) * 2 + (e & 1)) * n + r] = sum[h][g][e];
        }
}

// Block (n / 256, rows of y): both products of a token's stream, each times its 1 / rms.
__global__ void __launch_bounds__(256) finish(df_args a, Sizes z, Work work, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    const int streams = a.norm == DF_MEAN ? 1 : a.streams, n = a.n, r = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y / streams, s = blockIdx.y % streams, pieces = divide_up(a.k, 256);
    const auto inverse = [&](int u, int vectors) {
        float sum = 0.f;
        for (int i = 0; i < vectors * pieces; ++i) sum += work.square[size_t(u) * pieces + i];
        return 1.f / sqrtf(sum / (float(a.k) * float(vectors)) + a.eps);
    };
    const bool all = a.norm == DF_ALL;
    const float by[2] = {inverse(t, 1) / a.We.global_scale, inverse(z.embeddings + t * streams + (all ? 0 : s), all ? streams : 1) / a.Wh.global_scale};
    if (r >= n) return;
    float sum[2] = {0.f, 0.f};
    for (int i = 0; i < z.splits; ++i) {
        const float* p = work.sum + size_t(i) * z.groups * 8 * n;
        sum[0] += p[size_t(t) * n + r];
        sum[1] += p[size_t(z.embeddings + blockIdx.y) * n + r];
    }
    const float v = fmaf(sum[0], by[0], sum[1] * by[1]);
    y[size_t(blockIdx.y) * ldy + r] = a.gate ? fmaf(a.gate[r], v, a.embed[size_t(t) * a.k + r]) : v;
}

// ---- Launching ----

constexpr int MAX_STREAMS = 64;

int vectors(const df_args& a) { return a.norm == DF_MEAN ? 1 : a.streams; }
bool tiles(const df_args& a) { return a.m > 1 || vectors(a) > 4; }
int tile_tokens(const df_args& a) {
    const int most = a.m * vectors(a);
    return most <= 16 ? 16 : most <= 32 ? 32 : 64;
}

Sizes sizes(const df_args& a) {
    Sizes z;
    z.embeddings = divide_up(a.m, 8) * 8;
    z.hidden = divide_up(a.m * vectors(a), 8) * 8;
    z.groups = (z.embeddings + z.hidden) / 8;
    z.segments = divide_up(a.k, SEG);
    // the columns are split until a processor has 6 tiles
    const int tokens = tile_tokens(a), tiles = divide_up(a.n, ROWS) * (divide_up(z.embeddings, tokens) + divide_up(z.hidden, tokens));
    const int want = divide_up(attribute(cudaDevAttrMultiProcessorCount) * 6, tiles), most = divide_up(a.k, SEG * 2);
    z.splits = want < most ? want : most;
    z.fragment = size_t(z.groups) * z.segments * PRODUCTS * 256 * PARTS;
    z.scale = size_t(z.groups) * z.segments * 64;
    z.square = (size_t(z.groups) * 8 * divide_up(a.k, 256) * 4 + 15) & ~size_t(15);
    z.sum = size_t(z.splits) * z.groups * 8 * a.n * 4;
    return z;
}

template <int F>
void run(const df_args& a, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    const int streams = vectors(a);
    const bool aligned = F == BF16 || (a.k % 32 == 0 && a.We.stride % 32 == 0 && a.Wh.stride % 32 == 0);
    if (!tiles(a)) {
        const auto go = [&](auto width) {
            constexpr int V = decltype(width)::value;
            launch(aligned ? rows<F, V, true> : rows<F, V, false>, dim3(divide_up(a.n, F_ROWS)), F_WARPS * 32, stream, a, y, ldy);
        };
        if (streams == 1) go(std::integral_constant<int, 1>());
        else if (streams == 2) go(std::integral_constant<int, 2>());
        else go(std::integral_constant<int, 4>());
        return;
    }
    const Sizes z = sizes(a);
    uint8_t* p = static_cast<uint8_t*>(scratch);
    Work w;
    w.fragment = p, p += z.fragment;
    w.scale = reinterpret_cast<float*>(p), p += z.scale;
    w.square = reinterpret_cast<float*>(p), p += z.square;
    w.sum = reinterpret_cast<float*>(p);
    launch(prepare, dim3(divide_up(a.k, 256), z.groups * 8), 256, stream, a, z.embeddings, w);
    const int tokens = tile_tokens(a);
    const auto kernel = tokens == 16   ? (aligned ? tile<F, 2, 2, 1, true> : tile<F, 2, 2, 1, false>)
                        : tokens == 32 ? (aligned ? tile<F, 4, 4, 1, true> : tile<F, 4, 4, 1, false>)
                                       : (aligned ? tile<F, 4, 4, 2, true> : tile<F, 4, 4, 2, false>);
    const int each = divide_up(a.n, ROWS) * z.splits;
    launch(kernel, dim3(each * (divide_up(z.embeddings, tokens) + divide_up(z.hidden, tokens))), 128, stream, a, z, w);
    launch(finish, dim3(divide_up(a.n, 256), a.m * streams), 256, stream, a, z, w, y, ldy);
}

}  // namespace

extern "C" {
const char* draft_fusion_cuda_error() { return g_err.c_str(); }

size_t draft_fusion_cuda_scratch_bytes(const df_args* a) {
    if (!tiles(*a)) return 16;
    const Sizes z = sizes(*a);
    return z.fragment + z.scale + z.square + z.sum;
}

int draft_fusion_cuda(const df_args* args, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    try {
        df_args a = *args;
        if (attribute(cudaDevAttrComputeCapabilityMajor) < 8) throw std::runtime_error("compute capability 8.0 or later");
        if (a.format != NVFP4 && a.format != BF16) throw std::runtime_error("format 0 (NVFP4) or 1 (bfloat16)");
        if (a.norm < DF_EACH || a.norm > DF_MEAN) throw std::runtime_error("norm 0, 1 or 2");
        if (a.k < 16 || a.k % 16 || a.k > 16384) throw std::runtime_error("k must be a multiple of 16, at most 16,384");
        if (a.n < 1 || a.m < 1 || a.streams < 1 || a.streams > MAX_STREAMS) throw std::runtime_error("n, m and 1 to 64 streams");
        if (int64_t(a.m) * a.streams > 32768) throw std::runtime_error("at most 32,768 rows of hidden states a call");
        if (a.We.stride % 16 || a.Wh.stride % 16) throw std::runtime_error("strides must be multiples of 16");
        if (a.gains != 1 && (a.gains != a.streams || a.norm == DF_MEAN)) throw std::runtime_error("one hnorm, or one for each stream");
        if (a.gate && (a.n != a.k || a.streams != 1)) throw std::runtime_error("the gate needs n = k and one stream");
        const auto at = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
        if ((at(a.We.W) | (a.format == NVFP4 && a.k % 32 ? 0 : at(a.Wh.W)) | at(a.embed) | at(a.hidden) | at(a.enorm) | at(a.hnorm) | at(scratch)) & 15 || at(a.Wh.W) & 7)
            throw std::runtime_error("weights, gains, states and scratch must be aligned to 16 bytes");
        if (a.format == BF16) a.We.global_scale = a.Wh.global_scale = 1.f;
        (a.format == NVFP4 ? run<NVFP4> : run<BF16>)(a, y, ldy, scratch, stream);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
}
