// See float_head.h.
//
// The bound: a weight's high byte says which quarter of a power of two it lies in; v is the middle of it, or 0 for a weight without an
// exponent code. Then for a row w and a token x
//     w * x = v * x + (w - v) * x <= v * x + |w - v| |x|
// with the 2-norms (Cauchy and Schwarz). |w - v| is a number for each row, stored when the matrix is packed, with room for the
// rounding of all sums. Five kernels for up to 16 tokens: `norm` takes |x|; `estimate` reads the high bytes, half of the matrix, for
// v * x; `bar` takes the exact product of the row with the largest estimate; `filter` lists the other rows whose bound is not below
// it; `refine` takes their products and the first of the largest.
//
// For all rows within a gap of the largest, `keep` lists the rows whose bound reaches bar - gap for any of the tokens, and `replace` reads
// each of them once and puts its exact products with all tokens in the place of the estimates. A row that is not listed has bounds, so
// estimates too, below bar - gap, and the largest product is not below bar. So the rows asked for are those whose entry is now at least
// the largest minus the gap: `tally` counts them in every 256 rows, `gather` writes them in order.
#include "float_head.h"

#include <algorithm>
#include <climits>
#include <cuda_bf16.h>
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

constexpr int TILE = 64, THREADS = 256, WARPS = THREADS / 32, TOKENS = 16;
constexpr int ESTIMATE_BLOCKS = 1024, REFINE_BLOCKS = 256, REPLACE_BLOCKS = 1024;

struct State {  // of a token
    float norm;
    float bar;
    int first;  // the row whose product is the bar
    int count;  // of the rows to refine
    unsigned done;
    int top;  // key_of the largest exact product
};

struct Row {
    const uint4 *high, *low;  // [k / 16]
};
__device__ __forceinline__ Row row_at(const uint8_t* W, int r, int n, int k) {
    const int first = r / TILE * TILE, rows = min(TILE, n - first);
    const uint8_t* high = W + size_t(first) * k * 2 + size_t(r - first) * k;
    return {reinterpret_cast<const uint4*>(high), reinterpret_cast<const uint4*>(high + size_t(rows) * k)};
}

// Weights are read once, front to back: keep them from pushing the rest out of the cache.
__device__ __forceinline__ uint4 stream_in(const uint4* p) {
#if __CUDA_ARCH__ >= 1000
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return __ldcs(p);
#endif
}

// Two bytes, in bits 0-7 and 16-23, to two bfloat16. `fields` has the same value in both halves.
__device__ __forceinline__ uint32_t twice(uint32_t v) { return v | v << 16; }
__device__ __forceinline__ uint32_t lower2(uint32_t v) { return __byte_perm(v, 0u, 0x4140u); }
__device__ __forceinline__ uint32_t upper2(uint32_t v) { return __byte_perm(v, 0u, 0x4342u); }
// All ones in each half where bits 2-6 are not all 0
__device__ __forceinline__ uint32_t coded(uint32_t h) { return (((h & 0x007c007cu) + 0x007c007cu & 0x00800080u) >> 7) * 0xffffu; }

// The middle of the numbers with these high bytes. middle = twice((base - 1) << 7 | 16)
__device__ __forceinline__ uint32_t middle_of(uint32_t h, uint32_t middle) {
    return ((h & 0x00800080u) << 8 | ((h & 0x007f007fu) << 5) + middle) & coded(h);
}
// The numbers themselves. exponent = twice(base << 7)
__device__ __forceinline__ uint32_t exact(uint32_t h, uint32_t l, uint32_t exponent) {
    const uint32_t escape = l & 0x00e000e0u, some = ((escape + 0x00e000e0u & 0x01000100u) >> 8) * 0xffffu, own = coded(h);
    const uint32_t e = (((h & 0x007c007cu) << 5) + exponent - 0x00800080u & own) | (exponent - (escape << 2) & some & ~own);
    return (h & 0x00800080u) << 8 | e | (h & 0x00030003u) << 5 | (l & 0x001f001fu);
}

__device__ __forceinline__ float dot2(uint32_t w, float x0, float x1, float sum) {
    return fmaf(__uint_as_float(w & 0xffff0000u), x1, fmaf(__uint_as_float(w << 16), x0, sum));
}

// Integers in the order of the numbers, for atomicMax; and back.
__device__ __forceinline__ int key_of(float v) { return __float_as_int(v) ^ (__float_as_int(v) >> 31 & 0x7fffffff); }
__device__ __forceinline__ float of_key(int v) { return __int_as_float(v ^ (v >> 31 & 0x7fffffff)); }

// The exact product of a row, by the 32 threads of a warp; the result is thread 0's.
__device__ __forceinline__ float product(const uint8_t* W, const uint8_t* base, int r, int n, int k, const float* x) {
    const Row w = row_at(W, r, n, k);
    const uint32_t exponent = twice(uint32_t(base[r / TILE]) << 7);
    float y = 0;
    for (int c = threadIdx.x & 31; c < k / 16; c += 32) {
        const uint4 h4 = stream_in(w.high + c), l4 = stream_in(w.low + c);
        const uint32_t h[4] = {h4.x, h4.y, h4.z, h4.w}, l[4] = {l4.x, l4.y, l4.z, l4.w};
        UNROLL for (int i = 0; i < 4; ++i) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(x) + c * 4 + i);
            y = dot2(exact(lower2(h[i]), lower2(l[i]), exponent), a.x, a.y, y);
            y = dot2(exact(upper2(h[i]), upper2(l[i]), exponent), a.z, a.w, y);
        }
    }
    for (int off = 16; off; off >>= 1) y += __shfl_down_sync(~0u, y, off);
    return y;
}

struct Best {
    float value = -INFINITY;
    int row = -1;
    __device__ __forceinline__ void offer(float v, int r) {
        if (r >= 0 && (row < 0 || v > value || (v == value && r < row))) value = v, row = r;
    }
};

// The best of the block's 256 threads, for thread 0.
__device__ __forceinline__ Best best_of_block(Best mine, float* value, int* row) {
    value[threadIdx.x] = mine.value, row[threadIdx.x] = mine.row;
    __syncthreads();
    for (int s = THREADS / 2; s; s >>= 1) {
        if (threadIdx.x < unsigned(s)) {
            mine.offer(value[threadIdx.x + s], row[threadIdx.x + s]);
            value[threadIdx.x] = mine.value, row[threadIdx.x] = mine.row;
        }
        __syncthreads();
    }
    return mine;
}

// The sum of the block's threads' numbers, for thread 0.
__device__ __forceinline__ double sum_of_block(double v, double* shared) {
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(~0u, v, off);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0;
    if (threadIdx.x == 0)
        for (int i = 0; i < WARPS; ++i) v += shared[i];
    return v;
}

// A block a tile: its base; `bad` if it cannot be packed.
__global__ void base_kernel(const uint16_t* __restrict__ W, int n, int k, uint8_t* __restrict__ base, int* bad) {
    __shared__ int least, most, odd;
    const int first = blockIdx.x * TILE;
    const size_t count = size_t(min(TILE, n - first)) * k;
    if (threadIdx.x == 0) least = 255, most = 0, odd = 0;
    __syncthreads();
    int lo = 255, hi = 0, wrong = 0;
    for (size_t i = threadIdx.x; i < count; i += THREADS) {
        const int w = W[size_t(first) * k + i] & 0x7fff, e = w >> 7;
        if (w) lo = min(lo, e), hi = max(hi, e), wrong |= e == 0 || e == 255;
    }
    atomicMin(&least, lo), atomicMax(&most, hi), atomicOr(&odd, wrong);
    __syncthreads();
    if (threadIdx.x) return;
    if (odd || most - least > 37) atomicOr(bad, 1);
    base[blockIdx.x] = most ? max(least, most - 30) : 1;
}

// `chunk` rows from row `first`, a tile's beginning, into `to`.
__global__ void pack_kernel(const uint16_t* __restrict__ W, uint8_t* __restrict__ to, int n, int k, int first, int chunk, const uint8_t* __restrict__ bases,
                            float* __restrict__ rest) {
    __shared__ double shared[WARPS];
    const int r = blockIdx.x, tile = r / TILE * TILE, base = bases[(first + r) / TILE];
    uint8_t *high = to + size_t(tile) * k * 2 + size_t(r - tile) * k, *low = high + size_t(min(TILE, chunk - tile)) * k;
    double off = 0, all = 0;
    for (int j = threadIdx.x; j < k; j += THREADS) {
        const uint32_t w = W[size_t(first + r) * k + j], sign = w >> 8 & 0x80, mantissa = w & 127;
        const int code = int(w >> 7 & 255) - base + 1;
        uint32_t h = sign, l = 0;
        if (w & 0x7fff) h |= mantissa >> 5 | (code > 0 ? code << 2 : 0), l = (mantissa & 31) | (code > 0 ? 0 : (1 - code) << 5);
        high[j] = uint8_t(h), low[j] = uint8_t(l);
        const double v = __uint_as_float(w << 16), d = v - __uint_as_float(middle_of(h, uint32_t(base - 1) << 7 | 16) << 16);
        off += d * d, all += v * v;
    }
    off = sum_of_block(off, shared);
    __syncthreads();
    all = sum_of_block(all, shared);
    // An estimate has k / 32 + 5 roundings of 2^-24 and, for several tokens, activations rounded to 2^-16; for k >= 128 the second
    // term is more than both and than what the sums of the bound itself lose.
    if (threadIdx.x == 0) rest[first + r] = float(sqrt(off) * 1.001 + k * 4 * 1.1920929e-7 * sqrt(all));
}

__global__ void rows_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const int32_t* __restrict__ ids, float* __restrict__ to) {
    const int r = ids[blockIdx.x];
    const Row w = row_at(W, r, n, k);
    const uint32_t exponent = uint32_t(base[r / TILE]) << 7;
    for (int j = threadIdx.x; j < k; j += THREADS) {
        const uint32_t h = reinterpret_cast<const uint8_t*>(w.high)[j], l = reinterpret_cast<const uint8_t*>(w.low)[j];
        to[size_t(blockIdx.x) * k + j] = __uint_as_float(exact(h, l, twice(exponent)) << 16);
    }
}

// A block a token.
__global__ void norm_kernel(const float* __restrict__ x, int k, State* st) {
    PDL_WAIT();
    __shared__ double shared[WARPS];
    double sum = 0;
    for (int j = threadIdx.x; j < k; j += THREADS) {
        const double v = __ldg(x + size_t(blockIdx.x) * k + j);
        sum += v * v;
    }
    sum = sum_of_block(sum, shared);
    if (threadIdx.x == 0) st[blockIdx.x].norm = float(sqrt(sum) * 1.001);
}

// One token: four rows a warp, which share the reads of x.
__global__ void estimate_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const float* __restrict__ x, float* __restrict__ y,
                                float* __restrict__ values, int* __restrict__ rows) {
    PDL_WAIT();
    __shared__ float value[WARPS];
    __shared__ int row[WARPS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    Best best;
    for (int r = (blockIdx.x * WARPS + warp) * 4; r < n; r += gridDim.x * WARPS * 4) {
        const uint4* w = row_at(W, r, n, k).high;
        const uint32_t middle = twice(uint32_t(__ldg(base + r / TILE) - 1) << 7 | 16);
        const int have = min(4, n - r);
        float sum[4] = {};
        for (int c = lane; c < k / 16; c += 32) {
            float4 a[4];
            UNROLL for (int i = 0; i < 4; ++i) a[i] = __ldg(reinterpret_cast<const float4*>(x) + c * 4 + i);
            UNROLL for (int s = 0; s < 4; ++s) {
                if (s < have) {
                    const uint4 h4 = stream_in(w + size_t(s) * (k / 16) + c);
                    const uint32_t h[4] = {h4.x, h4.y, h4.z, h4.w};
                    UNROLL for (int i = 0; i < 4; ++i)
                        sum[s] = dot2(middle_of(upper2(h[i]), middle), a[i].z, a[i].w, dot2(middle_of(lower2(h[i]), middle), a[i].x, a[i].y, sum[s]));
                }
            }
        }
        UNROLL for (int s = 0; s < 4; ++s) {
            for (int off = 16; off; off >>= 1) sum[s] += __shfl_down_sync(~0u, sum[s], off);
            if (lane == 0 && s < have) y[r + s] = sum[s], best.offer(sum[s], r + s);
        }
    }
    if (lane == 0) value[warp] = best.value, row[warp] = best.row;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < WARPS; ++i) best.offer(value[i], row[i]);
        values[blockIdx.x] = best.value, rows[blockIdx.x] = best.row;
    }
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// M tokens, 2 to 16, on the tensor cores: 16 rows a warp, 128 columns at a time, each activation as two bfloat16 that add up to it.
template <int M>
__global__ void estimates_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const float* __restrict__ x, float* __restrict__ y,
                                 float* __restrict__ values, int* __restrict__ rows) {
    PDL_WAIT();
    constexpr int G = (M + 7) / 8;  // results of 8 tokens each
    __shared__ uint4 high[WARPS][16][8];  // row r's 16 bytes c are at c ^ (r & 7), so that the threads of a read use different banks
    __shared__ uint32_t x0[G * 8][64], x1[G * 8][64];
    __shared__ float value[G * 8][WARPS];
    __shared__ int row[G * 8][WARPS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    Best best[G][2];  // for tokens 8 e + 2 q and 8 e + 2 q + 1
    for (int start = blockIdx.x * WARPS * 16; start < n; start += gridDim.x * WARPS * 16) {
        const int r = start + warp * 16;
        const bool active = r < n;
        const uint4* w = active ? row_at(W, r, n, k).high : nullptr;
        const uint32_t middle = active ? twice(uint32_t(__ldg(base + r / TILE) - 1) << 7 | 16) : 0;
        float d[G][4] = {};
        for (int from = 0; from < k; from += 128) {
            for (int i = threadIdx.x; i < M * 64; i += THREADS) {
                const float2 f = __ldg(reinterpret_cast<const float2*>(x + size_t(i >> 6) * k + from) + (i & 63));
                const __nv_bfloat162 a = __float22bfloat162_rn(f);
                const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(f.x - __bfloat162float(a.x), f.y - __bfloat162float(a.y)));
                x0[i >> 6][i & 63] = *reinterpret_cast<const uint32_t*>(&a), x1[i >> 6][i & 63] = *reinterpret_cast<const uint32_t*>(&b);
            }
            if (active) {
                UNROLL for (int i = 0; i < 4; ++i) {
                    const int s = i * 4 + (lane >> 3), c = lane & 7;
                    high[warp][s][c ^ (s & 7)] = r + s < n ? stream_in(w + size_t(s) * (k / 16) + from / 16 + c) : make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();
            if (active) {
                UNROLL for (int c = 0; c < 8; ++c) {
                    const uint16_t* one = reinterpret_cast<const uint16_t*>(&high[warp][g][c ^ g]) + q;
                    const uint16_t* two = reinterpret_cast<const uint16_t*>(&high[warp][g + 8][c ^ g]) + q;
                    const uint32_t a[4] = {middle_of(lower2(one[0]), middle), middle_of(lower2(two[0]), middle), middle_of(lower2(one[4]), middle),
                                           middle_of(lower2(two[4]), middle)};
                    const int at = c * 8 + q;
                    UNROLL for (int e = 0; e < G; ++e) {
                        const int t = e * 8 + g;
                        mma(d[e], a, t < M ? x0[t][at] : 0, t < M ? x0[t][at + 4] : 0);
                        mma(d[e], a, t < M ? x1[t][at] : 0, t < M ? x1[t][at + 4] : 0);
                    }
                }
            }
            __syncthreads();
        }
        UNROLL for (int i = 0; i < 4 * G; ++i) {
            const int e = i >> 2, t = e * 8 + q * 2 + (i & 1), s = r + g + (i & 2) * 4;
            if (t < M && s < n) y[size_t(t) * n + s] = d[e][i & 3], best[e][i & 1].offer(d[e][i & 3], s);
        }
    }
    UNROLL for (int i = 0; i < 2 * G; ++i) {
        Best& own = best[i >> 1][i & 1];
        for (int off = 16; off >= 4; off >>= 1) {
            const float v = __shfl_down_sync(~0u, own.value, off);
            const int s = __shfl_down_sync(~0u, own.row, off);
            if (lane + off < 32) own.offer(v, s);
        }
        const int t = (i >> 1) * 8 + q * 2 + (i & 1);
        if (g == 0) value[t][warp] = own.value, row[t][warp] = own.row;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        const int t = threadIdx.x, at = t * gridDim.x + blockIdx.x;
        Best all;
        for (int i = 0; i < WARPS; ++i) all.offer(value[t][i], row[t][i]);
        values[at] = all.value, rows[at] = all.row;
    }
}

// A block a token.
__global__ void bar_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const float* __restrict__ x, const float* __restrict__ values,
                           const int* __restrict__ rows, int count, State* st) {
    PDL_WAIT();
    __shared__ float value[THREADS];
    __shared__ int row[THREADS];
    const int t = blockIdx.x;
    Best best;
    for (int i = threadIdx.x; i < count; i += THREADS) best.offer(values[t * count + i], rows[t * count + i]);
    best_of_block(best, value, row);
    if (threadIdx.x < 32) {
        const int first = row[0];
        const float bar = product(W, base, first, n, k, x + size_t(t) * k);
        if (threadIdx.x == 0) st[t].bar = bar, st[t].first = first, st[t].count = 0, st[t].done = 0, st[t].top = INT_MIN;
    }
}

__global__ void filter_kernel(int n, const float* __restrict__ y, const float* __restrict__ rest, State* __restrict__ states, int* __restrict__ list) {
    PDL_WAIT();
    const size_t t = blockIdx.y;
    State* st = states + t;
    const int r = blockIdx.x * THREADS + threadIdx.x, lane = threadIdx.x & 31;
    const bool keep = r < n && r != st->first && !(fmaf(st->norm, rest[r], y[t * n + r]) + 1e-5f < st->bar);
    const unsigned mask = __ballot_sync(~0u, keep);
    if (!mask) return;
    int at = lane ? 0 : atomicAdd(&st->count, __popc(mask));
    at = __shfl_sync(~0u, at, 0);
    if (keep) list[t * n + at + __popc(mask & ((1u << lane) - 1))] = r;
}

__global__ void refine_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const float* __restrict__ x, State* states,
                              const int* __restrict__ lists, float* all_values, int* all_rows, int32_t* __restrict__ out) {
    PDL_WAIT();
    __shared__ float value[THREADS];
    __shared__ int row[THREADS];
    __shared__ int last;
    const size_t t = blockIdx.y;
    State* st = states + t;
    const int* list = lists + t * n;
    float* values = all_values + t * REFINE_BLOCKS;
    int* rows = all_rows + t * REFINE_BLOCKS;
    const int count = st->count, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // As many blocks work as there are warps' worth of rows; for up to 32 rows only the first.
    const int blocks = count <= 32 ? 1 : min(int(gridDim.x), (count + WARPS - 1) / WARPS);
    if (int(blockIdx.x) >= blocks) return;
    Best best;
    for (int i = blockIdx.x * WARPS + warp; i < count; i += blocks * WARPS) {
        const float y = product(W, base, list[i], n, k, x + t * k);
        if (lane == 0) best.offer(y, list[i]);
    }
    if (lane == 0) value[warp] = best.value, row[warp] = best.row;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < WARPS; ++i) best.offer(value[i], row[i]);
        last = blocks == 1;
        if (!last) {
            values[blockIdx.x] = best.value, rows[blockIdx.x] = best.row;
            __threadfence();
            last = atomicAdd(&st->done, 1u) + 1 == unsigned(blocks);
            __threadfence();
        }
    }
    __syncthreads();
    if (!last) return;
    if (blocks > 1) {
        best = Best();
        for (int i = threadIdx.x; i < blocks; i += THREADS) best.offer(__ldcg(values + i), __ldcg(rows + i));
        best = best_of_block(best, value, row);
    }
    if (threadIdx.x == 0) {
        best.offer(st->bar, st->first);
        out[t] = best.row;
    }
}

// Lists the rows that any of the `tokens` tokens keeps. The bound's margins are those of filter_kernel, so the bar's own row is among them.
__global__ void keep_kernel(int n, int tokens, const float* __restrict__ y, const float* __restrict__ rest, const float* __restrict__ gap, State* __restrict__ st,
                            int* __restrict__ list) {
    PDL_WAIT();
    const int r = blockIdx.x * THREADS + threadIdx.x, lane = threadIdx.x & 31;
    bool keep = false;
    if (r < n) {
        const float off = rest[r];
        for (int t = 0; t < tokens; ++t) keep |= !(fmaf(st[t].norm, off, y[size_t(t) * n + r]) + 1e-5f < st[t].bar - gap[t]);
    }
    const unsigned mask = __ballot_sync(~0u, keep);
    if (!mask) return;
    int at = lane ? 0 : atomicAdd(&st->count, __popc(mask));
    at = __shfl_sync(~0u, at, 0);
    if (keep) list[at + __popc(mask & ((1u << lane) - 1))] = r;
}

// The listed rows' products with all M tokens, for a read of the row: ROWS rows a warp, which share the reads of x.
template <int M>
__global__ void replace_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const float* __restrict__ x, State* __restrict__ st,
                               const int* __restrict__ list, float* __restrict__ y) {
    PDL_WAIT();
    constexpr int ROWS = 4;
    const int count = st->count, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int top[M];
    UNROLL for (int t = 0; t < M; ++t) top[t] = INT_MIN;
    for (int i = (blockIdx.x * WARPS + warp) * ROWS; i < count; i += gridDim.x * WARPS * ROWS) {
        const int have = min(ROWS, count - i);
        int r[ROWS];
        Row w[ROWS];
        uint32_t exponent[ROWS];
        UNROLL for (int s = 0; s < ROWS; ++s) {
            r[s] = list[i + min(s, have - 1)];
            w[s] = row_at(W, r[s], n, k);
            exponent[s] = twice(uint32_t(base[r[s] / TILE]) << 7);
        }
        float sum[ROWS][M] = {};
        for (int c = lane; c < k / 16; c += 32) {
            uint4 h4[ROWS] = {}, l4[ROWS] = {};
            UNROLL for (int s = 0; s < ROWS; ++s)
                if (s < have) h4[s] = stream_in(w[s].high + c), l4[s] = stream_in(w[s].low + c);
            UNROLL for (int j = 0; j < 4; ++j) {
                uint32_t a[ROWS], b[ROWS];
                UNROLL for (int s = 0; s < ROWS; ++s) {
                    const uint32_t h = j == 0 ? h4[s].x : j == 1 ? h4[s].y : j == 2 ? h4[s].z : h4[s].w;
                    const uint32_t l = j == 0 ? l4[s].x : j == 1 ? l4[s].y : j == 2 ? l4[s].z : l4[s].w;
                    a[s] = exact(lower2(h), lower2(l), exponent[s]), b[s] = exact(upper2(h), upper2(l), exponent[s]);
                }
                UNROLL for (int t = 0; t < M; ++t) {
                    const float4 v = __ldg(reinterpret_cast<const float4*>(x + size_t(t) * k) + c * 4 + j);
                    UNROLL for (int s = 0; s < ROWS; ++s) sum[s][t] = dot2(b[s], v.z, v.w, dot2(a[s], v.x, v.y, sum[s][t]));
                }
            }
        }
        UNROLL for (int t = 0; t < M; ++t) {
            UNROLL for (int s = 0; s < ROWS; ++s) {
                for (int off = 16; off; off >>= 1) sum[s][t] += __shfl_down_sync(~0u, sum[s][t], off);
                if (lane == 0 && s < have) y[size_t(t) * n + r[s]] = sum[s][t], top[t] = max(top[t], key_of(sum[s][t]));
            }
        }
    }
    UNROLL for (int t = 0; t < M; ++t)
        if (top[t] != INT_MIN) atomicMax(&st[t].top, top[t]);
}

__global__ void tally_kernel(int n, const float* __restrict__ y, const float* __restrict__ gap, const State* __restrict__ st, int* __restrict__ tallies) {
    PDL_WAIT();
    const size_t t = blockIdx.y;
    const int r = blockIdx.x * THREADS + threadIdx.x;
    const int own = __syncthreads_count(r < n && y[t * n + r] >= of_key(st[t].top) - gap[t]);
    if (threadIdx.x == 0) tallies[t * gridDim.x + blockIdx.x] = own;
}

__global__ void gather_kernel(int n, const float* __restrict__ y, const float* __restrict__ gap, const State* __restrict__ st, const int* __restrict__ tallies, int most,
                              int32_t* __restrict__ count, int32_t* __restrict__ row, float* __restrict__ logit) {
    PDL_WAIT();
    __shared__ int before[THREADS];
    const size_t t = blockIdx.y;
    const int r = blockIdx.x * THREADS + threadIdx.x, lane = threadIdx.x & 31, blocks = gridDim.x, own = tallies[t * blocks + blockIdx.x];
    const bool last = int(blockIdx.x) == blocks - 1;
    if (!own && !last) return;
    int at = 0;
    for (int i = threadIdx.x; i < int(blockIdx.x); i += THREADS) at += tallies[t * blocks + i];
    for (int off = 16; off; off >>= 1) at += __shfl_down_sync(~0u, at, off);
    if (lane == 0) before[threadIdx.x >> 5] = at;
    __syncthreads();
    at = 0;
    for (int i = 0; i < WARPS; ++i) at += before[i];
    if (last && threadIdx.x == 0) count[t] = at + own;
    __syncthreads();
    const float v = r < n ? y[t * n + r] : 0;
    const bool in = r < n && v >= of_key(st[t].top) - gap[t];
    const unsigned mask = __ballot_sync(~0u, in);
    if (lane == 0) before[threadIdx.x >> 5] = __popc(mask);
    __syncthreads();
    for (int i = 0; i < threadIdx.x >> 5; ++i) at += before[i];
    at += __popc(mask & ((1u << lane) - 1));
    if (in && at < most) row[t * most + at] = r, logit[t * most + at] = v;
}

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class F>
int guard(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

template <class... P, class... A>
void launch(void (*kernel)(P...), dim3 blocks, cudaStream_t stream, bool dependent, A... args) {
    cudaLaunchConfig_t config = {};
    config.gridDim = blocks, config.blockDim = dim3(THREADS), config.stream = stream;
    cudaLaunchAttribute early = {};
    early.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    early.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &early, config.numAttrs = dependent ? 1 : 0;
    check(cudaLaunchKernelEx(&config, kernel, static_cast<P>(args)...), "launch");
}

template <int... I>
decltype(&replace_kernel<1>) replace_for(int tokens, std::integer_sequence<int, I...>) {
    static constexpr decltype(&replace_kernel<1>) all[] = {replace_kernel<I + 1>...};
    return all[tokens - 1];
}

template <int... I>
decltype(&estimates_kernel<2>) estimates_for(int tokens, std::integer_sequence<int, I...>) {
    static constexpr decltype(&estimates_kernel<2>) all[] = {estimates_kernel<I + 2>...};
    return all[tokens - 2];
}

void shape(const void* W, int n, int k) {
    if (n < 1 || k < 128 || k % 128) throw std::runtime_error("k must be a multiple of 128");
    if (reinterpret_cast<uintptr_t>(W) % 16) throw std::runtime_error("the matrix must be 16-byte aligned");
}

size_t round16(size_t n) { return (n + 15) & ~size_t(15); }

// What both searches begin with.
struct Call {
    const uint8_t *W, *base;
    const float* x;
    int n, k, m;
    cudaStream_t stream;
    bool early;  // dependent launch
    State* st;
    float *y, *values;
    int *list, *rows;

    Call(const void* W, const uint8_t* base, int n, int k, const float* x, int m, void* scratch, cudaStream_t stream)
        : W(static_cast<const uint8_t*>(W)), base(base), x(x), n(n), k(k), m(m), stream(stream) {
        shape(W, n, k);
        if (reinterpret_cast<uintptr_t>(x) % 16) throw std::runtime_error("the activations must be 16-byte aligned");
        int device = 0, major = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        early = major >= 9;
        const size_t most = std::min(m, TOKENS);
        char* at = static_cast<char*>(scratch);
        st = reinterpret_cast<State*>(at);
        y = reinterpret_cast<float*>(at += round16(TOKENS * sizeof(State)));
        list = reinterpret_cast<int*>(at += round16(most * n * 4));
        values = reinterpret_cast<float*>(at += round16(most * n * 4));
        rows = reinterpret_cast<int*>(at += most * ESTIMATE_BLOCKS * 4);
    }
    // Estimates and a bar for the tokens from t on; how many tokens that are.
    int bars(int t) const {
        const int now = std::min(TOKENS, m - t), together = WARPS * (now == 1 ? 4 : 16), blocks = std::min(ESTIMATE_BLOCKS, (n + together - 1) / together);
        const float* xt = x + size_t(t) * k;
        // The first kernel of a call waits for whatever ran before it: that may not let others in early.
        launch(norm_kernel, dim3(now), stream, early && t, xt, k, st);
        if (now == 1)
            launch(estimate_kernel, dim3(blocks), stream, early, W, base, n, k, xt, y, values, rows);
        else
            launch(estimates_for(now, std::make_integer_sequence<int, TOKENS - 1>()), dim3(blocks), stream, early, W, base, n, k, xt, y, values, rows);
        launch(bar_kernel, dim3(now), stream, early, W, base, n, k, xt, values, rows, blocks, st);
        return now;
    }
};

}  // namespace

extern "C" {

const char* float_head_error() { return g_err.c_str(); }

int float_head_tiles(int n) { return (n + TILE - 1) / TILE; }
size_t float_head_tile_bytes(int k) { return size_t(TILE) * k * 2; }

int float_head_pack(void* W, int n, int k, float* rest, uint8_t* base, void* staging, size_t staging_bytes, cudaStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        const size_t tiles = staging_bytes / float_head_tile_bytes(k), line = size_t(k) * 2;
        if (!tiles) throw std::runtime_error("the staging memory is smaller than a tile");
        int bad = 0;
        check(cudaMemsetAsync(staging, 0, 4, stream), "clear");
        launch(base_kernel, dim3(float_head_tiles(n)), stream, false, static_cast<const uint16_t*>(W), n, k, base, static_cast<int*>(staging));
        check(cudaMemcpyAsync(&bad, staging, 4, cudaMemcpyDeviceToHost, stream), "copy");
        check(cudaStreamSynchronize(stream), "base");
        if (bad) throw std::runtime_error("64 rows have exponents more than 37 apart, or a weight is subnormal or not finite");
        const int most = int(std::min<size_t>(tiles, 1024)) * TILE;
        for (int first = 0; first < n; first += most) {
            const int rows = std::min(most, n - first);
            launch(pack_kernel, dim3(rows), stream, false, static_cast<const uint16_t*>(W), static_cast<uint8_t*>(staging), n, k, first, rows, base, rest);
            check(cudaMemcpyAsync(static_cast<uint8_t*>(W) + first * line, staging, rows * line, cudaMemcpyDeviceToDevice, stream), "copy");
        }
    });
}

int float_head_rows(const void* W, const uint8_t* base, int n, int k, const int32_t* ids, int count, float* to, cudaStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        launch(rows_kernel, dim3(count), stream, false, static_cast<const uint8_t*>(W), base, n, k, ids, to);
    });
}

size_t float_head_scratch_bytes(int n, int m) {
    const size_t t = std::min(m, TOKENS);
    return round16(t * n * 4) * 2 + t * ESTIMATE_BLOCKS * 8 + round16(TOKENS * sizeof(State));
}

int float_head_argmax(const void* W, const float* rest, const uint8_t* base, int n, int k, const float* x, int m, int32_t* row, void* scratch, cudaStream_t stream) {
    return guard([&] {
        const Call c(W, base, n, k, x, m, scratch, stream);
        for (int t = 0; t < m; t += TOKENS) {
            const int now = c.bars(t);
            launch(filter_kernel, dim3((n + THREADS - 1) / THREADS, now), stream, c.early, n, c.y, rest, c.st, c.list);
            launch(refine_kernel, dim3(std::min(REFINE_BLOCKS, (n + WARPS - 1) / WARPS), now), stream, c.early, c.W, base, n, k, x + size_t(t) * k, c.st, c.list,
                   c.values, c.rows, row + t);
        }
    });
}

size_t float_head_within_scratch_bytes(int n, int m) {
    return float_head_scratch_bytes(n, m) + size_t(std::min(m, TOKENS)) * ((n + THREADS - 1) / THREADS) * 4;
}

int float_head_within(const void* W, const float* rest, const uint8_t* base, int n, int k, const float* x, int m, const float* gap, int most, int32_t* count,
                      int32_t* row, float* logit, void* scratch, cudaStream_t stream) {
    return guard([&] {
        if (most < 1) throw std::runtime_error("room for no row");
        const Call c(W, base, n, k, x, m, scratch, stream);
        int* tallies = reinterpret_cast<int*>(static_cast<char*>(scratch) + float_head_scratch_bytes(n, m));
        for (int t = 0; t < m; t += TOKENS) {
            const int now = c.bars(t);
            const dim3 grid((n + THREADS - 1) / THREADS, now);
            launch(keep_kernel, dim3(grid.x), stream, c.early, n, now, c.y, rest, gap + t, c.st, c.list);
            launch(replace_for(now, std::make_integer_sequence<int, TOKENS>()), dim3(std::min(REPLACE_BLOCKS, (n + 31) / 32)), stream, c.early, c.W, base, n, k,
                   x + size_t(t) * k, c.st, c.list, c.y);
            launch(tally_kernel, grid, stream, c.early, n, c.y, gap + t, c.st, tallies);
            launch(gather_kernel, grid, stream, c.early, n, c.y, gap + t, c.st, tallies, most, count + t, row + size_t(t) * most, logit + size_t(t) * most);
        }
    });
}
}
