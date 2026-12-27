// See float_head.h.
//
// The bound: a weight's high byte says which quarter of a power of two it lies in; v is the middle of it, or 0 for a weight without an
// exponent code. Then for a row w and a token x
//     w * x = v * x + (w - v) * x <= v * x + |w - v| |x|
// with the 2-norms (Cauchy and Schwarz). |w - v| is a number for each row, stored when the matrix is packed, with room for the
// rounding of all sums. Five kernels for up to 16 tokens, six for more than one: `norm`
// takes |x|; `split` writes each activation as two bfloat16; `estimate` reads the high bytes, half of the matrix, for
// v * x; `bar` takes the exact product of the row with the largest estimate; `filter` lists the other rows whose bound is not below
// it; `refine` takes their products and the first of the largest.
#include "float_head.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#define UNROLL _Pragma("unroll")

namespace {

constexpr int TILE = 64, THREADS = 256, WAVES = THREADS / 32, TOKENS = 16;
constexpr int ESTIMATE_BLOCKS = 1024, REFINE_BLOCKS = 256;
constexpr int NEAR_K = 4096;  // up to here a block keeps a copy of the token

struct State {  // of a token
    float norm;
    float bar;
    int first;  // the row whose product is the bar
    int count;  // of the rows to refine
    unsigned done;
};

struct Row {
    const uint4 *high, *low;  // [k / 16]
};
__device__ __forceinline__ Row row_at(const uint8_t* W, int r, int n, int k) {
    const int first = r / TILE * TILE, rows = min(TILE, n - first);
    const uint8_t* high = W + size_t(first) * k * 2 + size_t(r - first) * k;
    return {reinterpret_cast<const uint4*>(high), reinterpret_cast<const uint4*>(high + size_t(rows) * k)};
}

// Two bytes, in bits 0-7 and 16-23, to two bfloat16. `fields` has the same value in both halves.
__device__ __forceinline__ uint4 read(const uint4* p) { return *p; }
__device__ __forceinline__ uint32_t twice(uint32_t v) { return v | v << 16; }
__device__ __forceinline__ uint32_t lower2(uint32_t v) { return (v & 0xff) | (v & 0xff00) << 8; }
__device__ __forceinline__ uint32_t upper2(uint32_t v) { return lower2(v >> 16); }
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

// The exact product of a row, by the 32 threads of a wave; the result is thread 0's.
__device__ __forceinline__ float product(const uint8_t* W, const uint8_t* base, int r, int n, int k, const float* x) {
    const Row w = row_at(W, r, n, k);
    const uint32_t exponent = twice(uint32_t(base[r / TILE]) << 7);
    float y = 0;
    for (int c = threadIdx.x & 31; c < k / 16; c += 32) {
        const uint4 h4 = read(w.high + c), l4 = read(w.low + c);
        const uint32_t h[4] = {h4.x, h4.y, h4.z, h4.w}, l[4] = {l4.x, l4.y, l4.z, l4.w};
        UNROLL for (int i = 0; i < 4; ++i) {
            const float4 a = reinterpret_cast<const float4*>(x)[c * 4 + i];
            y = dot2(exact(lower2(h[i]), lower2(l[i]), exponent), a.x, a.y, y);
            y = dot2(exact(upper2(h[i]), upper2(l[i]), exponent), a.z, a.w, y);
        }
    }
    for (int off = 16; off; off >>= 1) y += __shfl_down(y, off, 32);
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
    for (int off = 16; off; off >>= 1) v += __shfl_down(v, off, 32);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0;
    if (threadIdx.x == 0)
        for (int i = 0; i < WAVES; ++i) v += shared[i];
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
    __shared__ double shared[WAVES];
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
    __shared__ double shared[WAVES];
    double sum = 0;
    for (int j = threadIdx.x; j < k; j += THREADS) {
        const double v = x[size_t(blockIdx.x) * k + j];
        sum += v * v;
    }
    sum = sum_of_block(sum, shared);
    if (threadIdx.x == 0) st[blockIdx.x].norm = float(sqrt(sum) * 1.001);
}

// One token: four rows a wave, which share the reads of x.
__global__ void estimate_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const float* __restrict__ x, float* __restrict__ y,
                                float* __restrict__ values, int* __restrict__ rows) {
    __shared__ float value[WAVES];
    __shared__ int row[WAVES];
    __shared__ float4 kept[NEAR_K / 4];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool near = k <= NEAR_K;
    if (near) {
        for (int i = threadIdx.x; i < k / 4; i += THREADS) kept[i] = reinterpret_cast<const float4*>(x)[i];
        __syncthreads();
    }
    Best best;
    for (int r = (blockIdx.x * WAVES + wave) * 4; r < n; r += gridDim.x * WAVES * 4) {
        const uint4* w = row_at(W, r, n, k).high;
        const uint32_t middle = twice(uint32_t(base[r / TILE] - 1) << 7 | 16);
        const int have = min(4, n - r);
        float sum[4] = {};
        for (int c = lane; c < k / 16; c += 32) {
            float4 a[4];
            UNROLL for (int i = 0; i < 4; ++i) a[i] = near ? kept[c * 4 + i] : reinterpret_cast<const float4*>(x)[c * 4 + i];
            UNROLL for (int s = 0; s < 4; ++s) {
                if (s < have) {
                    const uint4 h4 = read(w + size_t(s) * (k / 16) + c);
                    const uint32_t h[4] = {h4.x, h4.y, h4.z, h4.w};
                    UNROLL for (int i = 0; i < 4; ++i)
                        sum[s] = dot2(middle_of(upper2(h[i]), middle), a[i].z, a[i].w, dot2(middle_of(lower2(h[i]), middle), a[i].x, a[i].y, sum[s]));
                }
            }
        }
        UNROLL for (int s = 0; s < 4; ++s) {
            for (int off = 16; off; off >>= 1) sum[s] += __shfl_down(sum[s], off, 32);
            if (lane == 0 && s < have) y[r + s] = sum[s], best.offer(sum[s], r + s);
        }
    }
    if (lane == 0) value[wave] = best.value, row[wave] = best.row;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < WAVES; ++i) best.offer(value[i], row[i]);
        values[blockIdx.x] = best.value, rows[blockIdx.x] = best.row;
    }
}

__device__ __forceinline__ uint32_t rounded(float v) {  // to bfloat16, halves to even; in the upper half
    const uint32_t u = __float_as_uint(v);
    return (u + 0x7fff + (u >> 16 & 1)) & 0xffff0000u;
}

// Each activation as two bfloat16 that add up to it: [2][TOKENS][k]. A block a token.
__global__ void split_kernel(const float* __restrict__ x, int k, uint16_t* __restrict__ to) {
    const size_t at = size_t(blockIdx.x) * k;
    for (int j = threadIdx.x; j < k; j += THREADS) {
        const uint32_t a = rounded(x[at + j]);
        to[at + j] = uint16_t(a >> 16), to[TOKENS * size_t(k) + at + j] = uint16_t(rounded(x[at + j] - __uint_as_float(a)) >> 16);
    }
}

using Codes = short __attribute__((vector_size(32)));
using Sums = float __attribute__((vector_size(32)));

// 2 to 16 tokens on the matrix instructions: 16 rows a wave, 128 columns at a time. MANY, for more than 8: a result for the tokens'
// first halves and one for the second. Otherwise both share one, whose 16 columns are 8 first and 8 second halves.
template <bool MANY>
__global__ void estimates_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const uint16_t* __restrict__ x, int m,
                                 float* __restrict__ y, float* __restrict__ values, int* __restrict__ rows) {
    __shared__ uint4 high[WAVES][16][8];
    __shared__ float value[TOKENS][WAVES];
    __shared__ int row[TOKENS][WAVES];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane & 15, odd = lane >> 4;
    const bool used = MANY ? g < m : (g & 7) < m;
    const uint4* own = reinterpret_cast<const uint4*>(x + size_t(MANY || g < 8 ? g : g + 8) * k);
    Best best;  // for token g
    for (int r = (blockIdx.x * WAVES + wave) * 16; r < n; r += gridDim.x * WAVES * 16) {
        const uint4* w = row_at(W, r, n, k).high;
        const uint32_t middle = twice(uint32_t(base[r / TILE] - 1) << 7 | 16);
        Sums sum = {}, more = {};
        for (int from = 0; from < k; from += 128) {
            UNROLL for (int i = 0; i < 4; ++i) {
                const int s = i * 4 + (lane >> 3), c = lane & 7;
                high[wave][s][c] = r + s < n ? w[size_t(s) * (k / 16) + from / 16 + c] : make_uint4(0, 0, 0, 0);
            }
            __builtin_amdgcn_wave_barrier();
            UNROLL for (int c = 0; c < 8; ++c) {
                const uint4 h4 = high[wave][g][c];
                const uint32_t h[4] = {h4.x, h4.y, h4.z, h4.w};
                struct { uint32_t v[8]; } a;
                struct { uint4 v[2]; } b = {};
                UNROLL for (int i = 0; i < 4; ++i) a.v[i * 2] = middle_of(lower2(h[i]), middle), a.v[i * 2 + 1] = middle_of(upper2(h[i]), middle);
                if (used) b.v[0] = own[from / 8 + c * 2], b.v[1] = own[from / 8 + c * 2 + 1];
                sum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(Codes, a), __builtin_bit_cast(Codes, b), sum);
                if (MANY) {
                    if (used) b.v[0] = own[k * 2 + from / 8 + c * 2], b.v[1] = own[k * 2 + from / 8 + c * 2 + 1];  // 16 tokens on
                    more = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(Codes, a), __builtin_bit_cast(Codes, b), more);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        UNROLL for (int i = 0; i < 8; ++i) {
            const float v = sum[i] + (MANY ? more[i] : __shfl_down(sum[i], 8, 32));
            const int s = r + i * 2 + odd;
            if (g < m && s < n) y[size_t(g) * n + s] = v, best.offer(v, s);
        }
    }
    const float v = __shfl_down(best.value, 16, 32);
    const int s = __shfl_down(best.row, 16, 32);
    if (lane < min(m, 16)) {
        best.offer(v, s);
        value[lane][wave] = best.value, row[lane][wave] = best.row;
    }
    __syncthreads();
    if (threadIdx.x < m) {
        const int t = threadIdx.x, at = t * gridDim.x + blockIdx.x;
        Best all;
        for (int i = 0; i < WAVES; ++i) all.offer(value[t][i], row[t][i]);
        values[at] = all.value, rows[at] = all.row;
    }
}

// A block a token.
__global__ void bar_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const float* __restrict__ x, const float* __restrict__ values,
                           const int* __restrict__ rows, int count, State* st) {
    __shared__ float value[THREADS];
    __shared__ int row[THREADS];
    const int t = blockIdx.x;
    Best best;
    for (int i = threadIdx.x; i < count; i += THREADS) best.offer(values[t * count + i], rows[t * count + i]);
    best_of_block(best, value, row);
    if (threadIdx.x < 32) {
        const int first = row[0];
        const float bar = product(W, base, first, n, k, x + size_t(t) * k);
        if (threadIdx.x == 0) st[t].bar = bar, st[t].first = first, st[t].count = 0, st[t].done = 0;
    }
}

__global__ void filter_kernel(int n, const float* __restrict__ y, const float* __restrict__ rest, State* __restrict__ states, int* __restrict__ list) {
    const size_t t = blockIdx.y;
    State* st = states + t;
    __shared__ int some, from;
    if (threadIdx.x == 0) some = 0;
    __syncthreads();
    const int r = blockIdx.x * THREADS + threadIdx.x;
    const bool keep = r < n && r != st->first && !(fmaf(st->norm, rest[r], y[t * n + r]) + 1e-5f < st->bar);
    const int at = keep ? atomicAdd(&some, 1) : 0;
    __syncthreads();
    if (threadIdx.x == 0 && some) from = atomicAdd(&st->count, some);
    __syncthreads();
    if (keep) list[t * n + from + at] = r;
}

__global__ void refine_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, int n, int k, const float* __restrict__ x, State* states,
                              const int* __restrict__ lists, float* all_values, int* all_rows, int32_t* __restrict__ out) {
    __shared__ float value[THREADS];
    __shared__ int row[THREADS];
    __shared__ int last;
    const size_t t = blockIdx.y;
    State* st = states + t;
    const int* list = lists + t * n;
    float* values = all_values + t * REFINE_BLOCKS;
    int* rows = all_rows + t * REFINE_BLOCKS;
    const int count = st->count, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // As many blocks work as there are waves' worth of rows; for up to 32 rows only the first.
    const int blocks = count <= 32 ? 1 : min(int(gridDim.x), (count + WAVES - 1) / WAVES);
    if (int(blockIdx.x) >= blocks) return;
    Best best;
    for (int i = blockIdx.x * WAVES + wave; i < count; i += blocks * WAVES) {
        const float y = product(W, base, list[i], n, k, x + t * k);
        if (lane == 0) best.offer(y, list[i]);
    }
    if (lane == 0) value[wave] = best.value, row[wave] = best.row;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < WAVES; ++i) best.offer(value[i], row[i]);
        last = blocks == 1;
        if (!last) {
            values[blockIdx.x] = best.value, rows[blockIdx.x] = best.row;
            __threadfence();
            last = __hip_atomic_fetch_add(&st->done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1 == unsigned(blocks);
        }
    }
    __syncthreads();
    if (!last) return;
    if (blocks > 1) {
        best = Best();
        for (int i = threadIdx.x; i < blocks; i += THREADS) 
            best.offer(__hip_atomic_load(values + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), __hip_atomic_load(rows + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        best = best_of_block(best, value, row);
    }
    if (threadIdx.x == 0) {
        best.offer(st->bar, st->first);
        out[t] = best.row;
    }
}

thread_local std::string g_err;

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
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

void shape(const void* W, int n, int k) {
    if (n < 1 || k < 128 || k % 128) throw std::runtime_error("k must be a multiple of 128");
    if (reinterpret_cast<uintptr_t>(W) % 16) throw std::runtime_error("the matrix must be 16-byte aligned");
}

size_t round16(size_t n) { return (n + 15) & ~size_t(15); }

}  // namespace

extern "C" {

const char* float_head_error() { return g_err.c_str(); }

int float_head_tiles(int n) { return (n + TILE - 1) / TILE; }
size_t float_head_tile_bytes(int k) { return size_t(TILE) * k * 2; }

int float_head_pack(void* W, int n, int k, float* rest, uint8_t* base, void* staging, size_t staging_bytes, hipStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        const size_t tiles = staging_bytes / float_head_tile_bytes(k), line = size_t(k) * 2;
        if (!tiles) throw std::runtime_error("the staging memory is smaller than a tile");
        int bad = 0;
        check(hipMemsetAsync(staging, 0, 4, stream), "clear");
        base_kernel<<<dim3(float_head_tiles(n)), THREADS, 0, stream>>>(static_cast<const uint16_t*>(W), n, k, base, static_cast<int*>(staging));
        check(hipGetLastError(), "launch");
        check(hipMemcpyAsync(&bad, staging, 4, hipMemcpyDeviceToHost, stream), "copy");
        check(hipStreamSynchronize(stream), "base");
        if (bad) throw std::runtime_error("64 rows have exponents more than 37 apart, or a weight is subnormal or not finite");
        const int most = int(std::min<size_t>(tiles, 1024)) * TILE;
        for (int first = 0; first < n; first += most) {
            const int rows = std::min(most, n - first);
            pack_kernel<<<dim3(rows), THREADS, 0, stream>>>(static_cast<const uint16_t*>(W), static_cast<uint8_t*>(staging), n, k, first, rows, base, rest);
            check(hipGetLastError(), "launch");
            check(hipMemcpyAsync(static_cast<uint8_t*>(W) + first * line, staging, rows * line, hipMemcpyDeviceToDevice, stream), "copy");
        }
    });
}

int float_head_rows(const void* W, const uint8_t* base, int n, int k, const int32_t* ids, int count, float* to, hipStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        rows_kernel<<<dim3(count), THREADS, 0, stream>>>(static_cast<const uint8_t*>(W), base, n, k, ids, to);
        check(hipGetLastError(), "launch");
    });
}

size_t float_head_scratch_bytes(int n, int k, int m) {
    const size_t t = std::min(m, TOKENS);
    return round16(t * n * 4) * 2 + t * ESTIMATE_BLOCKS * 8 + round16(TOKENS * sizeof(State)) + (m > 1 ? size_t(k) * TOKENS * 4 : 0);
}

int float_head_argmax(const void* W, const float* rest, const uint8_t* base, int n, int k, const float* x, int m, int32_t* row, void* scratch, hipStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        if (reinterpret_cast<uintptr_t>(x) % 16) throw std::runtime_error("the activations must be 16-byte aligned");
        const uint8_t* w = static_cast<const uint8_t*>(W);
        const size_t most = std::min(m, TOKENS);
        char* at = static_cast<char*>(scratch);
        State* st = reinterpret_cast<State*>(at);
        float* y = reinterpret_cast<float*>(at += round16(TOKENS * sizeof(State)));
        int* list = reinterpret_cast<int*>(at += round16(most * n * 4));
        float* values = reinterpret_cast<float*>(at += round16(most * n * 4));
        int* rows = reinterpret_cast<int*>(at += most * ESTIMATE_BLOCKS * 4);
        uint16_t* halves = reinterpret_cast<uint16_t*>(at += most * ESTIMATE_BLOCKS * 4);
        for (int t = 0; t < m; t += TOKENS) {
            const int now = std::min(TOKENS, m - t), together = WAVES * (now == 1 ? 4 : 16), blocks = std::min(ESTIMATE_BLOCKS, (n + together - 1) / together);
            const float* xt = x + size_t(t) * k;
            norm_kernel<<<dim3(now), THREADS, 0, stream>>>(xt, k, st);
            if (now == 1) {
                estimate_kernel<<<dim3(blocks), THREADS, 0, stream>>>(w, base, n, k, xt, y, values, rows);
            } else {
                split_kernel<<<dim3(now), THREADS, 0, stream>>>(xt, k, halves);
                if (now > 8)
                    estimates_kernel<true><<<dim3(blocks), THREADS, 0, stream>>>(w, base, n, k, halves, now, y, values, rows);
                else
                    estimates_kernel<false><<<dim3(blocks), THREADS, 0, stream>>>(w, base, n, k, halves, now, y, values, rows);
            }
            bar_kernel<<<dim3(now), THREADS, 0, stream>>>(w, base, n, k, xt, values, rows, blocks, st);
            filter_kernel<<<dim3((n + THREADS - 1) / THREADS, now), THREADS, 0, stream>>>(n, y, rest, st, list);
            refine_kernel<<<dim3(std::min(REFINE_BLOCKS, (n + WAVES - 1) / WAVES), now), THREADS, 0, stream>>>(w, base, n, k, xt, st, list, values, rows, row + t);
            check(hipGetLastError(), "launch");
        }
    });
}
}
