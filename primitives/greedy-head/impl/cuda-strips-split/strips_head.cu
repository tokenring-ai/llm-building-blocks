// See strips_head.h.
//
// A code u of 0 to 63 is 8 * high + low, and its weight is scale * (u - 32) = scale * ((8 * high - 28.5) + (low - 3.5)). So
//     estimate = sum over columns of scale * (8 * high - 28.5) * x
//     product  = estimate + sum over columns of r * x,     r = scale * (low - 3.5), |low - 3.5| <= 3.5
// and that last sum is at most each of
//     sum over groups of 16 columns of |scale| * 3.5 * sum|x|       which needs nothing stored
//     |r| * |x|                                                     (Cauchy and Schwarz) with |r| from `norm`
// Five kernels for a token: `prepare` sums up its groups; `bounds` reads scales and high halves, 114 of 210 bytes; `bar` takes the exact
// product of the row with the largest estimate; `filter` lists the other rows whose bound is not below it; `refine` takes their products
// and the first of the largest; if they are many, it first tightens their bounds with the low bits.
#include "strips_head.h"

#include <algorithm>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the stream runs its
// last blocks. PDL_WAIT waits for that one's writes and then lets the next one in. On older cards both compile to a plain launch.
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

constexpr int STRIP = 16, STRIPS = 4, TILE = STRIP * STRIPS, BLOCK = 210;
constexpr int THREADS = 256, WARPS = THREADS / 32, BOUND_WARPS = 4, REFINE_BLOCKS = 256, SCREEN_FROM = 1024;

struct State {
    unsigned long long best;  // of `bounds`: the largest estimate, as an unsigned number of the same order, above the inverted row
    float length;             // |x|, rounded up
    float bar;
    int first;  // the row whose product is the bar
    int count;  // of the rows to refine
    unsigned done;
};

struct Token {
    float* d;        // [steps]
    float* sum;      // [steps * 2], the sum of 16 codes
    float* size;     // [steps * 2], |d| * the sum of 16 codes' sizes
    const uint4* q;  // [steps * 2]
};

struct Strip {
    const uint32_t *high, *low;  // `low` of the strip's first row
    const int8_t* scale;
    const __half* large;
};
__host__ __device__ __forceinline__ size_t strip_bytes(int k) { return size_t(k / 256) * BLOCK * STRIP; }
__device__ __forceinline__ Strip strip_at(const uint8_t* W, int strip, int n, int k) {
    const int first = strip / STRIPS * STRIPS, own = strip - first, strips = min(STRIPS, (n + STRIP - 1) / STRIP - first);
    const uint8_t* tile = W + size_t(first) * strip_bytes(k);
    const size_t half = size_t(k) * 6;  // bytes of the high or the low bits of 16 rows
    const uint8_t *low = tile + strips * half, *scale = low + strips * half, *large = scale + size_t(strips) * k;
    return {reinterpret_cast<const uint32_t*>(tile + own * half), reinterpret_cast<const uint32_t*>(low + own * half),
            reinterpret_cast<const int8_t*>(scale) + size_t(own) * k, reinterpret_cast<const __half*>(large) + size_t(own) * (k / 256) * STRIP};
}

// a's bytes are unsigned, b's signed
__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int sum) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sum));
    return out;
}

constexpr uint32_t ONES = 0x01010101u, PAIRS = 0x03030303u;

// 3 bits of 16 columns in groups of 4 (group i of bytes): pairs[i] * 2 + the single bit `bit` + i
template <int BIT>
__device__ __forceinline__ int dot_high(uint32_t pairs, uint32_t single, uint4 q) {
    int s = dot4((pairs & PAIRS) << 1 | (single >> BIT & ONES), q.x, 0);
    s = dot4((pairs >> 1 & PAIRS << 1) | (single >> (BIT + 1) & ONES), q.y, s);
    s = dot4((pairs >> 3 & PAIRS << 1) | (single >> (BIT + 2) & ONES), q.z, s);
    return dot4((pairs >> 5 & PAIRS << 1) | (single >> (BIT + 3) & ONES), q.w, s);
}

// The low 3 bits
template <int BIT>
__device__ __forceinline__ int dot_low(uint32_t pairs, uint32_t single, uint4 q) {
    int s = dot4((single >> BIT & ONES) << 2 | (pairs & PAIRS), q.x, 0);
    s = dot4((single >> (BIT + 1) & ONES) << 2 | (pairs >> 2 & PAIRS), q.y, s);
    s = dot4((single >> (BIT + 2) & ONES) << 2 | (pairs >> 4 & PAIRS), q.z, s);
    return dot4((single >> (BIT + 3) & ONES) << 2 | (pairs >> 6 & PAIRS), q.w, s);
}

// All 6 bits of 16 columns
template <int BIT>
__device__ __forceinline__ int dot_all(uint32_t high, uint32_t bit3, uint32_t low, uint32_t bit2, uint4 q) {
    const uint32_t x[4] = {q.x, q.y, q.z, q.w};
    int s = 0;
    UNROLL for (int i = 0; i < 4; ++i)
        s = dot4((high >> 2 * i & PAIRS) << 4 | (bit3 >> (BIT + i) & ONES) << 3 | (bit2 >> (BIT + i) & ONES) << 2 | (low >> 2 * i & PAIRS), x[i], s);
    return s;
}

// The exact product of a row, by the 32 threads of a warp; the result is thread 0's. The low bits lie together, the high ones 64 bytes
// apart.
__device__ __forceinline__ float product(const uint8_t* W, int r, int n, int k, const Token& t) {
    const Strip w = strip_at(W, r / STRIP, n, k);
    const int own = r % STRIP, steps = k / 32;
    const uint32_t* low = w.low + size_t(own) * steps * 3;
    float y = 0;
    for (int s = threadIdx.x & 31; s < steps; s += 32) {
        const uint32_t* h = w.high + size_t(s) * 48 + own;
        const uint32_t h0 = __ldg(h), h1 = __ldg(h + 16), h2 = __ldg(h + 32);
        const uint32_t l0 = __ldg(low + s * 3), l1 = __ldg(low + s * 3 + 1), l2 = __ldg(low + s * 3 + 2);
        const float a = float(dot_all<0>(h0, h2, l0, l2, __ldg(t.q + s * 2))) - 32 * __ldg(t.sum + s * 2);
        const float b = float(dot_all<4>(h1, h2, l1, l2, __ldg(t.q + s * 2 + 1))) - 32 * __ldg(t.sum + s * 2 + 1);
        const float sa = float(__ldg(w.scale + size_t(s) * 32 + own)), sb = float(__ldg(w.scale + size_t(s) * 32 + 16 + own));
        y += fmaf(a, sa, b * sb) * __ldg(t.d + s) * __half2float(__ldg(w.large + size_t(s >> 3) * 16 + own));
    }
    for (int off = 16; off; off >>= 1) y += __shfl_down_sync(~0u, y, off);
    return y;
}

// An upper bound for a row's product from its estimate and its low bits alone, which is the product but for rounding: for thread 0. The
// rounding matters. In a row of mostly zero weights both parts are large and cancel, and rows change places that the exact product keeps apart.
// Every partial sum is at most 32 * `all`, the sum of |scale| |x|; a thread of `bounds` adds up to steps / 8 terms, one here fewer, and then come a few more.
__device__ __forceinline__ float upper_from_low(const uint8_t* W, int r, int n, int k, const Token& t, float estimate) {
    const Strip w = strip_at(W, r / STRIP, n, k);
    const int own = r % STRIP, steps = k / 32;
    const uint32_t* low = w.low + size_t(own) * steps * 3;
    float y = 0, all = 0;
    for (int s = threadIdx.x & 31; s < steps; s += 32) {
        const uint32_t l0 = __ldg(low + s * 3), l1 = __ldg(low + s * 3 + 1), l2 = __ldg(low + s * 3 + 2);
        const float a = float(dot_low<0>(l0, l2, __ldg(t.q + s * 2))) - 3.5f * __ldg(t.sum + s * 2);
        const float b = float(dot_low<4>(l1, l2, __ldg(t.q + s * 2 + 1))) - 3.5f * __ldg(t.sum + s * 2 + 1);
        const float sa = float(__ldg(w.scale + size_t(s) * 32 + own)), sb = float(__ldg(w.scale + size_t(s) * 32 + 16 + own));
        const float large = __half2float(__ldg(w.large + size_t(s >> 3) * 16 + own));
        y += fmaf(a, sa, b * sb) * __ldg(t.d + s) * large;
        all += (fabsf(sa) * __ldg(t.size + s * 2) + fabsf(sb) * __ldg(t.size + s * 2 + 1)) * fabsf(large);
    }
    for (int off = 16; off; off >>= 1) y += __shfl_down_sync(~0u, y, off), all += __shfl_down_sync(~0u, all, off);
    return estimate + y + float(steps / 8 + 24) * 32 * 6e-8f * all;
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

// A block for each row, of `rows` from row `first` on, a tile's beginning, into `to`. Rows from n on, which fill up the last strip, are 0.
__global__ void __launch_bounds__(THREADS) pack_kernel(const uint8_t* __restrict__ W, uint8_t* __restrict__ to, float* __restrict__ norm, int n, int k, int first,
                                                       int rows) {
    const int r = blockIdx.x, own = r % STRIP, steps = k / 32;
    const bool real = first + r < n;
    const uint8_t* from = W + size_t(first + r) * (k / 256) * BLOCK;
    const Strip w = strip_at(to, r / STRIP, rows, k);
    uint32_t *high = const_cast<uint32_t*>(w.high) + own, *low = const_cast<uint32_t*>(w.low) + size_t(own) * steps * 3;
    double rest = 0, whole = 0;
    for (int s = threadIdx.x; s < steps; s += THREADS) {
        const uint8_t* b = from + size_t(s >> 3) * BLOCK;
        const int half = s >> 2 & 1, quarter = s & 3;  // of 256 columns; of 128
        const uint8_t *four = b + half * 64 + (quarter & 1) * 32, *two = b + 128 + half * 32;
        uint32_t h[3] = {}, l[3] = {};
        const uint16_t bits = real ? uint16_t(b[208] | b[209] << 8) : 0;
        const double d = __half2float(__ushort_as_half(bits));
        int8_t scale[2] = {};
        UNROLL for (int g = 0; g < 2; ++g) scale[g] = real ? int8_t(b[192 + (s & 7) * 2 + g]) : 0;
        for (int c = 0; real && c < 32; ++c) {
            const uint32_t u = (four[c] >> (quarter & 2 ? 4 : 0) & 15u) | (two[c] >> 2 * quarter & 3u) << 4;
            const int g = c >> 4, group = c >> 2 & 3, byte = 8 * (c & 3);
            h[g] |= (u >> 4) << (byte + 2 * group), h[2] |= (u >> 3 & 1u) << (byte + 4 * g + group);
            l[g] |= (u & 3u) << (byte + 2 * group), l[2] |= (u >> 2 & 1u) << (byte + 4 * g + group);
            const double sc = d * scale[g], all = sc * (int(u) - 32), left = sc * (int(u & 7) - 3.5);
            whole += all * all, rest += left * left;
        }
        UNROLL for (int i = 0; i < 3; ++i) high[size_t(s) * 48 + i * 16] = h[i], low[s * 3 + i] = l[i];
        UNROLL for (int g = 0; g < 2; ++g) const_cast<int8_t*>(w.scale)[size_t(s) * 32 + g * 16 + own] = scale[g];
        if ((s & 7) == 0) const_cast<__half*>(w.large)[size_t(s >> 3) * 16 + own] = __ushort_as_half(bits);
    }
    __shared__ double part[2][THREADS];
    part[0][threadIdx.x] = rest, part[1][threadIdx.x] = whole;
    __syncthreads();
    if (threadIdx.x || !real) return;
    for (int i = 1; i < THREADS; ++i) rest += part[0][i], whole += part[1][i];
    // Rounded up; the second term covers the rounding of the estimate, whose terms are together at most (|w| + |r|) |x|.
    norm[first + r] = float(sqrt(rest) * 1.001 + k * 4 * 1.1920929e-7 * sqrt(whole));
}

__global__ void rows_kernel(const uint8_t* __restrict__ W, int n, int k, const int32_t* __restrict__ ids, float* __restrict__ to) {
    const int r = ids[blockIdx.x], own = r % STRIP;
    const Strip w = strip_at(W, r / STRIP, n, k);
    for (int c = threadIdx.x; c < k; c += THREADS) {
        const int s = c >> 5, g = c >> 4 & 1, group = c >> 2 & 3, byte = 8 * (c & 3);
        const uint32_t *h = w.high + size_t(s) * 48 + own, *l = w.low + (size_t(own) * (k / 32) + s) * 3;
        const uint32_t u = (h[g * 16] >> (byte + 2 * group) & 3u) << 4 | (h[32] >> (byte + 4 * g + group) & 1u) << 3 |
                           (l[2] >> (byte + 4 * g + group) & 1u) << 2 | (l[g] >> (byte + 2 * group) & 3u);
        to[size_t(blockIdx.x) * k + c] = __half2float(w.large[size_t(c >> 8) * 16 + own]) * float(w.scale[size_t(c >> 4) * 16 + own]) * float(int(u) - 32);
    }
}

// One warp for 32 columns.
__global__ void __launch_bounds__(THREADS) prepare_kernel(const uint16_t* __restrict__ xd, int k, Token t, State* __restrict__ st) {
    PDL_WAIT();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float squares = 0;
    for (int s = warp; s < k / 32; s += WARPS) {
        const int q = reinterpret_cast<const int8_t*>(t.q + s * 2)[lane];
        const float d = __half2float(__ushort_as_half(xd[s]));
        int sum = q, size = abs(q);
        for (int off = 8; off; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off), size += __shfl_xor_sync(~0u, size, off);
        squares = fmaf(d * float(q), d * float(q), squares);
        if (lane == 0) t.d[s] = d;
        if ((lane & 15) == 0) t.sum[s * 2 + (lane >> 4)] = float(sum), t.size[s * 2 + (lane >> 4)] = fabsf(d) * float(size);
    }
    for (int off = 16; off; off >>= 1) squares += __shfl_down_sync(~0u, squares, off);
    __shared__ float part[WARPS];
    if (lane == 0) part[warp] = squares;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < WARPS; ++i) squares += part[i];
    *st = {0, sqrtf(squares) * 1.0005f, 0, 0, 0, 0};
}

struct Step {
    uint32_t h0, h1, h2;
    float s0, s1, large;
};

// A block for each strip: threads l and l + 16 of a warp have the strip's row l and every other step.
__global__ void __launch_bounds__(BOUND_WARPS * 32) bounds_kernel(const uint8_t* __restrict__ W, const float* __restrict__ norm, int n, int k, Token t,
                                                                  State* __restrict__ st, float* __restrict__ bound, float* __restrict__ estimate) {
    const int warp = threadIdx.x >> 5, own = threadIdx.x & 15, half = threadIdx.x >> 4 & 1, steps = k / 32;
    const Strip w = strip_at(W, blockIdx.x, n, k);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // While the kernel before this one still runs: bring the weights nearer.
    for (size_t at = size_t(threadIdx.x) * 128; at < size_t(steps) * 192; at += BOUND_WARPS * 32 * 128)
        asm volatile("prefetch.global.L2 [%0];" : : "l"(reinterpret_cast<const uint8_t*>(w.high) + at));
#endif
    PDL_WAIT();
    float y = 0, error = 0;
    auto load = [&](int s) -> Step {
        const uint32_t* h = w.high + size_t(s) * 48 + own;
        const int8_t* scale = w.scale + size_t(s) * 32 + own;
        return {__ldg(h), __ldg(h + 16), __ldg(h + 32), float(__ldg(scale)), float(__ldg(scale + 16)), __half2float(__ldg(w.large + size_t(s >> 3) * 16 + own))};
    };
    auto add = [&](const Step& p, int s) {
        const float a = fmaf(8.f, float(dot_high<0>(p.h0, p.h2, __ldg(t.q + s * 2))), -28.5f * __ldg(t.sum + s * 2));
        const float b = fmaf(8.f, float(dot_high<4>(p.h1, p.h2, __ldg(t.q + s * 2 + 1))), -28.5f * __ldg(t.sum + s * 2 + 1));
        y += fmaf(a, p.s0, b * p.s1) * __ldg(t.d + s) * p.large;
        error += (fabsf(p.s0) * __ldg(t.size + s * 2) + fabsf(p.s1) * __ldg(t.size + s * 2 + 1)) * fabsf(p.large);
    };
    // `steps` is a multiple of 8. Two steps at a time, so that their reads are on the way together.
    int s = warp * 2 + half;
    for (; s + BOUND_WARPS * 2 < steps; s += BOUND_WARPS * 4) {
        const Step p = load(s), q = load(s + BOUND_WARPS * 2);
        add(p, s), add(q, s + BOUND_WARPS * 2);
    }
    if (s < steps) add(load(s), s);
    y += __shfl_xor_sync(~0u, y, 16), error += __shfl_xor_sync(~0u, error, 16);
    __shared__ float ys[BOUND_WARPS][16], errors[BOUND_WARPS][16];
    if (!half) ys[warp][own] = y, errors[warp][own] = error;
    __syncthreads();
    if (warp) return;
    unsigned long long best = 0;
    const int r = blockIdx.x * STRIP + own;
    if (!half && r < n) {
        UNROLL for (int i = 1; i < BOUND_WARPS; ++i) y += ys[i][own], error += errors[i][own];
        error *= 3.5f;
        // Rounding: the terms of an estimate are at most 8.2 times those of its error; the margin covers it. `norm` has its own.
        const float by_size = error * 1.001f + 1e-4f * (fabsf(y) + error) + 1e-5f, by_length = __ldg(norm + r) * st->length;
        bound[r] = y + fminf(by_size, by_length), estimate[r] = y;
        const uint32_t bits = __float_as_uint(y + 0.f);  // + 0: no negative zero
        best = static_cast<unsigned long long>(bits >> 31 ? ~bits : bits ^ 0x80000000u) << 32 | ~uint32_t(r);
    }
    for (int off = 8; off; off >>= 1) {
        const unsigned long long other = __shfl_xor_sync(~0u, best, off);
        if (other > best) best = other;
    }
    if (threadIdx.x == 0 && best > *const_cast<const volatile unsigned long long*>(&st->best)) atomicMax(&st->best, best);
}

__global__ void bar_kernel(const uint8_t* __restrict__ W, int n, int k, Token t, State* __restrict__ st) {
    PDL_WAIT();
    const int first = int(~uint32_t(st->best));
    const float bar = product(W, first, n, k, t);
    if (threadIdx.x == 0) st->bar = bar, st->first = first;
}

__global__ void filter_kernel(int n, const float* __restrict__ bound, State* __restrict__ st, int* __restrict__ list) {
    PDL_WAIT();
    const int lane = threadIdx.x & 31, first = st->first;
    const float bar = st->bar;
    for (int at = (blockIdx.x * THREADS + threadIdx.x) * 4; at - lane * 4 < n; at += gridDim.x * THREADS * 4) {
        float4 v = {};
        if (at < n) v = *reinterpret_cast<const float4*>(bound + at);  // the array is a multiple of 16 bytes
        const float b[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int i = 0; i < 4; ++i) {
            const int r = at + i;
            const bool keep = r < n && r != first && !(b[i] < bar);
            const unsigned mask = __ballot_sync(~0u, keep);
            if (!mask) continue;
            int to = lane ? 0 : atomicAdd(&st->count, __popc(mask));
            to = __shfl_sync(~0u, to, 0);
            if (keep) list[to + __popc(mask & ((1u << lane) - 1))] = r;
        }
    }
}

__global__ void refine_kernel(const uint8_t* __restrict__ W, int n, int k, Token t, State* st, const float* __restrict__ estimate, const int* __restrict__ list, float* values, int* rows,
                              int32_t* __restrict__ out) {
    PDL_WAIT();
    __shared__ float value[THREADS];
    __shared__ int row[THREADS];
    __shared__ int last;
    const int count = st->count, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // As many blocks work as there are warps' worth of rows; for up to 32 rows only the first.
    const int blocks = count <= 32 ? 1 : min(int(gridDim.x), (count + WARPS - 1) / WARPS);
    if (int(blockIdx.x) >= blocks) return;
    // Of many rows, only those take part with their high bits that the low ones do not rule out.
    const bool screen = count > SCREEN_FROM;
    const float bar = st->bar;
    Best best;
    for (int i = blockIdx.x * WARPS + warp; i < count; i += blocks * WARPS) {
        const int r = list[i];
        if (screen) {
            const float most = upper_from_low(W, r, n, k, t, __ldg(estimate + r));
            if (__shfl_sync(~0u, int(most < fmaxf(bar, best.value)), 0)) continue;
        }
        const float y = product(W, r, n, k, t);
        if (lane == 0) best.offer(y, r);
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
        out[0] = best.row;
    }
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
void launch(void (*kernel)(P...), int blocks, int threads, cudaStream_t stream, bool dependent, A... args) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(blocks), config.blockDim = dim3(threads), config.stream = stream;
    cudaLaunchAttribute early = {};
    early.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    early.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &early, config.numAttrs = dependent ? 1 : 0;
    check(cudaLaunchKernelEx(&config, kernel, static_cast<P>(args)...), "launch");
}

void shape(const void* W, int n, int k) {
    if (n < 1 || k < 256 || k % 256) throw std::runtime_error("k must be a multiple of 256");
    if (reinterpret_cast<uintptr_t>(W) % 16) throw std::runtime_error("the matrix must be 16-byte aligned");
}

int strips_of(int n) { return (n + STRIP - 1) / STRIP; }
size_t round16(size_t n) { return (n + 15) & ~size_t(15); }

}  // namespace

extern "C" {

const char* strips_head_error() { return g_err.c_str(); }

size_t strips_head_bytes(int n, int k) { return strips_of(n) * strip_bytes(k); }
size_t strips_head_tile_bytes(int k) { return STRIPS * strip_bytes(k); }

int strips_head_pack(void* W, int n, int k, float* norm, void* staging, size_t staging_bytes, cudaStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        const size_t tiles = staging_bytes / strips_head_tile_bytes(k), line = size_t(k / 256) * BLOCK;
        if (!tiles) throw std::runtime_error("the staging memory is smaller than a tile");
        const int most = int(std::min<size_t>(tiles, 1024)) * TILE, all = strips_of(n) * STRIP;
        for (int first = 0; first < all; first += most) {
            const int rows = std::min(most, all - first);
            launch(pack_kernel, rows, THREADS, stream, false, static_cast<const uint8_t*>(W), static_cast<uint8_t*>(staging), norm, n, k, first, rows);
            check(cudaMemcpyAsync(static_cast<uint8_t*>(W) + first * line, staging, rows * line, cudaMemcpyDeviceToDevice, stream), "copy");
        }
    });
}

int strips_head_rows(const void* W, int n, int k, const int32_t* ids, int count, float* to, cudaStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        launch(rows_kernel, count, THREADS, stream, false, static_cast<const uint8_t*>(W), n, k, ids, to);
    });
}

size_t strips_head_scratch_bytes(int n, int k) { return round16(size_t(n) * 4) * 3 + REFINE_BLOCKS * 8 + round16(sizeof(State)) + size_t(k / 32) * 20; }

int strips_head_argmax(const void* W, const float* norm, int n, int k, const int8_t* xq, const uint16_t* xd, int m, int32_t* row, void* scratch,
                       cudaStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        if (reinterpret_cast<uintptr_t>(xq) % 16) throw std::runtime_error("the tokens' codes must be 16-byte aligned");
        int device = 0, major = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        const bool early = major >= 9;
        const int steps = k / 32;
        const uint8_t* w = static_cast<const uint8_t*>(W);
        char* at = static_cast<char*>(scratch);
        float* bound = reinterpret_cast<float*>(at);
        int* list = reinterpret_cast<int*>(at += round16(size_t(n) * 4));
        float* estimate = reinterpret_cast<float*>(at += round16(size_t(n) * 4));
        float* values = reinterpret_cast<float*>(at += round16(size_t(n) * 4));
        int* rows = reinterpret_cast<int*>(at += REFINE_BLOCKS * 4);
        State* st = reinterpret_cast<State*>(at += REFINE_BLOCKS * 4);
        float* f = reinterpret_cast<float*>(at += round16(sizeof(State)));
        for (int i = 0; i < m; ++i) {
            const Token t = {f, f + steps, f + 3 * steps, reinterpret_cast<const uint4*>(xq + size_t(i) * k)};
            // The first kernel of a call waits for whatever ran before it: that may not let others in early.
            launch(prepare_kernel, 1, THREADS, stream, early && i, xd + size_t(i) * steps, k, t, st);
            launch(bounds_kernel, strips_of(n), BOUND_WARPS * 32, stream, early, w, norm, n, k, t, st, bound, estimate);
            launch(bar_kernel, 1, 32, stream, early, w, n, k, t, st);
            launch(filter_kernel, std::min(512, (n + 4 * THREADS - 1) / (4 * THREADS)), THREADS, stream, early, n, bound, st, list);
            launch(refine_kernel, std::min(REFINE_BLOCKS, (n + WARPS - 1) / WARPS), THREADS, stream, early, w, n, k, t, st, estimate, list, values, rows, row + i);
        }
    });
}
}
