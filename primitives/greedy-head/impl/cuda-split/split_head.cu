// See split_head.h.
//
// A code is (16 * high - 120.5) + (low - 7.5), and |low - 7.5| <= 7.5. So with a block's scales dw and dx and the token's codes q,
//     estimate = sum over blocks of dw dx (16 * sum(high q) - 120.5 * sum(q))
//     |product - estimate| <= sum over blocks of |dw| |dx| * 7.5 * sum|q|
// which needs nothing stored for a row or a block besides its scale. Five kernels for a token: `prepare` sums up its blocks; `bounds`
// reads scales and high halves, 18 of 34 bytes; `bar` takes the exact product of the row with the largest estimate; `filter` lists the
// other rows whose bound is not below it; `refine` takes their products and the first of the largest.
#include "split_head.h"

#include <algorithm>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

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

constexpr int TILE = 64, BLOCK = 34, THREADS = 256, WARPS = THREADS / 32;
constexpr int BOUND_BLOCKS = 1024, REFINE_BLOCKS = 256;

struct State {
    float bar;
    int first;  // the row whose product is the bar
    int count;  // of the rows to refine
    unsigned done;
};

struct Token {  // each [nb] but the last
    float *d, *scale, *offset, *spread;
    int* sum;
    const uint32_t* q;  // [nb][8]
};

struct Row {
    const __half* d;
    const uint4 *high, *low;
};
__device__ __forceinline__ Row row_at(const uint8_t* W, int r, int n, int nb) {
    const int first = r / TILE * TILE, rows = min(TILE, n - first);
    const uint8_t* tile = W + size_t(first) * nb * BLOCK;
    const size_t blocks = size_t(rows) * nb, own = size_t(r - first) * nb;
    const uint4* high = reinterpret_cast<const uint4*>(tile + blocks * 2);
    return {reinterpret_cast<const __half*>(tile) + own, high + own, high + blocks + own};
}

// a's bytes are unsigned, b's signed
__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int sum) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sum));
    return out;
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

constexpr uint32_t NIBBLES = 0x0f0f0f0fu;

__device__ __forceinline__ int dot_high(uint4 h, const uint32_t* q) {
    int s = dot4(h.x & NIBBLES, q[0], 0);
    s = dot4(h.y & NIBBLES, q[1], s), s = dot4(h.z & NIBBLES, q[2], s), s = dot4(h.w & NIBBLES, q[3], s);
    s = dot4(h.x >> 4 & NIBBLES, q[4], s), s = dot4(h.y >> 4 & NIBBLES, q[5], s);
    return dot4(h.w >> 4 & NIBBLES, q[7], dot4(h.z >> 4 & NIBBLES, q[6], s));
}

__device__ __forceinline__ int dot_all(uint4 h, uint4 l, const uint32_t* q, int sum) {
    const uint32_t a[4] = {h.x, h.y, h.z, h.w}, b[4] = {l.x, l.y, l.z, l.w};
    int s = 0;
    UNROLL for (int i = 0; i < 4; ++i) {
        s = dot4((a[i] & NIBBLES) << 4 | (b[i] & NIBBLES), q[i], s);
        s = dot4((a[i] & ~NIBBLES) | (b[i] >> 4 & NIBBLES), q[4 + i], s);
    }
    return s - sum * 128;
}

// The exact product of a row, by the 32 threads of a warp; the result is thread 0's.
__device__ __forceinline__ float product(const uint8_t* W, int r, int n, int nb, const Token& t) {
    const Row w = row_at(W, r, n, nb);
    float y = 0;
    for (int b = threadIdx.x & 31; b < nb; b += 32)
        y = fmaf(__half2float(__ldg(w.d + b)) * __ldg(t.d + b), float(dot_all(stream_in(w.high + b), stream_in(w.low + b), t.q + b * 8, __ldg(t.sum + b))), y);
    for (int off = 16; off; off >>= 1) y += __shfl_down_sync(~0u, y, off);
    return y;
}

// Rounding: the terms of an estimate are at most 32 times those of its spread, and there are nb of them; the margin covers it.
__device__ __forceinline__ float upper(float estimate, float error) {
    return estimate + error * 1.001f + 1e-4f * (fabsf(estimate) + error) + 1e-5f;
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

// `chunk` rows from row `first`, a tile's beginning, into `to`.
__global__ void pack_kernel(const uint8_t* __restrict__ W, uint8_t* __restrict__ to, int n, int nb, int first, int chunk) {
    const int r = blockIdx.x, tile = r / TILE * TILE;
    const size_t blocks = size_t(min(TILE, chunk - tile)) * nb, own = size_t(r - tile) * nb;
    const uint8_t* from = W + size_t(first + r) * nb * BLOCK;
    uint8_t* at = to + size_t(tile) * nb * BLOCK;
    for (int b = threadIdx.x; b < nb; b += THREADS) {
        const uint8_t* s = from + size_t(b) * BLOCK;
        reinterpret_cast<uint16_t*>(at)[own + b] = uint16_t(s[0] | s[1] << 8);
        uint8_t *high = at + blocks * 2 + (own + b) * 16, *low = high + blocks * 16;
        UNROLL for (int j = 0; j < 16; ++j) {
            const uint32_t u = s[2 + j] ^ 0x80u, v = s[18 + j] ^ 0x80u;
            high[j] = uint8_t(u >> 4 | (v & 0xf0u));
            low[j] = uint8_t((u & 15u) | v << 4);
        }
    }
}

__global__ void rows_kernel(const uint8_t* __restrict__ W, int n, int nb, const int32_t* __restrict__ ids, float* __restrict__ to) {
    const Row w = row_at(W, ids[blockIdx.x], n, nb);
    for (int c = threadIdx.x; c < nb * 32; c += THREADS) {
        const int b = c >> 5, j = c & 15;
        const uint32_t h = reinterpret_cast<const uint8_t*>(w.high + b)[j], l = reinterpret_cast<const uint8_t*>(w.low + b)[j];
        const uint32_t u = c & 16 ? (h & 0xf0u) | l >> 4 : (h & 15u) << 4 | (l & 15u);
        to[size_t(blockIdx.x) * nb * 32 + c] = __half2float(w.d[b]) * float(int(u) - 128);
    }
}

// One warp a block of 32 columns.
__global__ void prepare_kernel(const uint16_t* __restrict__ xd, int nb, Token t) {
    PDL_WAIT();
    const int lane = threadIdx.x & 31;
    for (int b = threadIdx.x >> 5; b < nb; b += WARPS) {
        const int q = reinterpret_cast<const int8_t*>(t.q + b * 8)[lane];
        int sum = q, size = abs(q);
        for (int off = 16; off; off >>= 1) sum += __shfl_down_sync(~0u, sum, off), size += __shfl_down_sync(~0u, size, off);
        if (lane) continue;
        const float d = __half2float(__ushort_as_half(xd[b]));
        t.d[b] = d, t.scale[b] = 16 * d, t.offset[b] = -120.5f * d * float(sum), t.spread[b] = 7.5f * fabsf(d) * float(size), t.sum[b] = sum;
    }
}

// Four rows a warp, which share the reads of the token.
__global__ void bounds_kernel(const uint8_t* __restrict__ W, int n, int nb, Token t, float* __restrict__ bound, float* __restrict__ values, int* __restrict__ rows) {
    PDL_WAIT();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    Best best;
    for (int r = (blockIdx.x * WARPS + warp) * 4; r < n; r += gridDim.x * WARPS * 4) {
        const Row w = row_at(W, r, n, nb);
        const int have = min(4, n - r);
        float y[4] = {}, error[4] = {};
        for (int b = lane; b < nb; b += 32) {
            uint32_t q[8];
            UNROLL for (int i = 0; i < 8; ++i) q[i] = __ldg(t.q + b * 8 + i);
            const float scale = __ldg(t.scale + b), offset = __ldg(t.offset + b), spread = __ldg(t.spread + b);
            UNROLL for (int i = 0; i < 4; ++i) {
                if (i < have) {
                    const float d = __half2float(__ldg(w.d + size_t(i) * nb + b));
                    y[i] = fmaf(d, fmaf(scale, float(dot_high(stream_in(w.high + size_t(i) * nb + b), q)), offset), y[i]);
                    error[i] = fmaf(fabsf(d), spread, error[i]);
                }
            }
        }
        UNROLL for (int i = 0; i < 4; ++i) {
            for (int off = 16; off; off >>= 1) y[i] += __shfl_down_sync(~0u, y[i], off), error[i] += __shfl_down_sync(~0u, error[i], off);
            if (lane == 0 && i < have) {
                bound[r + i] = upper(y[i], error[i]);
                best.offer(y[i], r + i);
            }
        }
    }
    __shared__ float value[WARPS];
    __shared__ int row[WARPS];
    if (lane == 0) value[warp] = best.value, row[warp] = best.row;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < WARPS; ++i) best.offer(value[i], row[i]);
        values[blockIdx.x] = best.value, rows[blockIdx.x] = best.row;
    }
}

__global__ void bar_kernel(const uint8_t* __restrict__ W, int n, int nb, Token t, const float* __restrict__ values, const int* __restrict__ rows, int count, State* st) {
    PDL_WAIT();
    __shared__ float value[THREADS];
    __shared__ int row[THREADS];
    Best best;
    for (int i = threadIdx.x; i < count; i += THREADS) best.offer(values[i], rows[i]);
    best_of_block(best, value, row);
    if (threadIdx.x < 32) {
        const int first = row[0];
        const float bar = product(W, first, n, nb, t);
        if (threadIdx.x == 0) *st = {bar, first, 0, 0};
    }
}

__global__ void filter_kernel(int n, const float* __restrict__ bound, State* __restrict__ st, int* __restrict__ list) {
    PDL_WAIT();
    const int r = blockIdx.x * THREADS + threadIdx.x, lane = threadIdx.x & 31;
    const bool keep = r < n && r != st->first && !(bound[r] < st->bar);
    const unsigned mask = __ballot_sync(~0u, keep);
    if (!mask) return;
    int at = lane ? 0 : atomicAdd(&st->count, __popc(mask));
    at = __shfl_sync(~0u, at, 0);
    if (keep) list[at + __popc(mask & ((1u << lane) - 1))] = r;
}

__global__ void refine_kernel(const uint8_t* __restrict__ W, int n, int nb, Token t, State* st, const int* __restrict__ list, float* values, int* rows,
                              int32_t* __restrict__ out) {
    PDL_WAIT();
    __shared__ float value[THREADS];
    __shared__ int row[THREADS];
    __shared__ int last;
    const int count = st->count, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // As many blocks work as there are warps' worth of rows; for up to 32 rows only the first.
    const int blocks = count <= 32 ? 1 : min(int(gridDim.x), (count + WARPS - 1) / WARPS);
    if (int(blockIdx.x) >= blocks) return;
    Best best;
    for (int i = blockIdx.x * WARPS + warp; i < count; i += blocks * WARPS) {
        const float y = product(W, list[i], n, nb, t);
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
void launch(void (*kernel)(P...), int blocks, cudaStream_t stream, bool dependent, A... args) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(blocks), config.blockDim = dim3(THREADS), config.stream = stream;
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

size_t round16(size_t n) { return (n + 15) & ~size_t(15); }

}  // namespace

extern "C" {

const char* split_head_error() { return g_err.c_str(); }

size_t split_head_tile_bytes(int k) { return size_t(TILE) * (k / 32) * BLOCK; }

int split_head_pack(void* W, int n, int k, void* staging, size_t staging_bytes, cudaStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        const size_t tiles = staging_bytes / split_head_tile_bytes(k), line = size_t(k / 32) * BLOCK;
        if (!tiles) throw std::runtime_error("the staging memory is smaller than a tile");
        const int most = int(std::min<size_t>(tiles, 1024)) * TILE;
        for (int first = 0; first < n; first += most) {
            const int rows = std::min(most, n - first);
            launch(pack_kernel, rows, stream, false, static_cast<const uint8_t*>(W), static_cast<uint8_t*>(staging), n, k / 32, first, rows);
            check(cudaMemcpyAsync(static_cast<uint8_t*>(W) + first * line, staging, rows * line, cudaMemcpyDeviceToDevice, stream), "copy");
        }
    });
}

int split_head_rows(const void* W, int n, int k, const int32_t* ids, int count, float* to, cudaStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        launch(rows_kernel, count, stream, false, static_cast<const uint8_t*>(W), n, k / 32, ids, to);
    });
}

size_t split_head_scratch_bytes(int n, int k) { return round16(size_t(n) * 4) * 2 + BOUND_BLOCKS * 8 + round16(sizeof(State)) + size_t(k / 32) * 20; }

int split_head_argmax(const void* W, int n, int k, const int8_t* xq, const uint16_t* xd, int m, int32_t* row, void* scratch, cudaStream_t stream) {
    return guard([&] {
        shape(W, n, k);
        int device = 0, major = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        const bool early = major >= 9;
        const int nb = k / 32, blocks = std::min(BOUND_BLOCKS, (n + 4 * WARPS - 1) / (4 * WARPS));
        const uint8_t* w = static_cast<const uint8_t*>(W);
        char* at = static_cast<char*>(scratch);
        float* bound = reinterpret_cast<float*>(at);
        int* list = reinterpret_cast<int*>(at += round16(size_t(n) * 4));
        float* values = reinterpret_cast<float*>(at += round16(size_t(n) * 4));
        int* rows = reinterpret_cast<int*>(at += BOUND_BLOCKS * 4);
        State* st = reinterpret_cast<State*>(at += BOUND_BLOCKS * 4);
        float* f = reinterpret_cast<float*>(at += round16(sizeof(State)));
        for (int t = 0; t < m; ++t) {
            const Token token = {f, f + nb, f + 2 * nb, f + 3 * nb, reinterpret_cast<int*>(f + 4 * nb), reinterpret_cast<const uint32_t*>(xq + size_t(t) * k)};
            // The first kernel of a call waits for whatever ran before it: that may not let others in early.
            launch(prepare_kernel, 1, stream, early && t, xd + size_t(t) * nb, nb, token);
            launch(bounds_kernel, blocks, stream, early, w, n, nb, token, bound, values, rows);
            launch(bar_kernel, 1, stream, early, w, n, nb, token, values, rows, blocks, st);
            launch(filter_kernel, (n + THREADS - 1) / THREADS, stream, early, n, bound, st, list);
            launch(refine_kernel, std::min(REFINE_BLOCKS, (n + WARPS - 1) / WARPS), stream, early, w, n, nb, token, st, list, values, rows, row + t);
        }
    });
}
}
