#include "qwen_sparse_attention_cuda.h"

#include <cuda_fp16.h>
#include <cub/block/block_scan.cuh>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the
// stream runs its last blocks. PDL_WAIT, the first statement of every kernel here, waits for that one's writes and then
// lets the next one in. On older cards both compile to a plain launch.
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

namespace {

constexpr unsigned ALL = 0xffffffffu;

__device__ __forceinline__ unsigned shared_address(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void copy16(void* shared, const void* global) {  // 16 bytes, asynchronously
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared_address(shared)), "l"(global));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;"); }
template <int PENDING>
__device__ __forceinline__ void wait() {  // until at most PENDING groups of copies are under way
    asm volatile("cp.async.wait_group %0;" ::"n"(PENDING));
}

// ---- score ----

struct ScoreArgs {
    const float *q, *keys;
    const int* visible;
    float* scores;
    int m, blocks, ratio, heads, dim;
};

constexpr int FEW_WARPS = 8;  // of a block

// For a few tokens: a warp takes one key and all query heads of one token. STEPS: channels of a head / 32.
template <int STEPS>
__global__ void __launch_bounds__(FEW_WARPS * 32) k_score_few(const ScoreArgs a) {
    PDL_WAIT();
    const int lane = threadIdx.x % 32, b = blockIdx.x * FEW_WARPS + threadIdx.x / 32, token = blockIdx.y;
    if (b >= a.blocks) return;
    float score = 0.f;
    if (b < a.visible[token] / a.ratio) {
        float key[STEPS];
#pragma unroll
        for (int j = 0; j < STEPS; ++j) key[j] = a.keys[(size_t(b) * STEPS + j) * 32 + lane];
        for (int h = 0; h < a.heads; ++h) {
            const float* q = a.q + (size_t(token) * a.heads + h) * STEPS * 32 + lane;
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < STEPS; ++j) sum = fmaf(q[32 * j], key[j], sum);
            for (int s = 16; s; s /= 2) sum += __shfl_down_sync(ALL, sum, s);
            score += fmaxf(sum, 0.f);
        }
    } else {
        score = -INFINITY;
    }
    if (lane == 0) a.scores[size_t(token) * a.blocks + b] = score;
}

constexpr int QUERIES = 128, KEYS = 64, PIECE = 32;  // rows of a tile, and the channels in shared memory at a time

// For many tokens: a block takes 128 queries, which are all HEADS of some tokens, and 64 keys. A thread takes 8 queries
// and 4 keys, whose products stay in its registers.
template <int HEADS>
__global__ void __launch_bounds__(256) k_score_many(const ScoreArgs a) {
    PDL_WAIT();
    constexpr int MINE = 8 / HEADS;  // tokens of a thread; a block has 16 times as many
    __shared__ float qs[QUERIES][PIECE + 1], ks[KEYS][PIECE + 1];
    const int tid = threadIdx.x, x = tid % 16, y = tid / 16, t0 = blockIdx.y * (16 * MINE) + y, b0 = blockIdx.x * KEYS;
    int whole[MINE];  // blocks that a token sees
#pragma unroll
    for (int i = 0; i < MINE; ++i) whole[i] = t0 + 16 * i < a.m ? a.visible[t0 + 16 * i] / a.ratio : 0;
    int most = 0;
#pragma unroll
    for (int i = 0; i < MINE; ++i) most = max(most, whole[i]);
    float sum[MINE][HEADS][4] = {};
    if (__syncthreads_or(b0 < most)) {
        const size_t q0 = size_t(blockIdx.y) * QUERIES;
        const int rows = min(size_t(QUERIES), size_t(a.m) * HEADS - q0), keys = min(KEYS, a.blocks - b0);
        for (int c0 = 0; c0 < a.dim; c0 += PIECE) {
            for (int i = tid; i < QUERIES * PIECE; i += 256) qs[i / PIECE][i % PIECE] = i / PIECE < rows ? a.q[(q0 + i / PIECE) * a.dim + c0 + i % PIECE] : 0.f;
            for (int i = tid; i < KEYS * PIECE; i += 256) ks[i / PIECE][i % PIECE] = i / PIECE < keys ? a.keys[size_t(b0 + i / PIECE) * a.dim + c0 + i % PIECE] : 0.f;
            __syncthreads();
#pragma unroll 4
            for (int c = 0; c < PIECE; ++c) {
                float key[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) key[j] = ks[x + 16 * j][c];
#pragma unroll
                for (int i = 0; i < MINE; ++i) {
#pragma unroll
                    for (int h = 0; h < HEADS; ++h) {
                        const float q = qs[(y + 16 * i) * HEADS + h][c];
#pragma unroll
                        for (int j = 0; j < 4; ++j) sum[i][h][j] = fmaf(q, key[j], sum[i][h][j]);
                    }
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < MINE; ++i) {
        const int t = t0 + 16 * i;
        if (t >= a.m) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + x + 16 * j;
            if (b >= a.blocks) continue;
            float score = 0.f;
#pragma unroll
            for (int h = 0; h < HEADS; ++h) score += fmaxf(sum[i][h][j], 0.f);
            a.scores[size_t(t) * a.blocks + b] = b < whole[i] ? score : -INFINITY;
        }
    }
}

// ---- select ----

struct SelectArgs {
    const float* scores;
    const int* visible;
    int* idx;
    int blocks, ratio, k;
    bool fill;
};

// One block a token. Four passes over 8-bit digits, the highest first, narrow the cut down to one score; a scan of
// what each thread's blocks contribute then says where in the list they go. STAGED: the scores of a token fit in shared memory.
template <bool STAGED>
__global__ void __launch_bounds__(256) k_select(const SelectArgs a) {
    PDL_WAIT();
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int hist[256];
    __shared__ unsigned cut_value;
    __shared__ int cut_need, last;
    extern __shared__ unsigned keys[];
    const int token = blockIdx.x, tid = threadIdx.x, n = a.visible[token];
    const int whole = n / a.ratio, tail = n % a.ratio, width = a.k + a.ratio - 1;
    int* out = a.idx + size_t(token) * width;
    if (n <= width) {
        for (int i = tid; i < width; i += 256) out[i] = i < n ? i : -1;
        return;
    }
    const int places = a.fill ? width - tail : a.k, part = places % a.ratio;
    const int listed = places / a.ratio + (part ? 1 : 0);  // blocks, the last in rank perhaps in part
    const float* row = a.scores + size_t(token) * a.blocks;
    const auto from_score = [&](int b) {  // orders like the scores, which are not negative
        const float s = row[b];
        return s > 0.f ? __float_as_uint(s) : 0u;
    };
    if constexpr (STAGED) {
        for (int b = tid; b < whole; b += 256) keys[b] = from_score(b);
    }
    const auto key = [&](int b) {
        if constexpr (STAGED) {
            return keys[b];
        } else {
            return from_score(b);
        }
    };
    unsigned prefix = 0, mask = 0;
    int need = listed;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int b = tid; b < whole; b += 256) {
            const unsigned x = key(b);
            if ((x & mask) == prefix) atomicAdd(&hist[x >> shift & 255], 1);
        }
        __syncthreads();
        // Thread 255 - d has digit d and learns how many keys have a higher one: exactly one digit holds the cut.
        const int d = 255 - tid, here = hist[d];
        int above;
        Scan(tmp).ExclusiveSum(here, above);
        if (above < need && (d == 0 || above + here >= need)) {
            cut_need = need - above;
            cut_value = prefix | unsigned(d) << shift;
        }
        __syncthreads();
        need = cut_need;
        prefix = cut_value;
        mask |= 255u << shift;
        __syncthreads();
    }
    // Listed are the keys above `prefix` and, of those equal to it, the first `need`; the last of them is the last in rank.
    const int per = (whole + 255) / 256, lo = min(tid * per, whole), hi = min(lo + per, whole);
    int ties = 0;
    for (int b = lo; b < hi; ++b) ties += key(b) == prefix;
    int first_tie;
    Scan(tmp).ExclusiveSum(ties, first_tie);
    __syncthreads();
    int positions = 0;
    int rank = first_tie;
    for (int b = lo; b < hi; ++b) {
        const unsigned x = key(b);
        if (x == prefix && rank++ == need - 1) last = b;
        positions += x > prefix || (x == prefix && rank <= need) ? a.ratio : 0;
    }
    __syncthreads();
    if (part && last >= lo && last < hi) positions += part - a.ratio;
    int at;
    Scan(tmp).ExclusiveSum(positions, at);
    rank = first_tie;
    for (int b = lo; b < hi; ++b) {
        const unsigned x = key(b);
        if (x == prefix) ++rank;
        if (!(x > prefix || (x == prefix && rank <= need))) continue;
        const int count = part && b == last ? part : a.ratio;
        for (int j = 0; j < count; ++j) out[at++] = b * a.ratio + j;
    }
    // The tail follows every complete block.
    for (int i = places + tid; i < width; i += 256) out[i] = i < places + tail ? whole * a.ratio + i - places : -1;
}

// ---- attend: three kernels ----

enum { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };

struct Cache {
    const void* data;
    const uint16_t* scales;
};

template <int TYPE>
__device__ __forceinline__ float load(const Cache& c, size_t i) {
    if constexpr (TYPE == F32) {
        return static_cast<const float*>(c.data)[i];
    } else if constexpr (TYPE == F16) {
        return __half2float(static_cast<const __half*>(c.data)[i]);
    } else if constexpr (TYPE == BF16) {
        return __uint_as_float(unsigned(static_cast<const uint16_t*>(c.data)[i]) << 16);
    } else {
        return __half2float(__ushort_as_half(c.scales[i / 32])) * float(static_cast<const int8_t*>(c.data)[i]);
    }
}

struct AttendArgs {
    const float* q;
    Cache keys, values;
    const int* idx;
    float *y, *weights;  // weights [m][heads][k]
    int m, k, heads, kv_heads, dim;
    int value_bytes;  // of one channel
    float scale;
};

constexpr int MAX_DIM = 320;
constexpr int SCORE_WARPS = 8;   // of a block
constexpr int SCORE_PLACES = 2;  // of the list that a warp takes one after another

// A warp takes one place of a list and all query heads that share the head of the cache, so that a key is read once for
// them. D: the channels of a head, 0 for any.
template <int TYPE, int D>
__global__ void __launch_bounds__(SCORE_WARPS * 32) k_scores(const AttendArgs a) {
    PDL_WAIT();
    extern __shared__ float qs[];
    const int dim = D ? D : a.dim, share = a.heads / a.kv_heads;
    const int token = blockIdx.y / a.kv_heads, kv = blockIdx.y % a.kv_heads, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const size_t head0 = size_t(token) * a.heads + kv * share;
    for (int i = threadIdx.x; i < share * dim; i += SCORE_WARPS * 32) qs[i] = a.q[head0 * dim + i];
    __syncthreads();
    for (int place = blockIdx.x * SCORE_WARPS + warp; place < a.k; place += gridDim.x * SCORE_WARPS) {
        float* out = a.weights + head0 * a.k + place;
        const int position = a.idx[size_t(token) * a.k + place];
        if (position < 0) {
            if (lane == 0)
                for (int h = 0; h < share; ++h) out[size_t(h) * a.k] = -INFINITY;
            continue;
        }
        const size_t row = (size_t(position) * a.kv_heads + kv) * dim;
        // Bring the value on its way to the L2 cache: the last kernel reads values one key after another.
        if (lane * 128 < dim * a.value_bytes)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(static_cast<const char*>(a.values.data) + row * a.value_bytes + lane * 128));
        constexpr int STEPS = (D ? D : MAX_DIM) / 32;
        float key[STEPS];
#pragma unroll
        for (int j = 0; j < STEPS; ++j) key[j] = D || lane + 32 * j < dim ? load<TYPE>(a.keys, row + lane + 32 * j) : 0.f;
        for (int h = 0; h < share; ++h) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < STEPS; ++j)
                if (D || lane + 32 * j < dim) sum = fmaf(qs[h * dim + lane + 32 * j], key[j], sum);
            for (int s = 16; s; s /= 2) sum += __shfl_down_sync(ALL, sum, s);
            if (lane == 0) out[size_t(h) * a.k] = sum * a.scale;
        }
    }
}

// A value of every thread of a block of 256, combined pairwise.
template <class F>
__device__ __forceinline__ float reduce(float x, float (&tmp)[256], F f) {
    const int i = threadIdx.x;
    tmp[i] = x;
    __syncthreads();
    for (int s = 128; s; s /= 2) {
        if (i < s) tmp[i] = f(tmp[i], tmp[i + s]);
        __syncthreads();
    }
    x = tmp[0];
    __syncthreads();
    return x;
}

// One block a query head of a token. Places without a position score -infinity and get weight 0.
__global__ void __launch_bounds__(256) k_softmax(const AttendArgs a) {
    PDL_WAIT();
    __shared__ float tmp[256];
    float* row = a.weights + size_t(blockIdx.x) * a.k;
    float top = -INFINITY, sum = 0.f;
    for (int i = threadIdx.x; i < a.k; i += 256) top = fmaxf(top, row[i]);
    top = reduce(top, tmp, [](float x, float y) { return fmaxf(x, y); });
    if (top == -INFINITY) top = 0.f;  // an empty list
    for (int i = threadIdx.x; i < a.k; i += 256) {
        const float w = expf(row[i] - top);
        row[i] = w;
        sum += w;
    }
    sum = reduce(sum, tmp, [](float x, float y) { return x + y; });
    const float inv = sum == 0.f ? 0.f : 1.f / sum;
    for (int i = threadIdx.x; i < a.k; i += 256) row[i] *= inv;
}

// How many places of a list are filled: list[0 .. k) ends in negative numbers.
__device__ __forceinline__ int filled(const int* list, int k) {
    int lo = 0, hi = k;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        list[mid] >= 0 ? lo = mid + 1 : hi = mid;
    }
    return lo;
}

constexpr int VALUE_THREADS = 128, VALUE_BATCH = 64;

// A thread sums one channel for HEADS query heads that share a head of the cache. The loads of one batch of keys are
// under way while the batch before it is summed.
template <int TYPE, int HEADS>
__global__ void __launch_bounds__(VALUE_THREADS) k_values(const AttendArgs a) {
    PDL_WAIT();
    extern __shared__ __align__(16) int shared[];
    int* list = shared;
    float* ws = reinterpret_cast<float*>(shared + a.k);
    const int parts = a.heads / HEADS, token = blockIdx.x / parts, h0 = blockIdx.x % parts * HEADS, kv = h0 / (a.heads / a.kv_heads);
    const int c = blockIdx.y * VALUE_THREADS + threadIdx.x;
    const size_t head0 = size_t(token) * a.heads + h0;
#pragma unroll 8
    for (int i = threadIdx.x; i < a.k; i += VALUE_THREADS) {
        const int position = a.idx[size_t(token) * a.k + i];
        list[i] = position < 0 ? -1 : position * a.kv_heads + kv;  // the row of the cache
#pragma unroll
        for (int h = 0; h < HEADS; ++h) ws[h * a.k + i] = a.weights[(head0 + h) * a.k + i];
    }
    __syncthreads();
    if (c >= a.dim) return;
    const int n = filled(list, a.k), full = n / VALUE_BATCH * VALUE_BATCH;
    const auto value = [&](int i) { return load<TYPE>(a.values, size_t(unsigned(list[i])) * unsigned(a.dim) + unsigned(c)); };
    float sum[HEADS];
#pragma unroll
    for (int h = 0; h < HEADS; ++h) sum[h] = 0.f;
    float now[VALUE_BATCH], next[VALUE_BATCH];
    if (full) {
#pragma unroll
        for (int j = 0; j < VALUE_BATCH; ++j) now[j] = value(j);
    }
    for (int i = 0; i < full; i += VALUE_BATCH) {
        if (i + VALUE_BATCH < full) {
#pragma unroll
            for (int j = 0; j < VALUE_BATCH; ++j) next[j] = value(i + VALUE_BATCH + j);
        }
        float part[HEADS] = {};  // one sum over thousands of keys would round too much
#pragma unroll
        for (int j = 0; j < VALUE_BATCH; ++j) {
#pragma unroll
            for (int h = 0; h < HEADS; ++h) part[h] = fmaf(ws[h * a.k + i + j], now[j], part[h]);
        }
#pragma unroll
        for (int h = 0; h < HEADS; ++h) sum[h] += part[h];
#pragma unroll
        for (int j = 0; j < VALUE_BATCH; ++j) now[j] = next[j];
    }
    for (int i = full; i < n; ++i) {
        const float v = value(i);
#pragma unroll
        for (int h = 0; h < HEADS; ++h) sum[h] = fmaf(ws[h * a.k + i], v, sum[h]);
    }
#pragma unroll
    for (int h = 0; h < HEADS; ++h) a.y[(head0 + h) * a.dim + c] = sum[h];
}

constexpr int COLUMNS = 64;  // channels of a block, one a thread
constexpr int CHUNK = 256;   // keys copied at a time; two chunks are in shared memory

// The same for one query head and values of 2 bytes, which come through shared memory: a chunk is copied there while the
// one before it is summed. Rows start at a multiple of 16 bytes and have a multiple of 64 channels.
__host__ __device__ constexpr size_t staged_bytes(int k) { return (size_t(k) * 2 + 3 & ~size_t(3)) * 4 + size_t(2) * CHUNK * COLUMNS * 2; }

template <int TYPE>
__global__ void __launch_bounds__(COLUMNS) k_values_staged(const AttendArgs a) {
    PDL_WAIT();
    extern __shared__ __align__(16) int shared[];
    int* list = shared;
    float* ws = reinterpret_cast<float*>(shared + a.k);
    uint16_t* buffer = reinterpret_cast<uint16_t*>(shared + (size_t(a.k) * 2 + 3 & ~size_t(3)));
    const size_t head = blockIdx.x;
    const int token = head / a.heads, kv = int(head % a.heads) / (a.heads / a.kv_heads), c0 = blockIdx.y * COLUMNS, tid = threadIdx.x;
#pragma unroll 8
    for (int i = tid; i < a.k; i += COLUMNS) {
        const int position = a.idx[size_t(token) * a.k + i];
        list[i] = position < 0 ? -1 : position * a.kv_heads + kv;  // the row of the cache
        ws[i] = a.weights[head * a.k + i];
    }
    __syncthreads();
    const int n = filled(list, a.k), chunks = (n + CHUNK - 1) / CHUNK;
    const uint16_t* values = static_cast<const uint16_t*>(a.values.data);
    const auto stage = [&](int chunk) {
        if (chunk < chunks) {
            constexpr int PIECES = COLUMNS / 8;  // of 16 bytes
            uint16_t* to = buffer + (chunk & 1) * CHUNK * COLUMNS;
            const int first = chunk * CHUNK, count = min(n - first, CHUNK);
            for (int i = tid; i < count * PIECES; i += COLUMNS) {
                const int j = i / PIECES, p = i % PIECES;
                copy16(to + j * COLUMNS + p * 8, values + size_t(list[first + j]) * a.dim + c0 + p * 8);
            }
        }
        commit();
    };
    const auto number = [](uint16_t x) { return TYPE == F16 ? __half2float(__ushort_as_half(x)) : __uint_as_float(unsigned(x) << 16); };
    float sum = 0.f;
    stage(0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        stage(chunk + 1);
        wait<1>();
        __syncthreads();
        const uint16_t* column = buffer + (chunk & 1) * CHUNK * COLUMNS + tid;
        const float* w = ws + chunk * CHUNK;
        const int count = min(n - chunk * CHUNK, CHUNK), eights = count & ~7;
        float part = 0.f;  // one sum over thousands of keys would round too much
        for (int j = 0; j < eights; j += 8) {  // loaded together, so that the chain of sums does not wait for each load
            float v[8], p[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = number(column[(j + i) * COLUMNS]);
                p[i] = w[j + i];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) part = fmaf(p[i], v[i], part);
        }
        for (int j = eights; j < count; ++j) part = fmaf(w[j], number(column[j * COLUMNS]), part);
        sum += part;
        __syncthreads();
    }
    a.y[head * a.dim + c0 + tid] = sum;
}

// ---- attend_f16 ----

struct F16Args {
    const float* q;
    const __half *keys, *values;
    const int* idx;
    float* y;
    int m, k, heads, kv_heads;
    float factor;  // scale * log2(e)
};

constexpr int ROWS = 16;  // query heads of a warp, and keys of a tile
constexpr int TILES = 2;  // of keys in shared memory, beside one of values

__device__ __forceinline__ void load_matrix(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)));
}
__device__ __forceinline__ void load_transposed(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)));
}
// c [16][8] += a [16][16] * b [16][8], float16 in, float32 out
__device__ __forceinline__ void multiply(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pair(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__host__ __device__ constexpr int stride_of(int dim) { return dim + 8; }  // of rows in shared memory: spreads them over its banks
__host__ __device__ constexpr size_t f16_bytes(int dim) { return size_t(TILES + 1) * ROWS * stride_of(dim) * sizeof(__half); }

// One warp for each token and up to 16 query heads that share a head of the cache. The queries and the sums stay in
// registers; the keys of the next tile are copied while this one is computed, its values while its keys are
// multiplied. A block is a single warp, so that many of them per multiprocessor keep many copies under way.
template <int D>
__global__ void __launch_bounds__(32) k_attend_f16(const F16Args a) {
    PDL_WAIT();
    constexpr int STRIDE = stride_of(D), TILE = ROWS * STRIDE;
    extern __shared__ __align__(128) unsigned char tiles[];
    __half *key_tiles = reinterpret_cast<__half*>(tiles), *value_tile = key_tiles + TILES * TILE;
    const int share = a.heads / a.kv_heads, parts = (share + ROWS - 1) / ROWS;
    const int token = blockIdx.x, kv = blockIdx.y / parts, part = blockIdx.y % parts, lane = threadIdx.x;
    const int heads = min(share - part * ROWS, ROWS);
    const size_t head0 = size_t(token) * a.heads + kv * share + part * ROWS;
    const int* list = a.idx + size_t(token) * a.k;
    // The positions of tile t, one a lane, twice over; places after the end repeat the tile's first. count: how many there are.
    const auto positions = [&](int t, int& count) {
        const int i = t * ROWS + (lane & (ROWS - 1)), p = i < a.k ? list[i] : -1;
        count = __popc(__ballot_sync(ALL, p >= 0)) / 2;
        const int first = __shfl_sync(ALL, p, 0);
        return p < 0 ? first : p;
    };
    const auto copy = [&](const __half* from, __half* to, int position) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int p = __shfl_sync(ALL, position, r);
            if (lane * 8 < D) copy16(to + r * STRIDE + lane * 8, from + (size_t(p) * a.kv_heads + kv) * D + lane * 8);
        }
    };
    __half* queries = key_tiles + TILE;  // until the second tile of keys takes the place
    for (int i = lane; i < ROWS * D; i += 32) {
        const int r = i / D, c = i % D;
        queries[r * STRIDE + c] = __float2half(r < heads ? a.q[(head0 + r) * D + c] * a.factor : 0.f);
    }
    int count, next_count = 0;
    int now = positions(0, count), next = 0;
    if (count == ROWS) next = positions(1, next_count);
    if (count) copy(a.keys, key_tiles, now);
    commit();
    if (count) copy(a.values, value_tile, now);
    commit();
    __syncwarp();
    uint32_t qr[D / 16][4];
#pragma unroll
    for (int c = 0; c < D / 16; ++c) load_matrix(qr[c], queries + (lane & 15) * STRIDE + c * 16 + (lane >> 4) * 8);
    __syncwarp();
    float o[D / 8][4];  // each lane has rows lane / 4 and lane / 4 + 8 of the 16, and two channels in 8
#pragma unroll
    for (int j = 0; j < D / 8; ++j) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[j][e] = 0.f;
    }
    float top[2] = {-INFINITY, -INFINITY}, total[2] = {0.f, 0.f};
    const int pair_at = 2 * (lane & 3), m8 = lane >> 3;
    for (int t = 0; count; ++t) {
        if (next_count) copy(a.keys, key_tiles + (t + 1 & 1) * TILE, next);
        commit();
        wait<2>();
        __syncwarp();
        const __half* keys = key_tiles + (t & 1) * TILE;
        float s[2][4] = {};
#pragma unroll
        for (int c = 0; c < D / 16; ++c) {
            uint32_t b[4];
            load_matrix(b, keys + ((m8 >> 1) * 8 + (lane & 7)) * STRIDE + c * 16 + (m8 & 1) * 8);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                // Not added up by the instruction itself: it cuts off what does not fit its sum, always towards zero,
                // and a large logit would lose several units of its last place.
                float part[4] = {};
                multiply(part, qr[c], b[2 * j], b[2 * j + 1]);
#pragma unroll
                for (int e = 0; e < 4; ++e) s[j][e] += part[e];
            }
        }
        float best[2] = {-INFINITY, -INFINITY}, shrink[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (j * 8 + pair_at + (e & 1) >= count) s[j][e] = -INFINITY;
                best[e >> 1] = fmaxf(best[e >> 1], s[j][e]);
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {  // a new maximum shrinks the sums so far
            best[h] = fmaxf(best[h], __shfl_xor_sync(ALL, best[h], 1));
            best[h] = fmaxf(best[h], __shfl_xor_sync(ALL, best[h], 2));
            const float higher = fmaxf(top[h], best[h]);
            shrink[h] = exp2f(top[h] - higher);
            top[h] = higher;
            total[h] *= shrink[h];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[j][e] = exp2f(s[j][e] - top[e >> 1]);
                total[e >> 1] += s[j][e];
            }
        }
        const uint32_t p[4] = {pair(s[0][0], s[0][1]), pair(s[0][2], s[0][3]), pair(s[1][0], s[1][1]), pair(s[1][2], s[1][3])};
        wait<1>();
        __syncwarp();
#pragma unroll
        for (int j = 0; j < D / 8; j += 2) {
            uint32_t b[4];
            load_transposed(b, value_tile + ((m8 & 1) * 8 + (lane & 7)) * STRIDE + j * 8 + (m8 >> 1) * 8);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                // As above: over a hundred tiles the loss would come to 1e-5.
                float tile[4] = {};
                multiply(tile, p, b[2 * i], b[2 * i + 1]);
#pragma unroll
                for (int e = 0; e < 4; ++e) o[j + i][e] = fmaf(o[j + i][e], shrink[e >> 1], tile[e]);
            }
        }
        __syncwarp();
        if (next_count) copy(a.values, value_tile, next);
        commit();
        count = next_count;
        next_count = 0;
        if (count == ROWS) next = positions(t + 2, next_count);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        total[h] += __shfl_xor_sync(ALL, total[h], 1);
        total[h] += __shfl_xor_sync(ALL, total[h], 2);
        const int r = (lane >> 2) + h * 8;
        if (r >= heads) continue;
        const float inv = total[h] > 0.f ? 1.f / total[h] : 0.f;
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) a.y[(head0 + r) * D + j * 8 + pair_at + e] = o[j][h * 2 + e] * inv;
        }
    }
}

// ---- launches ----

thread_local std::string g_error;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
int attribute(cudaDeviceAttr a) {
    int device = 0, v = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&v, a, device), "cudaDeviceGetAttribute");
    return v;
}

template <class Args>
void launch(void (*kernel)(Args), dim3 grid, int threads, size_t shared, const Args& a, cudaStream_t stream) {
    if (shared > 32 * 1024)  // beside a kernel's own shared memory this may pass the 48 KB that need no asking
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = attribute(cudaDevAttrComputeCapabilityMajor) >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, a), "launch");
}

template <class F>
int guard(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("qwen sparse attention: ") + e.what();
        return -1;
    }
}

using AttendKernel = void (*)(AttendArgs);

template <int TYPE>
AttendKernel scores_kernel(int dim) {
    return dim == 256 ? k_scores<TYPE, 256> : dim == 192 ? k_scores<TYPE, 192> : dim == 128 ? k_scores<TYPE, 128> : dim == 64 ? k_scores<TYPE, 64> : k_scores<TYPE, 0>;
}

template <class F>
auto with_type(int type, F&& f) {  // f(a type known to the compiler)
    switch (type) {
        case F32: return f(std::integral_constant<int, F32>{});
        case F16: return f(std::integral_constant<int, F16>{});
        case BF16: return f(std::integral_constant<int, BF16>{});
        case Q8_0: return f(std::integral_constant<int, Q8_0>{});
    }
    throw std::runtime_error("a cache is none of float32, float16, bfloat16 and Q8_0");
}

}  // namespace

extern "C" {

const char* qsa_cuda_error() { return g_error.c_str(); }

int qsa_cuda_score(const float* q, const float* keys, const int* visible, int m, int blocks, int ratio, int heads, int dim,
                   float* scores, cudaStream_t stream) {
    return guard([&] {
        require(m > 0 && blocks > 0 && ratio > 0 && heads > 0, "the sizes must be positive");
        require(dim % 32 == 0 && dim >= 32 && dim <= 256, "dim must be a multiple of 32 up to 256");
        if (m >= 8 && (heads == 1 || heads == 2 || heads == 4 || heads == 8)) {
            const auto kernel = heads == 1 ? k_score_many<1> : heads == 2 ? k_score_many<2> : heads == 4 ? k_score_many<4> : k_score_many<8>;
            const int tokens = QUERIES / heads, rows = (m + tokens - 1) / tokens;
            require(rows <= 65535, "too many tokens");
            launch(kernel, dim3((blocks + KEYS - 1) / KEYS, rows), 256, 0, ScoreArgs{q, keys, visible, scores, m, blocks, ratio, heads, dim}, stream);
            return;
        }
        void (*const kernels[])(ScoreArgs) = {k_score_few<1>, k_score_few<2>, k_score_few<3>, k_score_few<4>, k_score_few<5>, k_score_few<6>, k_score_few<7>, k_score_few<8>};
        for (int t0 = 0; t0 < m; t0 += 65535) {
            const ScoreArgs a = {q + size_t(t0) * heads * dim, keys, visible + t0, scores + size_t(t0) * blocks, m - t0 < 65535 ? m - t0 : 65535, blocks, ratio, heads, dim};
            launch(kernels[dim / 32 - 1], dim3((blocks + FEW_WARPS - 1) / FEW_WARPS, a.m), FEW_WARPS * 32, 0, a, stream);
        }
    });
}

int qsa_cuda_select(const float* scores, const int* visible, int m, int blocks, int ratio, int k, int fill, int* idx,
                    cudaStream_t stream) {
    return guard([&] {
        require(m > 0 && blocks > 0 && ratio > 0 && k >= ratio && k % ratio == 0, "k must be a multiple of ratio, and the sizes positive");
        const SelectArgs a = {scores, visible, idx, blocks, ratio, k, fill != 0};
        const size_t shared = size_t(blocks) * 4;
        const bool staged = shared + 4096 <= size_t(attribute(cudaDevAttrMaxSharedMemoryPerBlockOptin));
        if (staged)
            launch(k_select<true>, m, 256, shared, a, stream);
        else
            launch(k_select<false>, m, 256, 0, a, stream);
    });
}

size_t qsa_cuda_attend_scratch_bytes(int m, int heads, int k) { return size_t(m) * heads * k * 4; }

int qsa_cuda_attend(const float* q, const QsaCudaCache* keys, const QsaCudaCache* values, const int* idx, int m, int k,
                    int heads, int kv_heads, int dim, float scale, float* y, void* scratch, cudaStream_t stream) {
    return guard([&] {
        require(m > 0 && k > 0 && dim > 0 && kv_heads > 0 && heads > 0 && heads % kv_heads == 0, "heads must be a multiple of kv_heads, and the sizes positive");
        require(k <= 12000 && heads <= 64 && dim <= MAX_DIM, "at most 12,000 positions a token, 64 heads and 320 channels");
        require(dim % 32 == 0 || (keys->type != Q8_0 && values->type != Q8_0), "Q8_0 needs whole blocks of 32 channels");
        const int share = heads / kv_heads, bytes = values->type == F32 ? 4 : values->type == Q8_0 ? 1 : 2;
        const int most = 65535 / kv_heads;  // tokens that fit in one grid
        const auto score = with_type(keys->type, [&](auto t) { return scores_kernel<t.value>(dim); });
        const bool two_bytes = values->type == F16 || values->type == BF16, aligned = reinterpret_cast<uintptr_t>(values->data) % 16 == 0;
        const bool staged = two_bytes && aligned && dim % COLUMNS == 0 && staged_bytes(k) <= size_t(attribute(cudaDevAttrMaxSharedMemoryPerBlockOptin));
        const bool four = share % 4 == 0 && size_t(k) * 20 <= 48 * 1024;
        const auto value = with_type(values->type, [&](auto t) { return AttendKernel(four ? k_values<t.value, 4> : k_values<t.value, 1>); });
        for (int t0 = 0; t0 < m; t0 += most) {
            const int tokens = m - t0 < most ? m - t0 : most;
            const size_t queries = size_t(t0) * heads;
            const AttendArgs a = {q + queries * dim, {keys->data, keys->scales}, {values->data, values->scales}, idx + size_t(t0) * k, y + queries * dim,
                                  static_cast<float*>(scratch) + queries * k, tokens, k, heads, kv_heads, dim, bytes, scale};
            constexpr int places = SCORE_WARPS * SCORE_PLACES;
            launch(score, dim3((k + places - 1) / places, tokens * kv_heads), SCORE_WARPS * 32, size_t(share) * dim * 4, a, stream);
            launch(k_softmax, tokens * heads, 256, 0, a, stream);
            if (staged)
                launch(values->type == F16 ? k_values_staged<F16> : k_values_staged<BF16>, dim3(tokens * heads, dim / COLUMNS), COLUMNS, staged_bytes(k), a, stream);
            else
                launch(value, dim3(tokens * heads / (four ? 4 : 1), (dim + VALUE_THREADS - 1) / VALUE_THREADS), VALUE_THREADS, size_t(k) * (four ? 20 : 8), a, stream);
        }
    });
}

int qsa_cuda_attend_f16(const float* q, const uint16_t* keys, const uint16_t* values, const int* idx, int m, int k,
                        int heads, int kv_heads, int dim, float scale, float* y, cudaStream_t stream) {
    return guard([&] {
        require(m > 0 && k > 0 && kv_heads > 0 && heads > 0 && heads % kv_heads == 0, "heads must be a multiple of kv_heads, and the sizes positive");
        require(dim == 64 || dim == 128 || dim == 192 || dim == 256, "dim must be 64, 128, 192 or 256");
        require(reinterpret_cast<uintptr_t>(keys) % 16 == 0 && reinterpret_cast<uintptr_t>(values) % 16 == 0, "the cache must be aligned to 16 bytes");
        const int parts = (heads / kv_heads + ROWS - 1) / ROWS;
        require(kv_heads * parts <= 65535, "too many heads");
        const F16Args a = {q, reinterpret_cast<const __half*>(keys), reinterpret_cast<const __half*>(values), idx, y, m, k, heads, kv_heads, scale * 1.4426950408889634f};
        const auto kernel = dim == 64 ? k_attend_f16<64> : dim == 128 ? k_attend_f16<128> : dim == 192 ? k_attend_f16<192> : k_attend_f16<256>;
        launch(kernel, dim3(m, kv_heads * parts), 32, f16_bytes(dim), a, stream);
    });
}
}
