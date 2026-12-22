// See latent_attention_cuda.h.
//
// A block takes some queries (heads of a token; in `dense` also of several) and a run of the rows they
// read, a tile of rows at a time: logits, softmax, weighted sums. The sums stay in registers. The weights of
// a tile are relative to the largest logit so far, and when a tile raises that, the sums before it are
// scaled down. `combine` puts the runs of a query together in the same way.
//
// - `attend_mma`, for float16 and bfloat16 caches: 32 queries by 32 rows, both products on the tensor
//   cores. The queries stay in registers too, so shared memory has room for two tiles: while one is
//   multiplied, the rows of the next are on their way.
// - `attend_f32`, for a float32 cache: 16 queries by 16 rows, in float32.
#include "latent_attention_cuda.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits
// for that one's writes and then lets the next one in. On older cards both compile to a plain launch.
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

enum { FLOAT32, FLOAT16, BFLOAT16 };

constexpr int MAX_LATENT = 512, MAX_ROPE = 64;

struct Args {
    const float *ql, *qr;   // [queries][latent], [queries][rope]
    const void *c, *kr;     // [n][latent], [n][rope]
    const int* idx;         // [m][k], or null: rows 0, 1, ...
    int m, n, k, heads, latent, rope;
    int queries, splits;    // queries = m * heads
    float scale;
    float* y;               // [queries][latent]
    float *sum, *top, *weight;  // with several splits: [splits][queries][latent], [splits][queries] twice
};

__host__ __device__ constexpr int up(int v, int to) { return (v + to - 1) / to * to; }

// ---- What both kernels share ----

// The rows of a block: how many each of its queries reads, and the tiles it takes.
template <int QUERIES, int ROWS>
struct Span {
    const int* list;  // of rows, or null
    int seen;         // rows of the query that reads most
    int tile, end;    // of this split
    // The row read as the j-th; 0 if there is none in this split.
    __device__ __forceinline__ int row(int j) const { return j < min(seen, end * ROWS) ? list ? list[j] : j : 0; }
    __device__ __forceinline__ explicit Span(const Args& a) {
        const int first = blockIdx.x * QUERIES;
        if (a.idx) {
            // Blocks do not mix tokens. A list ends at the first negative entry.
            list = a.idx + size_t(blockIdx.y) * a.k;
            int lo = 0, hi = a.k;
            if (list[a.k - 1] >= 0) lo = hi;  // most lists are full
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (list[mid] >= 0) lo = mid + 1;
                else hi = mid;
            }
            seen = lo;
        } else {
            list = nullptr;
            seen = a.n - a.m + min(first + QUERIES - 1, a.queries - 1) / a.heads + 1;
        }
        const int tiles = (seen + ROWS - 1) / ROWS;
        tile = int((long long)tiles * int(blockIdx.z) / a.splits);
        end = int((long long)tiles * int(blockIdx.z + 1) / a.splits);
    }
};

// Query i of this block: its number among all, or -1.
template <int QUERIES>
__device__ __forceinline__ int query(const Args& a, int i) {
    const int h = blockIdx.x * QUERIES + i;
    if (a.idx) return h < a.heads ? int(blockIdx.y) * a.heads + h : -1;
    return h < a.queries ? h : -1;
}
// How many rows query q reads, if the one of its block that reads most reads `seen`.
__device__ __forceinline__ int seen_by(const Args& a, int seen, int q) { return a.idx ? seen : a.n - a.m + q / a.heads + 1; }

template <int QUERIES>
struct Softmax {
    float top[QUERIES], weight[QUERIES], factor[QUERIES];  // the largest logit, the sum of weights, what a tile does to sums before it
};

// For COUNT queries, WIDTH lanes with a row each: logits (-infinity: not read) -> weights relative to the
// largest so far. The queries go through side by side, so that the waiting overlaps.
template <int WIDTH, int COUNT, int QUERIES>
__device__ __forceinline__ void soften(Softmax<QUERIES>& s, const int (&query)[COUNT], float (&v)[COUNT]) {
    float top[COUNT], sum[COUNT];
#pragma unroll
    for (int i = 0; i < COUNT; ++i) top[i] = v[i];
#pragma unroll
    for (int o = WIDTH / 2; o; o /= 2)
#pragma unroll
        for (int i = 0; i < COUNT; ++i) top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], o));
#pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        top[i] = fmaxf(top[i], s.top[query[i]]);
        v[i] = v[i] == -INFINITY ? 0.f : expf(v[i] - top[i]);
        sum[i] = v[i];
    }
#pragma unroll
    for (int o = WIDTH / 2; o; o /= 2)
#pragma unroll
        for (int i = 0; i < COUNT; ++i) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], o);
    if (threadIdx.x % WIDTH == 0)
#pragma unroll
        for (int i = 0; i < COUNT; ++i) {
            const int q = query[i];
            const float old = s.top[q], f = old == top[i] ? 1.f : old == -INFINITY ? 0.f : expf(old - top[i]);
            s.factor[q] = f;
            s.weight[q] = s.weight[q] * f + sum[i];
        }
    __syncwarp();  // all lanes have read s.top
    if (threadIdx.x % WIDTH == 0)
#pragma unroll
        for (int i = 0; i < COUNT; ++i) s.top[query[i]] = top[i];
}

// Where a query's sums go, and what they are multiplied with first.
struct Sink {
    float* out;
    float by;
};
template <int QUERIES>
__device__ __forceinline__ Sink sink(const Args& a, const Softmax<QUERIES>& s, int i, float unit) {
    const int q = query<QUERIES>(a, i);
    if (q < 0) return {nullptr, 0.f};
    if (a.splits > 1) return {a.sum + (size_t(blockIdx.z) * a.queries + q) * a.latent, unit};
    return {a.y + size_t(q) * a.latent, s.weight[i] > 0.f ? unit / s.weight[i] : 0.f};
}
template <int QUERIES>
__device__ __forceinline__ void store_softmax(const Args& a, const Softmax<QUERIES>& s) {
    if (a.splits == 1 || threadIdx.x >= QUERIES) return;
    const int q = query<QUERIES>(a, threadIdx.x);
    if (q < 0) return;
    a.top[size_t(blockIdx.z) * a.queries + q] = s.top[threadIdx.x];
    a.weight[size_t(blockIdx.z) * a.queries + q] = s.weight[threadIdx.x];
}
template <int QUERIES>
__device__ __forceinline__ void clear_softmax(Softmax<QUERIES>& s) {
    if (threadIdx.x < QUERIES) s.top[threadIdx.x] = -INFINITY, s.weight[threadIdx.x] = 0.f, s.factor[threadIdx.x] = 1.f;
}

// ---- Tensor cores ----

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

// Four 8 x 8 matrices of 16-bit numbers; each lane brings the address of one row of 8.
__device__ __forceinline__ void load_matrix(uint32_t (&r)[4], const uint16_t* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(row)));
}
__device__ __forceinline__ void load_transposed(uint32_t (&r)[4], const uint16_t* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(row)));
}
// c [16][8] += a [16][16] . b [16][8]
template <int CACHE>
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (CACHE == FLOAT16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}
__device__ __forceinline__ void copy_start(uint16_t* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(shared_address(to)), "l"(from));
}

// v as a sum of 16-bit floats, largest first. Two float16 hold 22 bits and more of a value down to 2^-24, three
// bfloat16 all 24.
template <int CACHE>
constexpr int PIECES = CACHE == FLOAT16 ? 2 : 3;
template <int CACHE>
__device__ __forceinline__ void split(float v, uint16_t (&piece)[PIECES<CACHE>]) {
#pragma unroll
    for (int i = 0; i < PIECES<CACHE>; ++i) {
        if constexpr (CACHE == FLOAT16) {
            const __half h = __float2half_rn(v);
            piece[i] = __half_as_ushort(h);
            v -= __half2float(h);
        } else {
            const __nv_bfloat16 h = __float2bfloat16_rn(v);
            piece[i] = __bfloat16_as_ushort(h);
            v -= __bfloat162float(h);
        }
    }
}
// float16 has few exponents: a query is brought to a largest value of 2^14 to 2^15, and weights, at most 1, to 2^15.
template <int CACHE>
constexpr float WEIGHT_UNIT = CACHE == FLOAT16 ? 32768.f : 1.f;

namespace tensor {
constexpr int QUERIES = 32, ROWS = 32, THREADS = 256, WARPS = 8;
constexpr int STEPS = (MAX_LATENT + MAX_ROPE) / 16 / 4;  // of 16 columns, for the warps that take a quarter of the width

// Shared memory, for rows of `wide` values (latent and rope each filled up to 16). Rows of 16-bit
// numbers are 8 longer than they need to be: that spreads 8 neighbours over all banks.
template <int CACHE>
struct Layout {
    int pitch;
    size_t logits, weights, softmax, bytes;
    // A row of padding steers clear of bank conflicts; with three pieces there is no room for it at the logits.
    static constexpr int WEIGHT_PITCH = ROWS + 8, LOGIT_PITCH = CACHE == BFLOAT16 ? ROWS : ROWS + 8;
    __host__ __device__ explicit Layout(int wide) : pitch(wide + 8) {
        logits = size_t(2) * ROWS * pitch * 2;  // behind the rows of two tiles
        weights = logits + size_t(4) * QUERIES * LOGIT_PITCH * 4;
        softmax = weights + size_t(PIECES<CACHE>) * QUERIES * WEIGHT_PITCH * 2;
        bytes = softmax + sizeof(Softmax<QUERIES>) + QUERIES * 4;
    }
};

template <int CACHE>
__global__ void __launch_bounds__(THREADS, 1) attend_mma(Args a) {
    PDL_WAIT();
    constexpr int P = PIECES<CACHE>;
    extern __shared__ __align__(16) unsigned char shared[];
    const int L = up(a.latent, 16), wide = L + up(a.rope, 16);
    const Layout<CACHE> at(wide);
    const int pitch = at.pitch;
    uint16_t* const srows = reinterpret_cast<uint16_t*>(shared);              // [2][row][wide]
    float* const slogits = reinterpret_cast<float*>(shared + at.logits);      // [quarter of the width][query][row]
    uint16_t* const sweights = reinterpret_cast<uint16_t*>(shared + at.weights);  // [piece][query][row]
    Softmax<QUERIES>& soft = *reinterpret_cast<Softmax<QUERIES>*>(shared + at.softmax);
    float* const unit = reinterpret_cast<float*>(shared + at.softmax + sizeof(soft));  // [query]: of its logits

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const Span<QUERIES, ROWS> span(a);

    // For the logits a warp takes 16 queries, all rows of the tile and a quarter of the width: its part of
    // the queries, as mma.m16n8k16 wants it, 16 columns a step.
    const int half = warp & 1, quarter = warp >> 1, k0 = wide / 16 * quarter / 4, steps = wide / 16 * (quarter + 1) / 4 - k0;
    uint32_t queries[STEPS][P][4];
    {
        float v[STEPS][4][2];
        float most[2] = {0.f, 0.f};
        const int q[2] = {query<QUERIES>(a, half * 16 + lane / 4), query<QUERIES>(a, half * 16 + lane / 4 + 8)};
#pragma unroll
        for (int k = 0; k < STEPS; ++k)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = (k0 + k) * 16 + lane % 4 * 2 + (e >> 1) * 8, i = q[e & 1];  // of an even column and the next
                float2 x = make_float2(0.f, 0.f);
                if (k < steps && i >= 0) {
                    if (d < a.latent) x = *reinterpret_cast<const float2*>(a.ql + size_t(i) * a.latent + d);
                    else if (d >= L && d - L < a.rope) x = *reinterpret_cast<const float2*>(a.qr + size_t(i) * a.rope + (d - L));
                }
                v[k][e][0] = x.x, v[k][e][1] = x.y;
                most[e & 1] = fmaxf(most[e & 1], fmaxf(fabsf(x.x), fabsf(x.y)));
            }
        float by[2] = {1.f, 1.f};
        if constexpr (CACHE == FLOAT16) {
            // A power of two for each query, from its largest value; the four quarters agree on it in shared memory.
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float x = most[i];
#pragma unroll
                for (int o = 1; o < 4; o *= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
                if (lane % 4 == 0) slogits[quarter * QUERIES + half * 16 + lane / 4 + 8 * i] = x;
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float x = 0.f;
#pragma unroll
                for (int w = 0; w < 4; ++w) x = fmaxf(x, slogits[w * QUERIES + half * 16 + lane / 4 + 8 * i]);
                by[i] = x > 0.f ? scalbnf(1.f, max(-126, min(126, 14 - ilogbf(x)))) : 1.f;
            }
        }
        if (quarter == 0 && lane % 4 == 0) unit[half * 16 + lane / 4] = a.scale / by[0], unit[half * 16 + lane / 4 + 8] = a.scale / by[1];
#pragma unroll
        for (int k = 0; k < STEPS; ++k)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint16_t lo[P], hi[P];
                split<CACHE>(v[k][e][0] * by[e & 1], lo);
                split<CACHE>(v[k][e][1] * by[e & 1], hi);
#pragma unroll
                for (int p = 0; p < P; ++p) queries[k][p][e] = lo[p] | uint32_t(hi[p]) << 16;
            }
        clear_softmax(soft);
        // What the rows do not fill stays zero.
        for (int d = tid; d < ROWS * pitch; d += THREADS) reinterpret_cast<uint32_t*>(srows)[d] = 0;
    }
    __syncthreads();

    const uint16_t* const c = static_cast<const uint16_t*>(a.c);
    const uint16_t* const kr = static_cast<const uint16_t*>(a.kr);
    // Eight threads a row, 8 values each at a time. The row's number is asked for a tile ahead.
    int row = span.row(span.tile * ROWS + tid / 8);
    const auto start = [&](int tile) {
        const int i = tid / 8, j = tile * ROWS + i;
        uint16_t* to = srows + ((tile & 1) * ROWS + i) * pitch;
        const bool there = tile < span.end && j < span.seen;
        for (int d = tid % 8 * 8; d < wide; d += 64) {
            if (d < L ? d >= a.latent : d - L >= a.rope) continue;
            if (there) copy_start(to + d, d < L ? c + size_t(row) * a.latent + d : kr + size_t(row) * a.rope + (d - L));
            else *reinterpret_cast<uint4*>(to + d) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;");
        row = span.row(j + ROWS);
    };

    float sum[2][8][4];  // of queries 16 m .. by the warp's columns 8 n .., as mma.m16n8k16 lays them out
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) sum[m][n][e] = 0.f;

    const int row8 = lane % 8, matrix = lane / 8;  // the row of 8 whose address a lane gives to ldmatrix
    if (span.tile < span.end) start(span.tile);
    for (int tile = span.tile; tile < span.end; ++tile) {
        start(tile + 1);
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        const uint16_t* rows = srows + (tile & 1) * ROWS * pitch;
        {
            float acc[ROWS / 8][4];
#pragma unroll
            for (int n = 0; n < ROWS / 8; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
            const uint16_t* ra = rows + (row8 + (matrix >> 1) * 8) * pitch + (matrix & 1) * 8 + k0 * 16;
#pragma unroll
            for (int k = 0; k < STEPS; ++k) {
                if (k >= steps) break;
                uint32_t b[ROWS / 16][4];
#pragma unroll
                for (int n = 0; n < ROWS / 16; ++n) load_matrix(b[n], ra + n * 16 * pitch + k * 16);
#pragma unroll
                for (int p = 0; p < P; ++p)
#pragma unroll
                    for (int n = 0; n < ROWS / 8; ++n) mma<CACHE>(acc[n], queries[k][p], b[n / 2][n % 2 * 2], b[n / 2][n % 2 * 2 + 1]);
            }
#pragma unroll
            for (int n = 0; n < ROWS / 8; ++n)
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    *reinterpret_cast<float2*>(slogits + (quarter * QUERIES + half * 16 + lane / 4 + i * 8) * at.LOGIT_PITCH + n * 8 + lane % 4 * 2) =
                        make_float2(acc[n][2 * i], acc[n][2 * i + 1]);
        }
        __syncthreads();
        // Softmax: a warp takes 4 queries, a lane a row.
        {
            constexpr int EACH = QUERIES / WARPS, Q = QUERIES * Layout<CACHE>::LOGIT_PITCH;
            int mine[EACH];
            float w[EACH];
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
                mine[i] = warp * EACH + i;
                const int q = query<QUERIES>(a, mine[i]);
                const float* l = slogits + mine[i] * at.LOGIT_PITCH + lane;
                const bool reads = q >= 0 && tile * ROWS + lane < seen_by(a, span.seen, q);
                w[i] = reads ? ((l[0] + l[Q]) + (l[2 * Q] + l[3 * Q])) * unit[mine[i]] : -INFINITY;
            }
            soften<ROWS>(soft, mine, w);
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
                uint16_t piece[P];
                split<CACHE>(w[i] * WEIGHT_UNIT<CACHE>, piece);
#pragma unroll
                for (int p = 0; p < P; ++p) sweights[(p * QUERIES + mine[i]) * at.WEIGHT_PITCH + lane] = piece[p];
            }
        }
        __syncthreads();
        if (warp * 64 < L) {
            // Sums: a warp takes all queries and 64 columns.
            float f[4];
            bool same = true;
#pragma unroll
            for (int i = 0; i < 4; ++i) f[i] = soft.factor[lane / 4 + 8 * i], same = same && f[i] == 1.f;
            if (!same)
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int n = 0; n < 8; ++n)
#pragma unroll
                        for (int e = 0; e < 4; ++e) sum[m][n][e] *= f[m * 2 + (e >> 1)];
            const uint16_t* ra = rows + (row8 + (matrix & 1) * 8) * pitch + warp * 64 + (matrix >> 1) * 8;
            const uint16_t* wa = sweights + (row8 + (matrix & 1) * 8) * at.WEIGHT_PITCH + (matrix >> 1) * 8;
#pragma unroll
            for (int k = 0; k < ROWS; k += 16) {
                uint32_t b[4][4];
#pragma unroll
                for (int n = 0; n < 4; ++n) load_transposed(b[n], ra + k * pitch + n * 16);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    uint32_t w[P][4];
#pragma unroll
                    for (int p = 0; p < P; ++p) load_matrix(w[p], wa + (p * QUERIES + m * 16) * at.WEIGHT_PITCH + k);
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        // Added up apart first: a tensor core cuts off what does not fit beside a large sum.
                        float part[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                        for (int p = P - 1; p >= 0; --p) mma<CACHE>(part, w[p], b[n / 2][n % 2 * 2], b[n / 2][n % 2 * 2 + 1]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) sum[m][n][e] += part[e];
                    }
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;");
    store_softmax(a, soft);
    const float per_weight = 1.f / WEIGHT_UNIT<CACHE>;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const Sink to = sink(a, soft, lane / 4 + 8 * i, per_weight);
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int d = warp * 64 + n * 8 + lane % 4 * 2 + e;
                if (to.out && d < a.latent) to.out[d] = sum[i >> 1][n][(i & 1) * 2 + e] * to.by;
            }
    }
}

}  // namespace tensor

// ---- float32 ----

namespace plain {
constexpr int QUERIES = 16, ROWS = 16, THREADS = 256;
constexpr int LQ = 4, LR = 8, LC = 8;  // queries, rows and columns of one thread
constexpr int PITCH4 = 17;  // float4s from one group of 4 columns to the next: spreads them over the banks
constexpr int LOADS = (MAX_LATENT + MAX_ROPE) / 4 / 16;  // float4s of a row for each of 16 threads

struct Shared {
    float logits[QUERIES][ROWS];
    float4 weights[ROWS][QUERIES / 4];
    Softmax<QUERIES> soft;
};

// v summed over the lanes of a warp; the sum of element `lane` ends up in v[0]. Every step adds up two
// halves of the lanes and leaves each with half of the values.
template <int O>
__device__ __forceinline__ void add_lanes(float (&v)[32]) {
    const bool upper = threadIdx.x & O;
#pragma unroll
    for (int e = 0; e < O; ++e) {
        const float mine = upper ? v[O + e] : v[e], theirs = upper ? v[e] : v[O + e];
        v[e] = mine + __shfl_xor_sync(0xffffffffu, theirs, O);
    }
    if constexpr (O > 1) {
        add_lanes<O / 2>(v);
    }
}

__global__ void __launch_bounds__(THREADS, 1) attend_f32(Args a) {
    PDL_WAIT();
    extern __shared__ __align__(16) unsigned char shared[];
    const int l4 = a.latent / 4, wide4 = (a.latent + a.rope) / 4;
    Shared& s = *reinterpret_cast<Shared*>(shared);
    float4* const sq = reinterpret_cast<float4*>(shared + sizeof(Shared));  // [column / 4][query]
    float4* const sr = sq + wide4 * PITCH4;                                // [column / 4][row]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const Span<QUERIES, ROWS> span(a);

    {
        const int i = tid / 16, q = query<QUERIES>(a, i);
        const float4* ql = reinterpret_cast<const float4*>(a.ql + size_t(max(q, 0)) * a.latent);
        const float4* qr = reinterpret_cast<const float4*>(a.qr + size_t(max(q, 0)) * a.rope);
        for (int d = tid % 16; d < wide4; d += 16)
            sq[d * PITCH4 + i] = q < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : d < l4 ? ql[d] : qr[d - l4];
        clear_softmax(s.soft);
    }

    // Sixteen threads a row. While a tile is multiplied, the next is on its way to registers.
    const float4* const c = static_cast<const float4*>(a.c);
    const float4* const kr = static_cast<const float4*>(a.kr);
    float4 next[LOADS];
    int row = span.row(span.tile * ROWS + tid / 16);
    const auto load = [&](int tile) {
        const int j = tile * ROWS + tid / 16;
        const bool there = tile < span.end && j < span.seen;
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const int d = tid % 16 + i * 16;
            next[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (there && d < wide4) next[i] = d < l4 ? c[size_t(row) * l4 + d] : kr[size_t(row) * (wide4 - l4) + d - l4];
        }
        row = span.row(j + ROWS);
    };

    const int i0 = (warp >> 1) * LQ;
    float sum[LQ][LC];  // queries i0 .. by columns 8 (tid % 64) ..
#pragma unroll
    for (int i = 0; i < LQ; ++i)
#pragma unroll
        for (int d = 0; d < LC; ++d) sum[i][d] = 0.f;

    load(span.tile);
    for (int tile = span.tile; tile < span.end; ++tile) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i)
            if (tid % 16 + i * 16 < wide4) sr[(tid % 16 + i * 16) * PITCH4 + tid / 16] = next[i];
        load(tile + 1);
        __syncthreads();
        {
            // Logits: a warp takes 4 queries by 8 rows, a lane every 32nd group of 4 columns.
            const int j0 = (warp & 1) * LR;
            float v[LQ * LR];  // [query][row]
#pragma unroll
            for (int e = 0; e < LQ * LR; ++e) v[e] = 0.f;
            for (int d = lane; d < wide4; d += 32) {
                float4 r[LR];
#pragma unroll
                for (int j = 0; j < LR; ++j) r[j] = sr[d * PITCH4 + j0 + j];
#pragma unroll
                for (int i = 0; i < LQ; ++i) {
                    const float4 q = sq[d * PITCH4 + i0 + i];
#pragma unroll
                    for (int j = 0; j < LR; ++j)
                        v[i * LR + j] = fmaf(q.w, r[j].w, fmaf(q.z, r[j].z, fmaf(q.y, r[j].y, fmaf(q.x, r[j].x, v[i * LR + j]))));
                }
            }
            add_lanes<16>(v);
            s.logits[i0 + lane / LR][j0 + lane % LR] = v[0];
        }
        __syncthreads();
        // Softmax: 16 lanes a query, a lane a row.
        {
            const int row_of = tid % ROWS, mine[1] = {tid / ROWS};
            const int q = query<QUERIES>(a, mine[0]);
            const bool reads = q >= 0 && tile * ROWS + row_of < seen_by(a, span.seen, q);
            float w[1] = {reads ? s.logits[mine[0]][row_of] * a.scale : -INFINITY};
            soften<ROWS>(s.soft, mine, w);
            reinterpret_cast<float*>(s.weights[row_of])[mine[0]] = w[0];
        }
        __syncthreads();
        const int d4 = tid % 64 * 2;
        if (d4 < l4) {
#pragma unroll
            for (int i = 0; i < LQ; ++i) {
                const float f = s.soft.factor[i0 + i];
#pragma unroll
                for (int d = 0; d < LC; ++d) sum[i][d] *= f;
            }
#pragma unroll 8
            for (int j = 0; j < ROWS; ++j) {
                const float4 r0 = sr[d4 * PITCH4 + j], r1 = sr[(d4 + 1) * PITCH4 + j];
                const float r[LC] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
                const float4 w4 = s.weights[j][i0 / 4];
                const float w[LQ] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                for (int i = 0; i < LQ; ++i)
#pragma unroll
                    for (int d = 0; d < LC; ++d) sum[i][d] = fmaf(w[i], r[d], sum[i][d]);
            }
        }
        __syncthreads();
    }
    __syncthreads();
    store_softmax(a, s.soft);
    const int d0 = tid % 64 * LC;
#pragma unroll
    for (int i = 0; i < LQ; ++i) {
        const Sink to = sink(a, s.soft, i0 + i, 1.f);
#pragma unroll
        for (int d = 0; d < LC; ++d)
            if (to.out && d0 + d < a.latent) to.out[d0 + d] = sum[i][d] * to.by;
    }
}

}  // namespace plain

// ---- The splits of a query put together, a block a query ----

constexpr int MAX_SPLITS = 256;

__global__ void __launch_bounds__(MAX_SPLITS) combine(Args a) {
    PDL_WAIT();
    __shared__ float top[MAX_SPLITS], weight[MAX_SPLITS];
    const int q = blockIdx.x + blockIdx.y * gridDim.x, tid = threadIdx.x;
    if (q >= a.queries) return;
    const bool mine = tid < a.splits;
    float t = -INFINITY, w = 0.f;
    if (mine) t = a.top[size_t(tid) * a.queries + q], w = a.weight[size_t(tid) * a.queries + q];
    top[tid] = t;
    __syncthreads();
    float most = -INFINITY;
    for (int s = 0; s < a.splits; ++s) most = fmaxf(most, top[s]);
    __syncthreads();
    const float f = t == -INFINITY ? 0.f : expf(t - most);
    top[tid] = f;  // from here the factor of a split
    weight[tid] = f * w;
    __syncthreads();
    float all = 0.f;
    for (int s = 0; s < a.splits; ++s) all += weight[s];
    const float by = all > 0.f ? 1.f / all : 0.f;
    constexpr int AHEAD = 8;  // loads under way at once
    for (int d = tid * 2; d < a.latent; d += 2 * MAX_SPLITS) {
        const float* from = a.sum + size_t(q) * a.latent + d;
        float2 v = make_float2(0.f, 0.f);
        for (int s = 0; s < a.splits; s += AHEAD) {
            float2 x[AHEAD];
#pragma unroll
            for (int i = 0; i < AHEAD; ++i)
                x[i] = s + i < a.splits ? *reinterpret_cast<const float2*>(from + size_t(s + i) * a.queries * a.latent) : make_float2(0.f, 0.f);
#pragma unroll
            for (int i = 0; i < AHEAD; ++i)
                if (s + i < a.splits) v.x = fmaf(top[s + i], x[i].x, v.x), v.y = fmaf(top[s + i], x[i].y, v.y);
        }
        *reinterpret_cast<float2*>(a.y + size_t(q) * a.latent + d) = make_float2(v.x * by, v.y * by);
    }
}

// ---- Launching ----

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

void launch(void (*kernel)(Args), dim3 grid, int threads, size_t shared, const Args& a, cudaStream_t stream) {
    if (shared > 48 * 1024)  // a block gets more only if the kernel's attribute allows it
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

// Blocks of queries, and into how many runs their rows are split. A block fills a processor (SM), so what counts is
// how many times all processors are filled, and how long that takes: a run, and a start of a few tiles.
struct Plan {
    int x, y, splits;
};
Plan plan(int m, int rows, int heads, bool lists, int cache) {
    const int of = cache == FLOAT32 ? plain::QUERIES : tensor::QUERIES, tile = cache == FLOAT32 ? plain::ROWS : tensor::ROWS;
    Plan p = {up(lists ? heads : m * heads, of) / of, lists ? m : 1, 1};
    const int processors = attribute(cudaDevAttrMultiProcessorCount), tiles = up(rows, tile) / tile;
    constexpr double START = 2, JOIN = 0.02;  // in tiles: before a run's first, and to add one run of all queries
    double best = 1e300;
    for (int s = 1; s <= MAX_SPLITS && s <= tiles; ++s) {
        const double blocks = double(p.x) * p.y * s;
        const double waves = double((long long)((blocks + processors - 1) / processors));
        const double cost = waves * (double((tiles + s - 1) / s) + START) + (s > 1 ? 2 + JOIN * s * m * heads / 128 : 0);
        if (cost < best) best = cost, p.splits = s;
    }
    return p;
}

size_t scratch_bytes(const Plan& p, int m, int heads, int latent) {
    return p.splits > 1 ? size_t(p.splits) * m * heads * (latent + 2) * 4 : 16;
}

void check_shape(int m, int n, int k, int heads, int latent, int rope, int cache) {
    if (m < 1 || heads < 1 || (k ? k < 0 : n < m)) throw std::runtime_error("no tokens, heads or positions");
    if ((long long)m * heads > 1 << 20) throw std::runtime_error("at most 1,048,576 heads of all tokens");
    if (m > 65535) throw std::runtime_error("at most 65,535 tokens");
    if (latent < 8 || latent > MAX_LATENT || latent % 8) throw std::runtime_error("latent must be a multiple of 8 up to 512");
    if (rope < 0 || rope > MAX_ROPE || rope % 8) throw std::runtime_error("rope must be a multiple of 8 up to 64");
    if (cache < FLOAT32 || cache > BFLOAT16) throw std::runtime_error("cache is 0 (float32), 1 (float16) or 2 (bfloat16)");
}

int run(Args a, int cache, void* scratch, cudaStream_t stream) {
    try {
        check_shape(a.m, a.n, a.k, a.heads, a.latent, a.rope, cache);
        const Plan p = plan(a.m, a.idx ? a.k : a.n, a.heads, a.idx, cache);
        a.queries = a.m * a.heads;
        a.splits = p.splits;
        a.sum = static_cast<float*>(scratch);
        a.top = a.sum + size_t(p.splits) * a.queries * a.latent;
        a.weight = a.top + size_t(p.splits) * a.queries;
        const dim3 grid(p.x, p.y, p.splits);
        const int wide = up(a.latent, 16) + up(a.rope, 16);
        const auto tiles = cache == FLOAT16 ? tensor::attend_mma<FLOAT16> : tensor::attend_mma<BFLOAT16>;
        const size_t shared = cache == FLOAT32   ? sizeof(plain::Shared) + size_t(a.latent + a.rope) / 2 * plain::PITCH4 * 16
                              : cache == FLOAT16 ? tensor::Layout<FLOAT16>(wide).bytes
                                                 : tensor::Layout<BFLOAT16>(wide).bytes;
        launch(cache == FLOAT32 ? plain::attend_f32 : tiles, grid, cache == FLOAT32 ? plain::THREADS : tensor::THREADS, shared, a, stream);
        if (p.splits > 1) {
            const int x = a.queries < 32768 ? a.queries : 32768;
            launch(combine, dim3(x, (a.queries + x - 1) / x), MAX_SPLITS, 0, a, stream);
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {

const char* latent_attention_cuda_error() { return g_err.c_str(); }

size_t latent_attention_cuda_scratch_bytes(int m, int n, int k, int heads, int latent, int, int cache) {
    return scratch_bytes(plan(m, k ? k : n, heads, k, cache), m, heads, latent);
}

int latent_attention_cuda_dense(const float* ql, const float* qr, const void* c, const void* kr, int cache, int m, int n,
                                int heads, int latent, int rope, float scale, float* y, void* scratch, cudaStream_t stream) {
    Args a = {ql, qr, c, kr, nullptr, m, n, 0, heads, latent, rope};
    a.scale = scale;
    a.y = y;
    return run(a, cache, scratch, stream);
}

int latent_attention_cuda_indexed(const float* ql, const float* qr, const void* c, const void* kr, int cache, const int* idx,
                                  int m, int k, int heads, int latent, int rope, float scale, float* y, void* scratch,
                                  cudaStream_t stream) {
    Args a = {ql, qr, c, kr, idx, m, 0, k, heads, latent, rope};
    a.scale = scale;
    a.y = y;
    return run(a, cache, scratch, stream);
}
}
