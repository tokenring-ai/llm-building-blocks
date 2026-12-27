// See qsa_tcgen05.h.
//
// - `rows`: two warps take one token and up to 16 of its query heads and walk its list in tiles of 16 positions.
// - `join` and `tiles`: the lists of neighbouring tokens of a prompt are mostly the same. So a group of tokens, whose query heads fill
//   the 128 lanes of the tensor cores' own memory ("tensor memory", TMEM), reads the union of its lists once, in tiles of 64
//   positions. A mask of 16 bits a position says which tokens listed it; for the others its score is minus infinity.
//   A block of `tiles` is a pipeline:
//     2 warps    bring keys and values into shared memory, one each
//     1 thread   starts the products: scores = queries x keys, and sums = weights x values
//     16 warps   turn a tile's scores into weights, a row of 128 four threads, and add up the tiles' sums
//   Barriers in shared memory count what each step needs.
//
// Both compute with float16 pairs: a query, a weight and a Q8_0 number is the sum of two float16 numbers, about 23 bits. For the range that
// float16 lacks, a query head is brought near 2^8 by a power of two and the weights are multiplied by one. The softmax is a
// running one: a weight is relative to the largest score so far, and a new maximum shrinks what was added up before it.
// The tensor cores cut their sums off instead of rounding them, so that sums over tiles are kept in float32 outside.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "qsa_tcgen05.h"

#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

#define UNROLL _Pragma("unroll")

// Programmatic dependent launch: a kernel is let in while the one before it in the stream runs its last
// blocks. This waits for that one's writes and then lets the next one in.
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)

namespace {

constexpr int D = 256;  // channels of a head
constexpr int F16 = 1, Q8_0 = 8;
constexpr unsigned ALL = 0xffffffffu;
constexpr float WEIGHT_ONE = 16384.f;  // what `rows` stores a weight of 1 as

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

// 2^x, and 0 below 2^-126: exp2f would take several instructions to give subnormal numbers.
__device__ __forceinline__ float two_to(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Two numbers as two pairs: the nearest float16 numbers, and those nearest to what these leave.
__device__ __forceinline__ void split(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 f = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - f.x, b - f.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

// The power of two that brings a number into [2^8, 2^9), 1 for a zero.
__device__ __forceinline__ float to_256(float largest) {
    const int e = __float_as_int(largest) >> 23 & 255;
    return largest > 0.f ? __int_as_float(min(max(127 + 8 + 127 - e, 1), 254) << 23) : 1.f;
}

// Eight codes times a scale as two float16 pairs, exactly: 18 bits hold a code times a float16 number.
__device__ __forceinline__ void decode8(uint2 codes, float scale, uint4& hi, uint4& lo) {
    uint32_t h[4], l[4];
    UNROLL for (int i = 0; i < 4; ++i) {
        const int two = int((i < 2 ? codes.x : codes.y) >> (i & 1) * 16);
        split(float(two << 24 >> 24) * scale, float(two << 16 >> 24) * scale, h[i], l[i]);
    }
    hi = make_uint4(h[0], h[1], h[2], h[3]);
    lo = make_uint4(l[0], l[1], l[2], l[3]);
}
__device__ __forceinline__ uint2 codes8(const QsaTcgen05Cache& from, size_t row, int c) {
    return *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(from.data) + row * D + c);
}

// Eight channels from c on of head `row` of a cache, numbered over all positions, as two float16 pairs.
__device__ __forceinline__ void load8(const QsaTcgen05Cache& from, size_t row, int c, uint4& hi, uint4& lo) {
    if (from.type == F16) {
        hi = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(from.data) + row * D + c);
        lo = make_uint4(0, 0, 0, 0);
        return;
    }
    decode8(codes8(from, row, c), __half2float(reinterpret_cast<const __half*>(from.scales)[row * (D / 32) + c / 32]), hi, lo);
}

// How many places of a list are filled.
__device__ __forceinline__ int filled(const int* list, int k) {
    int lo = 0, hi = k;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (list[mid] >= 0) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

struct Args {
    QsaTcgen05Args a;
    float factor;  // scale * log2(e)
    // of the groups of tokens: [groups][stride] positions and masks, [groups] how many
    int tokens, stride;  // tokens of a group
    int* keys;
    uint16_t* masks;
    int* counts;
};

__device__ __forceinline__ void copy16(void* shared, const void* global) {  // asynchronously
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared_address(shared)), "l"(global) : "memory");
}

// ---- Each token by itself ----

constexpr int ROWS = 16;                  // query heads of a block, and places of a list in a tile
constexpr int WARPS = 2, SLICE = D / WARPS;  // a warp has 128 channels of the queries and of the sums, in registers
constexpr int LD = D + 8;                 // of rows in shared memory: spreads them over its banks
constexpr int TILE = ROWS * LD;

// SPLIT: some of the cache is Q8_0. A tile in shared memory is then a pair, first of keys and then of values. Otherwise there
// are two of keys and one of values.
template <bool SPLIT>
constexpr size_t rows_shared() { return size_t(SPLIT ? 2 : 3) * TILE * 2 + WARPS * ROWS * ROWS * 4; }

__device__ __forceinline__ void load_matrix(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)) : "memory");
}
__device__ __forceinline__ void load_transposed(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)) : "memory");
}
// c [16][8] += a [16][16] * b [16][8], float16 in, float32 out
__device__ __forceinline__ void multiply16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Grid (tokens, kv_heads * parts). The keys of the next tile are copied while this one is computed, its values while its keys
// are multiplied.
template <bool SPLIT>
__global__ void __launch_bounds__(WARPS * 32) rows(const Args args) {
    PDL_WAIT();
    const QsaTcgen05Args& a = args.a;
    constexpr int PIECES = SLICE / 8;  // of 16 bytes in a warp's part of a row, of which a lane copies one from two rows of a tile...
    constexpr int COPIES = ROWS * PIECES / 32;  // ...which makes this many a tile
    extern __shared__ __align__(1024) unsigned char raw[];
    __half *const tiles = reinterpret_cast<__half*>(raw), *const value_tile = tiles + 2 * TILE;
    float* const partial = reinterpret_cast<float*>(tiles + (SPLIT ? 2 : 3) * TILE);  // [WARPS][16][16] scores
    const int share = a.heads / a.kv_heads, parts = up(share, ROWS);
    const int t = blockIdx.x, kv = blockIdx.y / parts, part = blockIdx.y % parts, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int heads = min(share - part * ROWS, ROWS), c0 = warp * SLICE;
    const size_t head0 = size_t(t) * a.heads + kv * share + part * ROWS;
    const int* list = a.idx + size_t(t) * a.k;
    const int n = filled(list, a.k), count_tiles = up(n, ROWS);
    // of the 16 rows of a product a lane has two, and of its columns 2, 2 + 1, + 8 and + 9
    const int two = 2 * (lane & 3), rr[2] = {lane >> 2, (lane >> 2) + 8}, m8 = lane >> 3;

    // The position at place r of tile i; places past the end repeat the tile's first.
    const auto position = [&](int i, int r) {
        const int j = i * ROWS + r;
        return list[j < n ? j : i * ROWS];
    };
    const auto cache_row = [&](int p) { return size_t(p) * a.kv_heads + kv; };
    // `places`: lane l has the position of place l % 16 of the tile
    const auto copy = [&](const QsaTcgen05Cache& from, __half* to, int places) {
        const int c = c0 + lane % PIECES * 8;
        UNROLL for (int e = 0; e < COPIES; ++e) {
            const int r = e * (32 / PIECES) + lane / PIECES;
            copy16(to + r * LD + c, static_cast<const __half*>(from.data) + cache_row(__shfl_sync(ALL, places, r)) * D + c);
        }
    };
    const auto bring = [&](const QsaTcgen05Cache& from, int i) {
        __syncthreads();
        const int c = c0 + lane % PIECES * 8;
        UNROLL for (int e = 0; e < COPIES; ++e) {
            const int r = e * (32 / PIECES) + lane / PIECES;
            load8(from, cache_row(position(i, r)), c, *reinterpret_cast<uint4*>(tiles + r * LD + c), *reinterpret_cast<uint4*>(tiles + TILE + r * LD + c));
        }
        __syncthreads();
    };
    const auto commit = [] { asm volatile("cp.async.commit_group;" ::: "memory"); };

    float x[2][SLICE / 16][4];
    float largest[2] = {0.f, 0.f};
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int c = 0; c < SLICE / 16; ++c) {
            float2 v[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
            if (rr[i] < heads) {
                const float* q = a.q + (head0 + rr[i]) * D + c0 + c * 16 + two;
                v[0] = *reinterpret_cast<const float2*>(q), v[1] = *reinterpret_cast<const float2*>(q + 8);
            }
            UNROLL for (int e = 0; e < 2; ++e) {
                x[i][c][2 * e] = v[e].x, x[i][c][2 * e + 1] = v[e].y;
                largest[i] = fmaxf(largest[i], fmaxf(fabsf(v[e].x), fabsf(v[e].y)));
            }
        }
    UNROLL for (int i = 0; i < 2; ++i) partial[(warp * ROWS + rr[i]) * 4 + (lane & 3)] = largest[i];
    __syncthreads();
    uint32_t qh[SLICE / 16][4], ql[SLICE / 16][4];
    float back[2];
    UNROLL for (int i = 0; i < 2; ++i) {
        UNROLL for (int e = 0; e < 8; ++e) largest[i] = fmaxf(largest[i], partial[((e >> 2) * ROWS + rr[i]) * 4 + (e & 3)]);
        const float near = to_256(largest[i]);
        back[i] = args.factor / near;
        UNROLL for (int c = 0; c < SLICE / 16; ++c)
            UNROLL for (int e = 0; e < 2; ++e) split(x[i][c][2 * e] * near, x[i][c][2 * e + 1] * near, qh[c][2 * e + i], ql[c][2 * e + i]);
    }
    __syncthreads();

    if constexpr (!SPLIT) {
        const int places = n ? position(0, lane & 15) : 0;
        if (n) copy(a.keys, tiles, places);
        commit();
        if (n) copy(a.values, value_tile, places);
        commit();
    }
    float o[SLICE / 8][4];
    UNROLL for (int j = 0; j < SLICE / 8; ++j)
        UNROLL for (int e = 0; e < 4; ++e) o[j][e] = 0.f;
    float top[2] = {-INFINITY, -INFINITY}, total[2] = {0.f, 0.f};
    for (int i = 0; i < count_tiles; ++i) {
        const int count = min(n - i * ROWS, ROWS);
        const __half* keys = tiles;
        int next = 0;
        if constexpr (SPLIT) {
            bring(a.keys, i);
        } else {
            keys = tiles + (i & 1) * TILE;
            if (i + 1 < count_tiles) {
                next = position(i + 1, lane & 15);
                copy(a.keys, tiles + (i + 1 & 1) * TILE, next);
            }
            commit();
            asm volatile("cp.async.wait_group 2;" ::: "memory");
            __syncthreads();
        }
        float s[2][4] = {};
        UNROLL for (int c = 0; c < SLICE / 16; ++c) {
            uint32_t b[4], bl[4];
            const int at = ((m8 >> 1) * 8 + (lane & 7)) * LD + c0 + c * 16 + (m8 & 1) * 8;
            load_matrix(b, keys + at);
            if constexpr (SPLIT) {
                load_matrix(bl, tiles + TILE + at);
            }
            UNROLL for (int j = 0; j < 2; ++j) {
                float p[4] = {};  // the small products first
                multiply16(p, ql[c], b[2 * j], b[2 * j + 1]);
                if constexpr (SPLIT) {
                    multiply16(p, qh[c], bl[2 * j], bl[2 * j + 1]);
                }
                multiply16(p, qh[c], b[2 * j], b[2 * j + 1]);
                UNROLL for (int e = 0; e < 4; ++e) s[j][e] += p[e];
            }
        }
        const int at = rr[0] * ROWS + two;
        UNROLL for (int j = 0; j < 2; ++j)
            UNROLL for (int h = 0; h < 2; ++h)
                *reinterpret_cast<float2*>(partial + (warp * ROWS + h * 8) * ROWS + at + j * 8) = make_float2(s[j][2 * h], s[j][2 * h + 1]);
        __syncthreads();
        float best[2] = {-INFINITY, -INFINITY}, shrink[2];
        UNROLL for (int j = 0; j < 2; ++j)
            UNROLL for (int h = 0; h < 2; ++h) {
                const float2 u = *reinterpret_cast<const float2*>(partial + h * 8 * ROWS + at + j * 8);  // in the same order in both warps
                const float2 v = *reinterpret_cast<const float2*>(partial + (ROWS + h * 8) * ROWS + at + j * 8);
                s[j][2 * h] = j * 8 + two < count ? (u.x + v.x) * back[h] : -INFINITY;
                s[j][2 * h + 1] = j * 8 + two + 1 < count ? (u.y + v.y) * back[h] : -INFINITY;
                best[h] = fmaxf(best[h], fmaxf(s[j][2 * h], s[j][2 * h + 1]));
            }
        UNROLL for (int h = 0; h < 2; ++h) {
            best[h] = fmaxf(best[h], __shfl_xor_sync(ALL, best[h], 1));
            best[h] = fmaxf(best[h], __shfl_xor_sync(ALL, best[h], 2));
            const float higher = fmaxf(top[h], best[h]);
            shrink[h] = two_to(top[h] - higher);
            top[h] = higher;
            total[h] *= shrink[h];
        }
        uint32_t ph[4], pl[4];
        UNROLL for (int j = 0; j < 2; ++j)
            UNROLL for (int h = 0; h < 2; ++h) {
                const float u = two_to(s[j][2 * h] - top[h]) * WEIGHT_ONE, v = two_to(s[j][2 * h + 1] - top[h]) * WEIGHT_ONE;
                total[h] += u + v;
                split(u, v, ph[2 * j + h], pl[2 * j + h]);
            }
        const __half* values = value_tile;
        if constexpr (SPLIT) {
            values = tiles;
            bring(a.values, i);
        } else {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
        }
        UNROLL for (int j = 0; j < SLICE / 8; j += 2) {
            uint32_t b[4], bl[4];
            const int from = ((m8 & 1) * 8 + (lane & 7)) * LD + c0 + j * 8 + (m8 >> 1) * 8;
            load_transposed(b, values + from);
            if constexpr (SPLIT) {
                load_transposed(bl, tiles + TILE + from);
            }
            UNROLL for (int k = 0; k < 2; ++k) {
                float p[4] = {};
                multiply16(p, pl, b[2 * k], b[2 * k + 1]);
                if constexpr (SPLIT) {
                    multiply16(p, ph, bl[2 * k], bl[2 * k + 1]);
                }
                multiply16(p, ph, b[2 * k], b[2 * k + 1]);
                UNROLL for (int e = 0; e < 4; ++e) o[j + k][e] = fmaf(o[j + k][e], shrink[e >> 1], p[e]);
            }
        }
        if constexpr (!SPLIT) {
            __syncthreads();
            if (i + 1 < count_tiles) copy(a.values, value_tile, next);
            commit();
        }
    }
    UNROLL for (int i = 0; i < 2; ++i) {
        total[i] += __shfl_xor_sync(ALL, total[i], 1);
        total[i] += __shfl_xor_sync(ALL, total[i], 2);
        if (rr[i] >= heads) continue;
        const float inv = total[i] > 0.f ? 1.f / total[i] : 0.f;  // 0: an empty list
        float* to = a.y + (head0 + rr[i]) * D + c0 + two;
        UNROLL for (int j = 0; j < SLICE / 8; ++j) *reinterpret_cast<float2*>(to + j * 8) = make_float2(o[j][i * 2] * inv, o[j][i * 2 + 1] * inv);
    }
}

// ---- The union of a group's lists ----

constexpr int KEYS = 64;          // positions of a tile
constexpr int LANES = 128;        // query heads of a group, at most
constexpr int MOST_TOKENS = 16;   // of a group: bits of a mask
constexpr int WORDS = 1024;       // of a bitmap of positions: a piece of 32,768 positions of the text at a time

__host__ __device__ constexpr int group_tokens(int share) { return LANES / share < MOST_TOKENS ? LANES / share : MOST_TOKENS; }
__host__ __device__ constexpr size_t union_stride(int k, int tokens) { return size_t(up(k * tokens, KEYS)) * KEYS; }

// A block a group: a bitmap for each token, from which come the positions in ascending order and their masks.
__global__ void __launch_bounds__(256) join(const Args args) {
    PDL_WAIT();
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int from[MOST_TOKENS], to[MOST_TOKENS], count[MOST_TOKENS];  // places of the lists in this piece of the text
    extern __shared__ uint32_t bits[];                                          // [tokens][WORDS]
    const QsaTcgen05Args& a = args.a;
    const int tid = threadIdx.x, group = blockIdx.x, t0 = group * args.tokens, tokens = min(args.tokens, a.m - t0);
    const int* const lists = a.idx + size_t(t0) * a.k;
    int* const keys = args.keys + size_t(group) * args.stride;
    uint16_t* const masks = args.masks + size_t(group) * args.stride;
    if (tid < tokens) count[tid] = filled(lists + size_t(tid) * a.k, a.k), to[tid] = 0;
    __syncthreads();
    int total = 0;
    for (;;) {
        int first = INT_MAX;  // the next position on any list
        UNROLL for (int t = 0; t < MOST_TOKENS; ++t)
            if (t < tokens && to[t] < count[t]) first = min(first, lists[size_t(t) * a.k + to[t]]);
        if (first == INT_MAX) break;
        first &= ~31;
        __syncthreads();
        if (tid < tokens) {
            int lo = to[tid], hi = count[tid];
            from[tid] = lo;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (lists[size_t(tid) * a.k + mid] - first < WORDS * 32) lo = mid + 1;
                else hi = mid;
            }
            to[tid] = lo;
        }
        for (int i = tid; i < tokens * WORDS; i += 256) bits[i] = 0;
        __syncthreads();
        for (int t = 0; t < tokens; ++t) {
            const int* list = lists + size_t(t) * a.k;
            for (int i = from[t] + tid; i < to[t]; i += 256) {
                const int p = list[i] - first;
                atomicOr(&bits[t * WORDS + (p >> 5)], 1u << (p & 31));
            }
        }
        __syncthreads();
        constexpr int MINE = WORDS / 256;
        uint32_t any[MINE];
        int here = 0, at, all;
        UNROLL for (int i = 0; i < MINE; ++i) {
            any[i] = 0;
            for (int t = 0; t < tokens; ++t) any[i] |= bits[t * WORDS + tid * MINE + i];
            here += __popc(any[i]);
        }
        Scan(tmp).ExclusiveSum(here, at, all);
        at += total;
        UNROLL for (int i = 0; i < MINE; ++i)
            for (uint32_t u = any[i]; u; u &= u - 1, ++at) {
                const int bit = __ffs(u) - 1;
                uint32_t mask = 0;
                for (int t = 0; t < tokens; ++t) mask |= (bits[t * WORDS + tid * MINE + i] >> bit & 1u) << t;
                keys[at] = first + (tid * MINE + i) * 32 + bit;
                masks[at] = uint16_t(mask);
            }
        total += all;
        __syncthreads();
    }
    for (int i = total + tid; i < up(total, KEYS) * KEYS; i += 256) masks[i] = 0;  // the end of the last tile
    if (tid == 0) args.counts[group] = total;
}

// ---- Instructions of the 5th generation ----

__device__ __forceinline__ void bar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(shared_address(bar)) : "memory");
}
// An arrival once the copies this thread has started are done.
__device__ __forceinline__ void bar_arrive_after_copies(uint64_t* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(shared_address(bar)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile("{\n"
                 ".reg .pred P1;\n"
                 "LAB_WAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@!P1 bra LAB_WAIT_%=;\n"
                 "}" ::"r"(shared_address(bar)), "r"(phase) : "memory");
}
// Before and after a synchronisation of threads that both use tensor memory.
__device__ __forceinline__ void tmem_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tmem_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// What this thread wrote to shared memory becomes visible to the tensor cores.
__device__ __forceinline__ void shared_to_products() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

constexpr uint32_t COLUMNS = 512;  // of tensor memory: all
// By a whole warp. The address comes back in shared memory.
__device__ __forceinline__ void tmem_alloc(uint32_t* address) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(shared_address(address)), "r"(COLUMNS) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_free(uint32_t address) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(address), "r"(COLUMNS) : "memory");
}
// Neighbouring columns of a thread's own lane.
__device__ __forceinline__ void tmem_load(uint32_t address, float (&r)[8]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
                 : "r"(address) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_load(uint32_t address, float (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]), "=f"(r[8]), "=f"(r[9]),
                   "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
                 : "r"(address) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_store(uint32_t address, const uint32_t (&r)[8]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(address), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]),
                 "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]) : "memory");
}
__device__ __forceinline__ void tmem_store(uint32_t address, const uint32_t (&r)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(address), "r"(r[0]),
                 "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]),
                 "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]) : "memory");
}

// Descriptors, bit by bit as in the manual's tables 49 and 51. Strides in bytes.
constexpr uint64_t SWIZZLE_128 = uint64_t(2) << 61;  // in rows of 128 bytes, 16-byte piece i of row r is stored in place i ^ r % 8
__device__ __forceinline__ uint64_t matrix(const void* shared, uint32_t leading, uint32_t stride, uint64_t swizzle = 0) {
    return uint64_t(shared_address(shared) >> 4) | uint64_t(leading >> 4) << 16 | uint64_t(stride >> 4) << 32 | uint64_t(1) << 46 | swizzle;
}
// 128 lanes by n columns, float16 x float16 to float32, 16 inner values. by_columns: the second matrix has neighbours of n side by side.
__host__ __device__ constexpr uint32_t product(int n, bool by_columns) {
    return 1u << 4 | uint32_t(by_columns) << 16 | uint32_t(n >> 3) << 17 | uint32_t(LANES >> 4) << 24;
}
__device__ __forceinline__ void multiply(uint32_t sums, uint64_t a, uint64_t b, uint32_t kind, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
                 "}" ::"r"(sums), "l"(a), "l"(b), "r"(kind), "r"(more) : "memory");
}
__device__ __forceinline__ void multiply_from_tmem(uint32_t sums, uint32_t a, uint64_t b, uint32_t kind, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n"
                 "}" ::"r"(sums), "r"(a), "l"(b), "r"(kind), "r"(more) : "memory");
}
// `bar` gets an arrival when all products this thread has started are done.
__device__ __forceinline__ void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(shared_address(bar)) : "memory");
}

// ---- The tiles of a union ----

constexpr int WEIGHERS = 512;  // threads
constexpr float UNIT = 256.f;  // what `tiles` stores a weight of 1 as
constexpr float ROOM = 7.f;    // so a score may be this much above what the weights are relative to: 2^15 fits float16

// Columns of tensor memory.
constexpr uint32_t SCORES = 0;      // two tiles of 64
constexpr uint32_t QUERIES = 128;   // the high halves, two to a column
constexpr uint32_t SUMS = 256;      // one tile's

// Matrices of queries and weights: 8 rows by 8 columns in 128 bytes, `wide` columns before the next 8 rows. In bytes:
__device__ __forceinline__ int place(int row, int c, int wide) { return ((row >> 3) * (wide >> 3) + (c >> 3) << 7) + ((row & 7) << 4) + ((c & 7) << 1); }

// A tile of keys or values: blocks of 64 channels one after another, in each 64 rows of 128 bytes with 8 pieces, swizzled. In bytes:
__device__ __forceinline__ int tile_place(int block, int row, int piece) { return block * (KEYS * 128) + row * 128 + ((piece ^ (row & 7)) << 4); }

// Fills the 227 KiB of shared memory a block of Thor may have. There is room for two tiles of a float16 cache, or for one of
// Q8_0, which is a pair.
// - float16: loaders have the hardware copy a tile while the other one is computed. Keys and values each have their loaders, as the room
//   for a tile's keys is free again long before that for its values.
// - Q8_0: decoding is work for many threads, so the weighers do it: the next tile's keys once this one's scores are there, a tile's values
//   once the last one's sums are. They ask for the codes one step earlier, so as not to wait for them.
template <bool CODES>
struct alignas(1024) Shared {
    static constexpr int LOADERS = CODES ? 0 : 64, THREADS = WEIGHERS + LOADERS + 32;
    static constexpr int TOGETHER = CODES ? 2 : 1;  // tiles whose sums are added up in tensor memory
    static constexpr int BROUGHT = CODES ? 1 : 2;  // tiles of keys
    __half keys[2][KEYS * D], values[2][KEYS * D];  // of the two tiles, or the halves of the pair
    __half queries_low[LANES * D], weights[LANES * KEYS], weights_low[LANES * KEYS];
    uint16_t masks[4][KEYS];  // four, as they come with the keys and are needed for longer
    float quarter[4][LANES];  // what the four threads of a lane tell each other
    uint64_t brought[BROUGHT], values_here[2], keys_used[2], values_used[2], scored[2], weighed, summed;
    uint32_t tmem;
};

// Grid (groups, kv_heads).
template <bool CODES>
__global__ void __launch_bounds__(Shared<CODES>::THREADS, 1) tiles(const Args args) {
    PDL_WAIT();
    extern __shared__ __align__(1024) unsigned char raw[];
    using S = Shared<CODES>;
    constexpr int TOGETHER = S::TOGETHER, LOADERS = S::LOADERS, BROUGHT = S::BROUGHT;
    S& s = *reinterpret_cast<S*>(raw);
    const QsaTcgen05Args& a = args.a;
    const int group = blockIdx.x, kv = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int share = a.heads / a.kv_heads, t0 = group * args.tokens, tokens = min(args.tokens, a.m - t0);
    const int count = args.counts[group], steps = up(count, KEYS);
    const int* const positions = args.keys + size_t(group) * args.stride;
    const uint16_t* const masks = args.masks + size_t(group) * args.stride;

    if (warp == 0) tmem_alloc(&s.tmem);
    if (tid == 0) {
        UNROLL for (int i = 0; i < BROUGHT; ++i) bar_init(&s.brought[i], CODES ? WEIGHERS : LOADERS / 2);
        UNROLL for (int i = 0; i < 2; ++i) bar_init(&s.values_here[i], CODES ? 1 : LOADERS / 2), bar_init(&s.keys_used[i], 1), bar_init(&s.values_used[i], 1), bar_init(&s.scored[i], 1);
        bar_init(&s.weighed, WEIGHERS), bar_init(&s.summed, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = s.tmem;

    // The cache's row of a place in the union; places past the end repeat the first.
    const auto cache_row = [&](int slot) { return size_t(positions[slot < count ? slot : 0]) * a.kv_heads + kv; };

    // A weigher has a lane, which is a token and one of its query heads, and a quarter of the lane's 256 channels and of a tile's 64 positions.
    const int row = tid & 127, token = row / share, part = warp >> 2;
    const bool live = token < tokens;
    const size_t head = size_t(t0 + token) * a.heads + kv * share + row % share;
    const uint32_t lanes = tmem + (uint32_t(warp & 3) * 32 << 16);
    const auto sync_lanes = [&] { asm volatile("bar.sync %0, 128;" ::"r"(2 + (warp & 3)) : "memory"); };  // the four warps of these lanes
    float back = 0.f;                                                                                      // from products to scores
    if (warp < WEIGHERS / 32) {
        const float* q = a.q + head * D + part * 64;
        float x[64], largest = 0.f;
        UNROLL for (int c = 0; c < 64; c += 4) {
            const float4 v = live ? *reinterpret_cast<const float4*>(q + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            x[c] = v.x, x[c + 1] = v.y, x[c + 2] = v.z, x[c + 3] = v.w;
            largest = fmaxf(largest, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        s.quarter[part][row] = largest;
        sync_lanes();
        const float near = to_256(fmaxf(fmaxf(s.quarter[0][row], s.quarter[1][row]), fmaxf(s.quarter[2][row], s.quarter[3][row])));
        back = args.factor / near;
        UNROLL for (int c = 0; c < 64; c += 32) {
            uint32_t hi[16], lo[16];
            UNROLL for (int e = 0; e < 16; ++e) split(x[c + 2 * e] * near, x[c + 2 * e + 1] * near, hi[e], lo[e]);
            tmem_store(lanes + QUERIES + (part * 64 + c) / 2, hi);
            UNROLL for (int e = 0; e < 16; e += 4)
                *reinterpret_cast<uint4*>(reinterpret_cast<char*>(s.queries_low) + place(row, part * 64 + c + 2 * e, D)) = make_uint4(lo[e], lo[e + 1], lo[e + 2], lo[e + 3]);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    shared_to_products();
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();

    if (warp >= WEIGHERS / 32 && warp < (WEIGHERS + LOADERS) / 32) {
        if constexpr (!CODES) {
            // Of a tile's pieces of 16 bytes (4 blocks of 64 channels, 64 rows, 8 pieces) a loader has one of each block of every fourth row.
            const int mine = tid & 31;
            const auto load = [&](const void* cache, __half (&tiles)[2][KEYS * D], uint64_t (&here)[2], uint64_t (&used)[2], bool keys) {
                for (int j = 0; j < steps; ++j) {
                    const int st = j & 1;
                    size_t from[KEYS / 4];
                    UNROLL for (int u = 0; u < KEYS / 4; ++u) from[u] = cache_row(j * KEYS + u * 4 + (mine >> 3));
                    if (j >= 2) bar_wait(&used[st], (j / 2 - 1) & 1);
                    UNROLL for (int block = 0; block < D / 64; ++block)
                        UNROLL for (int u = 0; u < KEYS / 4; ++u)
                            copy16(reinterpret_cast<char*>(tiles[st]) + tile_place(block, u * 4 + (mine >> 3), mine & 7), static_cast<const __half*>(cache) + from[u] * D + block * 64 + (mine & 7) * 8);
                    if (keys && mine < KEYS / 8) copy16(&s.masks[j & 3][mine * 8], masks + j * KEYS + mine * 8);
                    bar_arrive_after_copies(&here[st]);
                }
            };
            if (warp == WEIGHERS / 32) load(a.keys.data, s.keys, s.brought, s.keys_used, true);
            else load(a.values.data, s.values, s.values_here, s.values_used, false);
        }
    } else if (tid == WEIGHERS + LOADERS) {
        const uint32_t to_scores = product(KEYS, false), to_sums = product(D, true);
        const uint64_t ql = matrix(s.queries_low, 128, D / 8 * 128), w = matrix(s.weights, 128, KEYS / 8 * 128), wl = matrix(s.weights_low, 128, KEYS / 8 * 128);
        // the small products first: less is cut off a sum that is still small
        const auto score = [&](int j) {
            bar_wait(&s.brought[j % BROUGHT], j / BROUGHT & 1);
            tmem_after_sync();
            const uint64_t k = matrix(s.keys[j % BROUGHT], 16, 1024, SWIZZLE_128), kl = matrix(s.keys[1], 16, 1024, SWIZZLE_128);
            const uint32_t to = tmem + SCORES + (j & 1) * KEYS;
            const auto step = [](int c) { return (c >> 2) * (KEYS * 128 >> 4) + (c & 3) * 2; };  // 16 channels on, in units of 16 bytes
            UNROLL for (int c = 0; c < D / 16; ++c) multiply(to, ql + 16 * c, k + step(c), to_scores, c);
            if constexpr (CODES) {
                UNROLL for (int c = 0; c < D / 16; ++c) multiply_from_tmem(to, tmem + QUERIES + 8 * c, kl + step(c), to_scores, 1);
            }
            UNROLL for (int c = 0; c < D / 16; ++c) multiply_from_tmem(to, tmem + QUERIES + 8 * c, k + step(c), to_scores, 1);
            if constexpr (!CODES) commit(&s.keys_used[j & 1]);
            commit(&s.scored[j & 1]);
        };
        if (steps) score(0);
        for (int j = 0; j < steps; ++j) {
            if (j + 1 < steps) score(j + 1);
            if constexpr (!CODES) bar_wait(&s.values_here[j & 1], j >> 1 & 1);
            bar_wait(&s.weighed, j & 1);
            tmem_after_sync();
            const uint64_t v = matrix(s.values[j % BROUGHT], KEYS * 128, 1024, SWIZZLE_128), vl = matrix(s.values[1], KEYS * 128, 1024, SWIZZLE_128);
            const uint32_t to = tmem + SUMS;
            UNROLL for (int i = 0; i < KEYS / 16; ++i) multiply(to, wl + 16 * i, v + 128 * i, to_sums, j % TOGETHER + i);
            if constexpr (CODES) {
                UNROLL for (int i = 0; i < KEYS / 16; ++i) multiply(to, w + 16 * i, vl + 128 * i, to_sums, 1);
            }
            UNROLL for (int i = 0; i < KEYS / 16; ++i) multiply(to, w + 16 * i, v + 128 * i, to_sums, 1);
            if constexpr (!CODES) {
                commit(&s.values_used[j & 1]);
            }
            commit(&s.summed);
        }
    } else if (warp < WEIGHERS / 32) {
        const uint32_t bit = live ? 1u << token : 0u;
        // Weights are relative to 2^`top`, which is the largest score so far or up to ROOM below it. `sum` is relative to an older one
        // and to be multiplied by `shrink`.
        float top = -INFINITY, shrink = 1.f, total = 0.f, sum[64];
        UNROLL for (int c = 0; c < 64; ++c) sum[c] = 0.f;
        const uint32_t sums = lanes + SUMS + part * 64;
        const auto add = [&] {  // the sums in tensor memory
            UNROLL for (int c = 0; c < 64; c += 8) {
                float o[8];
                tmem_load(sums + c, o);
                UNROLL for (int e = 0; e < 8; ++e) sum[c + e] = fmaf(sum[c + e], shrink, o[e]);
            }
        };
        // Q8_0: a weigher decodes one piece of each block of one row of a tile.
        struct Codes {
            uint2 codes[D / 64];
            __half scale[D / 64];
        };
        const int r = tid >> 3 & (KEYS - 1), piece = tid & 7;
        const auto ask = [&](const QsaTcgen05Cache& from, int j, Codes& x) {
            if (!CODES || j >= steps) return;
            const size_t i = cache_row(j * KEYS + r);
            UNROLL for (int b = 0; b < D / 64; ++b) {
                x.codes[b] = codes8(from, i, b * 64 + piece * 8);
                x.scale[b] = reinterpret_cast<const __half*>(from.scales)[i * (D / 32) + b * 2 + (piece >> 2)];
            }
        };
        const auto decode = [&](const Codes& x, __half (&to)[2][KEYS * D]) {
            UNROLL for (int b = 0; b < D / 64; ++b) {
                const int at = tile_place(b, r, piece);
                decode8(x.codes[b], __half2float(x.scale[b]), *reinterpret_cast<uint4*>(reinterpret_cast<char*>(to[0]) + at), *reinterpret_cast<uint4*>(reinterpret_cast<char*>(to[1]) + at));
            }
        };
        const auto decode_keys = [&](const Codes& x, int j) {
            if (!CODES || j >= steps) return;
            decode(x, s.keys);
            if (tid < KEYS / 8) *reinterpret_cast<uint4*>(&s.masks[j & 3][tid * 8]) = *reinterpret_cast<const uint4*>(masks + j * KEYS + tid * 8);
            shared_to_products();
            bar_arrive(&s.brought[0]);
        };
        Codes next_keys, next_values;
        ask(a.keys, 0, next_keys);
        ask(a.values, 0, next_values);
        decode_keys(next_keys, 0);
        ask(a.keys, 1, next_keys);
        for (int j = 0; j < steps; ++j) {
            bar_wait(&s.scored[j & 1], j >> 1 & 1);
            tmem_after_sync();
            decode_keys(next_keys, j + 1);
            ask(a.keys, j + 2, next_keys);
            float x[16], best = -INFINITY;
            tmem_load(lanes + SCORES + (j & 1) * KEYS + part * 16, x);
            const uint32_t* mask = reinterpret_cast<const uint32_t*>(s.masks[j & 3] + part * 16);
            UNROLL for (int e = 0; e < 16; e += 2) {
                const uint32_t two = mask[e / 2];
                x[e] = two & bit ? x[e] * back : -INFINITY;
                x[e + 1] = two >> 16 & bit ? x[e + 1] * back : -INFINITY;
                best = fmaxf(best, fmaxf(x[e], x[e + 1]));
            }
            s.quarter[part][row] = best;
            sync_lanes();
            best = fmaxf(fmaxf(s.quarter[0][row], s.quarter[1][row]), fmaxf(s.quarter[2][row], s.quarter[3][row]));
            sync_lanes();
            const bool fresh = j % TOGETHER == 0;  // sums in tensor memory begin anew
            float less = 1.f;
            if (fresh ? best > top : best > top + ROOM) less = two_to(top - best), top = best;
            const float from = top > -INFINITY ? top : 0.f;  // nothing seen yet: the weights become zero
            uint32_t hi[8], lo[8];
            float here = 0.f;
            UNROLL for (int e = 0; e < 8; ++e) {
                const float u = two_to(x[2 * e] - from) * UNIT, v = two_to(x[2 * e + 1] - from) * UNIT;
                here += u + v;
                split(u, v, hi[e], lo[e]);
            }
            total = fmaf(total, less, here);
            if (j) bar_wait(&s.summed, (j - 1) & 1);
            tmem_after_sync();
            if (fresh) {
                if (j) add();
                shrink = less;
            } else if (shrink *= less; __any_sync(ALL, less != 1.f)) {
                UNROLL for (int c = 0; c < 64; c += 8) {
                    float o[8];
                    uint32_t u[8];
                    tmem_load(sums + c, o);
                    UNROLL for (int e = 0; e < 8; ++e) u[e] = __float_as_uint(o[e] * less);
                    tmem_store(sums + c, u);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            }
            if constexpr (CODES) {
                decode(next_values, s.values);
                ask(a.values, j + 1, next_values);
            }
            UNROLL for (int e = 0; e < 8; e += 4) {
                const int to = place(row, part * 16 + 2 * e, KEYS);
                *reinterpret_cast<uint4*>(reinterpret_cast<char*>(s.weights) + to) = make_uint4(hi[e], hi[e + 1], hi[e + 2], hi[e + 3]);
                *reinterpret_cast<uint4*>(reinterpret_cast<char*>(s.weights_low) + to) = make_uint4(lo[e], lo[e + 1], lo[e + 2], lo[e + 3]);
            }
            shared_to_products();
            tmem_before_sync();
            bar_arrive(&s.weighed);
        }
        s.quarter[part][row] = total;
        sync_lanes();
        total = s.quarter[0][row] + s.quarter[1][row] + s.quarter[2][row] + s.quarter[3][row];
        if (steps) {
            bar_wait(&s.summed, (steps - 1) & 1);
            tmem_after_sync();
            add();
        }
        const float inv = total > 0.f ? 1.f / total : 0.f;  // 0: an empty list
        if (live)
            UNROLL for (int c = 0; c < 64; c += 4)
                *reinterpret_cast<float4*>(a.y + head * D + part * 64 + c) = make_float4(sum[c] * inv, sum[c + 1] * inv, sum[c + 2] * inv, sum[c + 3] * inv);
    }

    tmem_before_sync();
    __syncthreads();
    if (warp == 0) {
        tmem_after_sync();
        tmem_free(tmem);
    }
}

// ---- Launching ----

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

void launch(void (*kernel)(Args), dim3 grid, int threads, size_t shared, const Args& a, cudaStream_t stream) {
    if (shared > 32 << 10) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    check(cudaLaunchKernelEx(&cfg, kernel, a), "launch");
}

template <class F>
int guard(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("sparse attention on tcgen05: ") + e.what();
        return -1;
    }
}

bool union_fits(int heads, int kv_heads) {
    const int share = heads / kv_heads;
    return share >= LANES / MOST_TOKENS && share <= LANES;
}

void check_args(const QsaTcgen05Args& a) {
    require(a.m > 0 && a.k > 0 && a.kv_heads > 0 && a.heads > 0 && a.heads % a.kv_heads == 0, "heads must be a multiple of kv_heads, and the sizes positive");
    for (const QsaTcgen05Cache* c : {&a.keys, &a.values}) {
        require(c->type == F16 || c->type == Q8_0, "a cache of float16 or Q8_0 only");
        require(reinterpret_cast<uintptr_t>(c->data) % (c->type == F16 ? 16 : 8) == 0, "the cache must be aligned to 16 bytes, or 8 for codes");
    }
    require(reinterpret_cast<uintptr_t>(a.q) % 16 == 0 && reinterpret_cast<uintptr_t>(a.y) % 16 == 0, "q and y must be aligned to 16 bytes");
}

}  // namespace

extern "C" {
const char* qsa_tcgen05_error() { return g_error.c_str(); }

bool qsa_tcgen05_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, tiles<false>) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

size_t qsa_tcgen05_union_scratch_bytes(int m, int k, int heads, int kv_heads) {
    if (m < 1 || k < 1 || heads < 1 || kv_heads < 1 || heads % kv_heads || !union_fits(heads, kv_heads)) return 0;
    const int tokens = group_tokens(heads / kv_heads);
    const size_t groups = up(m, tokens);
    return groups * (union_stride(k, tokens) * 6 + 16);
}

int qsa_tcgen05_attend_union(const QsaTcgen05Args* a, void* scratch, cudaStream_t stream) {
    return guard([&] {
        check_args(*a);
        require(a->keys.type == a->values.type, "keys and values of one type");
        require(union_fits(a->heads, a->kv_heads), "8 to 128 query heads to a head of the cache");
        require(reinterpret_cast<uintptr_t>(scratch) % 16 == 0, "scratch must be aligned to 16 bytes");
        Args g = {*a, a->scale * 1.4426950408889634f};
        g.tokens = group_tokens(a->heads / a->kv_heads);
        const int groups = up(a->m, g.tokens);
        require(groups <= 65535 && a->kv_heads <= 65535, "too many tokens or heads");
        g.stride = int(union_stride(a->k, g.tokens));
        g.masks = static_cast<uint16_t*>(scratch);
        g.keys = reinterpret_cast<int*>(g.masks + size_t(groups) * g.stride);
        g.counts = g.keys + size_t(groups) * g.stride;
        launch(join, groups, 256, size_t(g.tokens) * WORDS * 4, g, stream);
        if (a->keys.type == Q8_0) launch(tiles<true>, dim3(groups, a->kv_heads), Shared<true>::THREADS, sizeof(Shared<true>), g, stream);
        else launch(tiles<false>, dim3(groups, a->kv_heads), Shared<false>::THREADS, sizeof(Shared<false>), g, stream);
    });
}

int qsa_tcgen05_attend_rows(const QsaTcgen05Args* a, cudaStream_t stream) {
    return guard([&] {
        check_args(*a);
        const int blocks = a->kv_heads * up(a->heads / a->kv_heads, ROWS);
        require(blocks <= 65535, "too many heads");
        const Args g = {*a, a->scale * 1.4426950408889634f};
        const bool split = a->keys.type != F16 || a->values.type != F16;
        launch(split ? rows<true> : rows<false>, dim3(a->m, blocks), WARPS * 32, split ? rows_shared<true>() : rows_shared<false>(), g, stream);
    });
}

// Up to 39 tokens `rows` fills the GPU without queueing blocks, and is as fast or faster unless the lists are nearly the same.
static bool takes_union(int m, int heads, int kv_heads) { return m >= 40 && union_fits(heads, kv_heads); }

size_t qsa_tcgen05_scratch_bytes(int m, int k, int heads, int kv_heads) {
    return kv_heads > 0 && takes_union(m, heads, kv_heads) ? qsa_tcgen05_union_scratch_bytes(m, k, heads, kv_heads) : 0;
}
int qsa_tcgen05_attend(const QsaTcgen05Args* a, void* scratch, cudaStream_t stream) {
    if (a->kv_heads > 0 && a->keys.type == a->values.type && takes_union(a->m, a->heads, a->kv_heads)) return qsa_tcgen05_attend_union(a, scratch, stream);
    return qsa_tcgen05_attend_rows(a, stream);
}
}
