// See kv_attention_tcgen05.h.
//
// The queries that use one head of the cache are taken 128 at a time, neighbouring tokens together: as many as the tensor cores'
// own memory ("tensor memory", TMEM) has lanes. A block walks once over the positions that any of its queries sees, in
// tiles of 64 or 128, as a pipeline:
//     2 threads  have the copy engine bring tiles of keys and of values into shared memory, if both are float16
//     1 thread   starts the products: scores = queries x keys, and sums = weights x values
//     16 warps   turn a tile's scores into weights, a row of 128 four threads, and add up the tiles' sums. They also bring
//                the keys and values of other types, which must be decoded
// Barriers in shared memory count what each step needs.
//
// A query, a weight and a Q8_0 number is the sum of two float16 numbers, about 23 bits, so that nothing is rounded to float16
// alone. For the range that float16 lacks, a query is brought near 2^8 by a power of two, and a weight of 1 is stored as 2^8.
// The softmax is a running one: a weight is relative to the largest score so far, or to one not far below it, and a new
// maximum shrinks what was added up before it. The tensor cores cut their sums off instead of rounding them, so that only
// one or two tiles are added up in tensor memory, and those sums in float32 outside.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "kv_attention_tcgen05.h"

#include <algorithm>
#include <cuda.h>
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

enum { F16 = KV_TCGEN05_F16, Q8_0 = KV_TCGEN05_Q8_0, BF16 = KV_TCGEN05_BF16 };
constexpr int LANES = 128;             // queries of a block
constexpr int WEIGHERS = 512;          // threads
constexpr float WEIGHT_ONE = 256.f;    // what a weight of 1 is stored as
constexpr float ROOM = 7.f;            // so a score may be this much above what the weights are relative to: 2^15 fits float16

struct Args {
    KvTcgen05Shape s;
    KvTcgen05Cache k, v;
    const float* q;
    float* y;
    float factor;  // scale * log2(e)

    // Queries are numbered within a head of the cache: the heads of the first token that use it, those of the next ...
    __host__ __device__ int share() const { return s.heads / s.kv_heads; }
    __device__ int position(int r) const { return s.n - s.m + r / share(); }  // of its token
    __device__ int first(int r) const { return s.window ? max(0, position(r) - s.window + 1) : 0; }
    __device__ size_t row(int kv, int r) const { return size_t(r / share()) * s.heads + kv * share() + r % share(); }  // in q and y
};

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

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

// ---- Instructions of the 5th generation, and the copy engine ----

__device__ __forceinline__ void bar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(shared_address(bar)) : "memory");
}
// An arrival, and `bytes` that the copy engine will have to bring before the barrier opens.
__device__ __forceinline__ void bar_arrive_expect(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(shared_address(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile("{\n"
                 ".reg .pred P1;\n"
                 "LAB_WAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@!P1 bra LAB_WAIT_%=;\n"
                 "}" ::"r"(shared_address(bar)), "r"(phase) : "memory");
}
// A tile of the matrix that `map` describes, from byte `x` of row `y` on, to shared memory.
__device__ __forceinline__ void bulk_copy(void* to, const CUtensorMap* map, int x, int y, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(shared_address(to)),
                 "l"(map), "r"(x), "r"(y), "r"(shared_address(bar)) : "memory");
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
// 16 neighbouring columns of a thread's own lane. The numbers are there after tmem_loaded().
__device__ __forceinline__ void tmem_load16(uint32_t address, float* r) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]), "=f"(r[8]), "=f"(r[9]),
                   "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
                 : "r"(address) : "memory");
}
__device__ __forceinline__ void tmem_load8(uint32_t address, float (&r)[8]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
                 : "r"(address) : "memory");
}
__device__ __forceinline__ void tmem_loaded() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
// 8 columns
__device__ __forceinline__ void tmem_store(uint32_t address, const uint32_t (&r)[8]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(address), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]),
                 "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]) : "memory");
}
__device__ __forceinline__ void tmem_stored() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

// Descriptors, bit by bit as in the manual's tables 49 and 51. Strides in bytes.
constexpr uint64_t SWIZZLE_128 = uint64_t(2) << 61;  // in rows of 128 bytes, 16-byte piece i of row r is stored in place i ^ r % 8
__device__ __forceinline__ uint64_t matrix(const void* shared, uint32_t leading, uint32_t stride, uint64_t swizzle = 0) {
    return uint64_t(shared_address(shared) >> 4) | uint64_t(leading >> 4) << 16 | uint64_t(stride >> 4) << 32 | uint64_t(1) << 46 | swizzle;
}
// 128 lanes by n columns, float16 x float16 to float32, 16 inner values. by_columns: the second matrix has neighbours
// of n side by side.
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

// ---- The kernel ----

// Matrices of queries and weights: 8 rows by 8 columns in 128 bytes, `wide` columns before the next 8 rows. In bytes:
__device__ __forceinline__ int place(int row, int c, int wide) { return ((row >> 3) * (wide >> 3) + (c >> 3) << 7) + ((row & 7) << 4) + ((c & 7) << 1); }

// KQ, VQ: whether keys and values are Q8_0. DECODE: whether the weighers bring them, as they must unless both are float16. Then there
// is room for one tile at a time, which for Q8_0 is a pair; otherwise there are several, and the copy engine brings one while another
// is computed.
template <int D, bool DECODE, bool KQ, bool VQ>
struct alignas(1024) Shared {
    static_assert(DECODE || !(KQ || VQ));
    static constexpr bool QUERIES_FIT = D <= 128;  // both halves of the queries in tensor memory
    static constexpr int KEYS = D <= 128 ? 128 : 64;                 // positions of a tile
    static constexpr int KEY_TILES = DECODE ? 1 : D == 256 ? 2 : D == 128 ? 3 : 4, VALUE_TILES = DECODE ? 1 : D == 64 ? 4 : 2;  // in shared memory
    static constexpr int TOGETHER = 128 / KEYS;                      // tiles whose sums are added up in tensor memory
    static constexpr int THREADS = WEIGHERS + 96;
    // Columns of tensor memory: scores of two tiles, queries (two numbers to a column), one tile's sums
    static constexpr uint32_t SCORES = 0, QUERIES = 2 * KEYS, QUERIES_LOW = QUERIES + D / 2, SUMS = QUERIES_LOW + (QUERIES_FIT ? D / 2 : 0);
    static_assert(SUMS + D <= COLUMNS);

    __half keys[DECODE ? 2 : KEY_TILES][KEYS * D], values[DECODE ? 2 : VALUE_TILES][KEYS * D];  // or the halves of a pair
    __half weights[LANES * KEYS], weights_low[LANES * KEYS];
    __half queries_low[QUERIES_FIT ? 8 : LANES * D];
    static constexpr int TURNS = D == 64 || (D == 128 && DECODE) ? 2 : 1;
    float quarter[TURNS][4][LANES];  // what the four threads of a lane tell each other
    uint64_t keys_here[KEY_TILES], values_here[VALUE_TILES], keys_used[KEY_TILES], values_used[VALUE_TILES], scored[2], weighed, summed;
    uint32_t tmem;
};

// Eight channels as they are stored.
template <bool CODES>
struct Raw {
    uint4 bits;
};
template <>
struct Raw<true> {
    uint2 bits;
    __half scale;
};
__device__ __forceinline__ void load8(const KvTcgen05Cache& from, size_t row, int dim, int c, Raw<false>& x) {
    x.bits = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(from.data) + row * dim + c);
}
__device__ __forceinline__ void load8(const KvTcgen05Cache& from, size_t row, int dim, int c, Raw<true>& x) {
    x.bits = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(from.data) + row * dim + c);
    x.scale = reinterpret_cast<const __half*>(from.scales)[row * (dim / 32) + c / 32];
}
// As float16. bfloat16 has fewer digits: only what is below 2^-17 may be rounded, to a multiple of 2^-24.
__device__ __forceinline__ void decode8(const Raw<false>& x, bool bf16, uint4* hi, uint4*) {
    if (!bf16) {
        *hi = x.bits;
        return;
    }
    const uint32_t two[4] = {x.bits.x, x.bits.y, x.bits.z, x.bits.w};
    __half2 h[4];
    UNROLL for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(__uint_as_float(two[i] << 16), __uint_as_float(two[i] & 0xffff0000u));
    *hi = *reinterpret_cast<const uint4*>(h);
}
// As two float16 pairs, exactly: the product in float16, and what its rounding left, which float16 always holds.
__device__ __forceinline__ void decode8(const Raw<true>& x, bool, uint4* hi, uint4* lo) {
    const uint32_t four[2] = {x.bits.x ^ 0x80808080u, x.bits.y ^ 0x80808080u};
    const __half2 scale = __half2half2(x.scale), bias = __float2half2_rn(-1152.f);
    __half2 h[4], l[4];
    UNROLL for (int i = 0; i < 4; ++i) {
        const uint32_t two = __byte_perm(four[i / 2], 0x64646464u, i % 2 ? 0x4342 : 0x4140);  // 1024 + 128 + code, as float16
        const __half2 code = __hadd2(*reinterpret_cast<const __half2*>(&two), bias);
        h[i] = __hmul2(code, scale);
        l[i] = __hfma2(code, scale, __hneg2(h[i]));
    }
    *hi = *reinterpret_cast<const uint4*>(h);
    *lo = *reinterpret_cast<const uint4*>(l);
}

// What one of the weighers brings of a tile of keys or values: 8 channels of each block of 64 of each 64th row.
template <int D, int KEYS, bool CODES>
struct Pieces {
    static constexpr int ROWS = KEYS / 64, BLOCKS = D / 64;
    Raw<CODES> x[ROWS][BLOCKS];

    __device__ __forceinline__ void ask(const KvTcgen05Cache& from, int position, int end, int kv_heads, int kv) {
        if (position >= end) return;
        UNROLL for (int u = 0; u < ROWS; ++u) {
            // past the end the last row once more: its weight will be zero
            const size_t row = size_t(min(position + u * 64 + int(threadIdx.x >> 3), end - 1)) * kv_heads + kv;
            UNROLL for (int b = 0; b < BLOCKS; ++b) load8(from, row, D, b * 64 + (threadIdx.x & 7) * 8, x[u][b]);
        }
    }
    // A tile: the blocks one after another, in each KEYS rows of 128 bytes with 8 pieces, swizzled.
    __device__ __forceinline__ void decode(bool bf16, __half* hi, __half* lo) const {
        UNROLL for (int u = 0; u < ROWS; ++u)
            UNROLL for (int b = 0; b < BLOCKS; ++b) {
                const int row = u * 64 + (threadIdx.x >> 3), at = (b * KEYS + row) * 64 + ((threadIdx.x ^ row) & 7) * 8;
                decode8(x[u][b], bf16, reinterpret_cast<uint4*>(hi + at), reinterpret_cast<uint4*>(lo + at));
            }
    }
};

// Grid (128s of queries, kv_heads). The maps are for the copy engine.
template <int D, bool DECODE, bool KQ, bool VQ>
__global__ void __launch_bounds__(Shared<D, DECODE, KQ, VQ>::THREADS, 1) attend(const Args a, const __grid_constant__ CUtensorMap key_map, const __grid_constant__ CUtensorMap value_map) {
    PDL_WAIT();
    extern __shared__ __align__(1024) unsigned char raw[];
    using S = Shared<D, DECODE, KQ, VQ>;
    constexpr int KEYS = S::KEYS, KEY_TILES = S::KEY_TILES, VALUE_TILES = S::VALUE_TILES, TOGETHER = S::TOGETHER;
    S& s = *reinterpret_cast<S*>(raw);
    // The longest blocks first: a short one leaves less to wait for at the end.
    const int r0 = (gridDim.x - 1 - blockIdx.x) * LANES, kv = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int rows = min(a.s.m * a.share() - r0, LANES);
    const int begin = a.first(r0), end = a.position(r0 + rows - 1) + 1, steps = (end - begin + KEYS - 1) / KEYS;

    if (warp == 0) tmem_alloc(&s.tmem);
    if (tid == 0) {
        UNROLL for (int i = 0; i < KEY_TILES; ++i) bar_init(&s.keys_here[i], DECODE ? WEIGHERS : 1), bar_init(&s.keys_used[i], 1);
        UNROLL for (int i = 0; i < VALUE_TILES; ++i) bar_init(&s.values_here[i], 1), bar_init(&s.values_used[i], 1);
        UNROLL for (int i = 0; i < 2; ++i) bar_init(&s.scored[i], 1);
        bar_init(&s.weighed, WEIGHERS), bar_init(&s.summed, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = s.tmem;

    // A weigher has a lane, which is a query, and a quarter of its channels and of a tile's positions.
    const int row = tid & 127, part = warp >> 2;
    const bool live = row < rows;
    const uint32_t lanes = tmem + (uint32_t(warp & 3) * 32 << 16);
    const auto sync_lanes = [&] { asm volatile("bar.sync %0, 128;" ::"r"(2 + (warp & 3)) : "memory"); };  // the four warps of these lanes
    const auto share_quarters = [&](float x, int turn) -> const float (&)[4][LANES] {
        auto& all = s.quarter[turn % S::TURNS];
        if (S::TURNS == 1) sync_lanes();  // two memories in turn save this: nobody overwrites what is still to be read
        all[part][row] = x;
        sync_lanes();
        return all;
    };
    const auto largest_of_lane = [&](float x, int turn) {
        const auto& all = share_quarters(x, turn);
        return fmaxf(fmaxf(all[0][row], all[1][row]), fmaxf(all[2][row], all[3][row]));
    };
    float back = 0.f;                                                                                      // from products to scores
    if (warp < WEIGHERS / 32) {
        const float* q = a.q + a.row(kv, r0 + row) * D + part * (D / 4);
        float x[D / 4], largest = 0.f;
        UNROLL for (int c = 0; c < D / 4; c += 4) {
            const float4 v = live ? *reinterpret_cast<const float4*>(q + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            x[c] = v.x, x[c + 1] = v.y, x[c + 2] = v.z, x[c + 3] = v.w;
            largest = fmaxf(largest, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        const float near = to_256(largest_of_lane(largest, 1));
        back = a.factor / near;
        UNROLL for (int c = 0; c < D / 4; c += 16) {
            const int channel = part * (D / 4) + c;
            uint32_t hi[8], lo[8];
            UNROLL for (int e = 0; e < 8; ++e) split(x[c + 2 * e] * near, x[c + 2 * e + 1] * near, hi[e], lo[e]);
            tmem_store(lanes + S::QUERIES + channel / 2, hi);
            if constexpr (S::QUERIES_FIT) {
                tmem_store(lanes + S::QUERIES_LOW + channel / 2, lo);
            } else {
                UNROLL for (int e = 0; e < 8; e += 4)
                    *reinterpret_cast<uint4*>(reinterpret_cast<char*>(s.queries_low) + place(row, channel + 2 * e, D)) = make_uint4(lo[e], lo[e + 1], lo[e + 2], lo[e + 3]);
            }
        }
        tmem_stored();
    }
    shared_to_products();
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();

    if (tid == WEIGHERS || tid == WEIGHERS + 32) {
        if constexpr (!DECODE) {
            // Rows from n on, which hold anything, are outside of what the maps describe and come as zeros.
            const bool keys = tid == WEIGHERS;
            const int tiles = keys ? KEY_TILES : VALUE_TILES;
            const CUtensorMap* map = keys ? &key_map : &value_map;
            for (int j = 0; j < steps; ++j) {
                const int st = j % tiles;
                uint64_t* here = keys ? &s.keys_here[st] : &s.values_here[st];
                if (j >= tiles) bar_wait(keys ? &s.keys_used[st] : &s.values_used[st], (j / tiles - 1) & 1);
                bar_arrive_expect(here, KEYS * D * sizeof(__half));
                __half* to = keys ? s.keys[st] : s.values[st];
                UNROLL for (int block = 0; block < D / 64; ++block) bulk_copy(to + block * KEYS * 64, map, (kv * D + block * 64) * 2, begin + j * KEYS, here);
            }
        }
    } else if (tid == WEIGHERS + 64) {
        const uint32_t to_scores = product(KEYS, false), to_sums = product(D, true);
        const uint64_t ql = matrix(s.queries_low, 128, D / 8 * 128), w = matrix(s.weights, 128, KEYS / 8 * 128), wl = matrix(s.weights_low, 128, KEYS / 8 * 128);
        // the small products first: less is cut off a sum that is still small
        const auto score = [&](int j) {
            bar_wait(&s.keys_here[j % KEY_TILES], j / KEY_TILES & 1);
            tmem_after_sync();
            const uint64_t k = matrix(s.keys[j % KEY_TILES], 16, 1024, SWIZZLE_128);
            const uint32_t to = tmem + S::SCORES + (j & 1) * KEYS;
            const auto step = [](int c) { return (c >> 2) * (KEYS * 128 >> 4) + (c & 3) * 2; };  // 16 channels on, in units of 16 bytes
            UNROLL for (int c = 0; c < D / 16; ++c) {
                if constexpr (S::QUERIES_FIT) {
                    multiply_from_tmem(to, tmem + S::QUERIES_LOW + 8 * c, k + step(c), to_scores, c);
                } else {
                    multiply(to, ql + 16 * c, k + step(c), to_scores, c);
                }
            }
            if constexpr (KQ) {
                const uint64_t kl = matrix(s.keys[1], 16, 1024, SWIZZLE_128);
                UNROLL for (int c = 0; c < D / 16; ++c) multiply_from_tmem(to, tmem + S::QUERIES + 8 * c, kl + step(c), to_scores, 1);
            }
            UNROLL for (int c = 0; c < D / 16; ++c) multiply_from_tmem(to, tmem + S::QUERIES + 8 * c, k + step(c), to_scores, 1);
            if constexpr (!DECODE) commit(&s.keys_used[j % KEY_TILES]);
            commit(&s.scored[j & 1]);
        };
        score(0);
        for (int j = 0; j < steps; ++j) {
            if (j + 1 < steps) score(j + 1);
            if constexpr (!DECODE) bar_wait(&s.values_here[j % VALUE_TILES], j / VALUE_TILES & 1);
            bar_wait(&s.weighed, j & 1);
            tmem_after_sync();
            const uint64_t v = matrix(s.values[j % VALUE_TILES], KEYS * 128, 1024, SWIZZLE_128);
            const uint32_t to = tmem + S::SUMS;
            UNROLL for (int i = 0; i < KEYS / 16; ++i) multiply(to, wl + 16 * i, v + 128 * i, to_sums, j % TOGETHER + i);
            if constexpr (VQ) {
                const uint64_t vl = matrix(s.values[1], KEYS * 128, 1024, SWIZZLE_128);
                UNROLL for (int i = 0; i < KEYS / 16; ++i) multiply(to, w + 16 * i, vl + 128 * i, to_sums, 1);
            }
            UNROLL for (int i = 0; i < KEYS / 16; ++i) multiply(to, w + 16 * i, v + 128 * i, to_sums, 1);
            if constexpr (!DECODE) commit(&s.values_used[j % VALUE_TILES]);
            commit(&s.summed);
        }
    } else if (warp < WEIGHERS / 32) {
        const int low = live ? a.first(r0 + row) : 0, own = live ? a.position(r0 + row) : -1;  // what this lane's token sees
        // Weights are relative to e^`top`, which is the largest score so far or up to ROOM below it. `sum` is relative to an older one and
        // to be multiplied by `shrink`.
        float top = -INFINITY, shrink = 1.f, total = 0.f, sum[D / 4];
        UNROLL for (int c = 0; c < D / 4; ++c) sum[c] = 0.f;
        const uint32_t sums = lanes + S::SUMS + part * (D / 4);
        const auto add = [&] {  // the sums in tensor memory
            constexpr int AT_ONCE = D / 4 < 32 ? D / 4 : 32;
            UNROLL for (int c = 0; c < D / 4; c += AT_ONCE) {
                float o[AT_ONCE];
                UNROLL for (int e = 0; e < AT_ONCE; e += 16) tmem_load16(sums + c + e, o + e);
                tmem_loaded();
                UNROLL for (int e = 0; e < AT_ONCE; ++e) sum[c + e] = fmaf(sum[c + e], shrink, o[e]);
            }
        };
        // If the weighers bring keys and values: the next tile's keys once this one's scores are there, a tile's values
        // once the last one's sums are. They ask for them one step earlier, so as not to wait.
        const auto position = [&](int j) { return begin + j * KEYS; };
        const auto decode_keys = [&](const Pieces<D, KEYS, KQ>& x, int j) {
            if (!DECODE || j >= steps) return;
            x.decode(a.k.type == BF16, s.keys[0], s.keys[1]);
            shared_to_products();
            bar_arrive(&s.keys_here[0]);
        };
        Pieces<D, KEYS, KQ> next_keys;
        Pieces<D, KEYS, VQ> next_values;
        if constexpr (DECODE) {
            next_keys.ask(a.k, position(0), end, a.s.kv_heads, kv);
            next_values.ask(a.v, position(0), end, a.s.kv_heads, kv);
            decode_keys(next_keys, 0);
            next_keys.ask(a.k, position(1), end, a.s.kv_heads, kv);
        }
        for (int j = 0; j < steps; ++j) {
            bar_wait(&s.scored[j & 1], j >> 1 & 1);
            tmem_after_sync();
            if constexpr (DECODE) {
                decode_keys(next_keys, j + 1);
                next_keys.ask(a.k, position(j + 2), end, a.s.kv_heads, kv);
            }
            constexpr int MINE = KEYS / 4;
            float x[MINE], best = -INFINITY;
            UNROLL for (int e = 0; e < MINE; e += 16) tmem_load16(lanes + S::SCORES + (j & 1) * KEYS + part * MINE + e, x + e);
            tmem_loaded();
            const int p0 = begin + j * KEYS + part * MINE;
            if (p0 >= low && p0 + MINE - 1 <= own) {
                UNROLL for (int e = 0; e < MINE; ++e) x[e] *= back, best = fmaxf(best, x[e]);
            } else {
                UNROLL for (int e = 0; e < MINE; ++e) x[e] = p0 + e >= low && p0 + e <= own ? x[e] * back : -INFINITY, best = fmaxf(best, x[e]);
            }
            best = largest_of_lane(best, j & 1);
            const bool fresh = j % TOGETHER == 0;  // sums in tensor memory begin anew
            float less = 1.f;
            if (fresh ? best > top : best > top + ROOM) less = exp2f(top - best), top = best;
            const float from = top > -INFINITY ? top : 0.f;  // nothing seen yet: the weights become zero
            uint32_t hi[MINE / 2], lo[MINE / 2];
            float here = 0.f;
            UNROLL for (int e = 0; e < MINE / 2; ++e) {
                const float u = exp2f(x[2 * e] - from) * WEIGHT_ONE, v = exp2f(x[2 * e + 1] - from) * WEIGHT_ONE;
                here += u + v;
                split(u, v, hi[e], lo[e]);
            }
            total = fmaf(total, less, here);
            if (j) bar_wait(&s.summed, (j - 1) & 1);
            tmem_after_sync();
            if (fresh) {
                if (j) add();
                shrink = less;
            } else if (shrink *= less; __any_sync(0xffffffffu, less != 1.f)) {
                UNROLL for (int c = 0; c < D / 4; c += 8) {
                    float o[8];
                    uint32_t u[8];
                    tmem_load8(sums + c, o);
                    tmem_loaded();
                    UNROLL for (int e = 0; e < 8; ++e) u[e] = __float_as_uint(o[e] * less);
                    tmem_store(sums + c, u);
                }
                tmem_stored();
            }
            if constexpr (DECODE) {
                next_values.decode(a.v.type == BF16, s.values[0], s.values[1]);
                next_values.ask(a.v, position(j + 1), end, a.s.kv_heads, kv);
            }
            UNROLL for (int e = 0; e < MINE / 2; e += 4) {
                const int to = place(row, part * MINE + 2 * e, KEYS);
                *reinterpret_cast<uint4*>(reinterpret_cast<char*>(s.weights) + to) = make_uint4(hi[e], hi[e + 1], hi[e + 2], hi[e + 3]);
                *reinterpret_cast<uint4*>(reinterpret_cast<char*>(s.weights_low) + to) = make_uint4(lo[e], lo[e + 1], lo[e + 2], lo[e + 3]);
            }
            shared_to_products();
            tmem_before_sync();
            bar_arrive(&s.weighed);
        }
        const auto& totals = share_quarters(total, steps);
        total = totals[0][row] + totals[1][row] + totals[2][row] + totals[3][row];
        bar_wait(&s.summed, (steps - 1) & 1);
        tmem_after_sync();
        add();
        const float inv = 1.f / total;
        float* y = a.y + a.row(kv, r0 + row) * D + part * (D / 4);
        if (live)
            UNROLL for (int c = 0; c < D / 4; c += 4)
                *reinterpret_cast<float4*>(y + c) = make_float4(sum[c] * inv, sum[c + 1] * inv, sum[c + 2] * inv, sum[c + 3] * inv);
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

// The copy engine's description of a cache's first n rows, for tiles of `high` rows by 64 channels. What lies outside comes as zeros.
CUtensorMap describe(const KvTcgen05Cache& c, const KvTcgen05Shape& s, int high) {
    using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static const Encode encode = [] {  // from the driver, without linking to it
        void* f = nullptr;
        cudaDriverEntryPointQueryResult found;
        check(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &found), "cuTensorMapEncodeTiled");
        if (found != cudaDriverEntryPointSuccess) throw std::runtime_error("the driver has no cuTensorMapEncodeTiled");
        return reinterpret_cast<Encode>(f);
    }();
    CUtensorMap map;
    const cuuint64_t row = cuuint64_t(s.kv_heads) * s.dim * 2, size[2] = {row, cuuint64_t(s.n)};
    const cuuint32_t box[2] = {128, cuuint32_t(high)}, step[2] = {1, 1};
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(c.data), size, &row, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("the copy engine cannot read this cache");
    return map;
}

template <int D, bool DECODE, bool KQ, bool VQ>
void launch(const Args& a, cudaStream_t stream) {
    using S = Shared<D, DECODE, KQ, VQ>;
    static_assert(sizeof(S) <= 227 << 10);  // what a block of Thor may have
    CUtensorMap keys = {}, values = {};
    if (!DECODE) keys = describe(a.k, a.s, S::KEYS), values = describe(a.v, a.s, S::KEYS);
    auto* kernel = attend<D, DECODE, KQ, VQ>;
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(S))), "shared memory");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((a.s.m * a.share() + LANES - 1) / LANES, a.s.kv_heads);
    cfg.blockDim = dim3(S::THREADS);
    cfg.dynamicSmemBytes = sizeof(S);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    check(cudaLaunchKernelEx(&cfg, kernel, a, keys, values), "launch");
}
template <int D>
void launch(const Args& a, cudaStream_t stream) {
    const bool k = a.k.type == Q8_0, v = a.v.type == Q8_0;
    if (k) v ? launch<D, true, true, true>(a, stream) : launch<D, true, true, false>(a, stream);
    else if (v) launch<D, true, false, true>(a, stream);
    else a.k.type == F16 && a.v.type == F16 ? launch<D, false, false, false>(a, stream) : launch<D, true, false, false>(a, stream);
}

}  // namespace

extern "C" {
const char* kv_attention_tcgen05_error() { return g_error.c_str(); }

bool kv_attention_tcgen05_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, attend<128, false, false, false>) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

int kv_attention_tcgen05(const KvTcgen05Shape* s, const float* q, const KvTcgen05Cache* k, const KvTcgen05Cache* v, float* y, cudaStream_t stream) {
    try {
        require(s->m > 0 && s->n >= s->m && s->window >= 0 && s->kv_heads > 0 && s->heads > 0 && s->heads % s->kv_heads == 0, "bad shape");
        require(int64_t(s->m) * (s->heads / s->kv_heads) <= INT32_MAX - LANES && s->kv_heads <= 65535, "too many tokens or heads");
        for (const KvTcgen05Cache* c : {k, v}) {
            require(c->type == F16 || c->type == BF16 || c->type == Q8_0, "a cache of float16, bfloat16 or Q8_0 only");
            require(reinterpret_cast<uintptr_t>(c->data) % 16 == 0, "the cache must be on a 16-byte boundary");
        }
        require(reinterpret_cast<uintptr_t>(q) % 16 == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0, "q and y must be on a 16-byte boundary");
        const Args a = {*s, *k, *v, q, y, s->scale * 1.4426950408889634f};
        if (s->dim == 64) launch<64>(a, stream);
        else if (s->dim == 128) launch<128>(a, stream);
        else if (s->dim == 256) launch<256>(a, stream);
        else throw std::runtime_error("heads of 64, 128 or 256 channels only");
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("attention on tcgen05: ") + e.what();
        return 1;
    }
}
}
