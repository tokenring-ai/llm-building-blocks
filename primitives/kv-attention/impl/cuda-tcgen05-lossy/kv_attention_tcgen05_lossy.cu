// LOSSY: queries, softmax weights and sums over the cache are rounded more coarsely than ../../SPEC.md's bound allows. See
// kv_attention_tcgen05_lossy.h for what and how much.
//
// The queries that use one head of the cache are taken 128 at a time, neighbouring tokens together: as many as the tensor cores'
// own memory ("tensor memory", TMEM) has lanes. A block walks once over the positions that any of its queries sees, in
// tiles of 64 or 128, as a pipeline:
//     1 thread   has the copy engine bring tiles of keys and values into shared memory
//     1 thread   starts the products: scores = queries x keys, and sums += weights x values
//     16 warps   turn a tile's scores into weights, a row of 128 four threads. A Q8_0 or FP8 cache they also bring, in place of the copy
//                engine: each thread loads its codes into registers a tile ahead, and writes them as float16 when there is room
// Barriers in shared memory count what each step needs.
//
// The softmax is a running one: a weight is relative to the largest score so far, and a new maximum shrinks the sums, which
// stay in tensor memory to the end. The tensor cores cut sums off instead of rounding them.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "kv_attention_tcgen05_lossy.h"

#include <algorithm>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdexcept>
#include <string>
#include <type_traits>

#define UNROLL _Pragma("unroll")

// Programmatic dependent launch: a kernel is let in while the one before it in the stream runs its last
// blocks. This waits for that one's writes and then lets the next one in.
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)

namespace {

enum { F16 = KV_TCGEN05_LOSSY_F16, BF16 = KV_TCGEN05_LOSSY_BF16, Q8_0 = KV_TCGEN05_LOSSY_Q8_0, FP8 = KV_TCGEN05_LOSSY_FP8 };
__host__ __device__ constexpr bool has_codes(int type) { return type == Q8_0 || type == FP8; }
constexpr int LANES = 128;             // queries of a block
constexpr int WEIGHERS = 512;          // threads

struct Args {
    KvTcgen05LossyShape s;
    KvTcgen05LossyCache k, v;
    const float* q;
    float* y;
    float factor;  // scale * log2(e)

    // Queries are numbered within a head of the cache: the heads of the first token that use it, those of the next ...
    __host__ __device__ int share() const { return s.heads / s.kv_heads; }
    __device__ int position(int r) const { return s.n - s.m + r / share(); }  // of its token
    __device__ int first(int r) const { return s.window ? max(0, position(r) - s.window + 1) : 0; }
    __device__ size_t row(int kv, int r) const { return size_t(r / share()) * s.heads + kv * share() + r % share(); }  // in q and y
};

// 2^x, and 0 below 2^-126: exp2f would take several instructions to give subnormal numbers.
__device__ __forceinline__ float two_to(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

// Two numbers in one register, rounded to float16 or bfloat16.
template <bool BF>
__device__ __forceinline__ uint32_t pack(float a, float b) {
    if constexpr (BF) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

// The power of two that brings a number into [2^8, 2^9), 1 for a zero.
__device__ __forceinline__ float to_256(float largest) {
    const int e = __float_as_int(largest) >> 23 & 255;
    return largest > 0.f ? __int_as_float(min(max(127 + 8 + 127 - e, 1), 254) << 23) : 1.f;
}

// 2^e, for -126 <= e <= 127
__device__ __forceinline__ float power(int e) { return __int_as_float(e + 127 << 23); }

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
__device__ __forceinline__ void tmem_loaded() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tmem_store16(uint32_t address, const uint32_t (&r)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(address), "r"(r[0]),
                 "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]),
                 "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]) : "memory");
}
__device__ __forceinline__ void tmem_stored() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

// Descriptors, bit by bit as in the manual's tables 49 and 51. Strides in bytes.
constexpr uint64_t SWIZZLE_128 = uint64_t(2) << 61;  // in rows of 128 bytes, 16-byte piece i of row r is stored in place i ^ r % 8
__device__ __forceinline__ uint64_t matrix(const void* shared, uint32_t leading, uint32_t stride, uint64_t swizzle = 0) {
    return uint64_t(shared_address(shared) >> 4) | uint64_t(leading >> 4) << 16 | uint64_t(stride >> 4) << 32 | uint64_t(1) << 46 | swizzle;
}
// 128 lanes by n columns, 16 inner values, float16 x float16 or bfloat16 x bfloat16 to float32. by_columns: the second matrix has
// neighbours of n side by side.
__host__ __device__ constexpr uint32_t product(int n, bool bf16, bool by_columns) {
    return 1u << 4 | uint32_t(bf16) << 7 | uint32_t(bf16) << 10 | uint32_t(by_columns) << 16 | uint32_t(n >> 3) << 17 | uint32_t(LANES >> 4) << 24;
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

// DECODE: whether the weighers bring the cache. A tile at a time is then enough.
template <int D, bool DECODE>
struct alignas(1024) Shared {
    static constexpr int KEYS = D == 128 ? 128 : 64, TILES = DECODE ? 1 : D == 128 ? 2 : 3;  // positions of a tile; tiles in shared memory
    static constexpr int MULTIPLIER = WEIGHERS + (DECODE ? 0 : 32), THREADS = MULTIPLIER + 32;
    // Columns of tensor memory: scores of two tiles, queries (two numbers to a column), sums
    static constexpr uint32_t SCORES = 0, QUERIES = 2 * KEYS, SUMS = QUERIES + D / 2;
    static_assert(SUMS + D <= COLUMNS);

    __half keys[TILES][KEYS * D], values[TILES][KEYS * D];  // or bfloat16
    __half weights[LANES * KEYS];
    float quarter[4][LANES];  // what the four threads of a lane tell each other
    uint64_t here[TILES], used[TILES], scored[2], weighed, summed;
    uint32_t tmem;
    uint32_t largest[2];  // FP8: the bits of the largest scale of keys and of values
};

// Two signed bytes as float16: 1024 + 128 + x is the bits 0x6400 + (x ^ 0x80).
__device__ __forceinline__ __half2 codes_as_half(uint32_t two) {
    two ^= 0x8080;
    const uint32_t bits = 0x64006400u | (two & 0xff) | (two & 0xff00) << 8;
    return __hsub2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(1152.f));
}

// What one of the weighers brings of a tile of keys or values: 8 channels of each block of 64 of each 64th row.
template <int D, int KEYS, int TYPE>
struct Pieces {
    static constexpr int ROWS = KEYS / 64, BLOCKS = D / 64, SCALES = TYPE == FP8 ? 1 : BLOCKS;
    std::conditional_t<has_codes(TYPE), uint2, uint4> codes[ROWS][BLOCKS];  // or the numbers
    std::conditional_t<TYPE == FP8, float, __half> scale[ROWS][SCALES];

    __device__ __forceinline__ void ask(const KvTcgen05LossyCache& from, int position, int end, int kv_heads, int kv) {
        if (position >= end) return;
        UNROLL for (int u = 0; u < ROWS; ++u) {
            // past the end the last row once more: its weight will be zero
            const size_t row = size_t(min(position + u * 64 + int(threadIdx.x >> 3), end - 1)) * kv_heads + kv;
            UNROLL for (int b = 0; b < (has_codes(TYPE) ? SCALES : 0); ++b) {
                if constexpr (TYPE == FP8) scale[u][b] = static_cast<const float*>(from.scales)[row];
                else scale[u][b] = static_cast<const __half*>(from.scales)[row * (D / 32) + b * 2 + ((threadIdx.x & 7) >> 2)];
            }
            UNROLL for (int b = 0; b < BLOCKS; ++b)
                codes[u][b] = reinterpret_cast<const std::remove_reference_t<decltype(codes[u][b])>*>(from.data)[row * (D / 8) + b * 8 + (threadIdx.x & 7)];
        }
    }
    // A tile as float16, or bfloat16 if it is that: the blocks one after another, in each KEYS rows of 128 bytes with 8 pieces,
    // swizzled. FP8 is multiplied by `up`, a power of two.
    __device__ __forceinline__ void decode(float up, __half* to) const {
        UNROLL for (int u = 0; u < ROWS; ++u) {
            UNROLL for (int b = 0; b < BLOCKS; ++b) {
                const int row = u * 64 + (threadIdx.x >> 3), at = (b * KEYS + row) * 64 + ((threadIdx.x ^ row) & 7) * 8;
                if constexpr (!has_codes(TYPE)) {
                    *reinterpret_cast<uint4*>(to + at) = codes[u][b];
                } else {
                    __half2 s;
                    if constexpr (TYPE == FP8) s = __float2half2_rn(scale[u][0] * up);
                    else s = __half2half2(scale[u][b]);
                    const uint32_t w[4] = {codes[u][b].x & 0xffff, codes[u][b].x >> 16, codes[u][b].y & 0xffff, codes[u][b].y >> 16};
                    __half2 h[4];
                    UNROLL for (int i = 0; i < 4; ++i) {
                        if constexpr (TYPE == FP8) h[i] = __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(w[i]), __NV_E4M3));
                        else h[i] = codes_as_half(w[i]);
                        h[i] = __hmul2(h[i], s);
                    }
                    *reinterpret_cast<uint4*>(to + at) = *reinterpret_cast<const uint4*>(h);
                }
            }
        }
    }
};

// Grid (128s of queries, kv_heads). K, V: the types of keys and values, FP8 for both or neither. For bfloat16, queries and weights are
// rounded to that too, since the tensor cores multiply only numbers of one type.
template <int D, int K, int V>
__global__ void __launch_bounds__(Shared<D, has_codes(K) || has_codes(V)>::THREADS, 1) attend(const Args a, const __grid_constant__ CUtensorMap key_map, const __grid_constant__ CUtensorMap value_map) {
    PDL_WAIT();
    extern __shared__ __align__(1024) unsigned char raw[];
    constexpr bool KB = K == BF16, VB = V == BF16, DECODE = has_codes(K) || has_codes(V);
    static_assert((K == FP8) == (V == FP8));
    using S = Shared<D, DECODE>;
    constexpr int KEYS = S::KEYS, TILES = S::TILES, MINE = KEYS / 4, CHANNELS = D / 4;
    S& s = *reinterpret_cast<S*>(raw);
    // The longest blocks first: a short one leaves less to wait for at the end.
    const int r0 = (gridDim.x - 1 - blockIdx.x) * LANES, kv = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int rows = min(a.s.m * a.share() - r0, LANES);
    const int begin = a.first(r0), end = a.position(r0 + rows - 1) + 1, steps = (end - begin + KEYS - 1) / KEYS;

    if (warp == 0) tmem_alloc(&s.tmem);
    if (tid == 0) {
        UNROLL for (int i = 0; i < TILES; ++i) bar_init(&s.here[i], DECODE ? WEIGHERS : 1), bar_init(&s.used[i], 1);
        UNROLL for (int i = 0; i < 2; ++i) bar_init(&s.scored[i], 1);
        bar_init(&s.weighed, WEIGHERS), bar_init(&s.summed, 1);
        s.largest[0] = s.largest[1] = 0;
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
    const auto largest_of_lane = [&](float x) {
        s.quarter[part][row] = x;
        sync_lanes();
        x = fmaxf(fmaxf(s.quarter[0][row], s.quarter[1][row]), fmaxf(s.quarter[2][row], s.quarter[3][row]));
        sync_lanes();
        return x;
    };
    float back = 1.f;  // from products to scores
    if (warp < WEIGHERS / 32) {
        const float* q = a.q + a.row(kv, r0 + row) * D + part * CHANNELS;
        float x[CHANNELS], largest = 0.f;
        UNROLL for (int c = 0; c < CHANNELS; c += 4) {
            const float4 v = live ? *reinterpret_cast<const float4*>(q + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            x[c] = v.x * a.factor, x[c + 1] = v.y * a.factor, x[c + 2] = v.z * a.factor, x[c + 3] = v.w * a.factor;
            UNROLL for (int e = 0; e < 4; ++e) largest = fmaxf(largest, fabsf(x[c + e]));
        }
        // float16 has less range than a query may need. Powers of two round nothing.
        const float near = KB ? 1.f : to_256(largest_of_lane(largest));
        back = 1.f / near;
        UNROLL for (int c = 0; c < CHANNELS; c += 32) {
            uint32_t two[16];
            UNROLL for (int e = 0; e < 16; ++e) two[e] = pack<KB>(x[c + 2 * e] * near, x[c + 2 * e + 1] * near);
            tmem_store16(lanes + S::QUERIES + (part * CHANNELS + c) / 2, two);
        }
        tmem_stored();
        if constexpr (K == FP8) {
            // Scales may be of any size, and float16 is not. So all are taken relative to the largest of these positions.
            float k = 0.f, v = 0.f;
            #pragma unroll 8
            for (int p = begin + tid; p < end; p += WEIGHERS) {
                const size_t at = size_t(p) * a.s.kv_heads + kv;
                k = fmaxf(k, static_cast<const float*>(a.k.scales)[at]), v = fmaxf(v, static_cast<const float*>(a.v.scales)[at]);
            }
            UNROLL for (int h = 16; h; h /= 2) k = fmaxf(k, __shfl_xor_sync(0xffffffffu, k, h)), v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, h));
            if ((tid & 31) == 0) atomicMax(&s.largest[0], __float_as_uint(k)), atomicMax(&s.largest[1], __float_as_uint(v));
        }
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    // FP8: the powers of two that bring the largest scale into [2^6, 2^7), and so the largest number below 2^16
    const auto up = [&](int which) { return K == FP8 ? min(max(6 + 127 - int(s.largest[which] >> 23), -126), 126) : 0; };
    const int keys_up = up(0), values_up = up(1);

    if (!DECODE && tid == WEIGHERS) {
        // Rows from n on, which hold anything, are outside of what the maps describe and come as zeros.
        for (int j = 0; j < steps; ++j) {
            const int st = j % TILES;
            if (j >= TILES) bar_wait(&s.used[st], (j / TILES - 1) & 1);
            bar_arrive_expect(&s.here[st], 2 * KEYS * D * sizeof(__half));
            UNROLL for (int block = 0; block < D / 64; ++block) {
                bulk_copy(s.keys[st] + block * KEYS * 64, &key_map, (kv * D + block * 64) * 2, begin + j * KEYS, &s.here[st]);
                bulk_copy(s.values[st] + block * KEYS * 64, &value_map, (kv * D + block * 64) * 2, begin + j * KEYS, &s.here[st]);
            }
        }
    } else if (tid == S::MULTIPLIER) {
        const uint32_t to_scores = product(KEYS, KB, false), to_sums = product(D, VB, true);
        const uint64_t w = matrix(s.weights, 128, KEYS / 8 * 128);
        const auto score = [&](int j) {
            bar_wait(&s.here[j % TILES], j / TILES & 1);
            tmem_after_sync();
            const uint64_t k = matrix(s.keys[j % TILES], 16, 1024, SWIZZLE_128);
            UNROLL for (int c = 0; c < D / 16; ++c)  // 16 channels on is (c & 3) * 2 pieces of 16 bytes, and a block of 64 channels every four
                multiply_from_tmem(tmem + S::SCORES + (j & 1) * KEYS, tmem + S::QUERIES + 8 * c, k + (c >> 2) * (KEYS * 128 >> 4) + (c & 3) * 2, to_scores, c);
            commit(&s.scored[j & 1]);
        };
        score(0);
        for (int j = 0; j < steps; ++j) {
            if (j + 1 < steps) score(j + 1);
            bar_wait(&s.weighed, j & 1);
            tmem_after_sync();
            const uint64_t v = matrix(s.values[j % TILES], KEYS * 128, 1024, SWIZZLE_128);
            UNROLL for (int i = 0; i < KEYS / 16; ++i) multiply(tmem + S::SUMS, w + 16 * i, v + 128 * i, to_sums, j + i);
            if constexpr (!DECODE) commit(&s.used[j % TILES]);
            commit(&s.summed);
        }
    } else if (warp < WEIGHERS / 32) {
        const int low = live ? a.first(r0 + row) : 0, own = live ? a.position(r0 + row) : -1;  // what this lane's token sees
        float top = -INFINITY, total = 0.f;  // the largest score so far; the sum of the weights, which are relative to e^top
        const uint32_t sums = lanes + S::SUMS + part * CHANNELS;
        // Q8_0 and FP8: the next tile's keys go to shared memory once this one's scores are there, a tile's values once the last one's sums are. The
        // weighers ask for them one step earlier, so as not to wait.
        back *= power(-keys_up);
        Pieces<D, KEYS, K> next_keys;
        Pieces<D, KEYS, V> next_values;
        const auto ask = [&](auto& x, const KvTcgen05LossyCache& from, int j) { x.ask(from, begin + j * KEYS, end, a.s.kv_heads, kv); };
        const auto bring_keys = [&](int j) {
            if (j < steps) {
                next_keys.decode(power(keys_up), s.keys[0]);
                shared_to_products();
                bar_arrive(&s.here[0]);
            }
            ask(next_keys, a.k, j + 1);
        };
        if constexpr (DECODE) {
            ask(next_keys, a.k, 0);
            ask(next_values, a.v, 0);
            bring_keys(0);
        }
        for (int j = 0; j < steps; ++j) {
            bar_wait(&s.scored[j & 1], j >> 1 & 1);
            tmem_after_sync();
            if constexpr (DECODE) bring_keys(j + 1);
            float x[MINE], best = -INFINITY;
            UNROLL for (int e = 0; e < MINE; e += 16) tmem_load16(lanes + S::SCORES + (j & 1) * KEYS + part * MINE + e, x + e);
            tmem_loaded();
            const int p0 = begin + j * KEYS + part * MINE;
            if (__all_sync(0xffffffffu, p0 >= low && p0 + MINE - 1 <= own)) {
                UNROLL for (int e = 0; e < MINE; ++e) x[e] *= back, best = fmaxf(best, x[e]);
            } else {
                UNROLL for (int e = 0; e < MINE; ++e) x[e] = p0 + e >= low && p0 + e <= own ? x[e] * back : -INFINITY, best = fmaxf(best, x[e]);
            }
            best = largest_of_lane(best);
            float less = 1.f;
            if (best > top) less = two_to(top - best), top = best;
            const float from = top > -INFINITY ? top : 0.f;  // nothing seen yet: the weights become zero
            total = __fmul_rn(total, less);  // rounded here, not joined with the next sum
            uint32_t two[MINE / 2];
            UNROLL for (int e = 0; e < MINE / 2; ++e) {
                const float u = two_to(x[2 * e] - from), v = two_to(x[2 * e + 1] - from);
                total += u + v;
                two[e] = pack<VB>(u, v);
            }
            if (j) {
                bar_wait(&s.summed, (j - 1) & 1);
                tmem_after_sync();
                if (__any_sync(0xffffffffu, less != 1.f)) {
                    UNROLL for (int c = 0; c < CHANNELS; c += 16) {
                        float o[16];
                        uint32_t u[16];
                        tmem_load16(sums + c, o);
                        tmem_loaded();
                        UNROLL for (int e = 0; e < 16; ++e) u[e] = __float_as_uint(o[e] * less);
                        tmem_store16(sums + c, u);
                    }
                    tmem_stored();
                }
            }
            if constexpr (DECODE) {
                next_values.decode(power(values_up), s.values[0]);
                ask(next_values, a.v, j + 1);
            }
            UNROLL for (int e = 0; e < MINE / 2; e += 4)
                *reinterpret_cast<uint4*>(reinterpret_cast<char*>(s.weights) + place(row, part * MINE + 2 * e, KEYS)) = make_uint4(two[e], two[e + 1], two[e + 2], two[e + 3]);
            shared_to_products();
            tmem_before_sync();
            bar_arrive(&s.weighed);
        }
        s.quarter[part][row] = total;
        sync_lanes();
        const float inv = power(-values_up) / (s.quarter[0][row] + s.quarter[1][row] + s.quarter[2][row] + s.quarter[3][row]);
        bar_wait(&s.summed, (steps - 1) & 1);
        tmem_after_sync();
        float* y = a.y + a.row(kv, r0 + row) * D + part * CHANNELS;
        UNROLL for (int c = 0; c < CHANNELS; c += 16) {
            float o[16];
            tmem_load16(sums + c, o);
            tmem_loaded();
            if (live)
                UNROLL for (int e = 0; e < 16; e += 4)
                    *reinterpret_cast<float4*>(y + c + e) = make_float4(o[e] * inv, o[e + 1] * inv, o[e + 2] * inv, o[e + 3] * inv);
        }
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
CUtensorMap describe(const KvTcgen05LossyCache& c, const KvTcgen05LossyShape& s, int high) {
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

template <int D, int K, int V>
void launch(const Args& a, cudaStream_t stream) {
    using S = Shared<D, has_codes(K) || has_codes(V)>;
    static_assert(sizeof(S) <= 227 << 10);  // what a block of Thor may have
    CUtensorMap keys = {}, values = {};
    if (!has_codes(K) && !has_codes(V)) keys = describe(a.k, a.s, S::KEYS), values = describe(a.v, a.s, S::KEYS);
    auto* kernel = attend<D, K, V>;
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
template <int D, int K>
void launch(const Args& a, cudaStream_t stream) {
    if (a.v.type == Q8_0) launch<D, K, Q8_0>(a, stream);
    else if (a.v.type == BF16) launch<D, K, BF16>(a, stream);
    else launch<D, K, F16>(a, stream);
}
template <int D>
void launch(const Args& a, cudaStream_t stream) {
    if (a.k.type == FP8) launch<D, FP8, FP8>(a, stream);
    else if (a.k.type == Q8_0) launch<D, Q8_0>(a, stream);
    else if (a.k.type == BF16) launch<D, BF16>(a, stream);
    else launch<D, F16>(a, stream);
}

}  // namespace

extern "C" {
const char* kv_attention_tcgen05_lossy_error() { return g_error.c_str(); }

bool kv_attention_tcgen05_lossy_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, attend<128, F16, F16>) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

int kv_attention_tcgen05_lossy(const KvTcgen05LossyShape* s, const float* q, const KvTcgen05LossyCache* k, const KvTcgen05LossyCache* v, float* y, cudaStream_t stream) {
    try {
        require(s->m > 0 && s->n >= s->m && s->window >= 0 && s->kv_heads > 0 && s->heads > 0 && s->heads % s->kv_heads == 0, "bad shape");
        require(int64_t(s->m) * (s->heads / s->kv_heads) <= INT32_MAX - LANES && s->kv_heads <= 65535, "too many tokens or heads");
        for (const KvTcgen05LossyCache* c : {k, v}) {
            require(c->type == F16 || c->type == BF16 || has_codes(c->type), "a cache of float16, bfloat16, Q8_0 or FP8 only");
            require(reinterpret_cast<uintptr_t>(c->data) % 16 == 0, "the cache must be on a 16-byte boundary");
        }
        require(reinterpret_cast<uintptr_t>(q) % 16 == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0, "q and y must be on a 16-byte boundary");
        require((k->type == FP8) == (v->type == FP8), "keys and values both in FP8 or neither");
        const Args a = {*s, *k, *v, q, y, s->scale * 1.4426950408889634f};
        if (s->dim == 128) launch<128>(a, stream);
        else if (s->dim == 256) launch<256>(a, stream);
        else throw std::runtime_error("heads of 128 or 256 channels only");
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("lossy attention on tcgen05: ") + e.what();
        return 1;
    }
}
}
