// Tiles of a matrix product on the 5th generation of tensor cores (NVIDIA Thor, sm_110a), with weights read from strips of 16 rows.
// Included by one source file, which brings a `Format`: how the weights of 4 rows by 8 columns are read and made float16.
//
// A block of 17 warps makes the outputs of 128 rows of the matrix for 128 or 256 tokens:
//     16 warps        decode stages of 64 columns into a ring in shared memory, eight of them every other stage, a warp a strip,
//                     a thread 4 rows by 8 columns, which lie together in a strip. One thread has the copy engine bring the
//                     activations. In between they take the sums out of tensor memory (TMEM: 128 lanes of 512 words a
//                     processor) and add them up in registers
//     the seventeenth has a single thread that starts a stage's products
//
// The tensor cores cut off what does not fit where they align the products, always towards zero, so what a sum loses grows with
// its columns. Hence a new sum starts every 256 columns, or every 128 where there are few columns, whose sums may cancel more.
// There are two sets of sums, so that one is read while the other is added to.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#pragma once
#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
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

namespace strip_tiles {

constexpr int BK = 64;                    // columns of a tile's stage
constexpr int BN = 128;                   // outputs of a tile
constexpr int TILE_BYTES = 128 * BK * 2;  // of 128 rows of weights or of activations

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }

// ---- Activations ----

// x [m][k] to float16 times a power of two for each token, so that its largest magnitude is in [2^13, 2^14): nothing overflows
// and small values keep clear of float16's subnormals. `scale` [m]: what the results are to be multiplied by. A block a token.
// `column`, if not null: the column of x that comes at each place.
static __global__ void __launch_bounds__(256) halve_x(const float* __restrict__ x, int k, const int* __restrict__ column, __half2* __restrict__ out, float* __restrict__ scale) {
    PDL_WAIT();
    __shared__ float shared[8];
    const size_t t = blockIdx.x;
    const float* row = x + t * k;
    const auto four = [&](int c) {
        if (!column) return reinterpret_cast<const float4*>(row)[c];
        const int4 at = __ldg(reinterpret_cast<const int4*>(column) + c);
        return make_float4(row[at.x], row[at.y], row[at.z], row[at.w]);
    };
    float largest = 0.f;
    for (int c = threadIdx.x; c < k / 4; c += 256) {
        const float4 v = four(c);
        largest = fmaxf(largest, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    UNROLL for (int o = 16; o; o /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, o));
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = largest;
    __syncthreads();
    UNROLL for (int i = 0; i < 8; ++i) largest = fmaxf(largest, shared[i]);
    int e = 0;
    if (largest > 0.f && largest <= 3e38f) {
        frexpf(largest, &e);
        e -= 14;
    }
    const float by = ldexpf(1.f, -e);
    for (int c = threadIdx.x; c < k / 4; c += 256) {
        const float4 v = four(c);
        const __half2 a = __floats2half2_rn(v.x * by, v.y * by), b = __floats2half2_rn(v.z * by, v.w * by);
        reinterpret_cast<uint2*>(out + t * (k / 2))[c] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
    if (threadIdx.x == 0) scale[t] = ldexpf(1.f, e);
}

// ---- Weights ----

__device__ __forceinline__ __half2 both(float v) { return __float2half2_rn(v); }
__device__ __forceinline__ __half2 as_half2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t bits(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
template <class T>
__device__ __forceinline__ T load(const uint8_t* p) { return __ldg(reinterpret_cast<const T*>(p)); }

__device__ __forceinline__ void prefetch(const uint8_t* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// The bits of 4 rows, in the order of the rows, of an array that holds `BITS` for each of a strip's 16.
template <int BITS>
__device__ __forceinline__ uint32_t packed_rows(const uint8_t* p, int quad) {
    if constexpr (BITS == 8) {
        return load<uint32_t>(p + 4 * quad);
    } else if constexpr (BITS == 4) {
        return load<uint16_t>(p + 2 * quad);
    } else {  // at least two bytes' alignment is all there is
        const int bit = 4 * BITS * quad;
        const auto* at = reinterpret_cast<const uint16_t*>(p) + (bit >> 4);
        const uint32_t low = __ldg(at), high = (bit & 15) + 4 * BITS > 16 ? uint32_t(__ldg(at + 1)) : 0u;
        return (low | high << 16) >> (bit & 15);
    }
}

// The codes of 4 rows in 8 columns, as they lie in a strip (strips.h): `low` has a word a row.
struct Codes {
    uint4 low, high;
};
// Where they lie: `low` moves on by 32 * BITS bytes for 16 columns, `high` lies always as far from it.
template <int BITS>
struct Place {
    const uint8_t* low;
    int high;
    // `strip`: the strip's codes; `c`: the first of the 8 columns; `quad`: which 4 rows
    __device__ __forceinline__ Place(const uint8_t* strip, int c, int quad) {
        const int half = c >> 3 & 1, at = (BITS == 8 ? 128 : BITS >= 4 ? 64 : 0) * half + 16 * quad;
        low = strip + size_t(c >> 4) * (32 * BITS) + at;
        high = BITS == 8 ? 64 : BITS == 6 ? 128 + 16 * quad - at : (BITS == 5 ? 128 : 64) + 16 * half + 2 * quad - at;
    }
    __device__ __forceinline__ void read(Codes& v) const {
        v.low = load<uint4>(low);
        if constexpr (BITS == 8 || BITS == 6) v.high = load<uint4>(low + high);
        if constexpr (BITS == 3 || BITS == 5) v.high.x = load<uint16_t>(low + high), v.high.y = load<uint16_t>(low + high + 8);
    }
};
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// Row i's codes, a byte each: columns 0 to 3 and 4 to 7. `at`: 4 if the 8 columns are the second half of 16, or 0.
template <int BITS>
__device__ __forceinline__ void unpack(const Codes& v, int i, int at, uint32_t& a, uint32_t& b) {
    const uint32_t w = word(v.low, i);
    if constexpr (BITS == 8) {
        a = w, b = word(v.high, i);
    } else if constexpr (BITS >= 4) {
        a = w & 0x0f0f0f0fu, b = w >> 4 & 0x0f0f0f0fu;
    } else {
        a = w >> at & 0x03030303u, b = w >> (at + 2) & 0x03030303u;
    }
    if constexpr (BITS == 3 || BITS == 5) {  // four bits of a mask to one in each byte
        constexpr int TO = BITS - 1;
        a |= ((v.high.x >> 4 * i & 15) * 0x00204081u & 0x01010101u) << TO;
        b |= ((v.high.y >> 4 * i & 15) * 0x00204081u & 0x01010101u) << TO;
    }
    if constexpr (BITS == 6) {
        const uint32_t h = word(v.high, i);
        a |= (h >> at & 0x03030303u) << 4, b |= (h >> (at + 2) & 0x03030303u) << 4;
    }
}

// Element i of 4 float16 numbers in two words, twice.
__device__ __forceinline__ __half2 twice(uint32_t first, uint32_t second, int i) { return as_half2(__byte_perm(first, second, 0x1010 + 0x2222 * i)); }
// 1024 + u, for u below 1024.
__device__ __forceinline__ __half2 from_1024(uint32_t u) { return as_half2((0x6400u + u) * 0x10001u); }

// 4 bytes u to float16 (u - centre) * s + o, rounded once: the float16 with the bits 0x6400 + u is 1024 + u, and `base` is
// 1024 + centre.
template <bool OFFSET>
__device__ __forceinline__ void widen(uint32_t u, __half2 base, __half2 s, __half2 o, uint32_t& first, uint32_t& second) {
    const __half2 a = __hsub2(as_half2(__byte_perm(u, 0x64646464u, 0x4140)), base), b = __hsub2(as_half2(__byte_perm(u, 0x64646464u, 0x4342)), base);
    first = bits(OFFSET ? __hfma2(a, s, o) : __hmul2(a, s));
    second = bits(OFFSET ? __hfma2(b, s, o) : __hmul2(b, s));
}

// ---- Instructions ----

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void bar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(shared_address(bar)) : "memory");
}
__device__ __forceinline__ void bar_expect(uint64_t* bar, uint32_t bytes) {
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
// The copy engine: a tile of matrix `map` at (byte column, row); its bytes count for `bar`.
__device__ __forceinline__ void copy_tile(uint32_t to, const CUtensorMap* map, int col, int row, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(to),
                 "l"(map), "r"(col), "r"(row), "r"(shared_address(bar)) : "memory");
}
// So that the tensor cores see what this thread stored in shared memory.
__device__ __forceinline__ void shared_to_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// Before and after a synchronisation of threads that both use tensor memory.
__device__ __forceinline__ void tmem_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tmem_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// By a whole warp. The address comes back in shared memory.
__device__ __forceinline__ void tmem_alloc(uint32_t* address, uint32_t words) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(shared_address(address)), "r"(words) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_free(uint32_t address, uint32_t words) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(address), "r"(words) : "memory");
}
// 16 words of a thread's own lane.
__device__ __forceinline__ void tmem_load(uint32_t address, float (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]), "=f"(r[8]), "=f"(r[9]),
                   "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
                 : "r"(address) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// Descriptors, bit by bit as in the manual's tables 49 and 51. Activations: by rows, in the copy engine's 128-byte swizzle, whose
// pattern repeats every 8 rows, 1024 bytes. Weights: 8 columns of all rows, 16 bytes a row, 16 unused
// bytes, then the next 8 columns.
constexpr uint64_t ONE = 1;
__device__ __forceinline__ uint64_t activations_at(uint32_t shared) { return shared >> 4 | ONE << 16 | uint64_t(1024 >> 4) << 32 | ONE << 46 | ONE * 2 << 61; }
__device__ __forceinline__ uint64_t weights_at(uint32_t shared) { return shared >> 4 | uint64_t(BN + 1) << 16 | uint64_t(8 * 16 >> 4) << 32 | ONE << 46; }
constexpr uint32_t PRODUCT = 1u << 4 | uint32_t(BN >> 3) << 17 | uint32_t(128 >> 4) << 24;  // float16 x float16 to float32, 16 columns

// 128 tokens by BN rows by 16 columns; `more`: add to what is there.
__device__ __forceinline__ void multiply(uint32_t sums, uint64_t x, uint64_t w, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
                 "}" ::"r"(sums), "l"(x), "l"(w), "r"(PRODUCT), "r"(more) : "memory");
}
// `bar` gets an arrival when all products this thread has started are done.
__device__ __forceinline__ void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(shared_address(bar)) : "memory");
}

// ---- Tiles ----

struct Job {
    const float* scale;
    float* y;
    size_t ldy;
    float* part;      // where the columns are split: [splits][m][n rounded up to 4]
    int m, n, k;
    int split_steps;  // steps of 64 columns in each split but the last
    int sum_steps;    // steps to a sum in tensor memory
};

constexpr int WARPS = 16;                  // that decode, half of them one stage and half the next
constexpr int THREADS = (WARPS + 1) * 32;  // The registers of a processor suffice for one such block.
constexpr int STAGES = 3;
constexpr int SUMS = 2;                    // sets of sums in tensor memory

// H: 1 or 2, how many times 128 tokens
template <int H>
struct Shared {
    alignas(1024) uint8_t x[STAGES][H][TILE_BYTES];
    // 8 columns a uint4. The unused one after each 8 columns' rows has the stores of a warp, 8 columns apart, meet no bank twice.
    uint4 w[STAGES][BK / 8][BN + 1];
    uint64_t x_there[STAGES], w_there[STAGES], used[STAGES];  // a stage's
    uint64_t summed[SUMS], read[SUMS];                        // a set of sums'
    uint32_t tmem;
};

// `Format` has: BITS; Matrix, what the kernel gets to know of the weights, with `codes`; Numbers, the scales and offsets of 4 rows in 8
// columns; Place, which knows where those of 4 rows lie and loads them with read(matrix, column, numbers); and decode(), which makes
// the weights float16.
template <class Format, int H>
__global__ void __launch_bounds__(THREADS) tiles(const __grid_constant__ CUtensorMap x_map, const __grid_constant__ typename Format::Matrix matrix,
                                                 const __grid_constant__ Job job) {
    PDL_WAIT();
    constexpr int BITS = Format::BITS;
    extern __shared__ __align__(1024) uint8_t raw[];
    Shared<H>& sm = *reinterpret_cast<Shared<H>*>(raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (warp == 0) tmem_alloc(&sm.tmem, SUMS * H * BN);
    if (tid == 0) {
        UNROLL for (int s = 0; s < STAGES; ++s) bar_init(sm.x_there + s, 1), bar_init(sm.w_there + s, WARPS / 2), bar_init(sm.used + s, 1);
        UNROLL for (int s = 0; s < SUMS; ++s) bar_init(sm.summed + s, 1), bar_init(sm.read + s, WARPS);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = sm.tmem;

    // Which tile: 4 neighbours in n take turns with all of m, so that blocks at work together share W in the cache.
    int bn = blockIdx.x, bm = blockIdx.y;
    if (gridDim.y > 1) {
        const int i = bm * gridDim.x + bn, group = i / (4 * gridDim.y), in = i - group * 4 * gridDim.y, wide = min(4, int(gridDim.x) - group * 4);
        bm = in / wide, bn = group * 4 + in % wide;
    }
    const int r0 = bn * BN, t0 = bm * H * 128, high = min(H, up(job.m - t0, 128));  // tiles of 128 tokens that hold any
    const int first = blockIdx.z * job.split_steps, steps = min(job.split_steps, up(job.k, BK) - first), sum_steps = job.sum_steps;

    if (warp < WARPS) {
        const int turn = warp / (WARPS / 2), quad = lane & 3, place = lane >> 2, row = warp % (WARPS / 2) * 16 + quad * 4;
        const int strip = (r0 + row) / 16, begin = (first + turn) * BK + place * 8, end = r0 + row < job.n ? min(job.k, (first + steps) * BK) : 0;
        const uint8_t* W = matrix.codes + size_t(strip) * job.k * (2 * BITS);
        Place<BITS> codes_at(W, begin, quad);
        const typename Format::Place numbers_at(matrix, strip, quad);
        Codes codes{};
        typename Format::Numbers numbers{};
        // what lies at column c and up, and into the cache the codes 256 columns further on
        auto read = [&](int c) {
            codes_at.read(codes);
            codes_at.low += 2 * BK * (2 * BITS);
            numbers_at.read(matrix, c, numbers);
            const int later = (c & -BK) + 256;
            if (lane < BITS && later < job.k) prefetch(W + size_t(later) * (2 * BITS) + 128 * lane);
        };
        // A thread adds up H times 32 sums in its registers, from word `part` * 32 of a set. 128 words are the outputs for 128 tokens.
        const int part = warp / 4 * H;
        float total[H][32];
        UNROLL for (int q = 0; q < H; ++q)
            UNROLL for (int e = 0; e < 32; ++e) total[q][e] = 0.f;
        int done = 0;  // sums read
        auto read_sums = [&] {
            const int u = done % SUMS;
            bar_wait(sm.summed + u, done / SUMS & 1);
            tmem_after_sync();
            UNROLL for (int q = 0; q < H; ++q)
                UNROLL for (int half = 0; half < 32; half += 16) {
                    float v[16];
                    tmem_load(tmem + u * (H * BN) + (part + q) * 32 + half, v);
                    UNROLL for (int e = 0; e < 16; ++e) total[q][half + e] += v[e];
                }
            tmem_before_sync();
            __syncwarp();
            if (lane == 0) bar_arrive(sm.read + u);
            ++done;
        };

        int s = turn, c = begin;
        if (c < end) read(c);
        uint32_t used_phase = 1;
        for (int step = turn; step < steps; step += 2) {
            if (step >= STAGES) bar_wait(sm.used + s, used_phase);
            if (tid == turn * (WARPS / 2 * 32)) {
                bar_expect(sm.x_there + s, high * min(job.m, 128) * (BK * 2));
                UNROLL for (int h = 0; h < H; ++h)
                    if (h < high) copy_tile(shared_address(sm.x[s][h]), &x_map, (first + step) * (BK * 2), t0 + h * 128, sm.x_there + s);
            }
            uint4* to = &sm.w[s][place][row];
            if (c < end) {
                Format::decode(matrix, numbers, [&](int i, uint32_t& a, uint32_t& b) { unpack<BITS>(codes, i, place * 4 & 4, a, b); }, [&](int i, uint4 w) { to[i] = w; });
            } else {
                UNROLL for (int i = 0; i < 4; ++i) to[i] = make_uint4(0, 0, 0, 0);
            }
            c += 2 * BK;
            if (c < end) read(c);  // it comes while this thread does what follows
            shared_to_async();
            __syncwarp();
            if (lane == 0) bar_arrive(sm.w_there + s);
            if ((s += 2) >= STAGES) s -= STAGES, used_phase ^= 1;
            // a sum is read when all stages this thread may fill before it is done are full
            if (step + 2 > (done + 1) * sum_steps + STAGES - 2) read_sums();
        }
        while (done < up(steps, sum_steps)) read_sums();

        UNROLL for (int q = 0; q < H; ++q) {
            const int t = t0 + (part + q) / 4 * 128 + tid % 128, r = r0 + (part + q) % 4 * 32;
            if (t >= job.m) continue;
            const float by = job.scale[t];
            float* to = (gridDim.z == 1 ? job.y + t * job.ldy : job.part + (size_t(blockIdx.z) * job.m + t) * (up(job.n, 4) * 4)) + r;
            const bool quads = (reinterpret_cast<uintptr_t>(to) & 15) == 0;
            UNROLL for (int e = 0; e < 32; e += 4) {
                const int left = job.n - r - e;
                const float4 v = make_float4(total[q][e] * by, total[q][e + 1] * by, total[q][e + 2] * by, total[q][e + 3] * by);
                if (quads && left >= 4) {
                    *reinterpret_cast<float4*>(to + e) = v;
                } else {
                    if (left > 0) to[e] = v.x;
                    if (left > 1) to[e + 1] = v.y;
                    if (left > 2) to[e + 2] = v.z;
                    if (left > 3) to[e + 3] = v.w;
                }
            }
        }
    } else if (lane == 0) {
        // this one thread sets the pace: no divisions, and the descriptors are made before the waiting
        const uint64_t x0 = activations_at(shared_address(sm.x)), w0 = weights_at(shared_address(sm.w));
        int s = 0, u = 0, left = sum_steps;
        uint32_t phase = 0, read_phase = 1, more = 0;  // of the barriers' next turn; whether to add to a sum
        bool again = false;                            // whether all sets of sums were in use before
        for (int step = 0; step < steps; ++step) {
            const uint64_t x = x0 + s * (H * TILE_BYTES >> 4), w = w0 + s * (BK / 8 * (BN + 1));
            const uint32_t sums = tmem + u * (H * BN);
            if (!more && again) {
                bar_wait(sm.read + u, read_phase);
                tmem_after_sync();
            }
            bar_wait(sm.x_there + s, phase);
            bar_wait(sm.w_there + s, phase);
            UNROLL for (int q = 0; q < BK / 16; ++q) {
                UNROLL for (int h = 0; h < H; ++h)
                    if (h < high) multiply(sums + h * BN, x + (h * (TILE_BYTES >> 4) + q * 2), w + q * (2 * (BN + 1)), more);
                more = 1;
            }
            commit(sm.used + s);
            if (++s == STAGES) s = 0, phase ^= 1;
            if (--left == 0 || step + 1 == steps) {
                commit(sm.summed + u);
                more = 0, left = sum_steps;
                if (++u == SUMS) u = 0, read_phase ^= 1, again = true;
            }
        }
    }

    tmem_before_sync();
    __syncthreads();
    if (warp == 0) {
        tmem_after_sync();
        tmem_free(tmem, SUMS * H * BN);
    }
}

// The splits' sums, four outputs a thread.
static __global__ void __launch_bounds__(256) add_splits(const float4* __restrict__ part, int splits, int m, int n, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    const size_t quads = up(n, 4);
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < m * quads; i += size_t(gridDim.x) * 256) {
        const size_t t = i / quads;
        const int r = int(i % quads) * 4;
        float4 s = part[i];
        for (int p = 1; p < splits; ++p) {
            const float4 v = part[p * m * quads + i];
            s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
        }
        float* to = y + t * ldy + r;
        to[0] = s.x;
        if (r + 1 < n) to[1] = s.y;
        if (r + 2 < n) to[2] = s.z;
        if (r + 3 < n) to[3] = s.w;
    }
}

// ---- Launching ----

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

inline int attribute(cudaDeviceAttr a) {
    int dev = 0, v = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&v, a, dev), "cudaDeviceGetAttribute");
    return v;
}

template <class... KArgs, class... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, cudaStream_t stream, Args... args) {
    if (shared) check(cudaFuncSetAttribute((const void*)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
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
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

// The copy engine's description of the activations, for tiles of `high` rows by 128 bytes. What lies outside comes as zeros.
inline CUtensorMap describe(const void* p, size_t row_bytes, size_t m, int high) {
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
    const cuuint64_t size[2] = {row_bytes, m}, stride[1] = {row_bytes};
    const cuuint32_t box[2] = {BK * 2, cuuint32_t(high)}, step[2] = {1, 1};
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), size, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("the copy engine cannot read these activations");
    return map;
}

// How the work is shared out: tiles of `high` times 128 tokens, and the columns in splits of `steps` steps.
struct Shares {
    int high, splits, steps;
};
inline Shares share(int n, int k, int m) {
    const int sms = attribute(cudaDevAttrMultiProcessorCount), all = up(k, BK);
    const double each = std::max(0.04, m / 1600. * std::max(1., 32. / all));  // what a split adds, of a tile's time
    // The least time, in steps of a tile for 128 tokens; one for 256 takes about 1.55 times as long. The columns are split as long as
    // that shares the work out more evenly. Each split costs a tile's beginning and end, about as much as 11 steps, the writing
    // of all its results and adding them up. Measured.
    Shares best = {};
    double least = 0;
    for (int high = m > 128 ? 2 : 1; high; --high) {
        const int tiles = up(n, BN) * up(m, high * 128);
        for (int sp = 1; sp == 1 || ((high == 1 || tiles < sms) && sp <= 16 && all / sp >= 4); ++sp) {
            const int steps = up(all, sp), splits = up(all, steps);
            const double cost = (high == 2 ? 1.55 : 1.) * up(tiles * splits, sms) * (steps + 11.) * (splits > 1 ? 1 + each * splits : 1.);
            if (!best.high || cost < least) least = cost, best = {high, splits, steps};
        }
    }
    return best;
}

inline size_t x_bytes(int k, int m) { return size_t(m) * k * 2; }
inline size_t scale_bytes(int m) { return size_t(up(m, 4)) * 16; }
inline size_t scratch_bytes(int n, int k, int m) {
    const int splits = share(n, k, m).splits;
    return x_bytes(k, m) + scale_bytes(m) + (splits > 1 ? size_t(splits) * m * up(n, 4) * 16 : 0);
}

template <class Format>
void launch_product(const typename Format::Matrix& w, int n, int k, const int* column, const float* x, int m, float* y, size_t ldy, void* scratch,
                    cudaStream_t stream) {
    uint8_t* room = static_cast<uint8_t*>(scratch);
    float *scale = reinterpret_cast<float*>(room + x_bytes(k, m)), *part = reinterpret_cast<float*>(room + x_bytes(k, m) + scale_bytes(m));
    launch(halve_x, dim3(m), 256, 0, stream, x, k, column, reinterpret_cast<__half2*>(scratch), scale);
    const Shares by = share(n, k, m);
    const CUtensorMap x_map = describe(scratch, size_t(k) * 2, m, std::min(m, 128));
    const Job job = {scale, y, ldy, part, m, n, k, by.steps, k > 512 && n >= 16 ? 4 : 2};
    const dim3 grid(up(n, BN), up(m, by.high * 128), by.splits);
    if (by.high == 2) launch(tiles<Format, 2>, grid, THREADS, sizeof(Shared<2>), stream, x_map, w, job);
    else launch(tiles<Format, 1>, grid, THREADS, sizeof(Shared<1>), stream, x_map, w, job);
    if (by.splits > 1) launch(add_splits, dim3(std::min<size_t>((size_t(m) * up(n, 4) + 255) / 256, 65535)), 256, 0, stream, reinterpret_cast<const float4*>(part), by.splits, m, n, y, ldy);
}

// Whether the current device and this binary have the instructions.
template <class Format>
bool available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, tiles<Format, 1>) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

}  // namespace strip_tiles
