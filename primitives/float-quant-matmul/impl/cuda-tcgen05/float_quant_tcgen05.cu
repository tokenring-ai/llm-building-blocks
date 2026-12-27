// See float_quant_tcgen05.h.
//
// - NVFP4, up to 8 tokens with a small matrix: `rows`, float16 products of whole blocks of 16 columns, a lane a block.
// - Else: `tiles`, 128 tokens by 128 rows on the 5th generation of tensor cores. There a single thread starts a
//   product of whole tiles in shared memory, which adds to sums in a memory of its own ("tensor memory",
//   TMEM: 128 lanes of 512 words a processor). A block of threads works as a pipeline of three:
//     warp 4      has the copy engine bring tiles of 256 columns (NVFP4) or 128 (MXFP4, MXFP8) into a ring of stages in shared memory
//     warp 5      copies a stage's scales into tensor memory and starts its products
//     warps 0-3   read the sums, a lane of tensor memory a thread, and write the results
//   A block stays for all of its processor's tiles. Barriers in shared memory count what each step needs.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "float_quant_tcgen05.h"

#include <algorithm>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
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

enum { NVFP4 = 0, MXFP4 = 4, MXFP8 = 5 };  // the specification's `format`

constexpr int BM = 128, BN = 128;         // tokens and rows of a tile
constexpr int ROW_BYTES = 128;            // of a tile's codes in shared memory, for tokens and rows alike
constexpr int CODE_BYTES = 128 * ROW_BYTES;
constexpr int ATOM = 512;                 // bytes of the scales of 128 rows by 4 groups of columns, in the tensor cores' order

// What a format's tiles are like. The products of MXFP4 and MXFP8 take a column a byte, those of NVFP4 two.
template <int Format>
struct Kind {
    static constexpr int GROUP = 32;      // columns to a scale
    static constexpr int BK = 128;        // columns of a tile
    static constexpr int DEEP = 32;       // columns of a product
};
template <>
struct Kind<NVFP4> {
    static constexpr int GROUP = 16, BK = 256, DEEP = 64;
};
__host__ __device__ constexpr int columns_of(int format) { return format == NVFP4 ? Kind<NVFP4>::BK : Kind<MXFP4>::BK; }
__host__ __device__ constexpr int group_of(int format) { return format == NVFP4 ? Kind<NVFP4>::GROUP : Kind<MXFP4>::GROUP; }

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr int whole(int a, int b) { return up(a, b) * b; }

// Where the scale of row r, group g of columns lies, in rows of so many groups (a multiple of 4): in atoms of 128
// rows by 4 groups, each 32 lanes of 16 bytes, of which every four hold the scales of one row.
__device__ __forceinline__ size_t scale_at(int r, int g, int groups) {
    return size_t(r / 128) * groups * 128 + (g / 4) * ATOM + (r % 32) * 16 + r / 32 % 4 * 4 + g % 4;
}

// ---- Preparing ----

// Scales [n][own] to atoms of rows of `groups`, zeros where there is no row or column. A thread a word.
__global__ void __launch_bounds__(256) pack_scales(const uint8_t* __restrict__ scale, int n, int own, int groups, uint8_t* __restrict__ out) {
    PDL_WAIT();
    const int words = groups / 4;
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(whole(n, BN)) * words) return;
    const int r = int(i / words), g = int(i % words) * 4;
    uint32_t v = 0;
    UNROLL for (int b = 0; b < 4; ++b)
        if (r < n && g + b < own) v |= uint32_t(scale[size_t(r) * own + g + b]) << (8 * b);
    *reinterpret_cast<uint32_t*>(out + scale_at(r, g, groups)) = v;
}

// Codes in rows of so many 8-byte words to rows of `wide` words, the rest zeros.
__global__ void __launch_bounds__(256) pack_codes(const uint64_t* __restrict__ W, int n, int words, int wide, uint64_t* __restrict__ out) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(n) * wide) return;
    const size_t r = i / wide, c = i % wide;
    out[i] = c < size_t(words) ? W[r * words + c] : 0;
}

// Activations to codes [m][kp / 2] and scales, a thread 16 columns; zeros after column k. ATOMS: the scales in the
// tensor cores' order, else [m][kp / 16]. Each operation is the specification's, in its order.
template <bool ATOMS>
__global__ void __launch_bounds__(128) quantize(const float* __restrict__ x, int m, int k, float x_scale, uint8_t* __restrict__ code, uint8_t* __restrict__ scale) {
    PDL_WAIT();
    const int groups = whole(k, Kind<NVFP4>::BK) / 16;
    const size_t i = size_t(blockIdx.x) * 128 + threadIdx.x;
    if (i >= size_t(m) * groups) return;
    const int t = int(i / groups), g = int(i % groups);
    float v[16], most = 0.f;
    const float4* from = reinterpret_cast<const float4*>(x + size_t(t) * k + g * 16);
    UNROLL for (int j = 0; j < 4; ++j) {
        const float4 q = g < k / 16 ? from[j] : make_float4(0.f, 0.f, 0.f, 0.f);
        v[4 * j] = q.x, v[4 * j + 1] = q.y, v[4 * j + 2] = q.z, v[4 * j + 3] = q.w;
    }
    UNROLL for (int j = 0; j < 16; ++j) most = fmaxf(most, fabsf(v[j]));
    __nv_fp8_e4m3 s8;
    s8.__x = __nv_cvt_float_to_fp8(fminf(most / 6.f * x_scale, 448.f), __NV_SATFINITE, __NV_E4M3);
    const float s = float(s8) / x_scale;
    uint32_t word[2] = {0, 0};
    UNROLL for (int j = 0; j < 16; ++j) {
        const float q = s > 0.f ? fminf(fmaxf(v[j] / s, -6.f), 6.f) : 0.f;
        word[j / 8] |= uint32_t(__nv_cvt_float_to_fp4(q, __NV_E2M1, cudaRoundNearest) & 15) << (j % 8 * 4);
    }
    reinterpret_cast<uint2*>(code)[i] = make_uint2(word[0], word[1]);
    scale[ATOMS ? scale_at(t, g, groups) : i] = s8.__x;
}

// 32 values to MXFP8: codes, and the scale's byte. `v` becomes what is left of them, which float32 holds exactly.
__device__ __forceinline__ uint8_t round_mxfp8(float (&v)[32], uint32_t (&word)[8]) {
    float most = 0.f;
    UNROLL for (int j = 0; j < 32; ++j) most = fmaxf(most, fabsf(v[j]));
    int e;
    const float f = frexpf(most, &e);
    e -= f <= 0.875f ? 9 : 8;  // the least e with most <= 448 * 2^e = 0.875 * 2^(e + 9)
    if (most == 0.f || e < -126) {
        UNROLL for (int j = 0; j < 8; ++j) word[j] = 0;
        return 0;
    }
    const float up = __uint_as_float(uint32_t(127 - e) << 23), down = __uint_as_float(uint32_t(127 + e) << 23);
    UNROLL for (int j = 0; j < 32; j += 2) {
        const __nv_fp8x2_storage_t two = __nv_cvt_float2_to_fp8x2(make_float2(v[j] * up, v[j + 1] * up), __NV_SATFINITE, __NV_E4M3);
        const float2 back = __half22float2(__nv_cvt_fp8x2_to_halfraw2(two, __NV_E4M3));
        v[j] = fmaf(-back.x, down, v[j]), v[j + 1] = fmaf(-back.y, down, v[j + 1]);
        if (j % 4 == 0) word[j / 4] = two;
        else word[j / 4] |= uint32_t(two) << 16;
    }
    return uint8_t(e + 127);
}

// Activations to one or two MXFP8 numbers, a thread 32 columns: codes [numbers][m][kp] and scales in atoms, each number's `scale_bytes` long.
template <int Numbers>
__global__ void __launch_bounds__(128) quantize_mx(const float* __restrict__ x, int m, int k, uint8_t* __restrict__ code, uint8_t* __restrict__ scale, size_t scale_bytes) {
    PDL_WAIT();
    const int groups = whole(k, Kind<MXFP8>::BK) / 32;
    const size_t i = size_t(blockIdx.x) * 128 + threadIdx.x, all = size_t(m) * groups;
    if (i >= all) return;
    const int t = int(i / groups), g = int(i % groups);
    float v[32];
    const float4* from = reinterpret_cast<const float4*>(x + size_t(t) * k + g * 32);
    UNROLL for (int j = 0; j < 8; ++j) {
        const float4 q = g < k / 32 ? from[j] : make_float4(0.f, 0.f, 0.f, 0.f);
        v[4 * j] = q.x, v[4 * j + 1] = q.y, v[4 * j + 2] = q.z, v[4 * j + 3] = q.w;
    }
    UNROLL for (int d = 0; d < Numbers; ++d) {
        uint32_t w[8];
        scale[d * scale_bytes + scale_at(t, g, groups)] = round_mxfp8(v, w);
        uint4* to = reinterpret_cast<uint4*>(code + (d * all + i) * 32);
        to[0] = make_uint4(w[0], w[1], w[2], w[3]), to[1] = make_uint4(w[4], w[5], w[6], w[7]);
    }
}

// ---- A few tokens ----

__device__ __forceinline__ float e4m3(uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return float(v);
}

// Sixteen products of FP4 numbers; the sums of eight are exact in float16.
__device__ __forceinline__ float dot16(uint64_t a, uint64_t b) {
    __half2 sum = __float2half2_rn(0.f);
    UNROLL for (int j = 0; j < 8; ++j)
        sum = __hfma2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(a >> (8 * j)), __NV_E2M1), __nv_cvt_fp4x2_to_halfraw2(uint8_t(b >> (8 * j)), __NV_E2M1), sum);
    return __low2float(sum) + __high2float(sum);
}

// Grid (n / 16, m): a warp 4 rows of W, a lane every 32nd group of 16 columns. The token is copied to shared memory first.
__global__ void __launch_bounds__(128) rows(const uint64_t* __restrict__ W, int stride, const uint8_t* __restrict__ w_scale, const uint4* __restrict__ x,
                                            const uint4* __restrict__ x_scale, int n, int k, float last, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    constexpr int R = 4;
    extern __shared__ __align__(16) uint8_t shared[];
    const int kp = whole(k, Kind<NVFP4>::BK), t = blockIdx.y, lane = threadIdx.x & 31;
    uint4 *xs = reinterpret_cast<uint4*>(shared), *ss = xs + kp / 32;
    for (int i = threadIdx.x; i < kp / 32; i += 128) xs[i] = x[size_t(t) * (kp / 32) + i];
    for (int i = threadIdx.x; i < kp / 256; i += 128) ss[i] = x_scale[size_t(t) * (kp / 256) + i];
    __syncthreads();
    const int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    if (r0 >= n) return;
    float sum[R] = {0.f, 0.f, 0.f, 0.f};
    for (int g = lane; g < k / 16; g += 32) {
        const uint64_t a = reinterpret_cast<const uint64_t*>(xs)[g];
        const float s = e4m3(reinterpret_cast<const uint8_t*>(ss)[g]);
        UNROLL for (int r = 0; r < R; ++r)
            if (r0 + r < n) sum[r] = fmaf(dot16(a, W[size_t(r0 + r) * stride + g]), s * e4m3(w_scale[scale_at(r0 + r, g, kp / 16)]), sum[r]);
    }
    UNROLL for (int r = 0; r < R; ++r) {
        UNROLL for (int o = 16; o; o /= 2) sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], o);
        if (lane == 0 && r0 + r < n) y[size_t(t) * ldy + r0 + r] = sum[r] * last;
    }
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
// The copy engine: a tile of matrix `map` at (byte column, row), or plain bytes; they count for `bar`.
__device__ __forceinline__ void copy_tile(uint32_t to, const CUtensorMap* map, int col, int row, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(to),
                 "l"(map), "r"(col), "r"(row), "r"(shared_address(bar)) : "memory");
}
__device__ __forceinline__ void copy_bytes(uint32_t to, const void* from, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(to), "l"(from), "r"(bytes),
                 "r"(shared_address(bar)) : "memory");
}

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
// 32 words of a thread's own lane.
__device__ __forceinline__ void tmem_load(uint32_t address, float (&r)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]), "=f"(r[8]), "=f"(r[9]),
                   "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
                   "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]), "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]), "=f"(r[28]), "=f"(r[29]),
                   "=f"(r[30]), "=f"(r[31])
                 : "r"(address) : "memory");
}
__device__ __forceinline__ void tmem_loaded() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

// Descriptors, bit by bit as in the manual's tables 49 and 53. Codes: by rows, in the copy engine's 128-byte swizzle, whose pattern
// repeats every 8 rows, 1024 bytes. Scales: an atom, not swizzled.
constexpr uint64_t ONE = 1;
__device__ __forceinline__ uint64_t codes_at(uint32_t shared) { return shared >> 4 | ONE << 16 | uint64_t(1024 >> 4) << 32 | ONE << 46 | ONE * 2 << 61; }
__device__ __forceinline__ uint64_t atom_at(uint32_t shared) { return shared >> 4 | ONE << 16 | uint64_t(128 >> 4) << 32 | ONE << 46; }
constexpr uint32_t SIZE = uint32_t(BN >> 3) << 17 | uint32_t(BM >> 7) << 27;
constexpr uint32_t PRODUCT = SIZE | 1u << 7 | 1u << 10;  // E2M1 x E2M1, scales E4M3, 64 columns
// Table 52. E4M3 x E2M1 or E4M3, scales E8M0, 32 columns; the q-th scale of each word is taken.
template <int Format>
__device__ __forceinline__ uint32_t product_mx(uint32_t q) {
    return SIZE | (Format == MXFP4 ? 5u : 0u) << 10 | 1u << 23 | q << 4 | q << 29;
}

// An atom of scales from shared memory to 4 words of tensor memory in all 128 lanes.
__device__ __forceinline__ void copy_atom(uint32_t tmem, uint64_t atom) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(atom) : "memory");
}
// 128 tokens by 128 rows by 64 or 32 columns; `more`: add to what is there.
__device__ __forceinline__ void multiply(uint32_t sums, uint64_t x, uint64_t w, uint32_t x_scale, uint32_t w_scale, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %6, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n"
                 "}" ::"r"(sums), "l"(x), "l"(w), "r"(PRODUCT), "r"(x_scale), "r"(w_scale), "r"(more) : "memory");
}
__device__ __forceinline__ void multiply_mx(uint32_t sums, uint64_t x, uint64_t w, uint32_t product, uint32_t x_scale, uint32_t w_scale, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %6, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n"
                 "}" ::"r"(sums), "l"(x), "l"(w), "r"(product), "r"(x_scale), "r"(w_scale), "r"(more) : "memory");
}
// `bar` gets an arrival when all products and copies this thread has started are done.
__device__ __forceinline__ void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(shared_address(bar)) : "memory");
}

// ---- Tiles ----

struct Job {
    const uint8_t *x_scale, *w_scale;
    size_t next_scales;     // bytes from the scales of an activation's first number to those of its second
    float* y;
    size_t ldy;
    float* part;            // where the columns are split: [splits][m][n rounded up to 4]
    int m, n, steps;          // tiles of columns
    int splits, split_steps;  // tiles of columns in each split but the last
    int sum_steps;            // steps to a sum in tensor memory
    float last;             // what each result is multiplied by
};

struct Tile {
    int split, t, r, first, end;  // tile of tokens, tile of rows, steps
};
// The i-th of all tiles: 8 tiles of tokens take turns while the rows go by, so that neighbours in time share W in the cache.
__device__ __forceinline__ Tile tile(const Job& j, int i) {
    const int mt = up(j.m, BM), nt = up(j.n, BN);
    Tile a;
    a.split = i / (mt * nt);
    i %= mt * nt;
    const int group = i / (8 * nt), in = i - group * 8 * nt, tall = min(8, mt - group * 8);
    a.t = group * 8 + in % tall, a.r = in / tall;
    a.first = a.split * j.split_steps, a.end = min(a.first + j.split_steps, j.steps);
    return a;
}

constexpr int SUMS = 3;                  // tiles of sums in tensor memory
constexpr uint32_t WORDS = 512;          // of tensor memory: the sums, then two sets of scales

// A stage in shared memory: the codes of the activations' numbers, those of W, the activations' scales, those of W.
template <int Format, int Numbers>
struct Stage {
    static constexpr int SCALES = Kind<Format>::BK / Kind<Format>::GROUP / 4 * ATOM;
    static constexpr int X_SCALES = (Numbers + 1) * CODE_BYTES, W_SCALES = X_SCALES + Numbers * SCALES;
    static constexpr int FILLED = W_SCALES + SCALES, BYTES = (FILLED + 1023) / 1024 * 1024;
    static constexpr int COUNT = Numbers == 1 ? 5 : 4;
    static constexpr uint32_t SHARED = COUNT * (BYTES + 16) + SUMS * 16 + 16;
};

template <int Format, int Numbers>
__global__ void __launch_bounds__(192, 1) tiles(const __grid_constant__ CUtensorMap x_map, const __grid_constant__ CUtensorMap w_map, const __grid_constant__ Job job) {
    using S = Stage<Format, Numbers>;
    constexpr int STAGES = S::COUNT, STAGE_BYTES = S::BYTES, BK = Kind<Format>::BK, DEEP = Kind<Format>::DEEP;
    PDL_WAIT();
    extern __shared__ __align__(1024) uint8_t shared[];
    uint64_t *full = reinterpret_cast<uint64_t*>(shared + STAGES * STAGE_BYTES), *empty = full + STAGES;  // a stage's
    uint64_t *summed = empty + STAGES, *read = summed + SUMS;                                                // a tile of sums'
    uint32_t* address = reinterpret_cast<uint32_t*>(read + SUMS);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) tmem_alloc(address, WORDS);
    if (threadIdx.x == 0) {
        UNROLL for (int s = 0; s < STAGES; ++s) bar_init(full + s, 1), bar_init(empty + s, 1);
        UNROLL for (int s = 0; s < SUMS; ++s) bar_init(summed + s, 1), bar_init(read + s, 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = *address, memory = shared_address(shared);
    const int all = up(job.m, BM) * up(job.n, BN) * job.splits;
    const size_t scale_row = size_t(job.steps) * S::SCALES;  // of a tile's 128 rows

    if (warp == 4) {
        if (lane == 0) {
            int count = 0;
            // of MXFP4's half bytes only what is copied counts, not the gaps between
            const uint32_t bytes = S::FILLED - Numbers * (BM - min(job.m, BM)) * ROW_BYTES - (Format == MXFP4 ? CODE_BYTES / 2 : 0);
            for (int i = blockIdx.x; i < all; i += gridDim.x) {
                const Tile a = tile(job, i);
                for (int step = a.first; step < a.end; ++step, ++count) {
                    const int s = count % STAGES;
                    if (count >= STAGES) bar_wait(empty + s, (count / STAGES - 1) & 1);
                    const uint32_t to = memory + s * STAGE_BYTES;
                    bar_expect(full + s, bytes);
                    // a step is 128 of the map's elements: bytes, or for MXFP4's weights half bytes
                    UNROLL for (int d = 0; d < Numbers; ++d) {
                        copy_tile(to + d * CODE_BYTES, &x_map, step * 128, a.t * BM + d * job.m, full + s);
                        copy_bytes(to + S::X_SCALES + d * S::SCALES, job.x_scale + d * job.next_scales + a.t * scale_row + step * S::SCALES, S::SCALES, full + s);
                    }
                    copy_tile(to + Numbers * CODE_BYTES, &w_map, step * 128, a.r * BN, full + s);
                    copy_bytes(to + S::W_SCALES, job.w_scale + a.r * scale_row + step * S::SCALES, S::SCALES, full + s);
                }
            }
        }
    } else if (warp == 5) {
        if (lane == 0) {
            // this one thread sets the pace: no divisions, and a stage's descriptors are made once
            int s = 0, u = 0, slot = 0;
            uint32_t full_phase = 0, read_phase = 1;  // of the barriers' next turn
            bool used = false;                        // whether all tiles of sums were in use before
            for (int i = blockIdx.x; i < all; i += gridDim.x) {
                const Tile a = tile(job, i);
                for (int step = a.first; step < a.end;) {
                    if (used) {
                        bar_wait(read + u, read_phase);
                        tmem_after_sync();
                    }
                    const int end = min(step + job.sum_steps, a.end);
                    const uint32_t sums = tmem + u * BN;
                    for (uint32_t more = 0; step < end; ++step, more = 1) {
                        bar_wait(full + s, full_phase);
                        tmem_after_sync();
                        const uint32_t from = memory + s * STAGE_BYTES, scales = tmem + SUMS * BN + slot;
                        const uint64_t x = codes_at(from), w = x + (Numbers * CODE_BYTES >> 4), x_atoms = atom_at(from + S::X_SCALES), w_atoms = atom_at(from + S::W_SCALES);
                        // the products and copies of one thread see each other's tensor memory in order, so two sets of scales are enough
                        if constexpr (Format == NVFP4) {
                            UNROLL for (int q = 0; q < BK / DEEP; ++q) {
                                copy_atom(scales + q * 4, x_atoms + q * (ATOM >> 4));
                                copy_atom(scales + 16 + q * 4, w_atoms + q * (ATOM >> 4));
                                multiply(sums, x + q * 2, w + q * 2, scales + q * 4, scales + 16 + q * 4, more + q);
                            }
                        } else {
                            copy_atom(scales + 16, w_atoms);
                            UNROLL for (int d = 0; d < Numbers; ++d) copy_atom(scales + d * 4, x_atoms + d * (ATOM >> 4));
                            // the small second numbers first: what a sum loses goes with its size
                            for (int d = Numbers - 1; d >= 0; --d, more = 1)
                                UNROLL for (int q = 0; q < BK / DEEP; ++q)
                                    multiply_mx(sums, x + d * (CODE_BYTES >> 4) + q * 2, w + q * 2, product_mx<Format>(q), scales + d * 4, scales + 16, more + q);
                        }
                        commit(empty + s);
                        slot ^= 32;
                        if (++s == STAGES) s = 0, full_phase ^= 1;
                    }
                    commit(summed + u);
                    if (++u == SUMS) u = 0, read_phase ^= 1, used = true;
                }
            }
        }
    } else {
        int sums = 0;
        for (int i = blockIdx.x; i < all; i += gridDim.x) {
            const Tile a = tile(job, i);
            const int t = a.t * BM + threadIdx.x, r0 = a.r * BN;
            float sum[4][32];
            UNROLL for (int q = 0; q < 4; ++q)
                UNROLL for (int e = 0; e < 32; ++e) sum[q][e] = 0.f;
            for (int step = a.first; step < a.end; step += job.sum_steps, ++sums) {
                const int u = sums % SUMS;
                bar_wait(summed + u, (sums / SUMS) & 1);
                tmem_after_sync();
                UNROLL for (int q = 0; q < 4; ++q) {
                    float v[32];
                    tmem_load(tmem + u * BN + q * 32, v);
                    tmem_loaded();
                    UNROLL for (int e = 0; e < 32; ++e) sum[q][e] += v[e];
                }
                tmem_before_sync();
                __syncwarp();
                if (lane == 0) bar_arrive(read + u);
            }
            if (t >= job.m) continue;
            const bool whole_result = job.splits == 1;
            float* to = whole_result ? job.y + t * job.ldy + r0 : job.part + (size_t(a.split) * job.m + t) * whole(job.n, 4) + r0;
            const float by = whole_result ? job.last : 1.f;
            const int valid = whole_result ? job.n - r0 : whole(job.n, 4) - r0;
            const bool quads = (reinterpret_cast<uintptr_t>(to) & 15) == 0;
            UNROLL for (int q = 0; q < 4; ++q)
                UNROLL for (int e = 0; e < 32; e += 4) {
                    const int c = q * 32 + e;
                    const float4 v = make_float4(sum[q][e] * by, sum[q][e + 1] * by, sum[q][e + 2] * by, sum[q][e + 3] * by);
                    if (quads && c + 4 <= valid) {
                        *reinterpret_cast<float4*>(to + c) = v;
                    } else {
                        if (c < valid) to[c] = v.x;
                        if (c + 1 < valid) to[c + 1] = v.y;
                        if (c + 2 < valid) to[c + 2] = v.z;
                        if (c + 3 < valid) to[c + 3] = v.w;
                    }
                }
        }
    }

    tmem_before_sync();
    __syncthreads();
    if (warp == 0) {
        tmem_after_sync();
        tmem_free(tmem, WORDS);
    }
}

// The splits' sums, four outputs a thread.
__global__ void __launch_bounds__(256) add_splits(const float* __restrict__ part, int splits, int m, int n, float last, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, quads = up(n, 4);
    if (i >= m * quads) return;
    const size_t t = i / quads;
    const int r = int(i % quads) * 4;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < splits; ++p) {
        const float4 v = reinterpret_cast<const float4*>(part)[p * m * quads + i];
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
    }
    float* to = y + t * ldy + r;
    to[0] = s.x * last;
    if (r + 1 < n) to[1] = s.y * last;
    if (r + 2 < n) to[2] = s.z * last;
    if (r + 3 < n) to[3] = s.w * last;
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

template <class... KArgs, class... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, cudaStream_t stream, Args... args) {
    if (shared > 48 << 10) check(cudaFuncSetAttribute((const void*)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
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

// The copy engine's description of a matrix of bytes, for tiles of `high` rows by 128 bytes. What lies outside comes as zeros,
// but takes as long: with few tokens a tile has no more rows than there are.
// HALVES: of half bytes, 16 of which come as 8 bytes and 8 that mean nothing, as the products of MXFP4 want them.
CUtensorMap describe(const void* p, size_t row_bytes, size_t n, int high, bool halves = false) {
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
    const cuuint64_t size[2] = {halves ? row_bytes * 2 : row_bytes, n}, stride[1] = {row_bytes};
    const cuuint32_t box[2] = {ROW_BYTES, cuuint32_t(high)}, step[2] = {1, 1};
    if (encode(&map, halves ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), size, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("the copy engine cannot read this matrix");
    return map;
}

// Whether `rows` is faster, as measured on Thor: it reads W once for each token, the tiles once for 128.
bool few(int n, int k, int m) { return m <= 8 && size_t(m) * n * k <= size_t(m == 1 ? 8 : 5) << 19; }

// Columns to a sum in tensor memory; these sums are added in float32. The tensor cores cut their sums off instead of
// rounding them, and that adds up: with NVFP4, at 4096 columns to a sum the results of 4096 rows are off by 1.8e-6, at 1536 by 7e-7, at 512 by
// 4e-7. A token with few results may have small ones only, against which the same error weighs three times as much, or more: a matrix
// with few rows takes hardly longer with short sums. MXFP8's products lose more than those of FP4 (4096 columns, one or two numbers for
// each activation: at 1536 columns to a sum 9e-7 or 2.1e-6, at 768 5e-7 or 1e-6, at 512 3e-7 or 7e-7).
int sum_columns(int format, int numbers, int n) {
    if (format == NVFP4) return n < 1024 ? 512 : 1536;
    if (n <= 128) return 128;
    if (n < 1024) return 256;
    return numbers == 2 ? 512 : format == MXFP8 ? 768 : 1536;
}

// Into how many tiles of columns each part has where the columns are split, because there are fewer tiles than processors.
int split_steps(int format, int n, int k, int m) {
    const int tiles = up(m, BM) * up(n, BN), steps = up(k, columns_of(format)), most = steps * columns_of(format) / 512, sms = attribute(cudaDevAttrMultiProcessorCount);
    const int splits = tiles < sms && most >= 2 ? std::min({sms / tiles, most, 8}) : 1;
    return up(steps, splits);
}

int numbers_of(int op) { return op == FLOAT_QUANT_MXFP8X2 ? 2 : 1; }
// Of one number of all activations, and of the scales of a matrix or of one number.
size_t code_bytes(int format, int k, int m) { return size_t(m) * whole(k, columns_of(format)) / (format == NVFP4 ? 2 : 1); }
size_t scale_bytes(int format, int k, int n) { return size_t(whole(n, BM)) * whole(k, columns_of(format)) / group_of(format); }

// Bytes of a row of W, and what the copy engine needs of it: steps of 16 bytes, and with half bytes whole tiles.
size_t row_bytes(int format, int k) { return format == MXFP8 ? k : k / 2; }
size_t mapped_row_bytes(int format, int k) { return format == MXFP8 ? k : format == MXFP4 ? whole(k, 128) / 2 : whole(k, 32) / 2; }

template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
void check_sizes(int format, int n, int k) {
    if (format != NVFP4 && format != MXFP4 && format != MXFP8) throw std::runtime_error("no such format");
    if (n < 1 || k < 1 || k % group_of(format)) throw std::runtime_error("k is not a whole number of groups");
}
void check_aligned(const void* p, size_t to, const char* what) {
    if (reinterpret_cast<uintptr_t>(p) % to) throw std::runtime_error(std::string(what) + " must be aligned to " + std::to_string(to) + " bytes");
}

template <int Format, int Numbers>
void launch_tiles(int blocks, cudaStream_t stream, const CUtensorMap& x, const CUtensorMap& w, const Job& job) {
    launch(tiles<Format, Numbers>, dim3(blocks), 192, Stage<Format, Numbers>::SHARED, stream, x, w, job);
}

}  // namespace

extern "C" {
const char* float_quant_tcgen05_error() { return g_err.c_str(); }

bool float_quant_tcgen05_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, tiles<NVFP4, 1>) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

size_t float_quant_tcgen05_packed_bytes(int format, int n, int k) {
    return scale_bytes(format, k, n) + (mapped_row_bytes(format, k) != row_bytes(format, k) ? n * mapped_row_bytes(format, k) : 0);
}

int float_quant_tcgen05_pack(int format, int n, int k, const uint8_t* W, const uint8_t* scale, uint8_t* packed, cudaStream_t stream) {
    return guarded([&] {
        check_sizes(format, n, k);
        check_aligned(W, 16, "W"), check_aligned(packed, 32, "packed");
        const size_t own = row_bytes(format, k), wide = mapped_row_bytes(format, k);
        launch(pack_scales, dim3((scale_bytes(format, k, n) / 4 + 255) / 256), 256, 0, stream, scale, n, k / group_of(format),
               whole(k, columns_of(format)) / group_of(format), packed);
        if (wide != own)
            launch(pack_codes, dim3((n * wide / 8 + 255) / 256), 256, 0, stream, reinterpret_cast<const uint64_t*>(W), n, int(own / 8), int(wide / 8),
                   reinterpret_cast<uint64_t*>(packed + scale_bytes(format, k, n)));
    });
}

size_t float_quant_tcgen05_scratch_bytes(int format, int op, int n, int k, int m) {
    const int splits = format == NVFP4 && few(n, k, m) ? 1 : up(up(k, columns_of(format)), split_steps(format, n, k, m));
    return numbers_of(op) * (code_bytes(format, k, m) + scale_bytes(format, k, m)) + (splits > 1 ? size_t(splits) * m * whole(n, 4) * 4 : 0);
}

int float_quant_tcgen05_mul(const float_quant_matrix* w, int op, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const int format = w->format, n = w->n, k = w->k, kp = whole(k, columns_of(format)), numbers = numbers_of(op);
        check_sizes(format, n, k);
        if ((format == NVFP4) != (op == FLOAT_QUANT_NVFP4)) throw std::runtime_error("no such operation for this format");
        if (m < 1 || ldy < size_t(n)) throw std::runtime_error("bad sizes");
        check_aligned(w->W, 32, "W"), check_aligned(w->packed, 32, "packed"), check_aligned(x, 16, "x"), check_aligned(scratch, 16, "scratch");
        const size_t each = scale_bytes(format, k, m), stride = mapped_row_bytes(format, k);
        uint8_t *code = static_cast<uint8_t*>(scratch), *scale = code + numbers * code_bytes(format, k, m);
        const uint8_t* W = stride != row_bytes(format, k) ? w->packed + scale_bytes(format, k, n) : w->W;
        const float last = format == NVFP4 ? 1.f / w->global_scale / w->x_scale : 1.f;
        const dim3 blocks((size_t(m) * (kp / group_of(format)) + 127) / 128);
        if (format == NVFP4) {
            launch(few(n, k, m) ? quantize<false> : quantize<true>, blocks, 128, 0, stream, x, m, k, w->x_scale, code, scale);
            if (few(n, k, m)) {
                launch(rows, dim3(up(n, 16), m), 128, kp / 2 + kp / 16, stream, reinterpret_cast<const uint64_t*>(W), int(stride / 8), w->packed,
                       reinterpret_cast<const uint4*>(code), reinterpret_cast<const uint4*>(scale), n, k, last, y, ldy);
                return;
            }
        } else {
            launch(numbers == 1 ? quantize_mx<1> : quantize_mx<2>, blocks, 128, 0, stream, x, m, k, code, scale, each);
        }
        const int steps = kp / columns_of(format), in_split = split_steps(format, n, k, m), splits = up(steps, in_split);
        float* part = reinterpret_cast<float*>(scale + numbers * each);
        const Job job = {scale, w->packed, each, y, ldy, part, m, n, steps, splits, in_split, sum_columns(format, numbers, n) / columns_of(format), last};
        const CUtensorMap x_map = describe(code, code_bytes(format, k, 1), size_t(numbers) * m, std::min(m, BM));
        const CUtensorMap w_map = describe(W, stride, n, 128, format == MXFP4);
        const int grid = std::min(up(m, BM) * up(n, BN) * splits, attribute(cudaDevAttrMultiProcessorCount));
        if (format == NVFP4) launch_tiles<NVFP4, 1>(grid, stream, x_map, w_map, job);
        else if (format == MXFP4) (numbers == 1 ? launch_tiles<MXFP4, 1> : launch_tiles<MXFP4, 2>)(grid, stream, x_map, w_map, job);
        else (numbers == 1 ? launch_tiles<MXFP8, 1> : launch_tiles<MXFP8, 2>)(grid, stream, x_map, w_map, job);
        if (splits > 1) launch(add_splits, dim3((size_t(m) * up(n, 4) + 255) / 256), 256, 0, stream, part, splits, m, n, last, y, ldy);
    });
}
}
