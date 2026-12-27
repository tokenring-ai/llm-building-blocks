// See experts_tcgen05.h.
//
// - A few picks of small experts: `pick_product`, every pick by itself, float16 products of blocks of 16 columns, a lane a block.
// - More: the picks are counted by expert, each expert gets a run of rows that starts at a multiple of 128, and the
//   activations are packed into those rows. `plan` makes a list of tiles, up to 128 rows of one expert, on the card, and
//   the blocks of `tiles`, one a processor, share its products with all pieces of 128 rows of the expert's weights. They use the
//   5th generation of tensor cores: a single thread starts products of whole tiles in shared memory, which add to sums in
//   a memory of its own ("tensor memory", TMEM: 128 lanes of 512 words a processor). A block is a pipeline of three:
//     warp 4      has the copy engine bring steps of 256 columns into a ring of stages in shared memory
//     warp 5      copies a stage's scales into tensor memory and starts its products
//     warps 0-3   read the sums, a lane of tensor memory a thread, and write the results
//   Barriers in shared memory count what each step needs.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "experts_tcgen05.h"

#include <algorithm>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdexcept>
#include <string>

using BF16 = __nv_bfloat16;

#define UNROLL _Pragma("unroll")

// Programmatic dependent launch: a kernel is let in while the one before it in the stream runs its last
// blocks. This waits for that one's writes and then lets the next one in.
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)

namespace {

constexpr int MAX_EXPERTS = 512, MAX_PICKS = 128;
constexpr int BM = 128, BN = 128, BK = 256;  // activation rows, weight rows and columns of a step
constexpr int ATOM = 512;                    // bytes of the scales of 128 rows by 64 columns
constexpr int CODE_BYTES = 128 * BK / 2, SCALE_BYTES = BK / 64 * ATOM, STAGE_BYTES = 2 * (CODE_BYTES + SCALE_BYTES);

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr int whole(int a, int b) { return up(a, b) * b; }
__device__ __forceinline__ bool in_pool(int expert, int n) { return unsigned(expert) < unsigned(n); }

struct Tile {
    int expert, first;  // its first row among the expert's
};

// One stack as the kernels take it. The result of a product is multiplied by 1 / (global * x_scale).
struct Stack {
    const uint8_t* codes;   // [n][rows][columns / 2]
    const uint8_t* scales;  // [n][rows][columns / 16]
    const float* global;    // [n]
    const float* x_scale;   // [n]
    const uint8_t* packed;  // the scales in atoms, each expert's rows and columns filled up with zeros
};
__device__ __forceinline__ float alpha_of(const Stack& s, int e) { return __fdiv_rn(1.f, s.global[e] * s.x_scale[e]); }

__device__ __forceinline__ float e4m3(uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return float(v);
}

// Where the scale of row r, group g of 16 columns lies, in rows of k columns (a multiple of 64): in atoms of 128
// rows by 64 columns, each 32 lanes of 16 bytes, of which every four hold the scales of one row in a product.
__device__ __forceinline__ size_t scale_at(int r, int g, int k) {
    return size_t(r / 128) * k * 8 + (g / 4) * ATOM + (r % 32) * 16 + r / 32 % 4 * 4 + g % 4;
}

// Scales [n][rows][columns / 16] to atoms, zeros where there is no row or column. A thread a word.
__global__ void __launch_bounds__(256) pack_scales(const uint8_t* __restrict__ scale, int n, int rows, int columns, uint8_t* __restrict__ out) {
    PDL_WAIT();
    const int full = whole(rows, BN), kp = whole(columns, BK), words = kp / 64, groups = columns / 16;
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, each = size_t(full) * words;
    if (i >= n * each) return;
    const size_t e = i / each, in = i % each;
    const int r = int(in / words), g = int(in % words) * 4;
    uint32_t v = 0;
    UNROLL for (int b = 0; b < 4; ++b)
        if (r < rows && g + b < groups) v |= uint32_t(scale[(e * rows + r) * groups + g + b]) << (8 * b);
    *reinterpret_cast<uint32_t*>(out + e * each * 4 + scale_at(r, g, kp)) = v;
}

// ---- rounding activations ----

// 16 activations to an E4M3 scale and 16 E2M1 codes, the first of a pair in the low bits.
__device__ __forceinline__ uint2 pack16(const float* v, float peak, float c, uint8_t& code) {
    code = __nv_cvt_float_to_fp8(__fdiv_rn(peak, 6.f) * c, __NV_SATFINITE, __NV_E4M3);
    const float s = __fdiv_rn(e4m3(code), c);
    uint32_t w[2] = {0u, 0u};
UNROLL for (int j = 0; j < 8; ++j) {
        const float a = s == 0.f ? 0.f : __fdiv_rn(v[2 * j], s), b = s == 0.f ? 0.f : __fdiv_rn(v[2 * j + 1], s);
        const uint32_t lo = __nv_cvt_float_to_fp4(a, __NV_E2M1, cudaRoundNearest), hi = __nv_cvt_float_to_fp4(b, __NV_E2M1, cudaRoundNearest);
        w[j >> 2] |= (lo | (hi << 4)) << ((j & 3) * 8);
    }
    return make_uint2(w[0], w[1]);
}
__device__ __forceinline__ float load16(const float* x, float* v) {
    float peak = 0.f;
UNROLL for (int j = 0; j < 16; j += 4) {
        const float4 a = *reinterpret_cast<const float4*>(x + j);
        v[j] = a.x, v[j + 1] = a.y, v[j + 2] = a.z, v[j + 3] = a.w;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    return peak;
}
// The columns a last step is filled up with.
__device__ __forceinline__ float nothing16(float* v) {
    UNROLL for (int j = 0; j < 16; ++j) v[j] = 0.f;
    return 0.f;
}
// silu(gate) * up, rounded to bfloat16.
__device__ __forceinline__ float load16(const BF16* gate, const BF16* up, float* v) {
    const uint4 g4[2] = {reinterpret_cast<const uint4*>(gate)[0], reinterpret_cast<const uint4*>(gate)[1]};
    const uint4 u4[2] = {reinterpret_cast<const uint4*>(up)[0], reinterpret_cast<const uint4*>(up)[1]};
    const BF16 *gs = reinterpret_cast<const BF16*>(g4), *us = reinterpret_cast<const BF16*>(u4);
    float peak = 0.f;
UNROLL for (int j = 0; j < 16; ++j) {
        const float g = float(gs[j]);
        v[j] = float(BF16(__fdiv_rn(g, 1.f + expf(-g)) * float(us[j])));
        peak = fmaxf(peak, fabsf(v[j]));
    }
    return peak;
}

// ---- up to 8 tokens ----

// Packs the input of a pick: its token's x, or silu(gate) * up of the pick itself. Rows of columns / 2 bytes and of
// columns / 16 scales. grid (blocks of 512 columns, picks), 32 threads.
template <bool Down>
__global__ void pick_quantize(const float* x, const BF16* gate, const BF16* up, const int* idx, const float* c, int n, int k, uint8_t* packed,
                              uint8_t* scales, int columns) {
    PDL_WAIT();
    const int pick = blockIdx.y, e = idx[pick], i = blockIdx.x * blockDim.x + threadIdx.x, col = i * 16;
    if (col >= columns || !in_pool(e, n)) return;
    float v[16], peak;
    if constexpr (Down) {
        const size_t at = size_t(pick) * columns + col;
        peak = load16(gate + at, up + at, v);
    } else {
        peak = load16(x + size_t(pick / k) * columns + col, v);
    }
    uint8_t code;
    const uint2 w = pack16(v, peak, c[e], code);
    *reinterpret_cast<uint2*>(packed + size_t(pick) * (columns / 2) + col / 2) = w;
    scales[size_t(pick) * (columns / 16) + i] = code;
}

// The sum of 16 products of E2M1 values. They are multiples of 1/4 and at most 36: exact in float16.
__device__ __forceinline__ float block_dot(unsigned long long a, unsigned long long b) {
    __half2 dot = __float2half2_rn(0.f);
UNROLL for (int j = 0; j < 8; ++j)
        dot = __hfma2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(a >> (8 * j)), __NV_E2M1), __nv_cvt_fp4x2_to_halfraw2(uint8_t(b >> (8 * j)), __NV_E2M1), dot);
    const float2 parts = __half22float2(dot);
    return parts.x + parts.y;
}

// out[pick] = the rows of the pick's expert times its packed input, rounded to bfloat16. A warp takes R rows, a lane
// every 32nd block of 16 columns, PB of them loaded before the first is multiplied. grid (rows / 4R, picks, stacks),
// 128 threads; with two stacks (gate and up) the second writes behind the first's `picks` rows.
template <int R, int PB>
__global__ void __launch_bounds__(128) pick_product(const uint8_t* packed, const uint8_t* scales, const Stack first, const Stack second,
                                                    const int* idx, int n, BF16* out, size_t out_stride, int rows, int columns) {
    PDL_WAIT();
    extern __shared__ __align__(16) uint8_t shared[];
    const int pick = blockIdx.y, e = idx[pick];
    if (!in_pool(e, n)) return;
    const int half = columns / 2, blocks = columns / 16, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned long long* a = reinterpret_cast<unsigned long long*>(shared);
    uint8_t* sa = shared + half;
    {
        const uint4* from = reinterpret_cast<const uint4*>(packed + size_t(pick) * half);
        for (int i = threadIdx.x; i < half / 16; i += blockDim.x) reinterpret_cast<uint4*>(shared)[i] = from[i];
        const uint8_t* s = scales + size_t(pick) * blocks;
        for (int i = threadIdx.x; i < blocks; i += blockDim.x) sa[i] = s[i];
    }
    __syncthreads();
    const int row0 = (blockIdx.x * (blockDim.x / 32) + warp) * R;
    if (row0 >= rows) return;
    const Stack& stack = blockIdx.z ? second : first;
    out += blockIdx.z * out_stride;
    const size_t base = (size_t(e) * rows + row0) * blocks;
    const unsigned long long* w = reinterpret_cast<const unsigned long long*>(stack.codes) + base;
    const uint8_t* s = stack.scales + base;
    float sum[R];
UNROLL for (int r = 0; r < R; ++r) sum[r] = 0.f;
    for (int b0 = lane; b0 < blocks; b0 += 32 * PB) {
        unsigned long long bv[R][PB];
        uint8_t sb[R][PB];
UNROLL for (int i = 0; i < PB; ++i) {
            const int block = b0 + 32 * i;
UNROLL for (int r = 0; r < R; ++r)
                if (block < blocks) {
                    bv[r][i] = __ldg(w + size_t(r) * blocks + block);
                    sb[r][i] = __ldg(s + size_t(r) * blocks + block);
                }
        }
UNROLL for (int i = 0; i < PB; ++i) {
            const int block = b0 + 32 * i;
            if (block >= blocks) continue;
            const unsigned long long av = a[block];
            const float sf = e4m3(sa[block]);
UNROLL for (int r = 0; r < R; ++r) sum[r] = fmaf(block_dot(av, bv[r][i]), sf * e4m3(sb[r][i]), sum[r]);
        }
    }
    const float alpha = alpha_of(stack, e);
UNROLL for (int r = 0; r < R; ++r) {
        float v = sum[r];
UNROLL for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) out[size_t(pick) * rows + row0 + r] = BF16(v * alpha);
    }
}

// y[t] = sum over j of weight * down, the picks in their order. grid (h / 256, tokens), 256 threads.
__global__ void pick_reduce(const BF16* down, const int* idx, const float* weight, int n, int k, float* y, int h) {
    PDL_WAIT();
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h) return;
    const size_t first = size_t(blockIdx.y) * k;
    float sum = 0.f;
    for (int j = 0; j < k; ++j)
        if (in_pool(idx[first + j], n)) sum = fmaf(weight[first + j], float(down[(first + j) * h + col]), sum);
    y[size_t(blockIdx.y) * h + col] = sum;
}

// ---- a batch: rows by expert ----

__global__ void count_picks(const int* idx, int n, int* counts, int* ranks, int picks) {
    PDL_WAIT();
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < picks && in_pool(idx[p], n)) ranks[p] = atomicAdd(&counts[idx[p]], 1);
}

// Sums 512 numbers as they come, each with those before it.
__device__ __forceinline__ void scan512(int* v) {
    const int i = threadIdx.x;
    for (int d = 1; d < 512; d *= 2) {
        const int a = i >= d ? v[i - d] : 0;
        __syncthreads();
        v[i] += a;
        __syncthreads();
    }
}

// The first row of each expert, a multiple of 128, and the list of tiles.
__global__ void __launch_bounds__(512) plan(const int* counts, int n, int* offsets, int* total, Tile* tiles) {
    PDL_WAIT();
    __shared__ int rows[512], before[512];
    const int e = threadIdx.x, count = e < n ? counts[e] : 0, mine = up(count, BM);
    rows[e] = mine * BM;
    before[e] = mine;
    __syncthreads();
    scan512(rows);
    scan512(before);
    if (e < n) offsets[e] = e ? rows[e - 1] : 0;
    if (e == 0) *total = before[511];
    const int start = e ? before[e - 1] : 0;
    for (int i = 0; i < mine; ++i) tiles[start + i] = Tile{e, i * BM};
}

// Rows for the tensor cores have whole steps of 256 columns, the last filled up with zeros.
// Below 64 tokens: a thread packs 16 columns of one pick, of x or of silu(gate) * up.
template <bool Down>
__global__ void quantize_picks(const float* x, const BF16* gate, const BF16* up, const int* idx, const int* ranks, const int* offsets,
                               const float* c, int n, int k, size_t picks, uint8_t* packed, uint8_t* scales, int columns) {
    PDL_WAIT();
    const int groups = whole(columns, BK) / 16;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x, p = i / groups;
    if (p >= picks || !in_pool(idx[p], n)) return;
    const int e = idx[p], k16 = int(i % groups), col = k16 * 16;
    const size_t row = size_t(offsets[e]) + ranks[p], at = row * columns + col;
    float v[16], peak;
    if (col >= columns) {
        peak = nothing16(v);
    } else if constexpr (Down) {
        peak = load16(gate + at, up + at, v);
    } else {
        peak = load16(x + p / k * columns + col, v);
    }
    uint8_t code;
    const uint2 w = pack16(v, peak, c[e], code);
    *reinterpret_cast<uint2*>(packed + (row * groups + k16) * 8) = w;
    scales[size_t(offsets[e]) * groups + scale_at(ranks[p], k16, groups * 16)] = code;
}

// From 64 tokens on a block takes a token, whose picks it looks up once.
struct Row {
    size_t row;   // in the packed rows of all experts
    int first;    // its expert's first row
    int rank;     // its place among the expert's rows
    float c;      // the expert's activation scale
};
// The picks of a token in shared memory, those in the pool only. Returns how many.
__device__ __forceinline__ int rows_of(Row* rows, int* shared_count, const int* idx, const int* ranks, const int* offsets, const float* c, int n,
                                       int token, int k) {
    const int j = threadIdx.x;
    if (j < k) {
        const size_t p = size_t(token) * k + j;
        const int e = idx[p];
        rows[j].first = -1;
        if (in_pool(e, n)) rows[j] = Row{size_t(offsets[e]) + ranks[p], offsets[e], ranks[p], c ? c[e] : 0.f};
    }
    __syncthreads();
    if (j == 0) {
        int live = 0;
        for (int i = 0; i < k; ++i)
            if (rows[i].first >= 0) rows[live++] = rows[i];
        *shared_count = live;
    }
    __syncthreads();
    return *shared_count;
}

// Packs a token's x once for each of its picks. grid (tokens, blocks of 2048 columns), 128 threads.
__global__ void __launch_bounds__(128) quantize_input(const float* x, const int* idx, const int* ranks, const int* offsets, const float* c, int n,
                                                      int k, uint8_t* packed, uint8_t* scales, int columns) {
    PDL_WAIT();
    __shared__ Row rows[MAX_PICKS];
    __shared__ int shared_count;
    const int groups = whole(columns, BK) / 16, token = blockIdx.x, k16 = blockIdx.y * blockDim.x + threadIdx.x, col = k16 * 16;
    const int live = rows_of(rows, &shared_count, idx, ranks, offsets, c, n, token, k);
    if (k16 >= groups) return;
    float v[16];
    const float peak = col < columns ? load16(x + size_t(token) * columns + col, v) : nothing16(v);
    for (int j = 0; j < live; ++j) {
        const Row r = rows[j];
        uint8_t code;
        const uint2 w = pack16(v, peak, r.c, code);
        *reinterpret_cast<uint2*>(packed + (r.row * groups + k16) * 8) = w;
        scales[size_t(r.first) * groups + scale_at(r.rank, k16, groups * 16)] = code;
    }
}

// Packs silu(gate) * up of all picks of a token. grid (tokens), 128 threads.
__global__ void __launch_bounds__(128) quantize_middle(const BF16* gate, const BF16* up, const int* idx, const int* ranks, const int* offsets,
                                                       const float* c, int n, int k, uint8_t* packed, uint8_t* scales, int columns) {
    PDL_WAIT();
    __shared__ Row rows[MAX_PICKS];
    __shared__ int shared_count;
    const int live = rows_of(rows, &shared_count, idx, ranks, offsets, c, n, blockIdx.x, k), groups = whole(columns, BK) / 16;
    for (int i = threadIdx.x; i < live * groups; i += blockDim.x) {
        const Row r = rows[i / groups];
        const int k16 = i % groups;
        const size_t at = r.row * columns + k16 * 16;
        float v[16];
        const float peak = k16 * 16 < columns ? load16(gate + at, up + at, v) : nothing16(v);
        uint8_t code;
        const uint2 w = pack16(v, peak, r.c, code);
        *reinterpret_cast<uint2*>(packed + (r.row * groups + k16) * 8) = w;
        scales[size_t(r.first) * groups + scale_at(r.rank, k16, groups * 16)] = code;
    }
}

// y[t], the picks in their order, four columns a thread. grid (tokens, h / 1024), 256 threads.
template <class T>
__global__ void reduce(const T* down, const int* idx, const float* weight, const int* ranks, const int* offsets, int n, int k, float* y,
                       int h) {
    PDL_WAIT();
    const int token = blockIdx.x, col = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (col >= h) return;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < k; ++j) {
        const size_t p = size_t(token) * k + j;
        const int e = idx[p];
        if (!in_pool(e, n)) continue;
        const float w = weight[p];
        const T* d = down + (size_t(offsets[e]) + ranks[p]) * h + col;
        sum.x = fmaf(w, float(d[0]), sum.x);
        sum.y = fmaf(w, float(d[1]), sum.y);
        sum.z = fmaf(w, float(d[2]), sum.z);
        sum.w = fmaf(w, float(d[3]), sum.w);
    }
    *reinterpret_cast<float4*>(y + size_t(token) * h + col) = sum;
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
// Table 52. E4M3 x E2M1, scales E8M0, 32 columns; the q-th scale of each word is taken.
__device__ __forceinline__ uint32_t product_mx(uint32_t q) { return SIZE | 5u << 10 | 1u << 23 | q << 4 | q << 29; }

// An atom of scales from shared memory to 4 words of tensor memory in all 128 lanes.
__device__ __forceinline__ void copy_atom(uint32_t tmem, uint64_t atom) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(atom) : "memory");
}
// 128 tokens by 128 rows by 64 columns; `more`: add to what is there.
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

// ---- A batch: the products ----

constexpr int STAGES = 5, SUMS = 3;      // tiles of sums in tensor memory
constexpr uint32_t WORDS = 512;          // of tensor memory: the sums, then two sets of scales
constexpr uint32_t SHARED = STAGES * (STAGE_BYTES + 16) + SUMS * 16 + 16;
constexpr int HEIGHTS = 3;
__host__ __device__ constexpr int height(int i) { return 8 << 2 * i; }  // 8, 32, 128

struct Job {
    CUtensorMap x[HEIGHTS];  // the packed activations in tiles of 8, 32 and 128 rows: one takes as long as it is high
    CUtensorMap w[2];
    Stack stack[2];          // gate and up, which share the activations, or down alone
    BF16* out[2];
    const uint8_t* x_scale;
    const int *counts, *offsets, *total;
    const Tile* tiles;
    int stacks, rows, columns;
};

struct Work {
    int stack, expert, first, piece, count;  // count: the expert's rows from `first` on
};
__device__ __forceinline__ Work work(const Job& j, int i, int pieces) {
    const int wide = pieces * j.stacks, in = i % wide;
    const Tile t = j.tiles[i / wide];
    return {in / pieces, t.expert, t.first, in % pieces, j.counts[t.expert] - t.first};
}

__global__ void __launch_bounds__(192, 1) tiles(const __grid_constant__ Job job) {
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
    const int pieces = up(job.rows, BN), all = *job.total * pieces * job.stacks, steps = up(job.columns, BK);
    const size_t scale_row = size_t(steps) * BK * 8;  // of a tile's 128 rows

    if (warp == 4) {
        if (lane == 0) {
            int s = 0;
            uint32_t phase = 1;
            bool used = false;
            for (int i = blockIdx.x; i < all; i += gridDim.x) {
                const Work a = work(job, i, pieces);
                const int row = job.offsets[a.expert] + a.first, high = a.count > 32 ? 2 : a.count > 8 ? 1 : 0;
                const uint32_t bytes = STAGE_BYTES - (BM - height(high)) * (BK / 2);
                const uint8_t* x_scale = job.x_scale + size_t(row / BM) * scale_row;
                const uint8_t* w_scale = job.stack[a.stack].packed + (size_t(a.expert) * pieces + a.piece) * scale_row;
                for (int step = 0; step < steps; ++step) {
                    if (used) bar_wait(empty + s, phase);
                    const uint32_t to = memory + s * STAGE_BYTES;
                    bar_expect(full + s, bytes);
                    copy_tile(to, job.x + high, step * (BK / 2), row, full + s);
                    // behind an expert's last row the next one's come along; their results are not kept
                    copy_tile(to + CODE_BYTES, job.w + a.stack, step * (BK / 2), a.expert * job.rows + a.piece * BN, full + s);
                    copy_bytes(to + 2 * CODE_BYTES, x_scale + step * SCALE_BYTES, SCALE_BYTES, full + s);
                    copy_bytes(to + 2 * CODE_BYTES + SCALE_BYTES, w_scale + step * SCALE_BYTES, SCALE_BYTES, full + s);
                    if (++s == STAGES) s = 0, phase ^= 1, used = true;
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
                if (used) {
                    bar_wait(read + u, read_phase);
                    tmem_after_sync();
                }
                const uint32_t sums = tmem + u * BN;
                for (int step = 0; step < steps; ++step) {
                    bar_wait(full + s, full_phase);
                    tmem_after_sync();
                    const uint32_t from = memory + s * STAGE_BYTES, scales = tmem + SUMS * BN + slot;
                    const uint64_t x = codes_at(from), w = x + (CODE_BYTES >> 4), atoms = atom_at(from + 2 * CODE_BYTES);
                    // the products and copies of one thread see each other's tensor memory in order, so two sets of scales are enough
                    UNROLL for (int q = 0; q < BK / 64; ++q) {
                        copy_atom(scales + q * 4, atoms + q * (ATOM >> 4));
                        copy_atom(scales + 16 + q * 4, atoms + ((SCALE_BYTES + q * ATOM) >> 4));
                        multiply(sums, x + q * 2, w + q * 2, scales + q * 4, scales + 16 + q * 4, step + q);
                    }
                    commit(empty + s);
                    slot ^= 32;
                    if (++s == STAGES) s = 0, full_phase ^= 1;
                }
                commit(summed + u);
                if (++u == SUMS) u = 0, read_phase ^= 1, used = true;
            }
        }
    } else {
        int u = 0;
        uint32_t phase = 0;
        for (int i = blockIdx.x; i < all; i += gridDim.x) {
            const Work a = work(job, i, pieces);
            bar_wait(summed + u, phase);
            tmem_after_sync();
            float v[4][32];
            UNROLL for (int q = 0; q < 4; ++q) tmem_load(tmem + u * BN + q * 32, v[q]);
            tmem_loaded();
            tmem_before_sync();
            __syncwarp();
            if (lane == 0) bar_arrive(read + u);
            if (++u == SUMS) u = 0, phase ^= 1;
            if (int(threadIdx.x) >= a.count) continue;
            const float alpha = alpha_of(job.stack[a.stack], a.expert);
            BF16* to = job.out[a.stack] + (size_t(job.offsets[a.expert]) + a.first + threadIdx.x) * job.rows + a.piece * BN;
            UNROLL for (int q = 0; q < 4; ++q) {
                if (a.piece * BN + q * 32 >= job.rows) continue;  // rows come in 32s
                UNROLL for (int e = 0; e < 32; e += 8) {
                    __nv_bfloat162 p[4];
                    UNROLL for (int g = 0; g < 4; ++g) p[g] = __floats2bfloat162_rn(v[q][e + 2 * g] * alpha, v[q][e + 2 * g + 1] * alpha);
                    *reinterpret_cast<uint4*>(to + q * 32 + e) = *reinterpret_cast<const uint4*>(p);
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

// ---- MXFP4 experts with MXFP8 activations ----
//
// As above, with two differences. Gate and up are one product: a tile of 128 rows has 64 of each, so that a thread, which
// holds a pick's results of both, makes the codes of `down`'s activations from them at once. And a step is 128 columns.

constexpr int MX_ROWS = 64;  // of gate and of up in a tile

// 32 values to MXFP8: codes, and the scale's byte.
__device__ __forceinline__ uint8_t round_mxfp8(const float* v, uint4 (&word)[2]) {
    float most = 0.f;
    UNROLL for (int j = 0; j < 32; ++j) most = fmaxf(most, fabsf(v[j]));
    int e;
    const float f = frexpf(most, &e);
    e -= f <= 0.875f ? 9 : 8;  // the least e with most <= 448 * 2^e = 0.875 * 2^(e + 9)
    if (most == 0.f || e < -126) {
        word[0] = word[1] = make_uint4(0, 0, 0, 0);
        return 0;
    }
    const float up = __uint_as_float(uint32_t(127 - e) << 23);
    __nv_fp8x2_storage_t two[16];
    UNROLL for (int j = 0; j < 16; ++j) two[j] = __nv_cvt_float2_to_fp8x2(make_float2(v[2 * j] * up, v[2 * j + 1] * up), __NV_SATFINITE, __NV_E4M3);
    const auto four = [&](int j) { return uint32_t(two[2 * j]) | uint32_t(two[2 * j + 1]) << 16; };
    word[0] = make_uint4(four(0), four(1), four(2), four(3)), word[1] = make_uint4(four(4), four(5), four(6), four(7));
    return uint8_t(e + 127);
}

// Scales [n][rows][groups] to atoms of tiles of 128 rows. With `second`, 64 rows of each of the two. A thread a word.
__global__ void __launch_bounds__(256) pack_scales_mx(const uint8_t* __restrict__ first, const uint8_t* __restrict__ second, int n, int rows, int groups, int tiles,
                                                      uint8_t* __restrict__ out) {
    PDL_WAIT();
    const int words = up(groups, 4);
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, each = size_t(tiles) * BN * words;
    if (i >= n * each) return;
    const size_t e = i / each, in = i % each;
    const int r = int(in / words), g = int(in % words) * 4, of = r % BN, own = second ? r / BN * MX_ROWS + of % MX_ROWS : r;
    const uint8_t* scale = second && of >= MX_ROWS ? second : first;
    uint32_t v = 0;
    UNROLL for (int b = 0; b < 4; ++b)
        if (own < rows && g + b < groups) v |= uint32_t(scale[(e * rows + own) * groups + g + b]) << (8 * b);
    *reinterpret_cast<uint32_t*>(out + e * each * 4 + scale_at(r, g, words * 64)) = v;
}

// Codes in rows of so many 8-byte words to rows of `wide` words, the rest zeros.
__global__ void __launch_bounds__(256) pack_codes(const uint64_t* __restrict__ W, size_t rows, int words, int wide, uint64_t* __restrict__ out) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, r = i / wide, c = i % wide;
    if (r < rows) out[i] = c < size_t(words) ? W[r * words + c] : 0;
}

// Rounds a token's x and writes it once for each of its picks. grid (tokens, blocks of 4096 columns), 128 threads.
__global__ void __launch_bounds__(128) quantize_input_mx(const float* x, const int* idx, const int* ranks, const int* offsets, int n, int k, uint8_t* codes,
                                                         uint8_t* scales, int columns) {
    PDL_WAIT();
    __shared__ Row rows[MAX_PICKS];
    __shared__ int shared_count;
    const int groups = whole(columns, 128) / 32, token = blockIdx.x, g = blockIdx.y * blockDim.x + threadIdx.x;
    const int live = rows_of(rows, &shared_count, idx, ranks, offsets, nullptr, n, token, k);
    if (g >= groups) return;
    uint4 word[2] = {};
    uint8_t scale = 0;
    if (g * 32 < columns) {
        float v[32];
        UNROLL for (int j = 0; j < 32; j += 4) {
            const float4 a = *reinterpret_cast<const float4*>(x + size_t(token) * columns + g * 32 + j);
            v[j] = a.x, v[j + 1] = a.y, v[j + 2] = a.z, v[j + 3] = a.w;
        }
        scale = round_mxfp8(v, word);
    }
    for (int j = 0; j < live; ++j) {
        const Row r = rows[j];
        uint4* to = reinterpret_cast<uint4*>(codes + (r.row * groups + g) * 32);
        to[0] = word[0], to[1] = word[1];
        scales[size_t(r.first) * groups + scale_at(r.rank, g, groups * 16)] = scale;
    }
}

constexpr int MX_STAGES = 5, MX_SCALES = 2 * CODE_BYTES, MX_STAGE_BYTES = (MX_SCALES + 2 * ATOM + 1023) / 1024 * 1024;
constexpr uint32_t MX_SHARED = MX_STAGES * (MX_STAGE_BYTES + 16) + SUMS * 16 + 16;

struct JobMx {
    CUtensorMap x[HEIGHTS];  // the rounded activations in tiles of 8, 32 and 128 rows
    CUtensorMap w[2];        // gate and up, or down alone
    const uint8_t *x_scale, *w_scale;
    uint8_t *codes, *scales;  // of silu(gate) * up
    float* out;               // of down
    const int *counts, *offsets, *total;
    const Tile* tiles;
    int rows, steps, pieces;  // a weight matrix' rows; steps of 128 columns; tiles of rows
    int sum_steps;            // steps to a sum in tensor memory
};

template <bool Middle>
__global__ void __launch_bounds__(192, 1) tiles_mx(const __grid_constant__ JobMx job) {
    PDL_WAIT();
    extern __shared__ __align__(1024) uint8_t shared[];
    uint64_t *full = reinterpret_cast<uint64_t*>(shared + MX_STAGES * MX_STAGE_BYTES), *empty = full + MX_STAGES;
    uint64_t *summed = empty + MX_STAGES, *read = summed + SUMS;
    uint32_t* address = reinterpret_cast<uint32_t*>(read + SUMS);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) tmem_alloc(address, WORDS);
    if (threadIdx.x == 0) {
        UNROLL for (int s = 0; s < MX_STAGES; ++s) bar_init(full + s, 1), bar_init(empty + s, 1);
        UNROLL for (int s = 0; s < SUMS; ++s) bar_init(summed + s, 1), bar_init(read + s, 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = *address, memory = shared_address(shared);
    const int pieces = job.pieces, all = *job.total * pieces, steps = job.steps;
    const size_t scale_row = size_t(steps) * ATOM;  // of a tile's 128 rows

    if (warp == 4) {
        if (lane == 0) {
            int s = 0;
            uint32_t phase = 1;
            bool used = false;
            for (int i = blockIdx.x; i < all; i += gridDim.x) {
                const Tile t = job.tiles[i / pieces];
                const int piece = i % pieces, count = job.counts[t.expert] - t.first;
                const int row = job.offsets[t.expert] + t.first, high = count > 32 ? 2 : count > 8 ? 1 : 0;
                // of MXFP4's half bytes only what is copied counts, not the gaps between
                const uint32_t bytes = height(high) * 128 + CODE_BYTES / 2 + 2 * ATOM;
                const uint8_t* x_scale = job.x_scale + size_t(row / BM) * scale_row;
                const uint8_t* w_scale = job.w_scale + (size_t(t.expert) * pieces + piece) * scale_row;
                for (int step = 0; step < steps; ++step) {
                    if (used) bar_wait(empty + s, phase);
                    const uint32_t to = memory + s * MX_STAGE_BYTES;
                    bar_expect(full + s, bytes);
                    copy_tile(to, job.x + high, step * 128, row, full + s);
                    // behind an expert's last row the next one's come along; their results are not kept
                    if constexpr (Middle) {
                        copy_tile(to + CODE_BYTES, job.w, step * 128, t.expert * job.rows + piece * MX_ROWS, full + s);
                        copy_tile(to + CODE_BYTES + CODE_BYTES / 2, job.w + 1, step * 128, t.expert * job.rows + piece * MX_ROWS, full + s);
                    } else {
                        copy_tile(to + CODE_BYTES, job.w, step * 128, t.expert * job.rows + piece * BN, full + s);
                    }
                    copy_bytes(to + MX_SCALES, x_scale + step * ATOM, ATOM, full + s);
                    copy_bytes(to + MX_SCALES + ATOM, w_scale + step * ATOM, ATOM, full + s);
                    if (++s == MX_STAGES) s = 0, phase ^= 1, used = true;
                }
            }
        }
    } else if (warp == 5) {
        if (lane == 0) {
            int s = 0, u = 0, slot = 0;
            uint32_t full_phase = 0, read_phase = 1;
            bool used = false;
            for (int i = blockIdx.x; i < all; i += gridDim.x)
                for (int step = 0; step < steps;) {
                    if (used) {
                        bar_wait(read + u, read_phase);
                        tmem_after_sync();
                    }
                    const int end = min(step + job.sum_steps, steps);
                    const uint32_t sums = tmem + u * BN;
                    for (uint32_t more = 0; step < end; ++step, more = 1) {
                        bar_wait(full + s, full_phase);
                        tmem_after_sync();
                        const uint32_t from = memory + s * MX_STAGE_BYTES, scales = tmem + SUMS * BN + slot;
                        const uint64_t x = codes_at(from), w = x + (CODE_BYTES >> 4), atoms = atom_at(from + MX_SCALES);
                        copy_atom(scales, atoms), copy_atom(scales + 16, atoms + (ATOM >> 4));
                        UNROLL for (int q = 0; q < 4; ++q) multiply_mx(sums, x + q * 2, w + q * 2, product_mx(q), scales, scales + 16, more + q);
                        commit(empty + s);
                        slot ^= 32;
                        if (++s == MX_STAGES) s = 0, full_phase ^= 1;
                    }
                    commit(summed + u);
                    if (++u == SUMS) u = 0, read_phase ^= 1, used = true;
                }
        }
    } else {
        int u = 0;
        uint32_t phase = 0;
        for (int i = blockIdx.x; i < all; i += gridDim.x) {
            const Tile t = job.tiles[i / pieces];
            const int piece = i % pieces, count = job.counts[t.expert] - t.first;
            float sum[4][32];
            UNROLL for (int q = 0; q < 4; ++q)
                UNROLL for (int e = 0; e < 32; ++e) sum[q][e] = 0.f;
            for (int step = 0; step < steps; step += job.sum_steps) {
                bar_wait(summed + u, phase);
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
                if (++u == SUMS) u = 0, phase ^= 1;
            }
            if (int(threadIdx.x) >= count) continue;
            const size_t row = size_t(job.offsets[t.expert]) + t.first + threadIdx.x;
            if constexpr (Middle) {
                const int groups = pieces * (MX_ROWS / 32);
                UNROLL for (int q = 0; q < 2; ++q) {
                    const int g = piece * (MX_ROWS / 32) + q;
                    uint4 word[2] = {};
                    uint8_t scale = 0;
                    if (g * 32 < job.rows) {
                        UNROLL for (int e = 0; e < 32; ++e) sum[q][e] = __fdiv_rn(sum[q][e], 1.f + expf(-sum[q][e])) * sum[q + 2][e];
                        scale = round_mxfp8(sum[q], word);
                    }
                    uint4* to = reinterpret_cast<uint4*>(job.codes + (row * groups + g) * 32);
                    to[0] = word[0], to[1] = word[1];
                    job.scales[size_t(job.offsets[t.expert]) * groups + scale_at(t.first + threadIdx.x, g, groups * 16)] = scale;
                }
            } else {
                float4* to = reinterpret_cast<float4*>(job.out + row * job.rows + piece * BN);
                UNROLL for (int q = 0; q < 4; ++q) {
                    if (piece * BN + q * 32 >= job.rows) continue;  // rows come in 32s
                    UNROLL for (int e = 0; e < 32; e += 4) to[q * 8 + e / 4] = make_float4(sum[q][e], sum[q][e + 1], sum[q][e + 2], sum[q][e + 3]);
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
    const cuuint32_t box[2] = {BK / 2, cuuint32_t(high)}, step[2] = {1, 1};
    if (encode(&map, halves ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), size, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("the copy engine cannot read this matrix");
    return map;
}

// Whether every pick is multiplied by itself, as measured on Thor: that needs no sorting, but reads an expert's weights once for
// each of its picks instead of once for 128, and more slowly.
bool few(size_t picks, int h, int ffn) { return picks <= 16 && picks * h * ffn <= size_t(6) << 20; }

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
void check_sizes(int n, int rows, int columns) {
    if (n < 1 || n > MAX_EXPERTS || rows < 1 || rows % 32 || columns < 1 || columns % 32) throw std::runtime_error("n to 512, h and ffn multiples of 32");
}
void check_aligned(const void* p, size_t to, const char* what) {
    if (reinterpret_cast<uintptr_t>(p) % to) throw std::runtime_error(std::string(what) + " is not aligned to " + std::to_string(to) + " bytes");
}

struct Scratch {
    size_t rows;  // packed rows, with every expert's filled up to a multiple of 128
    int *counts, *ranks, *offsets, *total;
    Tile* tiles;
    uint8_t *packed, *scales;
    BF16 *gate, *up, *down;
    size_t bytes = 0;
    Scratch(void* base, int n, int k, int h, int ffn, int m) {
        const auto take = [&](auto*& p, size_t count) {
            p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(reinterpret_cast<uintptr_t>(base) + bytes);
            bytes += (count * sizeof(*p) + 255) / 256 * 256;
        };
        const size_t picks = size_t(m) * k, wide = whole(std::max(h, ffn), BK);
        rows = few(picks, h, ffn) ? picks : (picks + (BM - 1) * std::min<size_t>(n, picks) + BM - 1) / BM * BM;
        take(counts, n), take(ranks, picks), take(offsets, n), take(total, 1), take(tiles, picks / BM + n);
        take(packed, rows * wide / 2), take(scales, rows * wide / 16);
        take(gate, rows * ffn), take(up, rows * ffn), take(down, rows * h);
    }
};

// Steps of 128 columns to a sum in tensor memory; these sums are added in float32. The tensor cores cut their sums off instead of rounding
// them, and that adds up. A token with few results may have small ones only, against which the same error weighs more.
int sum_steps(int results) { return results < 1024 ? 2 : 12; }

struct ScratchMx {
    size_t rows;  // of all experts, each one's filled up to a multiple of 128
    int *counts, *ranks, *offsets, *total;
    Tile* tiles;
    uint8_t *x, *x_scale, *f, *f_scale;
    float* down;
    size_t bytes = 0;
    ScratchMx(void* base, int n, int k, int h, int ffn, int m) {
        const auto take = [&](auto*& p, size_t count) {
            p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(reinterpret_cast<uintptr_t>(base) + bytes);
            bytes += (count * sizeof(*p) + 255) / 256 * 256;
        };
        const size_t picks = size_t(m) * k, hp = whole(h, 128), fp = whole(ffn, 128);
        rows = (picks + (BM - 1) * std::min<size_t>(n, picks) + BM - 1) / BM * BM;
        take(counts, n), take(ranks, picks), take(offsets, n), take(total, 1), take(tiles, picks / BM + n);
        take(x, rows * hp), take(x_scale, rows * hp / 32), take(f, rows * fp), take(f_scale, rows * fp / 32), take(down, rows * h);
    }
};

// What moe_tcgen05_pack_mxfp4 writes: the scales of gate and up in common tiles, those of down, and the codes with whole tiles of columns
// where they have none.
struct PackedMx {
    int hp, fp;
    size_t down_scale, gate, up, down, bytes;  // where they begin
    PackedMx(int n, int h, int ffn) : hp(whole(h, 128)), fp(whole(ffn, 128)) {
        const size_t codes = hp == h ? 0 : size_t(n) * ffn * hp / 2;
        down_scale = size_t(n) * (fp * 2) * (hp / 32);
        gate = down_scale + size_t(n) * hp * (fp / 32);
        up = gate + codes, down = up + codes, bytes = down + (fp == ffn ? 0 : size_t(n) * h * fp / 2);
    }
};

}  // namespace

extern "C" {
const char* moe_tcgen05_error() { return g_err.c_str(); }

bool moe_tcgen05_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, tiles) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

size_t moe_tcgen05_packed_bytes(int n, int rows, int columns) { return size_t(n) * whole(rows, BN) * whole(columns, BK) / 16; }

int moe_tcgen05_pack(int n, int rows, int columns, const uint8_t* scale, uint8_t* packed, cudaStream_t stream) {
    return guarded([&] {
        check_sizes(n, rows, columns);
        check_aligned(packed, 16, "packed");
        launch(pack_scales, dim3((moe_tcgen05_packed_bytes(n, rows, columns) / 4 + 255) / 256), 256, 0, stream, scale, n, rows, columns, packed);
    });
}

size_t moe_tcgen05_scratch(int n, int k, int h, int ffn, int m) { return Scratch(nullptr, n, k, h, ffn, m).bytes; }

int moe_tcgen05_experts_quant(const MoeStack* gate, const MoeStack* up_, const MoeStack* down, const float* x_scale, const float* f_scale, int n,
                              int h, int ffn, const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch,
                              cudaStream_t stream) {
    return guarded([&] {
        check_sizes(n, h, ffn);
        if (k < 1 || k > MAX_PICKS || m < 1) throw std::runtime_error("k to 128");
        check_aligned(x, 16, "x"), check_aligned(y, 16, "y"), check_aligned(scratch, 256, "scratch");
        for (const MoeStack* s : {gate, up_, down}) check_aligned(s->codes, 16, "codes"), check_aligned(s->packed, 16, "packed");
        const Scratch s(scratch, n, k, h, ffn, m);
        const int picks = m * k;
        const Stack g{gate->codes, gate->scale, gate->global, x_scale, gate->packed}, u{up_->codes, up_->scale, up_->global, x_scale, up_->packed};
        const Stack d{down->codes, down->scale, down->global, f_scale, down->packed};
        if (few(picks, h, ffn)) {
            launch(pick_quantize<false>, dim3(up(h, 512), picks), 32, 0, stream, x, nullptr, nullptr, idx, x_scale, n, k, s.packed, s.scales, h);
            const auto product = [&](const Stack& a, const Stack& b, int stacks, BF16* out, int rows, int columns) {
                const size_t shared = columns / 2 + columns / 16, apart = size_t(picks) * rows;
                const int each = up(columns, 512);  // blocks of 16 columns a lane
                if (each <= 2)
                    launch(pick_product<8, 2>, dim3(up(rows, 32), picks, stacks), 128, shared, stream, s.packed, s.scales, a, b, idx, n, out, apart, rows, columns);
                else
                    launch(pick_product<2, 5>, dim3(up(rows, 8), picks, stacks), 128, shared, stream, s.packed, s.scales, a, b, idx, n, out, apart, rows, columns);
            };
            BF16* const second = s.gate + size_t(picks) * ffn;
            product(g, u, 2, s.gate, ffn, h);
            launch(pick_quantize<true>, dim3(up(ffn, 512), picks), 32, 0, stream, nullptr, s.gate, second, idx, f_scale, n, k, s.packed, s.scales, ffn);
            product(d, d, 1, s.down, h, ffn);
            launch(pick_reduce, dim3(up(h, 256), m), 256, 0, stream, s.down, idx, weight, n, k, y, h);
            return;
        }
        check(cudaMemsetAsync(s.counts, 0, size_t(n) * sizeof(int), stream), "cudaMemsetAsync");
        launch(count_picks, dim3(up(picks, 128)), 128, 0, stream, idx, n, s.counts, s.ranks, picks);
        launch(plan, dim3(1), 512, 0, stream, s.counts, n, s.offsets, s.total, s.tiles);
        const auto product = [&](const Stack& a, const Stack& b, int stacks, BF16* first, BF16* second, int rows, int columns) {
            Job j{};
            for (int i = 0; i < HEIGHTS; ++i) j.x[i] = describe(s.packed, whole(columns, BK) / 2, s.rows, height(i));
            j.w[0] = describe(a.codes, columns / 2, size_t(n) * rows, BN), j.w[1] = describe(b.codes, columns / 2, size_t(n) * rows, BN);
            j.stack[0] = a, j.stack[1] = b, j.out[0] = first, j.out[1] = second;
            j.x_scale = s.scales, j.counts = s.counts, j.offsets = s.offsets, j.total = s.total, j.tiles = s.tiles;
            j.stacks = stacks, j.rows = rows, j.columns = columns;
            launch(tiles, dim3(attribute(cudaDevAttrMultiProcessorCount)), 192, SHARED, stream, j);
        };
        const auto blocks = [&](int columns) { return dim3((size_t(picks) * (whole(columns, BK) / 16) + 127) / 128); };
        if (m < 64)
            launch(quantize_picks<false>, blocks(h), 128, 0, stream, x, nullptr, nullptr, idx, s.ranks, s.offsets, x_scale, n, k, picks, s.packed, s.scales, h);
        else
            launch(quantize_input, dim3(m, up(h, 2048)), 128, 0, stream, x, idx, s.ranks, s.offsets, x_scale, n, k, s.packed, s.scales, h);
        product(g, u, 2, s.gate, s.up, ffn, h);
        if (m < 64)
            launch(quantize_picks<true>, blocks(ffn), 128, 0, stream, nullptr, s.gate, s.up, idx, s.ranks, s.offsets, f_scale, n, k, picks, s.packed, s.scales,
                   ffn);
        else
            launch(quantize_middle, dim3(m), 128, 0, stream, s.gate, s.up, idx, s.ranks, s.offsets, f_scale, n, k, s.packed, s.scales, ffn);
        product(d, d, 1, s.down, nullptr, h, ffn);
        launch(reduce<BF16>, dim3(m, up(h, 1024)), 256, 0, stream, s.down, idx, weight, s.ranks, s.offsets, n, k, y, h);
    });
}

size_t moe_tcgen05_packed_bytes_mxfp4(int n, int h, int ffn) { return PackedMx(n, h, ffn).bytes; }

int moe_tcgen05_pack_mxfp4(int n, int h, int ffn, const MoeMxfp4* w, uint8_t* packed, cudaStream_t stream) {
    return guarded([&] {
        check_sizes(n, h, ffn);
        check_aligned(packed, 32, "packed");
        const PackedMx at(n, h, ffn);
        const auto scales = [&](const uint8_t* a, const uint8_t* b, int rows, int columns, int tiles, uint8_t* out) {
            launch(pack_scales_mx, dim3((size_t(n) * tiles * BN * up(columns, 128) + 255) / 256), 256, 0, stream, a, b, n, rows, columns / 32, tiles, out);
        };
        scales(w->gate_scale, w->up_scale, ffn, h, at.fp / MX_ROWS, packed);
        scales(w->down_scale, nullptr, h, ffn, at.hp / BN, packed + at.down_scale);
        const auto codes = [&](const uint8_t* from, int rows, int columns, uint8_t* out) {
            const int wide = whole(columns, 128) / 16;
            check_aligned(from, 8, "codes");
            launch(pack_codes, dim3((size_t(n) * rows * wide + 255) / 256), 256, 0, stream, reinterpret_cast<const uint64_t*>(from), size_t(n) * rows, columns / 16, wide,
                   reinterpret_cast<uint64_t*>(out));
        };
        if (at.hp != h) codes(w->gate, ffn, h, packed + at.gate), codes(w->up, ffn, h, packed + at.up);
        if (at.fp != ffn) codes(w->down, h, ffn, packed + at.down);
    });
}

size_t moe_tcgen05_scratch_mxfp8(int n, int k, int h, int ffn, int m) { return ScratchMx(nullptr, n, k, h, ffn, m).bytes; }

int moe_tcgen05_experts_mxfp8(const MoeMxfp4* w, const uint8_t* packed, int n, int h, int ffn, const int* idx, const float* weight, int k, const float* x, int m,
                              float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        check_sizes(n, h, ffn);
        if (k < 1 || k > MAX_PICKS || m < 1) throw std::runtime_error("k to 128");
        check_aligned(x, 16, "x"), check_aligned(y, 16, "y"), check_aligned(scratch, 256, "scratch"), check_aligned(packed, 32, "packed");
        const PackedMx at(n, h, ffn);
        const ScratchMx s(scratch, n, k, h, ffn, m);
        const uint8_t *gate = at.hp == h ? w->gate : packed + at.gate, *up_ = at.hp == h ? w->up : packed + at.up, *down = at.fp == ffn ? w->down : packed + at.down;
        for (const uint8_t* p : {gate, up_, down}) check_aligned(p, 32, "codes");
        const int picks = m * k, sms = attribute(cudaDevAttrMultiProcessorCount);
        check(cudaMemsetAsync(s.counts, 0, size_t(n) * sizeof(int), stream), "cudaMemsetAsync");
        launch(count_picks, dim3(up(picks, 128)), 128, 0, stream, idx, n, s.counts, s.ranks, picks);
        launch(plan, dim3(1), 512, 0, stream, s.counts, n, s.offsets, s.total, s.tiles);
        launch(quantize_input_mx, dim3(m, up(h, 4096)), 128, 0, stream, x, idx, s.ranks, s.offsets, n, k, s.x, s.x_scale, h);
        JobMx j{};
        j.counts = s.counts, j.offsets = s.offsets, j.total = s.total, j.tiles = s.tiles;
        for (int i = 0; i < HEIGHTS; ++i) j.x[i] = describe(s.x, at.hp, s.rows, height(i));
        j.w[0] = describe(gate, at.hp / 2, size_t(n) * ffn, MX_ROWS, true), j.w[1] = describe(up_, at.hp / 2, size_t(n) * ffn, MX_ROWS, true);
        j.x_scale = s.x_scale, j.w_scale = packed, j.codes = s.f, j.scales = s.f_scale;
        j.rows = ffn, j.steps = at.hp / 128, j.pieces = at.fp / MX_ROWS, j.sum_steps = 4;  // with 12 and one huge column, codes of f next to the middle of two came out wrong
        launch(tiles_mx<true>, dim3(sms), 192, MX_SHARED, stream, j);
        for (int i = 0; i < HEIGHTS; ++i) j.x[i] = describe(s.f, at.fp, s.rows, height(i));
        j.w[0] = describe(down, at.fp / 2, size_t(n) * h, BN, true);
        j.x_scale = s.f_scale, j.w_scale = packed + at.down_scale, j.out = s.down;
        j.rows = h, j.steps = at.fp / 128, j.pieces = at.hp / BN, j.sum_steps = sum_steps(h);
        launch(tiles_mx<false>, dim3(sms), 192, MX_SHARED, stream, j);
        launch(reduce<float>, dim3(m, up(h, 1024)), 256, 0, stream, s.down, idx, weight, s.ranks, s.offsets, n, k, y, h);
    });
}
}
