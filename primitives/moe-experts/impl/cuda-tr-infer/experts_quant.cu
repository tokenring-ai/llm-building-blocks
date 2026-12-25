// SPDX-License-Identifier: MIT
// experts_quant: NVFP4 weights times activations rounded to NVFP4, as tr-infer runs a mixture of experts.
//
// Up to 8 tokens: every pick by itself. Its activations are packed once; then a warp takes a few rows of its expert,
// loads their codes and scales at once and multiplies blocks of 16 in float16, where such a sum is exact.
// More tokens: the picks are counted by expert, each expert gets a run of rows that starts at a multiple of 128, and
// the activations are packed into those rows. A list of tiles (16 to 128 rows of one expert) is built on the card and
// a fixed number of blocks works through it on the FP4 tensor cores; in each block one warp only starts loads.
#include "launch.cuh"
#include "moe_tr_infer.h"

#include <algorithm>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

using namespace moe_tr;
using BF16 = __nv_bfloat16;

namespace {

constexpr int MAX_EXPERTS = 512, MAX_PICKS = 128;

struct Tile {
    int expert, first;  // its first row among the expert's
};

// One stack as the kernels take it. The result of a product is multiplied by 1 / (global * x_scale).
struct Stack {
    const uint8_t* codes;   // [n][rows][columns / 2]
    const uint8_t* scales;  // [n][rows][columns / 16]
    const float* global;    // [n]
    const float* x_scale;   // [n]
};
__device__ __forceinline__ float alpha_of(const Stack& s, int e) { return __fdiv_rn(1.f, s.global[e] * s.x_scale[e]); }

__device__ __forceinline__ float e4m3(uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return float(v);
}

// Where the scale of a packed activation row lies: atoms of 128 rows by 64 columns, 512 bytes each.
__host__ __device__ __forceinline__ int atom_index(int row, int k16, int columns) {
    return (row & 31) * 16 + ((row >> 5) & 3) * 4 + (k16 & 3) + ((k16 >> 2) << 9) + (row >> 7) * (columns << 3);
}

// ---- rounding activations ----

// 16 activations to an E4M3 scale and 16 E2M1 codes, the first of a pair in the low bits.
__device__ __forceinline__ uint2 pack16(const float* v, float peak, float c, uint8_t& code) {
    code = __nv_cvt_float_to_fp8(__fdiv_rn(peak, 6.f) * c, __NV_SATFINITE, __NV_E4M3);
    const float s = __fdiv_rn(e4m3(code), c);
    uint32_t w[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = s == 0.f ? 0.f : __fdiv_rn(v[2 * j], s), b = s == 0.f ? 0.f : __fdiv_rn(v[2 * j + 1], s);
        const uint32_t lo = __nv_cvt_float_to_fp4(a, __NV_E2M1, cudaRoundNearest), hi = __nv_cvt_float_to_fp4(b, __NV_E2M1, cudaRoundNearest);
        w[j >> 2] |= (lo | (hi << 4)) << ((j & 3) * 8);
    }
    return make_uint2(w[0], w[1]);
}
__device__ __forceinline__ float load16(const float* x, float* v) {
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j += 4) {
        const float4 a = *reinterpret_cast<const float4*>(x + j);
        v[j] = a.x, v[j + 1] = a.y, v[j + 2] = a.z, v[j + 3] = a.w;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    return peak;
}
// silu(gate) * up, rounded to bfloat16.
__device__ __forceinline__ float load16(const BF16* gate, const BF16* up, float* v) {
    const uint4 g4[2] = {reinterpret_cast<const uint4*>(gate)[0], reinterpret_cast<const uint4*>(gate)[1]};
    const uint4 u4[2] = {reinterpret_cast<const uint4*>(up)[0], reinterpret_cast<const uint4*>(up)[1]};
    const BF16 *gs = reinterpret_cast<const BF16*>(g4), *us = reinterpret_cast<const BF16*>(u4);
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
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
    WAIT_FOR_PREVIOUS();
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
#pragma unroll
    for (int j = 0; j < 8; ++j)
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
    WAIT_FOR_PREVIOUS();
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
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.f;
    for (int b0 = lane; b0 < blocks; b0 += 32 * PB) {
        unsigned long long bv[R][PB];
        uint8_t sb[R][PB];
#pragma unroll
        for (int i = 0; i < PB; ++i) {
            const int block = b0 + 32 * i;
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (block < blocks) {
                    bv[r][i] = __ldg(w + size_t(r) * blocks + block);
                    sb[r][i] = __ldg(s + size_t(r) * blocks + block);
                }
        }
#pragma unroll
        for (int i = 0; i < PB; ++i) {
            const int block = b0 + 32 * i;
            if (block >= blocks) continue;
            const unsigned long long av = a[block];
            const float sf = e4m3(sa[block]);
#pragma unroll
            for (int r = 0; r < R; ++r) sum[r] = fmaf(block_dot(av, bv[r][i]), sf * e4m3(sb[r][i]), sum[r]);
        }
    }
    const float alpha = alpha_of(stack, e);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = sum[r];
#pragma unroll
        for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) out[size_t(pick) * rows + row0 + r] = BF16(v * alpha);
    }
}

// y[t] = sum over j of weight * down, the picks in their order. grid (h / 256, tokens), 256 threads.
__global__ void pick_reduce(const BF16* down, const int* idx, const float* weight, int n, int k, float* y, int h) {
    WAIT_FOR_PREVIOUS();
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
    WAIT_FOR_PREVIOUS();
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

// The first row of each expert, a multiple of 128, and the list of tiles of `tile` rows.
__global__ void __launch_bounds__(512) plan(const int* counts, int n, int tile, int* offsets, int* total, Tile* tiles) {
    WAIT_FOR_PREVIOUS();
    __shared__ int rows[512], before[512];
    const int e = threadIdx.x, count = e < n ? counts[e] : 0, mine = (count + tile - 1) / tile;
    rows[e] = (count + 127) / 128 * 128;
    before[e] = mine;
    __syncthreads();
    scan512(rows);
    scan512(before);
    if (e < n) offsets[e] = e ? rows[e - 1] : 0;
    if (e == 0) *total = before[511];
    const int start = e ? before[e - 1] : 0;
    for (int i = 0; i < mine; ++i) tiles[start + i] = Tile{e, i * tile};
}

// Below 64 tokens: a thread packs 16 columns of one pick, of x or of silu(gate) * up.
template <bool Down>
__global__ void quantize_picks(const float* x, const BF16* gate, const BF16* up, const int* idx, const int* ranks, const int* offsets,
                               const float* c, int n, int k, size_t picks, uint8_t* packed, uint8_t* scales, int columns) {
    WAIT_FOR_PREVIOUS();
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x, p = i / (columns / 16);
    if (p >= picks || !in_pool(idx[p], n)) return;
    const int e = idx[p], k16 = int(i % (columns / 16)), col = k16 * 16;
    const size_t at = (size_t(offsets[e]) + ranks[p]) * columns + col;
    float v[16], peak;
    if constexpr (Down) {
        peak = load16(gate + at, up + at, v);
    } else {
        peak = load16(x + p / k * columns + col, v);
    }
    uint8_t code;
    const uint2 w = pack16(v, peak, c[e], code);
    *reinterpret_cast<uint2*>(packed + at / 2) = w;
    scales[size_t(offsets[e]) * (columns / 16) + atom_index(ranks[p], k16, columns)] = code;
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
        if (in_pool(e, n)) rows[j] = Row{size_t(offsets[e]) + ranks[p], offsets[e], ranks[p], c[e]};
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
    WAIT_FOR_PREVIOUS();
    __shared__ Row rows[MAX_PICKS];
    __shared__ int shared_count;
    const int token = blockIdx.x, k16 = blockIdx.y * blockDim.x + threadIdx.x, col = k16 * 16;
    const int live = rows_of(rows, &shared_count, idx, ranks, offsets, c, n, token, k);
    if (col >= columns) return;
    float v[16];
    const float peak = load16(x + size_t(token) * columns + col, v);
    for (int j = 0; j < live; ++j) {
        const Row r = rows[j];
        uint8_t code;
        const uint2 w = pack16(v, peak, r.c, code);
        *reinterpret_cast<uint2*>(packed + r.row * (columns / 2) + col / 2) = w;
        scales[size_t(r.first) * (columns / 16) + atom_index(r.rank, k16, columns)] = code;
    }
}

// Packs silu(gate) * up of all picks of a token. grid (tokens), 128 threads.
__global__ void __launch_bounds__(128) quantize_middle(const BF16* gate, const BF16* up, const int* idx, const int* ranks, const int* offsets,
                                                       const float* c, int n, int k, uint8_t* packed, uint8_t* scales, int columns) {
    WAIT_FOR_PREVIOUS();
    __shared__ Row rows[MAX_PICKS];
    __shared__ int shared_count;
    const int live = rows_of(rows, &shared_count, idx, ranks, offsets, c, n, blockIdx.x, k), blocks = columns / 16;
    for (int i = threadIdx.x; i < live * blocks; i += blockDim.x) {
        const Row r = rows[i / blocks];
        const int k16 = i % blocks;
        const size_t at = r.row * columns + k16 * 16;
        float v[16];
        const float peak = load16(gate + at, up + at, v);
        uint8_t code;
        const uint2 w = pack16(v, peak, r.c, code);
        *reinterpret_cast<uint2*>(packed + at / 2) = w;
        scales[size_t(r.first) * blocks + atom_index(r.rank, k16, columns)] = code;
    }
}

// y[t], the picks in their order, four columns a thread. grid (tokens, h / 1024), 256 threads.
__global__ void reduce(const BF16* down, const int* idx, const float* weight, const int* ranks, const int* offsets, int n, int k, float* y,
                       int h) {
    WAIT_FOR_PREVIOUS();
    const int token = blockIdx.x, col = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (col >= h) return;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < k; ++j) {
        const size_t p = size_t(token) * k + j;
        const int e = idx[p];
        if (!in_pool(e, n)) continue;
        const float w = weight[p];
        const BF16* d = down + (size_t(offsets[e]) + ranks[p]) * h + col;
        sum.x = fmaf(w, float(d[0]), sum.x);
        sum.y = fmaf(w, float(d[1]), sum.y);
        sum.z = fmaf(w, float(d[2]), sum.z);
        sum.w = fmaf(w, float(d[3]), sum.w);
    }
    *reinterpret_cast<float4*>(y + size_t(token) * h + col) = sum;
}

// ---- a batch: the products ----

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define ON_SM120(...) __VA_ARGS__
#else
#define ON_SM120(...)
#endif

// c += a (16 x 64 E2M1) * b (64 x 8), each group of 16 products times the two E4M3 scales of its row and column.
__device__ __forceinline__ void mma_fp4(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
    ON_SM120(asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};\n"
                          : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                          : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a), "h"(uint16_t(0)), "h"(uint16_t(0)),
                            "r"(scale_b));)
}
__device__ __forceinline__ void ldmatrix(uint32_t* r, uint32_t shared) {
    ON_SM120(asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                          : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared));)
}
__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void barrier_init(uint64_t* b, uint32_t count) {
    ON_SM120(asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(shared_address(b)), "r"(count) : "memory");)
}
__device__ __forceinline__ void barrier_arrive(uint64_t* b) {
    ON_SM120(asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(shared_address(b)) : "memory");)
}
__device__ __forceinline__ void barrier_expect(uint64_t* b, uint32_t bytes) {
    ON_SM120(asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(shared_address(b)), "r"(bytes) : "memory");)
}
__device__ __forceinline__ void barrier_wait(uint64_t* b, uint32_t phase) {
    ON_SM120(asm volatile("{\n.reg .pred P1;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra WAIT_%=;\n}\n" ::"r"(
                              shared_address(b)),
                          "r"(phase) : "memory");)
}
// Before a copy into a buffer whose last contents were read with ordinary loads: the barrier alone does not keep a late
// load from seeing the new contents.
__device__ __forceinline__ void copy_after_loads() { ON_SM120(asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");) }
__device__ __forceinline__ void load_box(uint32_t shared, const CUtensorMap* map, int byte, int row, uint64_t* b) {
    ON_SM120(asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(shared),
                          "l"(map), "r"(byte), "r"(row), "r"(shared_address(b)) : "memory");)
}
__device__ __forceinline__ void load_run(uint32_t shared, const void* from, uint32_t bytes, uint64_t* b) {
    ON_SM120(asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(shared), "l"(from),
                          "r"(bytes), "r"(shared_address(b)) : "memory");)
}
__device__ __forceinline__ void copy16(uint32_t shared, const void* from, bool there) {
    ON_SM120(asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(shared), "l"(from), "r"(there ? 16 : 0) : "memory");)
}
__device__ __forceinline__ void copy8(uint32_t shared, const void* from) {
    ON_SM120(asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(shared), "l"(from) : "memory");)
}
__device__ __forceinline__ void copy_commit() { ON_SM120(asm volatile("cp.async.commit_group;\n" ::: "memory");) }
template <int Left>
__device__ __forceinline__ void copy_wait() {
    ON_SM120(asm volatile("cp.async.wait_group %0;\n" ::"n"(Left) : "memory");)
}

// A step of a tile: `Columns` columns (128 or 256) of its activation rows and of 128 weight rows, and their scales. The
// codes lie as the tensor maps' swizzle puts them: Columns / 2 bytes a row, its 16-byte pieces exchanged by the row.
constexpr int WEIGHT_ROWS = 128;
template <int Columns>
__device__ __forceinline__ uint32_t swizzled(int row, int piece) {
    const uint32_t at = row * (Columns / 2) + piece * 16;
    return at ^ ((at >> 3) & (Columns / 2 - 16));
}

// Which rows, columns and scales a lane gives to the products of its warp, and which results it holds.
struct Lane {
    int a_row, a_piece, b_row, b_piece, a_scale, b_scale, row, col;
    __device__ __forceinline__ explicit Lane(int l)
        : a_row(l & 15), a_piece(l >> 4), b_row((l >> 4) * 8 + (l & 7)), b_piece((l >> 3) & 1), a_scale((l >> 2) + (l & 1) * 8), b_scale(l >> 2),
          row(l >> 2), col((l & 3) * 2) {}
};

// Adds one step to a warp's results: MM x 16 activation rows by 32 weight rows. `b_scales` holds Columns / 16 bytes a row.
template <int Columns, int MM>
__device__ __forceinline__ void multiply_step(float (&acc)[MM][4][4], const Lane& l, uint32_t a, uint32_t b, const uint8_t* a_scales,
                                              const uint8_t* b_scales, int first_row, int warp_row, int warp_col) {
#pragma unroll
    for (int part = 0; part < Columns / 64; ++part) {
        uint32_t av[MM][4], as[MM];
#pragma unroll
        for (int i = 0; i < MM; ++i) {
            ldmatrix(av[i], a + swizzled<Columns>(warp_row + i * 16 + l.a_row, part * 2 + l.a_piece));
            const int r = (first_row + warp_row + i * 16 + l.a_scale) & 127;
            as[i] = *reinterpret_cast<const uint32_t*>(a_scales + part * 512 + (r & 31) * 16 + (r >> 5) * 4);
        }
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int col = warp_col + j * 8;
            uint32_t bv[4];
            ldmatrix(bv, b + swizzled<Columns>(col + l.b_row, part * 2 + l.b_piece));
            const uint32_t s0 = *reinterpret_cast<const uint32_t*>(b_scales + (col + l.b_scale) * (Columns / 16) + part * 4);
            const uint32_t s1 = *reinterpret_cast<const uint32_t*>(b_scales + (col + 8 + l.b_scale) * (Columns / 16) + part * 4);
#pragma unroll
            for (int i = 0; i < MM; ++i) {
                mma_fp4(acc[i][j], av[i], bv[0], bv[1], as[i], s0);
                mma_fp4(acc[i][j + 1], av[i], bv[2], bv[3], as[i], s1);
            }
        }
    }
}
template <int MM>
__device__ __forceinline__ void clear(float (&acc)[MM][4][4]) {
#pragma unroll
    for (int i = 0; i < MM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
}
template <int MM>
__device__ __forceinline__ void store(const float (&acc)[MM][4][4], const Lane& l, BF16* out, size_t offset, int count, int row0, int col0,
                                      int rows, float alpha) {
#pragma unroll
    for (int i = 0; i < MM; ++i)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = row0 + i * 16 + l.row + half * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (r < count)
                    *reinterpret_cast<__nv_bfloat162*>(out + (offset + r) * rows + col0 + j * 8 + l.col) =
                        __floats2bfloat162_rn(acc[i][j][2 * half] * alpha, acc[i][j][2 * half + 1] * alpha);
        }
}

// The list of tiles times all 128-row pieces of their experts, shared among the blocks of a fixed grid. The last warp
// starts the loads of a step as soon as the other warps are done with the buffer; `Steps` buffers go round.
// A step has 256 columns, for which the weights' scales are 16 bytes a row, the least a tensor map loads.
template <int Rows, int Steps, int Warps, int PerSM>
__global__ void __launch_bounds__((Warps + 1) * 32, PerSM)
tile_product(const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map, const __grid_constant__ CUtensorMap s_map,
             const uint8_t* a_scales, const Stack stack, const int* counts, const int* offsets, const int* total, const Tile* tiles, BF16* out, int rows,
             int columns) {
    WAIT_FOR_PREVIOUS();
    constexpr int STEP = 256, A = Rows * STEP / 2, B = WEIGHT_ROWS * STEP / 2, ATOMS = STEP * 8, S = WEIGHT_ROWS * STEP / 16, STAGE = A + B + ATOMS + S;
    constexpr int DOWN = Warps == 4 ? 1 : 2, WARP_ROWS = Rows / DOWN, MM = WARP_ROWS / 16;
    extern __shared__ __align__(128) uint8_t shared[];
    uint64_t *full = reinterpret_cast<uint64_t*>(shared + Steps * STAGE), *empty = full + Steps;
    const int warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) {
        for (int s = 0; s < Steps; ++s) {
            barrier_init(&full[s], 1);
            barrier_init(&empty[s], Warps);
        }
        ON_SM120(asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");)
    }
    __syncthreads();
    const int pieces = rows / WEIGHT_ROWS, work = *total * pieces, steps = columns / STEP;
    const uint32_t base = shared_address(shared);
    int step = 0;
    if (warp == Warps) {
        if (threadIdx.x & 31) return;
        for (int w = blockIdx.x; w < work; w += gridDim.x) {
            const Tile t = tiles[w / pieces];
            const int piece = w % pieces, row = offsets[t.expert] + t.first;
            const uint8_t* s = a_scales + size_t(row >> 7) * (size_t(columns) << 3);
            for (int i = 0; i < steps; ++i, ++step) {
                const int stage = step % Steps;
                if (step >= Steps) barrier_wait(&empty[stage], uint32_t((step / Steps - 1) & 1));
                const uint32_t at = base + stage * STAGE;
                copy_after_loads();
                barrier_expect(&full[stage], STAGE);
                load_box(at, &a_map, i * STEP / 2, row, &full[stage]);
                load_box(at + A, &b_map, i * STEP / 2, t.expert * rows + piece * WEIGHT_ROWS, &full[stage]);
                load_run(at + A + B, s + size_t(i) * ATOMS, ATOMS, &full[stage]);
                load_box(at + A + B + ATOMS, &s_map, i * STEP / 16, t.expert * rows + piece * WEIGHT_ROWS, &full[stage]);
            }
        }
        return;
    }
    const Lane lane(threadIdx.x & 31);
    const int warp_row = warp / 4 * WARP_ROWS, warp_col = warp % 4 * 32;
    for (int w = blockIdx.x; w < work; w += gridDim.x) {
        const Tile t = tiles[w / pieces];
        const int col0 = w % pieces * WEIGHT_ROWS;
        const float alpha = alpha_of(stack, t.expert);
        float acc[MM][4][4];
        clear<MM>(acc);
        for (int i = 0; i < steps; ++i, ++step) {
            const int stage = step % Steps;
            barrier_wait(&full[stage], uint32_t((step / Steps) & 1));
            const uint8_t* s = shared + stage * STAGE + A + B;
            multiply_step<STEP, MM>(acc, lane, base + stage * STAGE, base + stage * STAGE + A, s, s + ATOMS, t.first, warp_row, warp_col);
            if ((threadIdx.x & 31) == 0) barrier_arrive(&empty[stage]);
        }
        store<MM>(acc, lane, out, offsets[t.expert], counts[t.expert], t.first + warp_row, col0 + warp_col, rows, alpha);
    }
}

// The same for an odd number of steps, whose rows of scales are not a multiple of 16 bytes: every thread copies.
template <int Rows>
__global__ void __launch_bounds__(Rows == 16 ? 128 : 256, Rows == 16 ? 2 : 1)
tile_product_copies(const uint8_t* packed, const uint8_t* a_scales, const Stack stack, const int* counts, const int* offsets, const int* total,
                    const Tile* tiles, BF16* out, int rows, int columns) {
    WAIT_FOR_PREVIOUS();
    constexpr int STEP = 128, A = Rows * STEP / 2, B = WEIGHT_ROWS * STEP / 2, ATOMS = STEP * 8, S = WEIGHT_ROWS * STEP / 16, STAGE = A + B + ATOMS + S;
    constexpr int Steps = 3;
    constexpr int DOWN = Rows == 16 ? 1 : 2, THREADS = DOWN * 128, WARP_ROWS = Rows / DOWN, MM = WARP_ROWS / 16;
    extern __shared__ __align__(128) uint8_t shared[];
    const int tid = threadIdx.x, warp = tid >> 5;
    const int pieces = rows / WEIGHT_ROWS, work = *total * pieces, steps = columns / STEP;
    const uint32_t base = shared_address(shared);
    const Lane lane(tid & 31);
    const int warp_row = warp / 4 * WARP_ROWS, warp_col = warp % 4 * 32;
    for (int w = blockIdx.x; w < work; w += gridDim.x) {
        const Tile t = tiles[w / pieces];
        const int col0 = w % pieces * WEIGHT_ROWS, count = counts[t.expert], first = offsets[t.expert];
        const size_t weight_row = size_t(t.expert) * rows + col0;
        const uint8_t* sa = a_scales + size_t((first + t.first) >> 7) * (size_t(columns) << 3);
        auto start = [&](int i) {
            const uint32_t at = base + i % Steps * STAGE;
#pragma unroll
            for (int c = tid; c < Rows * 4; c += THREADS) {
                const int r = t.first + (c >> 2);
                copy16(at + swizzled<STEP>(c >> 2, c & 3), packed + size_t(first + min(r, count - 1)) * (columns / 2) + i * STEP / 2 + (c & 3) * 16,
                       r < count);
            }
#pragma unroll
            for (int c = tid; c < WEIGHT_ROWS * 4; c += THREADS)
                copy16(at + A + swizzled<STEP>(c >> 2, c & 3), stack.codes + (weight_row + (c >> 2)) * (columns / 2) + i * STEP / 2 + (c & 3) * 16, true);
            if (tid < ATOMS / 16) copy16(at + A + B + tid * 16, sa + size_t(i) * ATOMS + tid * 16, true);
            if (tid < WEIGHT_ROWS) copy8(at + A + B + ATOMS + tid * 8, stack.scales + (weight_row + tid) * (columns / 16) + i * 8);
            copy_commit();
        };
        float acc[MM][4][4];
        clear<MM>(acc);
        for (int i = 0; i < min(Steps - 1, steps); ++i) start(i);
        for (int i = 0; i < steps; ++i) {
            const int next = i + Steps - 1;
            if (next < steps) {
                start(next);
                copy_wait<Steps - 2>();
            } else {
                copy_wait<0>();
            }
            __syncthreads();
            const int at = i % Steps * STAGE;
            const uint8_t* s = shared + at + A + B;
            multiply_step<STEP, MM>(acc, lane, base + at, base + at + A, s, s + ATOMS, t.first, warp_row, warp_col);
            __syncthreads();
        }
        store<MM>(acc, lane, out, first, count, t.first + warp_row, col0 + warp_col, rows, alpha_of(stack, t.expert));
    }
}

// ---- launching ----

using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                            const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// A tensor map over [rows][bytes], loading boxes of box_rows x box_bytes. The driver's function is looked up at run time,
// so nothing links against it.
CUtensorMap tensor_map(const void* p, size_t bytes, size_t rows, unsigned box_bytes, unsigned box_rows, CUtensorMapSwizzle swizzle) {
    static const Encode encode = [] {
        void* f = nullptr;
        cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &found) != cudaSuccess ||
            found != cudaDriverEntryPointSuccess)
            f = nullptr;
        return reinterpret_cast<Encode>(f);
    }();
    if (!encode) throw std::runtime_error("the driver has no cuTensorMapEncodeTiled");
    CUtensorMap map{};
    const cuuint64_t size[2] = {bytes, rows}, stride[1] = {bytes};
    const cuuint32_t box[2] = {box_bytes, box_rows}, every[2] = {1, 1};
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), size, stride, box, every, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("cuTensorMapEncodeTiled refused the weights (are they aligned to 16 bytes?)");
    return map;
}

struct Scratch {
    size_t rows;  // packed rows, with every expert's filled up to a multiple of 128
    int *counts, *ranks, *offsets, *total;
    Tile* tiles;
    uint8_t *packed, *scales;
    BF16 *gate, *up, *down;
    size_t bytes;
    Scratch(void* base, int n, int k, int h, int ffn, int m) {
        const size_t picks = size_t(m) * k, wide = std::max(h, ffn);
        const bool single = m <= 8;
        rows = single ? picks : picks + 127 * std::min<size_t>(n, picks);
        rows = single ? rows : (rows + 127) / 128 * 128;
        Pieces p{reinterpret_cast<uintptr_t>(base)};
        counts = p.take<int>(n), ranks = p.take<int>(picks), offsets = p.take<int>(n), total = p.take<int>(1);
        tiles = p.take<Tile>(picks / 16 + n);
        packed = p.take<uint8_t>(rows * wide / 2), scales = p.take<uint8_t>(rows * wide / 16);
        gate = p.take<BF16>(rows * ffn), up = p.take<BF16>(rows * ffn), down = p.take<BF16>(rows * h);
        bytes = p.used;
    }
};

template <int Rows, int Steps, int Warps, int PerSM>
void launch_tiles(const Card& c, const CUtensorMap& b, const CUtensorMap& bs, const Stack& stack, const Scratch& s, BF16* out, int rows, int columns,
                  cudaStream_t stream) {
    constexpr size_t shared = Steps * (Rows * 128 + 128 * 128 + 2048 + 2048) + 2 * Steps * sizeof(uint64_t);
    const CUtensorMap a = tensor_map(s.packed, columns / 2, s.rows, 128, Rows, CU_TENSOR_MAP_SWIZZLE_128B);
    launch(c, tile_product<Rows, Steps, Warps, PerSM>, c.sms * PerSM, (Warps + 1) * 32, shared, stream, a, b, bs, s.scales, stack, s.counts, s.offsets,
           s.total, s.tiles, out, rows, columns);
}

}  // namespace

extern "C" size_t moe_tr_experts_quant_scratch(int n, int k, int h, int ffn, int m) { return Scratch(nullptr, n, k, h, ffn, m).bytes; }

extern "C" int moe_tr_experts_quant(const MoeStack* gate, const MoeStack* up, const MoeStack* down, const float* x_scale, const float* f_scale, int n,
                                    int h, int ffn, const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch,
                                    cudaStream_t stream) {
    return guarded([&] {
        const Card c = card();
        if (c.major != 12 || c.minor != 0) throw std::runtime_error("needs compute capability 12.0, whose tensor cores multiply FP4");
        if (n < 1 || n > MAX_EXPERTS || k < 1 || k > MAX_PICKS || m < 1 || h < 128 || h % 128 || ffn < 128 || ffn % 128)
            throw std::runtime_error("n to 512, k to 128, h and ffn multiples of 128");
        const Scratch s(scratch, n, k, h, ffn, m);
        const int picks = m * k;
        const Stack g{gate->data, gate->scale, gate->global, x_scale}, u{up->data, up->scale, up->global, x_scale};
        const Stack d{down->data, down->scale, down->global, f_scale};
        if (m <= 8) {
            launch(c, pick_quantize<false>, dim3((h / 16 + 31) / 32, picks), 32, 0, stream, x, nullptr, nullptr, idx, x_scale, n, k, s.packed, s.scales,
                   h);
            const auto product = [&](const Stack& a, const Stack& b, int stacks, BF16* out, int rows, int columns) {
                const size_t shared = columns / 2 + columns / 16, apart = size_t(picks) * rows;
                const int each = (columns / 16 + 31) / 32;  // blocks of 16 columns a lane
                if (each <= 2 && stacks == 1 && c.sms >= 64)
                    launch(c, pick_product<4, 2>, dim3(rows / 16, picks, stacks), 128, shared, stream, s.packed, s.scales, a, b, idx, n, out, apart, rows,
                           columns);
                else if (each <= 2 && stacks == 1)
                    launch(c, pick_product<8, 2>, dim3(rows / 32, picks, stacks), 128, shared, stream, s.packed, s.scales, a, b, idx, n, out, apart, rows,
                           columns);
                else if (each <= 5)
                    launch(c, pick_product<2, 5>, dim3(rows / 8, picks, stacks), 128, shared, stream, s.packed, s.scales, a, b, idx, n, out, apart, rows,
                           columns);
                else
                    launch(c, pick_product<2, 8>, dim3(rows / 8, picks, stacks), 128, shared, stream, s.packed, s.scales, a, b, idx, n, out, apart, rows,
                           columns);
            };
            product(g, u, 2, s.gate, ffn, h);
            launch(c, pick_quantize<true>, dim3((ffn / 16 + 31) / 32, picks), 32, 0, stream, nullptr, s.gate, s.gate + size_t(picks) * ffn, idx, f_scale,
                   n, k, s.packed, s.scales, ffn);
            product(d, d, 1, s.down, h, ffn);
            launch(c, pick_reduce, dim3((h + 255) / 256, m), 256, 0, stream, s.down, idx, weight, n, k, y, h);
            return;
        }
        const int average = picks / n;
        // Tiles as the average expert fills them; an odd number of 128-column steps has only two sizes.
        const bool odd = h % 256 || ffn % 256;
        const int tile = odd ? (average <= 24 ? 16 : 64) : average <= 12 ? 16 : average <= 28 ? 32 : average <= 64 ? 64 : 128;
        check(cudaMemsetAsync(s.counts, 0, size_t(n) * sizeof(int), stream), "cudaMemsetAsync");
        launch(c, count_picks, (picks + 127) / 128, 128, 0, stream, idx, n, s.counts, s.ranks, picks);
        launch(c, plan, 1, 512, 0, stream, s.counts, n, tile, s.offsets, s.total, s.tiles);
        const auto product = [&](const Stack& a, BF16* out, int rows, int columns) {
            if (odd) {
                const size_t shared = 3 * (tile * 64 + 128 * 64 + 1024 + 1024);
                if (tile == 16)
                    launch(c, tile_product_copies<16>, c.sms * 2, 128, shared, stream, s.packed, s.scales, a, s.counts, s.offsets, s.total, s.tiles, out,
                           rows, columns);
                else
                    launch(c, tile_product_copies<64>, c.sms, 256, shared, stream, s.packed, s.scales, a, s.counts, s.offsets, s.total, s.tiles, out,
                           rows, columns);
                return;
            }
            const size_t all = size_t(n) * rows;
            const CUtensorMap b = tensor_map(a.codes, columns / 2, all, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
            const CUtensorMap bs = tensor_map(a.scales, columns / 16, all, 16, 128, CU_TENSOR_MAP_SWIZZLE_NONE);
            if (tile == 16) launch_tiles<16, 2, 4, 2>(c, b, bs, a, s, out, rows, columns, stream);
            else if (tile == 32) launch_tiles<32, 2, 4, 2>(c, b, bs, a, s, out, rows, columns, stream);
            else if (tile == 64) launch_tiles<64, 3, 8, 1>(c, b, bs, a, s, out, rows, columns, stream);
            else launch_tiles<128, 2, 8, 1>(c, b, bs, a, s, out, rows, columns, stream);
        };
        const bool few = m < 64;
        const auto blocks = [&](int columns) { return unsigned((size_t(picks) * (columns / 16) + 127) / 128); };
        if (few)
            launch(c, quantize_picks<false>, blocks(h), 128, 0, stream, x, nullptr, nullptr, idx, s.ranks, s.offsets, x_scale, n, k, picks, s.packed,
                   s.scales, h);
        else
            launch(c, quantize_input, dim3(m, (h / 16 + 127) / 128), 128, 0, stream, x, idx, s.ranks, s.offsets, x_scale, n, k, s.packed, s.scales, h);
        product(g, s.gate, ffn, h);
        product(u, s.up, ffn, h);
        if (few)
            launch(c, quantize_picks<true>, blocks(ffn), 128, 0, stream, nullptr, s.gate, s.up, idx, s.ranks, s.offsets, f_scale, n, k, picks,
                   s.packed, s.scales, ffn);
        else
            launch(c, quantize_middle, m, 128, 0, stream, s.gate, s.up, idx, s.ranks, s.offsets, f_scale, n, k, s.packed, s.scales, ffn);
        product(d, s.down, h, ffn);
        launch(c, reduce, dim3(m, (h / 4 + 255) / 256), 256, 0, stream, s.down, idx, weight, s.ranks, s.offsets, n, k, y, h);
    });
}
