// Mixture-of-experts with NVFP4 weights and activations as sums of two NVFP4 numbers, on Blackwell's 4-bit tensor cores.
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine at 8beb8f65497b3e66a1e33a1fd04ebd2249c69ae8,
// src/prefill/moe_nvfp4_tc.cu), changed as impl.json says.
//
// MIT License. Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
// Copyright (c) 2026 Mark Dierolf (the plan of a batch, the launches and the packing). Full text: LICENSE.
#include "experts_fp4x2.h"

#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include "picks.cuh"

namespace {

using namespace moe_tr;

constexpr int THREADS = 256;      // 8 warps: warp >> 2 is the half of the picks, warp & 3 the quarter of the rows of weights
constexpr int HALF = ITEM / 2;    // picks that a warp multiplies
constexpr int WR = 256;           // rows of weights of a tile: of gate and up 128 each
constexpr int STEP = 128;         // columns loaded at a time
constexpr int W64 = 36;           // bytes of 64 weights: 4 scales, 32 of codes
constexpr int W_BYTES = 2 * W64;  // of a row of a step
constexpr int W_PITCH = 112;      // in shared memory: the 72 bytes from any multiple of 4, whole 16 bytes; no bank conflicts
constexpr int A_BYTES = 64;       // the codes of a row of a step, for one of the two terms
constexpr int A_SCALES = 8;
static_assert(ITEM == 128, "as the kernel is laid out");

struct Stage {
    uint8_t code[2][ITEM][A_BYTES];  // the first term, the second term
    uint8_t scale[2][ITEM][A_SCALES];
    uint8_t w[WR][W_PITCH];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300
#define FP4_CORES 1

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void copy8(void* to, const void* from) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(shared_address(to)), "l"(from));
}
__device__ __forceinline__ void copy16(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(shared_address(to)), "l"(from));
}
__device__ __forceinline__ void load_matrix(uint32_t (&r)[4], const void* from) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(from)));
}
__device__ __forceinline__ void multiply(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
}

// Where 16 bytes of a row of codes are in shared memory: rows next to each other start in other banks.
__device__ __forceinline__ int swizzled(int row, int quarter) { return (quarter ^ (row >> 1 & 3)) * 16; }

// 16 values to NVFP4 under the row's scale g: the E4M3 code of their own scale, and their codes as the products read them, value
// j + 8 in the upper half of value j's byte. `v` becomes what is left. Every line is a float32 operation of the definition.
__device__ __forceinline__ uint8_t term(float (&v)[16], float g, float per_g, uint32_t (&codes)[2]) {
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) a = fmaxf(a, fabsf(v[j]));
    const __nv_fp8_e4m3 s(__fmul_rn(__fmul_rn(a, per_g), 1.0f / 6.0f));  // never above 448
    const float unit = __fmul_rn(float(s), g), per_unit = unit > 0.0f ? 1.0f / unit : 0.0f;
    codes[0] = codes[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __nv_fp4x2_e2m1 q(make_float2(__fmul_rn(v[j], per_unit), __fmul_rn(v[j + 8], per_unit)));  // beyond 6 is 6
        const float2 taken = float2(q);
        v[j] = fmaf(-taken.x, unit, v[j]), v[j + 8] = fmaf(-taken.y, unit, v[j + 8]);
        codes[j >> 2] |= uint32_t(q.__x) << 8 * (j & 3);
    }
    return s.__x;
}
#endif

// ---- the activations ----

// v [rows][columns] -> codes [rows][columns / 128][2 terms][64], scales [rows][columns / 128][2][8] and a float32 for each row,
// its largest magnitude / 2688. A warp does a row.
__global__ void __launch_bounds__(THREADS) round_twice(const float* __restrict__ v, int rows, int columns, uint8_t* __restrict__ codes,
                                                       uint8_t* __restrict__ scales, float* __restrict__ global) {
    WAIT_FOR_PREVIOUS();
#if defined(FP4_CORES)
    const int row = blockIdx.x * (THREADS / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float4* const from = reinterpret_cast<const float4*>(v + size_t(row) * columns);
    float a = 0.0f;
    for (int i = lane; i < columns / 4; i += 32) {
        const float4 u = from[i];
        a = fmaxf(a, fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float g = a < 0x1p-100f ? 0.0f : __fmul_rn(a, 1.0f / 2688.0f), per_g = g > 0.0f ? 1.0f / g : 0.0f;
    if (lane == 0) global[row] = g;
    codes += size_t(row) * columns, scales += size_t(row) * (columns / 8);
    for (int b = lane; b < columns / 16; b += 32) {
        float u[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 four = from[b * 4 + j];
            u[4 * j] = four.x, u[4 * j + 1] = four.y, u[4 * j + 2] = four.z, u[4 * j + 3] = four.w;
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t q[2];
            const int at = (b >> 3) * 16 + t * 8 + (b & 7);
            scales[at] = term(u, g, per_g, q);
            *reinterpret_cast<uint2*>(codes + at * 8) = make_uint2(q[0], q[1]);
        }
    }
#endif
}

// ---- the weights ----

// As the products read them: 64 columns together, the four scales first, then the codes with column j + 8 of each 16 in the upper
// half of column j's byte. [experts][gate, up, down][rows][columns / 64][36].
__global__ void pack(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int n, size_t per_expert, int which, uint8_t* __restrict__ out) {
    WAIT_FOR_PREVIOUS();
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * per_expert) return;
    uint8_t* o = out + (i / per_expert * 3 * per_expert + which * per_expert + i % per_expert) * W64;
    for (int s = 0; s < 4; ++s) o[s] = scales[i * 4 + s];
    for (int s = 0; s < 4; ++s)
        for (int j = 0; j < 8; ++j) {
            const uint8_t low = codes[i * 32 + s * 8 + j / 2], high = codes[i * 32 + s * 8 + 4 + j / 2];
            const int shift = 4 * (j & 1);
            o[4 + s * 8 + j] = uint8_t((low >> shift & 15) | (high >> shift & 15) << 4);
        }
}

__global__ void reciprocals(const float* __restrict__ gate, const float* __restrict__ up, const float* __restrict__ down, int n, float4* __restrict__ out) {
    WAIT_FOR_PREVIOUS();
    const int e = threadIdx.x + blockIdx.x * blockDim.x;
    if (e < n) out[e] = make_float4(1.0f / gate[e], 1.0f / up[e], 1.0f / down[e], 0.0f);
}

// ---- the products ----

// gate and up with the activation (GU), or down. A tile is up to 128 picks of an expert by 256 rows of its weights; the blocks of
// threads walk over the tiles until none is left. Row i of the activations is a token's for gate and up, a sorted pick's for down.
template <bool GU>
__global__ void __launch_bounds__(THREADS, 1)
    products(const uint8_t* __restrict__ blocks, const float4* __restrict__ globals, int h, int ffn, int k, const int* __restrict__ sorted,
             const Item* __restrict__ items, const int* __restrict__ total, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
             const float* __restrict__ row_global, float* __restrict__ out) {
    WAIT_FOR_PREVIOUS();
#if defined(FP4_CORES)
    extern __shared__ __align__(1024) uint8_t space[];
    Stage* const stages = reinterpret_cast<Stage*>(space);
    __shared__ int source[ITEM];
    const int columns = GU ? h : ffn, across = GU ? 2 * ffn / WR : h / WR, steps = columns / STEP;
    const size_t row_bytes = size_t(columns / 64) * W64, matrix_bytes = size_t(ffn) * (h / 64) * W64;
    const int tid = threadIdx.x, lane = tid & 31, half = tid >> 7, quarter = tid >> 5 & 3;
    const int group = lane >> 2, pair = lane & 3;
    const int a_row = (lane & 7) + (lane >> 3 & 1) * 8, a_part = lane >> 4, a_scale_row = (lane & 1) * 8 + (lane >> 2);

    const int64_t work = int64_t(*total) * across;
    for (int64_t w = blockIdx.x; w < work; w += gridDim.x) {
        const Item it = items[w / across];
        const int part = int(w % across);
        const uint8_t* const weights = blocks + 3 * matrix_bytes * it.expert + (GU ? 0 : 2 * matrix_bytes);
        const float4 global = globals[it.expert];
        const bool live = half * HALF < it.count;

        __syncthreads();
        if (tid < ITEM) {
            const int p = it.first + (tid < it.count ? tid : 0);
            source[tid] = GU ? sorted[p] / k : p;
        }
        __syncthreads();
        // This thread's share of each step's copies: 512 of 16 bytes of codes for each term, 128 of 8 bytes of scales, 256 rows of weights.
        const uint8_t* code_from[2];
        int code_row[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            code_row[i] = (tid + i * THREADS) >> 2;
            code_from[i] = codes + size_t(source[code_row[i]]) * columns + 16 * (tid & 3);
        }
        const uint8_t* const scale_from = scales + size_t(source[tid & (ITEM - 1)]) * (columns / 8);
        const int filled = it.count > HALF ? ITEM : HALF;
        const auto load = [&](int step) {
            Stage& s = stages[step & 1];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    if (code_row[i] < filled)
                        copy16(s.code[t][code_row[i]] + swizzled(code_row[i], tid & 3), code_from[i] + (step * 2 + t) * A_BYTES);
                if (tid < filled) copy8(s.scale[t][tid], scale_from + (step * 2 + t) * A_SCALES);
            }
#pragma unroll 2
            for (int p = 0; p < WR / (THREADS / 8); ++p) {  // 8 threads a row
                const int row = p * (THREADS / 8) + (tid >> 3), c = tid & 7;
                const size_t of_matrix = GU ? size_t(part) * (WR / 2) + row % (WR / 2) : size_t(part) * WR + row;
                const uintptr_t from = uintptr_t(weights + (GU && row >= WR / 2 ? matrix_bytes : 0) + of_matrix * row_bytes + size_t(step) * W_BYTES);
                const int shift = int(from & 15);
                if (c < (shift + W_BYTES + 15) / 16) copy16(s.w[row] + 16 * c, reinterpret_cast<const void*>(from - shift + 16 * c));
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        // Row `group` of the r-th 8 rows of this warp's weights. For all r the bytes start at the same place of 16.
        const auto weight_row = [&](int r) {
            return group + (GU ? (r >= 4 ? WR / 2 : 0) + quarter * 32 + (r & 3) * 8 : quarter * 64 + r * 8);
        };
        const int first_shift = int((uintptr_t(weights) + size_t(group) * row_bytes) & 15);

        float sum[4][8][4] = {};
        load(0);
#pragma unroll 1
        for (int step = 0; step < steps; ++step) {
            const bool more = step + 1 < steps;
            if (more) {
                load(step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            if (live) {
                const Stage& s = stages[step & 1];
                const int shift = (first_shift + step * W_BYTES) & 15;
#pragma unroll 1
                for (int c = 0; c < 2; ++c) {  // 64 columns
#pragma unroll
                    for (int four = 0; four < 8; four += 4) {  // fewer registers than all eight at once
                        uint32_t b0[4], b1[4], scale_b[4];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const uint8_t* const p = s.w[weight_row(four + r)] + shift + c * W64;
                            scale_b[r] = *reinterpret_cast<const uint32_t*>(p);
                            b0[r] = *reinterpret_cast<const uint32_t*>(p + 4 + 4 * pair);
                            b1[r] = *reinterpret_cast<const uint32_t*>(p + 20 + 4 * pair);
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            // The cores cut digits off what they add to. So both terms' products are added to zero there, and to the sum here.
                            const int row = half * HALF + i * 16;
                            float d[4][4] = {};
#pragma unroll
                            for (int t = 0; t < 2; ++t) {
                                uint32_t a[4];
                                load_matrix(a, s.code[t][row + a_row] + swizzled(row + a_row, c * 2 + a_part));
                                const uint32_t scale_a = *reinterpret_cast<const uint32_t*>(s.scale[t][row + a_scale_row] + 4 * c);
#pragma unroll
                                for (int r = 0; r < 4; ++r) multiply(d[r], a, b0[r], b1[r], scale_a, scale_b[r]);
                            }
#pragma unroll
                            for (int j = 0; j < 16; ++j) sum[i][four + j / 4][j % 4] += d[j / 4][j % 4];
                        }
                    }
                }
            }
            __syncthreads();  // the next step's copies go where this one was read
        }
        if (!live) continue;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int row = half * HALF + i * 16 + e * 8 + group;
                if (row >= it.count) continue;
                const float g = row_global[source[row]];
                if constexpr (GU) {
                    float* const to = out + size_t(it.first + row) * ffn + part * (WR / 2) + quarter * 32 + pair * 2;
                    const float g_gate = g * global.x, g_up = g * global.y;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        float2 f;
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const float gate = sum[i][r][2 * e + c] * g_gate, up = sum[i][r + 4][2 * e + c] * g_up;
                            (c ? f.y : f.x) = gate / (1.0f + expf(-gate)) * up;
                        }
                        *reinterpret_cast<float2*>(to + 8 * r) = f;
                    }
                } else {
                    float* const to = out + size_t(sorted[it.first + row]) * h + part * WR + quarter * 64 + pair * 2;
                    const float g_down = g * global.z;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        *reinterpret_cast<float2*>(to + 8 * r) = make_float2(sum[i][r][2 * e] * g_down, sum[i][r][2 * e + 1] * g_down);
                }
            }
        }
    }
#endif
}

// ---- launching ----

struct Rounded {
    uint8_t *codes, *scales;
    float* global;
};
struct Scratch {
    int *sorted, *total;
    Item* items;
    Rounded x, f;
    float *hidden, *out;
    size_t bytes;
};
Scratch carve(void* p, int n, int k, int h, int ffn, int m) {
    Pieces s{reinterpret_cast<uintptr_t>(p)};
    const size_t picks = size_t(m) * k;
    const auto rounded = [&](size_t rows, int columns) {
        Rounded r;
        r.codes = s.take<uint8_t>(rows * columns);
        r.scales = s.take<uint8_t>(rows * (columns / 8));
        r.global = s.take<float>(rows);
        return r;
    };
    Scratch z;
    z.sorted = s.take<int>(picks);
    z.total = s.take<int>(1);
    z.items = s.take<Item>(picks / ITEM + n);
    z.x = rounded(m, h);
    z.f = rounded(picks, ffn);
    z.hidden = s.take<float>(picks * ffn);
    z.out = s.take<float>(picks * h);
    z.bytes = s.used;
    return z;
}

size_t weight_bytes(int n, int h, int ffn) { return (3 * size_t(n) * ffn * (h / 64) * W64 + 255) / 256 * 256; }

Card checked(int n, int h, int ffn) {
    const Card c = card();
    if (c.major != 12) throw std::runtime_error("needs compute capability 12.x: no other card has this product");
    if (n < 1 || n > MAX_EXPERTS) throw std::runtime_error("1 to 512 experts");
    if (h < 1 || ffn < 1 || h % 256 || ffn % 128) throw std::runtime_error("h must be a multiple of 256 and ffn of 128");
    return c;
}

}  // namespace

const char* moe_fp4x2_error() { return error_text; }

size_t moe_fp4x2_packed_bytes(int n, int h, int ffn) { return weight_bytes(n, h, ffn) + n * sizeof(float4); }
size_t moe_fp4x2_scratch_bytes(int n, int k, int h, int ffn, int m) { return carve(nullptr, n, k, h, ffn, m).bytes; }

int moe_fp4x2_pack(const uint8_t* const w[3], const uint8_t* const scale[3], const float* const global[3], int n, int h, int ffn,
                   void* packed, cudaStream_t stream) {
    return guarded([&] {
        const Card c = checked(n, h, ffn);
        const size_t per_expert = size_t(ffn) * (h / 64);
        uint8_t* const blocks = static_cast<uint8_t*>(packed);
        for (int i = 0; i < 3; ++i)
            launch(c, pack, dim3(unsigned((n * per_expert + 255) / 256)), 256, 0, stream, w[i], scale[i], n, per_expert, i, blocks);
        launch(c, reciprocals, dim3((n + 255) / 256), 256, 0, stream, global[0], global[1], global[2], n,
               reinterpret_cast<float4*>(blocks + weight_bytes(n, h, ffn)));
    });
}

int moe_fp4x2_experts(const void* packed, int n, int h, int ffn, const int* idx, const float* weight, int k, const float* x, int m,
                      float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const Card c = checked(n, h, ffn);
        if (m < 1 || k < 1 || m > 65535 || size_t(m) * k > 0x7fffffff / 2) throw std::runtime_error("1 to 65,535 tokens");
        const Scratch z = carve(scratch, n, k, h, ffn, m);
        const uint8_t* const blocks = static_cast<const uint8_t*>(packed);
        const float4* const globals = reinterpret_cast<const float4*>(blocks + weight_bytes(n, h, ffn));
        const int picks = m * k, tiles = picks / ITEM + (picks < n ? picks : n);
        const auto grid = [&](int across) {  // as many blocks as the card holds at once
            const size_t work = size_t(tiles) * across;
            return dim3(unsigned(work < size_t(2 * c.sms) ? work : size_t(2 * c.sms)));
        };
        const auto rows = [](int count) { return dim3((count + THREADS / 32 - 1) / (THREADS / 32)); };
        const size_t shared = 2 * sizeof(Stage);
        launch(c, round_twice, rows(m), THREADS, 0, stream, x, m, h, z.x.codes, z.x.scales, z.x.global);
        launch(c, make_plan, dim3(1), 512, 0, stream, idx, picks, n, z.sorted, z.items, z.total);
        launch(c, products<true>, grid(2 * ffn / WR), THREADS, shared, stream, blocks, globals, h, ffn, k, z.sorted, z.items, z.total,
               z.x.codes, z.x.scales, z.x.global, z.hidden);
        // Picks outside the pool leave rows behind the last that hold anything. They are rounded too and never read.
        launch(c, round_twice, rows(picks), THREADS, 0, stream, z.hidden, picks, ffn, z.f.codes, z.f.scales, z.f.global);
        launch(c, products<false>, grid(h / WR), THREADS, shared, stream, blocks, globals, h, ffn, k, z.sorted, z.items, z.total,
               z.f.codes, z.f.scales, z.f.global, z.out);
        launch(c, combine, dim3(m, h / 256), 256, 0, stream, z.out, idx, weight, n, k, y, h);
    });
}
