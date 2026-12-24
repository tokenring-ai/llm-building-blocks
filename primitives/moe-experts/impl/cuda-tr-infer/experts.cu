// SPDX-License-Identifier: MIT
// experts: weights of any type times float32 activations, as tr-infer runs the experts of a layer whose activations
// are not rounded.
//
// Up to 8 tokens: every pick by itself. A warp takes one row of gate and of up, or four of down, each lane eight columns
// of every 256, multiplied in float32.
// More tokens: a plan on the card sorts the picks by expert and cuts each expert's picks into items of at most 64.
// The warps of an item decode a row once for eight picks. Items of more than eight of bfloat16 and NVFP4 go to the bfloat16
// tensor cores instead, each activation as the sum of three bfloat16, which is exact.
#include "launch.cuh"
#include "moe_tr_infer.h"
#include "units.cuh"

#include <algorithm>

using namespace moe_tr;

namespace {

constexpr int MAX_EXPERTS = 512, DOWN_ROWS = 4, AT_ONCE = 8, ITEM = 64;

// One stack as the kernels take it.
struct Stack {
    const uint8_t* data;
    const uint8_t* scale;
    const float* global;
    size_t expert;     // bytes of an expert's `data`
    int row, columns;  // bytes and columns of a row
    template <int T>
    __device__ __forceinline__ Row at(int e, int r, int rows) const {
        Row w{data + size_t(e) * expert + size_t(r) * row, nullptr};
        if constexpr (T == NVFP4) {
            w.scale = scale + (size_t(e) * rows + r) * (columns / 16);
        }
        return w;
    }
    // A finished sum: NVFP4's expert scale divides all weights of an expert alike, so it is left to the end.
    template <int T>
    __device__ __forceinline__ float finish(float sum, int e) const {
        if constexpr (T == NVFP4) {
            return __fdiv_rn(sum, global[e]);
        } else {
            return sum;
        }
    }
};

__device__ __forceinline__ float gated(float g, float u) { return g / (1.f + expf(-g)) * u; }

// ---- up to 8 tokens ----

// S rows of `columns` weights times x: a lane's partial sums, then the warp's. `Steps` steps of 256 columns are loaded before
// the first is multiplied.
template <int T, int S, int Steps>
__device__ __forceinline__ void row_products(const Row (&rows)[S], int columns, const float* __restrict__ x, float (&out)[S]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int s = 0; s < S; ++s) out[s] = 0.f;
    for (int c0 = 8 * lane; c0 < columns; c0 += 256 * Steps) {
        float4 v[Steps][2];
        Unit<T> u[S][Steps];
#pragma unroll
        for (int i = 0; i < Steps; ++i) {
            const int c = c0 + 256 * i;
            if (c >= columns) continue;
            v[i][0] = reinterpret_cast<const float4*>(x + c)[0];
            v[i][1] = reinterpret_cast<const float4*>(x + c)[1];
#pragma unroll
            for (int s = 0; s < S; ++s) u[s][i].load(rows[s], c);
        }
#pragma unroll
        for (int i = 0; i < Steps; ++i) {
            if (c0 + 256 * i >= columns) continue;
#pragma unroll
            for (int s = 0; s < S; ++s) out[s] += u[s][i].dot(&v[i][0].x);
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
        for (int d = 16; d; d >>= 1) out[s] += __shfl_xor_sync(0xffffffffu, out[s], d);
}

// act[pick] = silu(gate x) * (up x). grid (ffn / 4, picks), 128 threads.
template <int T, int Steps>
__global__ void __launch_bounds__(128) pick_gate_up(const Stack gate, const Stack up, const float* __restrict__ x, const int* __restrict__ idx, int n,
                                                    int k, float* __restrict__ act, int ffn) {
    WAIT_FOR_PREVIOUS();
    const int pick = blockIdx.y, r = blockIdx.x * 4 + (threadIdx.x >> 5), e = idx[pick];
    if (r >= ffn || !in_pool(e, n)) return;
    const Row rows[2] = {gate.at<T>(e, r, ffn), up.at<T>(e, r, ffn)};
    float v[2];
    row_products<T, 2, Steps>(rows, gate.columns, x + size_t(pick / k) * gate.columns, v);
    if (threadIdx.x & 31) return;
    act[size_t(pick) * ffn + r] = gated(gate.finish<T>(v[0], e), up.finish<T>(v[1], e));
}

// out[pick] = down act[pick], four rows a warp. grid (h / 16, picks), 128 threads.
template <int T, int Steps>
__global__ void __launch_bounds__(128) pick_down(const Stack down, const float* __restrict__ act, const int* __restrict__ idx, int n,
                                                 float* __restrict__ out, int h) {
    WAIT_FOR_PREVIOUS();
    const int pick = blockIdx.y, r = (blockIdx.x * 4 + (threadIdx.x >> 5)) * DOWN_ROWS, e = idx[pick];
    if (r >= h || !in_pool(e, n)) return;
    Row rows[DOWN_ROWS];
#pragma unroll
    for (int s = 0; s < DOWN_ROWS; ++s) rows[s] = down.at<T>(e, r + s, h);
    float v[DOWN_ROWS];
    row_products<T, DOWN_ROWS, Steps>(rows, down.columns, act + size_t(pick) * down.columns, v);
    if (threadIdx.x & 31) return;
#pragma unroll
    for (int s = 0; s < DOWN_ROWS; ++s) out[size_t(pick) * h + r + s] = down.finish<T>(v[s], e);
}

// y[t] = sum over j of weight * out, the picks in their order. grid (tokens, h / 256), 256 threads.
__global__ void combine(const float* __restrict__ out, const int* __restrict__ idx, const float* __restrict__ weight, int n, int k,
                        float* __restrict__ y, int h) {
    WAIT_FOR_PREVIOUS();
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= h) return;
    const size_t first = size_t(blockIdx.x) * k;
    float sum = 0.f;
    for (int j = 0; j < k; ++j)
        if (in_pool(idx[first + j], n)) sum = fmaf(weight[first + j], out[(first + j) * h + col], sum);
    y[size_t(blockIdx.x) * h + col] = sum;
}

// ---- a batch: picks sorted by expert ----

struct Item {
    int expert, first, count;
};
struct Plan {
    const Item* items;
    const int* picks;  // sorted by expert
    const int* total;  // how many items there are; the grids are launched for as many as there could be
};

// One block of 512 threads: thread e counts, places and cuts up the picks of expert e.
__global__ void __launch_bounds__(512) make_plan(const int* __restrict__ idx, int picks, int n, int* __restrict__ sorted,
                                                 Item* __restrict__ items, int* __restrict__ total) {
    WAIT_FOR_PREVIOUS();
    __shared__ int count[512], rows[512], tiles[512], next[512];
    const int e = threadIdx.x;
    count[e] = 0;
    __syncthreads();
    for (int p = e; p < picks; p += 512)
        if (in_pool(idx[p], n)) atomicAdd(&count[idx[p]], 1);
    __syncthreads();
    const int c = count[e], mine = (c + ITEM - 1) / ITEM;
    rows[e] = c, tiles[e] = mine;
    __syncthreads();
    for (int d = 1; d < 512; d <<= 1) {
        const int a = e >= d ? rows[e - d] : 0, b = e >= d ? tiles[e - d] : 0;
        __syncthreads();
        rows[e] += a, tiles[e] += b;
        __syncthreads();
    }
    const int start = rows[e] - c, first_tile = tiles[e] - mine;
    next[e] = start;
    __syncthreads();
    for (int p = e; p < picks; p += 512)
        if (in_pool(idx[p], n)) sorted[atomicAdd(&next[idx[p]], 1)] = p;
    for (int i = 0; i < mine; ++i) items[first_tile + i] = Item{e, start + i * ITEM, min(ITEM, c - i * ITEM)};
    if (e == 511) *total = tiles[511];
}

// S rows times the inputs of up to eight picks: x + (pick / per) * columns.
template <int T, int S>
__device__ __forceinline__ void row_products_of_8(const Row (&rows)[S], int columns, const float* __restrict__ x, int per, const int (&pick)[AT_ONCE],
                                                  int live, float (&out)[S][AT_ONCE]) {
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t) out[s][t] = 0.f;
    for (int c = 8 * (threadIdx.x & 31); c < columns; c += 256) {
        Unit<T> u[S];
#pragma unroll
        for (int s = 0; s < S; ++s) u[s].load(rows[s], c);
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t) {
            if (t >= live) break;
            const float4* from = reinterpret_cast<const float4*>(x + size_t(pick[t] / per) * columns + c);
            const float4 v[2] = {from[0], from[1]};
#pragma unroll
            for (int s = 0; s < S; ++s) out[s][t] += u[s].dot(&v[0].x);
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t)
#pragma unroll
            for (int d = 16; d; d >>= 1) out[s][t] += __shfl_xor_sync(0xffffffffu, out[s][t], d);
}

// As pick_gate_up, for the picks of an item. grid (ffn / 4, items), 128 threads.
template <int T>
__global__ void __launch_bounds__(128) item_gate_up(const Stack gate, const Stack up, const float* __restrict__ x, int k, const Plan plan,
                                                    float* __restrict__ act, int ffn, int most) {
    WAIT_FOR_PREVIOUS();
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (int(blockIdx.y) >= *plan.total || r >= ffn) return;
    const Item item = plan.items[blockIdx.y];
    if (item.count > most) return;
    const Row rows[2] = {gate.at<T>(item.expert, r, ffn), up.at<T>(item.expert, r, ffn)};
    for (int t0 = 0; t0 < item.count; t0 += AT_ONCE) {
        const int live = min(AT_ONCE, item.count - t0);
        int pick[AT_ONCE];
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t) pick[t] = plan.picks[item.first + t0 + min(t, live - 1)];
        float v[2][AT_ONCE];
        row_products_of_8<T, 2>(rows, gate.columns, x, k, pick, live, v);
        if (threadIdx.x & 31) continue;
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t)
            if (t < live) act[size_t(pick[t]) * ffn + r] = gated(gate.finish<T>(v[0][t], item.expert), up.finish<T>(v[1][t], item.expert));
    }
}

// As pick_down, for the picks of an item. grid (h / 16, items), 128 threads.
template <int T>
__global__ void __launch_bounds__(128) item_down(const Stack down, const float* __restrict__ act, const Plan plan, float* __restrict__ out, int h,
                                                 int most) {
    WAIT_FOR_PREVIOUS();
    const int r = (blockIdx.x * 4 + (threadIdx.x >> 5)) * DOWN_ROWS;
    if (int(blockIdx.y) >= *plan.total || r >= h) return;
    const Item item = plan.items[blockIdx.y];
    if (item.count > most) return;
    Row rows[DOWN_ROWS];
#pragma unroll
    for (int s = 0; s < DOWN_ROWS; ++s) rows[s] = down.at<T>(item.expert, r + s, h);
    for (int t0 = 0; t0 < item.count; t0 += AT_ONCE) {
        const int live = min(AT_ONCE, item.count - t0);
        int pick[AT_ONCE];
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t) pick[t] = plan.picks[item.first + t0 + min(t, live - 1)];
        float v[DOWN_ROWS][AT_ONCE];
        row_products_of_8<T, DOWN_ROWS>(rows, down.columns, act, 1, pick, live, v);
        if (threadIdx.x & 31) continue;
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t)
#pragma unroll
            for (int s = 0; s < DOWN_ROWS; ++s)
                if (t < live) out[size_t(pick[t]) * h + r + s] = down.finish<T>(v[s][t], item.expert);
    }
}

// ---- a batch on the bfloat16 tensor cores ----

// v = high + middle + low exactly, unless v is so small that a part falls below bfloat16's range.
__device__ __forceinline__ void split(float v, __nv_bfloat16& high, __nv_bfloat16& middle, __nv_bfloat16& low) {
    high = __float2bfloat16_rn(v);
    const float r = v - __bfloat162float(high);
    middle = __float2bfloat16_rn(r);
    low = __float2bfloat16_rn(r - __bfloat162float(middle));
}

// bfloat16 weights: 32 columns a step, weights copied for the next step while this one is multiplied.
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix(uint32_t* r, const void* shared, uint32_t offset) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(uint32_t(__cvta_generic_to_shared(shared)) + offset));
}
__device__ __forceinline__ void copy16(void* shared, uint32_t offset, const void* from, bool there) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(uint32_t(__cvta_generic_to_shared(shared)) + offset), "l"(from),
                 "r"(there ? 16 : 0)
                 : "memory");
}
// Row r, 16-byte piece c of a tile of 32 bfloat16 a row: the pieces exchanged so that eight rows lie in eight banks.
__device__ __forceinline__ uint32_t swizzled(int r, int c) { return uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); }

constexpr int BYTES = 64;  // of 32 bfloat16

struct Inputs {
    __align__(16) uint8_t part[3][ITEM * BYTES];
};
// Splits columns c0 .. c0 + 31 of the picks' inputs. All 128 threads.
__device__ __forceinline__ void split_inputs(Inputs& in, const float* x, const int* row_of, int count, int columns, int c0) {
    const int pieces = (count + 15) / 16 * 64;
    for (int i = threadIdx.x; i < pieces; i += 128) {
        const int t = i >> 2, c = c0 + (i & 3) * 8;
        __nv_bfloat16 v[3][8];
#pragma unroll
        for (int p = 0; p < 3; ++p) *reinterpret_cast<uint4*>(v[p]) = make_uint4(0, 0, 0, 0);
        if (t < count && c < columns) {
            const float4* from = reinterpret_cast<const float4*>(x + size_t(row_of[t]) * columns + c);
            const float4 a[2] = {from[0], from[1]};
#pragma unroll
            for (int j = 0; j < 8; ++j) split((&a[0].x)[j], v[0][j], v[1][j], v[2][j]);
        }
#pragma unroll
        for (int p = 0; p < 3; ++p) *reinterpret_cast<uint4*>(in.part[p] + swizzled(t, i & 3)) = *reinterpret_cast<const uint4*>(v[p]);
    }
}

// 32 NVFP4 weights of a row, without the expert's global scale: a code of two significant bits times a scale of four, exact in
// bfloat16.
struct Fp4Piece {
    uint2 codes[2];
    uint8_t scale[2];
    __device__ __forceinline__ void load(const Row& row, int c, int columns) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const bool there = row.data && c + i * 16 < columns;
            codes[i] = there ? __ldg(reinterpret_cast<const uint2*>(row.data + c / 2) + i) : make_uint2(0u, 0u);
            scale[i] = there ? __ldg(row.scale + c / 16 + i) : 0;
        }
    }
    __device__ __forceinline__ void decode(uint8_t* tile, int r) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = i & 1 ? codes[i >> 1].y : codes[i >> 1].x;
            const float s = e4m3(scale[i >> 1]);
            __nv_bfloat162 out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = e2m1x2((w >> (8 * j)) & 255u);
                out[j] = __floats2bfloat162_rn(v.x * s, v.y * s);
            }
            *reinterpret_cast<uint4*>(tile + swizzled(r, i)) = *reinterpret_cast<const uint4*>(out);
        }
    }
};

// S matrices of 128 / S rows each, from row0 on, times the inputs of up to 64 picks: gate and up, or down. A warp has 16 rows
// of each of the two, or 32 of the one. store(pick, row, value, value) gets the results of the warp's row and of the second
// matrix's, or of the row 16 further down. The weights of the next step are on their way while a step is multiplied.
template <int T, int S>
struct Shared {
    __align__(16) uint8_t w[T == NVFP4 ? 1 : 2][128 * BYTES];
    Inputs in;
    int pick[ITEM], token[ITEM];
};
template <int T, int S, class Store>
__device__ __forceinline__ void tensor_tile(const Stack* const (&stacks)[S], int expert, int rows, int row0, const float* x, const int* row_of, int count,
                                            Shared<T, S>& shared, Store&& store) {
    constexpr int ROWS = 128 / S;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, columns = stacks[0]->columns, steps = (columns + 31) >> 5,
              eights = (count + 7) >> 3;
    const auto tile_row = [&](int i) {
        const int r = row0 + i % ROWS;
        return r < rows ? stacks[i / ROWS]->template at<T>(expert, r, rows) : Row{nullptr, nullptr};
    };
    Fp4Piece next;
    const auto start = [&](int step) {
        if constexpr (T == NVFP4) {
            next.load(tile_row(tid), step * 32, columns);
        } else {
#pragma unroll
            for (int i = tid; i < 512; i += 128) {
                const uint8_t* from = tile_row(i >> 2).data;
                const int c = step * 32 + (i & 3) * 8;
                const bool there = from && c < columns;
                copy16(shared.w[step & 1], swizzled(i >> 2, i & 3), there ? from + size_t(c) * 2 : stacks[0]->data, there);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
    };
    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int q = 0; q < 8; ++q) acc[i][q][0] = acc[i][q][1] = acc[i][q][2] = acc[i][q][3] = 0.f;
    const int first[2] = {S == 2 ? warp * 16 : warp * 32, S == 2 ? ROWS + warp * 16 : warp * 32 + 16};
    start(0);
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const uint8_t* w = shared.w[T == NVFP4 ? 0 : step & 1];
        if constexpr (T == NVFP4) {
            const Fp4Piece now = next;
            if (step + 1 < steps) start(step + 1);
            split_inputs(shared.in, x, row_of, count, columns, step * 32);
            now.decode(shared.w[0], tid);
        } else {
            split_inputs(shared.in, x, row_of, count, columns, step * 32);
            if (step + 1 < steps) {
                start(step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
        }
        __syncthreads();
        uint32_t a[2][2][4];
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int i = 0; i < 2; ++i) ldmatrix(a[half][i], w, swizzled(first[i] + (lane & 15), half * 2 + (lane >> 4)));
#pragma unroll
        for (int q = 0; q < 8; q += 2) {
            if (q >= eights) break;
            // Each step has its own sums, which are added to the running ones with float32 rounding: the tensor cores'
            // own additions are less exact.
            float part[2][2][4] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int p = 2; p >= 0; --p) {  // the smallest part first
                    uint32_t b[4];
                    ldmatrix(b, shared.in.part[p], swizzled(q * 8 + ((lane >> 4) << 3 | (lane & 7)), half * 2 + ((lane >> 3) & 1)));
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        mma_bf16(part[i][0], a[half][i], b[0], b[1]);
                        mma_bf16(part[i][1], a[half][i], b[2], b[3]);
                    }
                }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][q][j] += part[i][0][j], acc[i][q + 1][j] += part[i][1][j];
        }
        if (step + 1 < steps) __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < 8; ++q)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = q * 8 + 2 * (lane & 3) + j;
            if (t >= count) continue;
#pragma unroll
            for (int half = 0; half < 2; ++half)
                store(t, row0 + first[0] + (lane >> 2) + half * 8, acc[0][q][2 * half + j], acc[1][q][2 * half + j]);
        }
}

// grid (ffn / 64, items), 128 threads.
template <int T>
__global__ void __launch_bounds__(128) tensor_gate_up(const Stack gate, const Stack up, const float* __restrict__ x, int k, const Plan plan,
                                                      float* __restrict__ act, int ffn, int least) {
    WAIT_FOR_PREVIOUS();
    if (int(blockIdx.y) >= *plan.total) return;
    const Item item = plan.items[blockIdx.y];
    if (item.count <= least) return;
    __shared__ Shared<T, 2> shared;
    if (int(threadIdx.x) < item.count) {
        const int p = plan.picks[item.first + threadIdx.x];
        shared.pick[threadIdx.x] = p, shared.token[threadIdx.x] = p / k;
    }
    const Stack* const stacks[2] = {&gate, &up};
    tensor_tile<T, 2>(stacks, item.expert, ffn, blockIdx.x * 64, x, shared.token, item.count, shared, [&](int t, int r, float a, float b) {
        if (r < ffn) act[size_t(shared.pick[t]) * ffn + r] = gated(gate.finish<T>(a, item.expert), up.finish<T>(b, item.expert));
    });
}

// grid (h / 128, items), 128 threads.
template <int T>
__global__ void __launch_bounds__(128) tensor_down(const Stack down, const float* __restrict__ act, const Plan plan, float* __restrict__ out, int h,
                                                   int least) {
    WAIT_FOR_PREVIOUS();
    if (int(blockIdx.y) >= *plan.total) return;
    const Item item = plan.items[blockIdx.y];
    if (item.count <= least) return;
    __shared__ Shared<T, 1> shared;
    if (int(threadIdx.x) < item.count) shared.pick[threadIdx.x] = plan.picks[item.first + threadIdx.x];
    const Stack* const stacks[1] = {&down};
    tensor_tile<T, 1>(stacks, item.expert, h, blockIdx.x * 128, act, shared.pick, item.count, shared, [&](int t, int r, float a, float b) {
        const size_t at = size_t(shared.pick[t]) * h + r;
        if (r < h) out[at] = down.finish<T>(a, item.expert);
        if (r + 16 < h) out[at + 16] = down.finish<T>(b, item.expert);
    });
}

// ---- launching ----

struct Scratch {
    int most;  // the most items there can be
    int *sorted, *total;
    Item* items;
    float *act, *out;
    size_t bytes;
    Scratch(void* base, int n, int k, int h, int ffn, int m) {
        const size_t picks = size_t(m) * k;
        most = int(std::min<size_t>(n, picks) + picks / ITEM);
        Pieces p{reinterpret_cast<uintptr_t>(base)};
        sorted = p.take<int>(picks), total = p.take<int>(1), items = p.take<Item>(most);
        act = p.take<float>(picks * ffn), out = p.take<float>(picks * h);
        bytes = p.used;
    }
};

struct Call {
    Card c;
    Stack gate, up, down;
    int n, h, ffn, k, m;
    const int* idx;
    const float* x;
    Scratch s;
    cudaStream_t stream;

    template <int T>
    void run() {
        const int picks = m * k;
        if (m <= 8) {
            const dim3 wide((ffn + 3) / 4, picks), narrow((h + 15) / 16, picks);
            if (h <= 768) launch(c, pick_gate_up<T, 1>, wide, 128, 0, stream, gate, up, x, idx, n, k, s.act, ffn);
            else launch(c, pick_gate_up<T, 2>, wide, 128, 0, stream, gate, up, x, idx, n, k, s.act, ffn);
            if (ffn <= 768) launch(c, pick_down<T, 1>, narrow, 128, 0, stream, down, s.act, idx, n, s.out, h);
            else launch(c, pick_down<T, 2>, narrow, 128, 0, stream, down, s.act, idx, n, s.out, h);
            return;
        }
        launch(c, make_plan, 1, 512, 0, stream, idx, picks, n, s.sorted, s.items, s.total);
        const Plan plan{s.items, s.sorted, s.total};
        // Items of up to `few` picks by rows, larger ones on the tensor cores.
        constexpr bool tensor = T == NVFP4 || T == BFLOAT16;
        const int few = tensor ? AT_ONCE : ITEM;
        launch(c, item_gate_up<T>, dim3((ffn + 3) / 4, s.most), 128, 0, stream, gate, up, x, k, plan, s.act, ffn, few);
        if constexpr (tensor) {
            launch(c, tensor_gate_up<T>, dim3((ffn + 63) / 64, s.most), 128, 0, stream, gate, up, x, k, plan, s.act, ffn, few);
        }
        launch(c, item_down<T>, dim3((h + 15) / 16, s.most), 128, 0, stream, down, s.act, plan, s.out, h, few);
        if constexpr (tensor) {
            launch(c, tensor_down<T>, dim3((h + 127) / 128, s.most), 128, 0, stream, down, s.act, plan, s.out, h, few);
        }
    }
};

}  // namespace

extern "C" const char* moe_tr_error() { return error_text; }

extern "C" size_t moe_tr_experts_scratch(int n, int k, int h, int ffn, int m) { return Scratch(nullptr, n, k, h, ffn, m).bytes; }

extern "C" int moe_tr_experts(int type, const MoeStack* gate, const MoeStack* up, const MoeStack* down, int n, int h, int ffn, const int* idx,
                              const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const Block b = block_of(type);
        if (!b.columns) throw std::runtime_error("no such type of weights");
        if (n < 1 || n > MAX_EXPERTS || k < 1 || m < 1 || h < 1 || ffn < 1 || h % b.columns || ffn % b.columns)
            throw std::runtime_error("n to 512, h and ffn whole blocks");
        const auto stack = [&](const MoeStack* w, int rows, int columns) {
            const int row = columns / b.columns * b.bytes;
            return Stack{w->data, w->scale, w->global, size_t(rows) * row, row, columns};
        };
        Call call{card(), stack(gate, ffn, h), stack(up, ffn, h), stack(down, h, ffn), n, h, ffn, k, m, idx, x, Scratch(scratch, n, k, h, ffn, m),
                  stream};
        if (call.c.major < 8) throw std::runtime_error("needs compute capability 8.0");
        if (call.s.most > 65535) throw std::runtime_error("too many picks for one call: split the batch");
        switch (type) {
            case Q4_0: call.run<Q4_0>(); break;
            case Q4_1: call.run<Q4_1>(); break;
            case Q5_0: call.run<Q5_0>(); break;
            case Q5_1: call.run<Q5_1>(); break;
            case Q8_0: call.run<Q8_0>(); break;
            case Q2_K: call.run<Q2_K>(); break;
            case Q3_K: call.run<Q3_K>(); break;
            case Q4_K: call.run<Q4_K>(); break;
            case Q5_K: call.run<Q5_K>(); break;
            case Q6_K: call.run<Q6_K>(); break;
            case BFLOAT16: call.run<BFLOAT16>(); break;
            case NVFP4: call.run<NVFP4>(); break;
        }
        launch(call.c, combine, dim3(m, (h + 255) / 256), 256, 0, stream, call.s.out, idx, weight, n, k, y, h);
    });
}
