// EXL3 experts: silu(gate x) * (up x) through down, the weights decoded in registers.
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine, src/kernels/cuda/exl3_kernels.cu, exl3_prefill_fused.cuh and
// exl3_la_repack.cu at 8beb8f65497b3e66a1e33a1fd04ebd2249c69ae8).
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
// The grouping of the picks and the launches: Copyright (c) 2026 Mark Dierolf (MIT). See LICENSE.
//
// One token (`experts`): a block takes 128 outputs, a warp a column of tiles 16 wide, a lane 8 weights of a tile: float32
// multiply-adds. Gate and up split their inputs over 4 blocks on a large card; down adds up the parts and turns them back.
// Several tokens (`experts_f16`): tensor cores, up to 64 rows of an expert against the same decoded weights. The block that ends gate and up also gates and
// rotates what down reads.
#include "exl3_experts_cuda.h"
#include "exl3_lanes.cuh"
#include "launch.cuh"
#include "picks.cuh"

using namespace exl3_slender;

namespace {

// ---- the layout

template <int B>
__global__ void to_lanes(const uint32_t* __restrict__ trellis, int blocks_n, int blocks_k, uint32_t* __restrict__ lanes) {
    WAIT_FOR_PREVIOUS();
    // one block for 128 x 128 weights, one warp for a unit
    const int lane = threadIdx.x & 31, column = threadIdx.x >> 5, share = 4 * B;
    const size_t matrix = size_t(blockIdx.z) * blocks_n * blocks_k * 256 * B;
    const uint32_t* from = trellis + matrix + (size_t(blockIdx.y) * 8 * blocks_n * 8 + blockIdx.x * 8 + column) * share;
    uint32_t* unit = lanes + matrix + unit_at(blockIdx.x, blockIdx.y, column, blocks_k, B);
    uint32_t words[B] = {};
    for (int tile = 0; tile < 8; ++tile) {
        const uint32_t* w = from + size_t(tile) * blocks_n * 8 * share;
        for (int part = 0; part < share; part += 4) {  // 4 bits, the highest first; every share is a whole number of these
            const int bit = share * lane + part, to = tile * share + share - 4 - part;
            const uint32_t four = w[bit / 32] >> (28 - bit % 32) & 15;
#pragma unroll
            for (int i = 0; i < B; ++i)
                if (i == to / 32) words[i] |= four << to % 32;
        }
    }
#pragma unroll
    for (int i = 0; i < B; ++i) unit[word_at(i, lane, B)] = words[i];
}

// ---- one token

struct Side {
    const uint32_t* lanes;
    const uint16_t *suh, *svh;
};
Side side_of(const Exl3Matrices& m) { return {m.lanes, m.suh, m.svh}; }

// A lane's share of the product with one unit. z: 128 rotated inputs.
template <int B>
__device__ __forceinline__ void dot_unit(const Words<B>& u, const float* z, int lane, float& left, float& right) {
    const float2* pairs = reinterpret_cast<const float2*>(z) + (lane & 3);
    each_tile<B>(u, lane, [&](int tile, const Weights& w) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 v = pairs[tile * 8 + i * 4], l = floats(w.left[i]), r = floats(w.right[i]);
            left = fmaf(v.x, l.x, left), left = fmaf(v.y, l.y, left);
            right = fmaf(v.x, r.x, right), right = fmaf(v.y, r.y, right);
        }
    });
}

// The product with `count` units, one below the other. The next one is loaded before one is decoded.
template <int B>
__device__ __forceinline__ void dot_units(const uint32_t* unit, int count, const float* z, int lane, float& left, float& right) {
    if (count <= 0) return;
    Words<B> next = load_unit<B>(unit, lane);
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
        const Words<B> now = next;
        unit += 256 * B;
        if (i + 1 < count) next = load_unit<B>(unit, lane);
        dot_unit<B>(now, z + i * 128, lane, left, right);
    }
}

__device__ __forceinline__ void sum_of_four(float& v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
}

// gate x or up x for every pick. grid (ffn / 128, picks, sides * parts).
// HALVES: 512 threads, of which each half takes half of the inputs; parts is 1, and `out` is the product.
// Otherwise 256 threads, and `out` gets the sum over a part of the inputs, not yet rotated back.
template <int B, bool HALVES>
__global__ void __launch_bounds__(HALVES ? 512 : 256, HALVES ? 2 : 4)
    gate_up_one(const int* idx, int rows, int picks, int pool, const float* x, Side gate, Side up, int h, int ffn, int parts, int first_side, float* out) {
    WAIT_FOR_PREVIOUS();
    constexpr int HELD = 16, WARPS = HALVES ? 16 : 8;  // blocks of 128 inputs in shared memory at a time
    __shared__ __align__(16) float z[HELD * 128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, column = warp & 7, half = warp >> 3;
    const int block = blockIdx.x, blocks_k = h / 128, side = first_side + blockIdx.z / parts, part = blockIdx.z % parts;
    const Side& s = side ? up : gate;
    const int mine = blocks_k / parts, first = part * mine, last = first + mine;
    for (int row = blockIdx.y; row < rows; row += gridDim.y) {
        const int e = idx[row];
        if (!in_pool(e, pool)) continue;
        const uint32_t* lanes = s.lanes + size_t(e) * blocks_k * ffn * 2 * B;
        const uint16_t* suh = s.suh + size_t(e) * h;
        const float* v = x + size_t(row / picks) * h;
        float left = 0, right = 0;
        for (int from = first; from < last; from += HELD) {
            const int held = min(HELD, last - from);
            __syncthreads();
            for (int b = warp; b < held; b += WARPS) {
                const int at = (from + b) * 128 + lane * 4;
                reinterpret_cast<float4*>(z)[b * 32 + lane] = rotate(times(*reinterpret_cast<const float4*>(v + at), four_halves(suh + at)), lane);
            }
            __syncthreads();
            const int split = HALVES ? (held + 1) / 2 : held, skip = half ? split : 0;
            dot_units<B>(lanes + unit_at(block, from + skip, column, blocks_k, B), half ? held - split : split, z + skip * 128, lane, left, right);
        }
        sum_of_four(left), sum_of_four(right);
        float* to = out + (size_t(side * parts + part) * rows + row) * ffn + block * 128;
        const int at = column * 16 + lane / 4;
        if constexpr (HALVES) {
            __syncthreads();
            if (!half && !(lane & 3)) z[at] = left, z[at + 8] = right;
            __syncthreads();
            if (half && !(lane & 3)) z[at] += left, z[at + 8] += right;
            __syncthreads();
            if (!warp) {
                const float4 r = rotate(reinterpret_cast<const float4*>(z)[lane], lane);
                reinterpret_cast<float4*>(to)[lane] = times(r, four_halves(s.svh + size_t(e) * ffn + block * 128 + lane * 4));
            }
        } else if (!(lane & 3)) {
            to[at] = left, to[at + 8] = right;
        }
    }
}

// silu(gate) * up through down for every pick. grid (h / 128, picks). `whole`: the products are finished, else they are in `parts`.
template <int B>
__global__ void __launch_bounds__(256, 2) down_one(const int* idx, int rows, int pool, const float* sums, bool whole, int parts, Side gate, Side up, Side down, int h,
                                            int ffn, float* out) {
    WAIT_FOR_PREVIOUS();
    constexpr int HELD = 8;
    __shared__ __align__(16) float z[HELD * 128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, block = blockIdx.x, blocks_k = ffn / 128;
    const size_t of_side = size_t(parts) * rows * ffn;
    for (int row = blockIdx.y; row < rows; row += gridDim.y) {
        const int e = idx[row];
        if (!in_pool(e, pool)) continue;
        const uint32_t* lanes = down.lanes + size_t(e) * blocks_k * h * 2 * B;
        const size_t inner = size_t(e) * ffn;
        float left = 0, right = 0;
        for (int from = 0; from < blocks_k; from += HELD) {
            const int held = min(HELD, blocks_k - from);
            __syncthreads();
            if (warp < held) {
                const int at = (from + warp) * 128 + lane * 4;
                const auto product = [&](int side, const uint16_t* svh) {
                    const float* p = sums + side * of_side + size_t(row) * ffn + at;
                    float4 v = *reinterpret_cast<const float4*>(p);
                    if (whole) return v;
                    for (int i = 1; i < parts; ++i) {
                        p += size_t(rows) * ffn;
                        const float4 more = *reinterpret_cast<const float4*>(p);
                        v.x += more.x, v.y += more.y, v.z += more.z, v.w += more.w;
                    }
                    return times(rotate(v, lane), four_halves(svh + inner + at));
                };
                const float4 g = product(0, gate.svh), u = product(1, up.svh);
                reinterpret_cast<float4*>(z)[warp * 32 + lane] = rotate(times(gated(g, u), four_halves(down.suh + inner + at)), lane);
            }
            __syncthreads();
            dot_units<B>(lanes + unit_at(block, from, warp, blocks_k, B), held, z, lane, left, right);
        }
        sum_of_four(left), sum_of_four(right);
        __syncthreads();
        if (!(lane & 3)) z[warp * 16 + lane / 4] = left, z[warp * 16 + lane / 4 + 8] = right;
        __syncthreads();
        if (!warp) {
            const float4 r = rotate(reinterpret_cast<const float4*>(z)[lane], lane);
            reinterpret_cast<float4*>(out + size_t(row) * h + block * 128)[lane] = times(r, four_halves(down.svh + size_t(e) * h + block * 128 + lane * 4));
        }
    }
}

// ---- several tokens

// The rotated inputs of gate and of up for every row of the plan, as float16: z[side][row][h]. A warp takes 128 inputs of a row.
__global__ void __launch_bounds__(256) rotate_inputs(const int* sorted, const int* idx, int picks, const int* placed, const float* x, const uint16_t* suh_gate,
                                              const uint16_t* suh_up, int sides, int h, int rows, uint16_t* z) {
    WAIT_FOR_PREVIOUS();
    const int lane = threadIdx.x & 31, blocks_k = h / 128;
    const size_t chunk = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const int row = int(chunk / blocks_k), at = int(chunk % blocks_k) * 128 + lane * 4;
    if (row >= *placed) return;
    const int pick = sorted[row], e = idx[pick];
    const float4 v = *reinterpret_cast<const float4*>(x + size_t(pick / picks) * h + at);
#pragma unroll 1
    for (int side = 0; side < sides; ++side) {
        const float4 r = rotate(times(v, four_halves((side ? suh_up : suh_gate) + size_t(e) * h + at)), lane);
        *reinterpret_cast<uint2*>(z + (size_t(side) * rows + row) * h + at) = make_uint2(halves(r.x, r.y), halves(r.z, r.w));
    }
}

__device__ __forceinline__ void load_a(uint32_t (&a)[4], uint32_t address) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// One unit times up to 16 M rows. z: shared address of 128 rotated inputs for each row, pieces of 16 bytes exchanged by the row.
template <int B, int M>
__device__ __forceinline__ void multiply_unit(const uint32_t* unit, uint32_t z, int count, int lane, float (&left)[M][4], float (&right)[M][4]) {
    const int row = lane & 15;
    const Words<B> u = load_unit<B>(unit, lane);
    each_tile<B>(u, lane, [&](int tile, const Weights& w) {
        const uint32_t at = z + row * 256 + ((tile * 2 + (lane >> 4)) ^ (row & 7)) * 16;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m && m * 16 >= count) break;
            uint32_t a[4];
            load_a(a, at + m * 4096);
            mma(left[m], a, w.left);
            mma(right[m], a, w.right);
        }
    });
}
template <int M>
__device__ void multiply_unit_any(int rate2, const uint32_t* unit, uint32_t z, int count, int lane, float (&left)[M][4], float (&right)[M][4]) {
    switch (rate2) {
#define CASE(B) case B: multiply_unit<B, M>(unit, z, count, lane, left, right); break;
        CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(10) CASE(12) CASE(14) CASE(16)
#undef CASE
    }
}

// Rows of rotated float16 times one matrix (SIDES 1: down) or two (gate and up) of their expert; grid: blocks_n for every item, 512 threads, two
// groups of 8 warps. M is 4, and each group has 128 outputs of its own; or it is 1, and each has half of the inputs.
// B: the rate, 0 if gate and up differ.
// SIDES 1: out[pick][n] = the product. SIDES 2: out[row][n] = silu(gate) * up, rotated for `down`, float16.
template <int B, int M, int SIDES>
__global__ void __launch_bounds__(512, M == 1 ? 2 : 1) rows_product(const Item* items, const int* total, const int* sorted, const uint16_t* z_of_rows, size_t second_side,
                                                             Side a, Side b, int rate_a, int rate_b, const uint16_t* suh_next, int k, int n, void* out) {
    WAIT_FOR_PREVIOUS();
    constexpr bool HALVES = M == 1;
    constexpr int GROUPS = HALVES ? 1 : 2, RANGES = HALVES ? 2 : 1, ROWS = 16 * M;
    union Shared {
        uint16_t z[2][RANGES][ROWS][128];
        float sums[GROUPS][SIDES][16][132];  // 4 more: the threads of a group then write to different banks
    };
    __shared__ __align__(16) Shared s;
    const int blocks_n = n / 128 / GROUPS + (n / 128 % GROUPS ? 1 : 0), blocks_k = k / 128;
    const int which = blockIdx.x / blocks_n;
    if (which >= *total) return;
    const Item item = items[which];
    const int tid = threadIdx.x, lane = tid & 31, column = tid >> 5 & 7, second = tid >> 8;
    const int block = int(blockIdx.x % blocks_n) * GROUPS + (HALVES ? 0 : second), range = HALVES ? second : 0;
    const bool idle = block * 128 >= n;  // the last block may have outputs for one group only
    const int middle = HALVES ? (blocks_k + 1) / 2 : blocks_k;
    const int first = range ? middle : 0, mine = range ? blocks_k - middle : middle;
    const int count = item.count;
    const size_t of_matrix = size_t(k) * n / 64;  // words, times the rate
    const Side side[2] = {a, b};
    const int rate[2] = {B ? B : rate_a, B ? B : rate_b};

    // rows beyond `count`, to the end of a tile, hold anything: no other row sees them
    const auto fetch = [&](int step) {  // each of the 16-byte pieces of 128 inputs by one thread
        const int c = first + step / SIDES;
        if (step >= mine * SIDES) return;
        const uint16_t* from = z_of_rows + (SIDES == 2 && step & 1 ? second_side : 0) + size_t(item.first) * k + c * 128;
        const int piece = tid % 16;
#pragma unroll
        for (int i = 0; i < (HALVES ? 1 : 2); ++i) {
            const int r = HALVES ? tid / 16 % 16 : tid / 16 + i * 32;
            if (r < count)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(uint32_t(__cvta_generic_to_shared(&s.z[step & 1][range][r][(piece ^ (r & 7)) * 8]))),
                             "l"(from + size_t(r) * k + piece * 8) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float left[SIDES][M][4], right[SIDES][M][4];
#pragma unroll
    for (int i = 0; i < SIDES * M * 4; ++i) left[i / 4 / M][i / 4 % M][i % 4] = right[i / 4 / M][i / 4 % M][i % 4] = 0.f;
    fetch(0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < middle; ++c) {  // `middle` is the longer range
#pragma unroll
        for (int i = 0; i < SIDES; ++i) {
            const int step = c * SIDES + i;
            fetch(step + 1);
            if (!idle && c < mine) {
                const uint32_t* unit = side[i].lanes + size_t(item.expert) * of_matrix * rate[i] + unit_at(block, first + c, column, blocks_k, rate[i]);
                const uint32_t z = uint32_t(__cvta_generic_to_shared(s.z[step & 1][range]));
                float l[M][4], r[M][4];  // sums of 128 inputs: the tensor cores lose more digits on long ones than float32 additions do
#pragma unroll
                for (int j = 0; j < M * 4; ++j) l[j / 4][j % 4] = r[j / 4][j % 4] = 0.f;
                if constexpr (B != 0) multiply_unit<B, M>(unit, z, count, lane, l, r);
                else multiply_unit_any<M>(rate[i], unit, z, count, lane, l, r);
#pragma unroll
                for (int j = 0; j < M * 4; ++j) left[i][j / 4][j % 4] += l[j / 4][j % 4], right[i][j / 4][j % 4] += r[j / 4][j % 4];
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

    // 16 rows at a time: turned back by a warp each, and what follows
    const int group = HALVES ? 0 : second, warps = HALVES ? 16 : 8, warp = HALVES ? tid >> 5 : column;
    const int at = column * 16 + (lane & 3) * 2, low = lane >> 2;
    const size_t to = size_t(item.expert) * n + block * 128 + lane * 4;
    float4 svh[SIDES], suh = {};
    if (!idle) {
#pragma unroll
        for (int i = 0; i < SIDES; ++i) svh[i] = four_halves(side[i].svh + to);
        if constexpr (SIDES == 2) suh = four_halves(suh_next + to);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        if (m * 16 >= count) break;
        if (m) __syncthreads();
        const auto put = [&](bool add) {
#pragma unroll
            for (int i = 0; i < SIDES; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float* p = &s.sums[group][i][low + j / 2 * 8][at + j % 2];
                    p[0] = add ? p[0] + left[i][m][j] : left[i][m][j];
                    p[8] = add ? p[8] + right[i][m][j] : right[i][m][j];
                }
        };
        if (!range) put(false);
        __syncthreads();
        if constexpr (HALVES) {
            if (range) put(true);
            __syncthreads();
        }
        if (idle) continue;
#pragma unroll
        for (int r = warp; r < 16; r += warps) {
            const int row = m * 16 + r;
            if (row >= count) break;
            float4 v[SIDES];
#pragma unroll
            for (int i = 0; i < SIDES; ++i) v[i] = times(rotate(reinterpret_cast<const float4*>(s.sums[group][i][r])[lane], lane), svh[i]);
            if constexpr (SIDES == 2) {
                const float4 f = rotate(times(gated(v[0], v[1]), suh), lane);
                *reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + size_t(item.first + row) * n + block * 128 + lane * 4) =
                    make_uint2(halves(f.x, f.y), halves(f.z, f.w));
            } else {
                *reinterpret_cast<float4*>(static_cast<float*>(out) + size_t(sorted[item.first + row]) * n + block * 128 + lane * 4) = v[0];
            }
        }
    }
}

// ---- launches

template <class F>
void with_rate(int rate2, F&& f) {
    switch (rate2) {
#define CASE(B) case B: f(std::integral_constant<int, B>()); return;
        CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(10) CASE(12) CASE(14) CASE(16)
#undef CASE
    }
    throw std::runtime_error("the rate is 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7 or 8 bits");
}

void check_shape(const Exl3Experts& e, int m, int picks) {
    if (e.h < 128 || e.ffn < 128 || e.h % 128 || e.ffn % 128) throw std::runtime_error("h and ffn are multiples of 128");
    if (e.pool < 1 || m < 1 || picks < 1 || m > (1 << 24) / picks) throw std::runtime_error("pool, m and picks are at least 1, m * picks at most 2^24");
}

struct One {
    float *sums, *out;
};
int parts_of(const Card& c, int h) {  // worth it where the blocks of one token do not fill the card
    int parts = c.sms > 44 ? 4 : 1;
    while (h / 128 % parts) parts /= 2;
    return parts;
}
One one_scratch(Pieces& s, const Exl3Experts& e, size_t rows) {
    One p;
    p.sums = s.take<float>(rows * e.ffn * 8);
    p.out = s.take<float>(rows * e.h);
    return p;
}

constexpr int FEW = 16;  // up to so many picks for each expert, items have 16 rows
struct Several {
    int *sorted, *total, *placed;
    Item* items;
    uint16_t *z, *f;
    float* out;
};
Several several_scratch(Pieces& s, const Exl3Experts& e, size_t rows) {
    Several p;
    p.sorted = s.take<int>(rows);
    p.total = s.take<int>(2);
    p.placed = p.total + 1;
    p.items = s.take<Item>(rows);
    p.z = s.take<uint16_t>(rows * e.h * (e.shared_suh ? 1 : 2));
    p.f = s.take<uint16_t>(rows * e.ffn);
    p.out = s.take<float>(rows * e.h);
    return p;
}

void run_combine(const Card& c, const float* out, const int* idx, const float* weight, const Exl3Experts& e, int m, int picks, float* y, cudaStream_t stream) {
    launch(c, combine, dim3(m, (e.h + 255) / 256), 256, 0, stream, out, idx, weight, e.pool, picks, y, e.h);
}

}  // namespace

const char* exl3_experts_cuda_error() { return error_text; }

int exl3_experts_cuda_lanes(const uint16_t* trellis, int count, int n, int k, int rate2, uint32_t* lanes, cudaStream_t stream) {
    return guarded([&] {
        const Card c = card();
        with_rate(rate2, [&](auto B) {
            for (int e = 0; e < count; e += 65535) {
                const size_t skip = size_t(e) * k * n / 64 * rate2;
                launch(c, to_lanes<decltype(B)::value>, dim3(n / 128, k / 128, min(count - e, 65535)), 256, 0, stream, reinterpret_cast<const uint32_t*>(trellis) + skip,
                       n / 128, k / 128, lanes + skip);
            }
        });
    });
}

size_t exl3_experts_cuda_scratch_bytes(const Exl3Experts& e, int m, int picks, bool f16) {
    Pieces s{0};
    if (f16) several_scratch(s, e, size_t(m) * picks);
    else one_scratch(s, e, size_t(m) * picks);
    return s.used;
}

int exl3_experts_cuda(const Exl3Experts& e, const int* idx, const float* weight, int m, int picks, const float* x, float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        check_shape(e, m, picks);
        const Card c = card();
        const int rows = m * picks, parts = parts_of(c, e.h), y_blocks = min(rows, 65535);
        Pieces s{reinterpret_cast<uintptr_t>(scratch)};
        const One p = one_scratch(s, e, rows);
        const Side gate = side_of(e.gate), up = side_of(e.up), down = side_of(e.down);
        const auto sides = [&](int rate2, int first, int count) {
            with_rate(rate2, [&](auto B) {
                launch(c, parts > 1 ? gate_up_one<decltype(B)::value, false> : gate_up_one<decltype(B)::value, true>, dim3(e.ffn / 128, y_blocks, count * parts),
                       parts > 1 ? 256 : 512, 0, stream, idx, rows, picks, e.pool, x, gate, up, e.h, e.ffn, parts, first, p.sums);
            });
        };
        if (e.gate.rate2 == e.up.rate2) sides(e.gate.rate2, 0, 2);
        else sides(e.gate.rate2, 0, 1), sides(e.up.rate2, 1, 1);
        with_rate(e.down.rate2, [&](auto B) {
            launch(c, down_one<decltype(B)::value>, dim3(e.h / 128, y_blocks), 256, 0, stream, idx, rows, e.pool, p.sums, parts == 1, parts, gate, up, down, e.h, e.ffn, p.out);
        });
        run_combine(c, p.out, idx, weight, e, m, picks, y, stream);
    });
}

int exl3_experts_cuda_f16(const Exl3Experts& e, const int* idx, const float* weight, int m, int picks, const float* x, float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        check_shape(e, m, picks);
        if (e.pool > MAX_EXPERTS) throw std::runtime_error("experts_f16 takes a pool of at most 512");
        const Card c = card();
        const int rows = m * picks, sides = e.shared_suh ? 1 : 2;
        Pieces s{reinterpret_cast<uintptr_t>(scratch)};
        const Several p = several_scratch(s, e, rows);
        const Side gate = side_of(e.gate), up = side_of(e.up), down = side_of(e.down);
        const bool few = rows <= FEW * e.pool;
        const int item = few ? 16 : 64, items = min(rows, rows / item + min(rows, e.pool));
        launch(c, make_plan, dim3(1), 512, 0, stream, idx, rows, e.pool, item, p.sorted, p.items, p.total);
        launch(c, rotate_inputs, dim3((size_t(rows) * (e.h / 128) + 7) / 8), 256, 0, stream, p.sorted, idx, picks, p.placed, x, e.gate.suh, e.up.suh, sides, e.h, rows, p.z);
        const auto product = [&](int rate_a, int rate_b, auto SIDES, const uint16_t* z, Side a, Side b, const uint16_t* suh_next, int k, int n, void* out) {
            constexpr int S = decltype(SIDES)::value;
            const int blocks = items * (few ? n / 128 : (n + 255) / 256);
            const auto go = [&](auto B) {
                launch(c, few ? rows_product<decltype(B)::value, 1, S> : rows_product<decltype(B)::value, 4, S>, dim3(blocks), 512, 0, stream, p.items, p.total, p.sorted, z,
                       sides == 2 ? size_t(rows) * k : 0, a, b, rate_a, rate_b, suh_next, k, n, out);
            };
            if (rate_a == rate_b) with_rate(rate_a, go);
            else if constexpr (S == 2) go(std::integral_constant<int, 0>());
        };
        product(e.gate.rate2, e.up.rate2, std::integral_constant<int, 2>(), p.z, gate, up, e.down.suh, e.h, e.ffn, p.f);
        product(e.down.rate2, e.down.rate2, std::integral_constant<int, 1>(), p.f, down, down, nullptr, e.ffn, e.h, p.out);
        run_combine(c, p.out, idx, weight, e, m, picks, y, stream);
    });
}
