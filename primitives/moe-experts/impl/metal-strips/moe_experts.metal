// The mixture-of-experts step from weights in strips of 16 rows on Metal. Formulas and shapes: ../../SPEC.md. The strips: strips.h.
// How to dispatch: moe_experts_metal.h.
//
// - A token or so, moe_pick_*: every pick by itself in float32. Lanes side by side take the rows of a strip, whose codes lie side by
//   side; gate and up are multiplied together, so that x is read once for both; down with all picks of a token.
// - A batch: moe_group sorts the pairs of a token and an expert by expert, moe_tiles cuts each expert's into tiles, and moe_tile_*
//   decode 32 rows by 64 columns to float16 in threadgroup memory and multiply them with a tile by the tensor operations of the M5.
//   A weight is a number that float16 holds exactly: a code less its zero point, in most of the K formats and NVFP4 times its small
//   scale; the other scales are applied to the sums. An activation is a sum of two float16, after a power of two that brings its
//   row's largest between 2^13 and 2^14 (moe_split): they are as close to it as a float32 is, down to 2^-16 of the largest. What a
//   group of columns has as a bias goes into the whole numbers as far as those can take it, and the rest is multiplied with the
//   sum of the group's activations. moe_combine adds up a token's picks, in their order.
// - experts_f16: the same with weights and activations rounded to one float16 each.
//
// Compile with -fmetal-math-mode=safe: experts_f16 defines its roundings, and the split needs its differences exact.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "moe_experts_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant int STEP [[function_constant(6)]];      // columns of a product
constant int SUMS [[function_constant(7)]];      // columns of a sum of activations, 0 without
constant bool ROUNDED [[function_constant(8)]];  // experts_f16
constant bool SQUARED [[function_constant(9)]];  // clamped squared ReLU, no gate
constant bool GATHER [[function_constant(10)]];  // moe_split: the row of a slot is that of its token
constant bool FOLDED = LARGE != LARGE_NONE && STEP == MOE_COLUMNS && !ROUNDED;  // the small scale is in the weight
constant int MATRICES = SQUARED ? 1 : 2;         // up, and gate

inline bool exists(constant MoeArgs& a, int expert) { return expert >= 0 && expert < a.n; }

// ---- Activations ----

// e^s, infinity from 2^128 and zero below 2^-126.
inline float exponential(float s) {
    s = clamp(s, -1000.0f, 1000.0f);
    const float k = rint(s * 1.44269504f);
    float f = fma(k, -0x1.62e4p-1f, s);  // ln 2 in two parts, the first with few bits
    f = fma(k, -0x1.7f7d1cp-20f, f);
    float p = 1.0f / 5040.0f;
    p = fma(p, f, 1.0f / 720.0f);
    p = fma(p, f, 1.0f / 120.0f);
    p = fma(p, f, 1.0f / 24.0f);
    p = fma(p, f, 1.0f / 6.0f);
    p = fma(p, f, 0.5f);
    p = fma(p, f, 1.0f);
    p = fma(p, f, 1.0f);
    const int e = int(k);
    if (e > 127) return INFINITY;
    return e < -126 ? 0.0f : p * as_type<float>(uint(e + 127) << 23);
}
// v: up x, and gate x
inline float activation(constant MoeArgs& a, float2 v) {
    if (SQUARED) {
        const float s = a.limit * precise::tanh(max(v.x, 0.0f) / a.limit);
        return s * s;
    }
    return v.y / (1.0f + exponential(-v.y)) * v.x;
}

inline float power(int e) { return as_type<float>(uint(e + 127) << 23); }  // 2^e, for -126 .. 127
// 2^e v, for e that two factors can reach
template <typename V>
inline V times_power(V v, int e) { return v * power(e / 2) * power(e - e / 2); }

// Each row's p: 2^13 <= 2^-p * largest < 2^14, or 0
kernel void moe_peak(constant MoeSplit& s [[buffer(19)]], device const float* x [[buffer(20)]], device int* exponents [[buffer(21)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float all[32];
    float4 high = 0.0f;
    for (uint j = 4 * t; j < uint(s.columns); j += 4096)
        high = max(high, abs(float4(*(device const packed_float4*)(x + size_t(row) * s.columns + j))));
    const float part = simd_max(max(max(high.x, high.y), max(high.z, high.w)));
    if (lane == 0) all[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const float peak = simd_max(all[lane]);
    if (lane == 0) exponents[row] = peak > 0.0f ? int(as_type<uint>(peak) >> 23) - 127 - 13 : 0;
}

// A simdgroup takes 128 activations of a row. Behind the numbers of all rows come the sums of each SUMS of them.
kernel void moe_split(constant MoeArgs& a [[buffer(0)]], device const int* pair_of [[buffer(14)]], device const int2* groups [[buffer(16)]],
                      constant MoeSplit& s [[buffer(19)]], device const float* x [[buffer(20)]], device const int* exponents [[buffer(21)]],
                      device half* out [[buffer(22)]], device int* own [[buffer(23)]], uint2 at [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const int row = at.y, j = at.x * 128 + 4 * lane;
    if (!a.few && row >= groups[a.n - 1].x + groups[a.n - 1].y) return;  // no such slot: picks outside the pool
    const int from = GATHER ? pair_of[row] / a.k : row, e = exponents[from];
    if (GATHER && j == 0) own[row] = e;
    if (j >= s.columns) return;
    const float4 v = times_power(float4(*(device const packed_float4*)(x + size_t(from) * s.columns + j)), -e);
    const half4 first = half4(v);
    const size_t i = size_t(row) * s.columns + j, plane = size_t(s.rows) * s.columns;
    *(device packed_half4*)(out + i) = first;
    if (ROUNDED) return;
    *(device packed_half4*)(out + plane + i) = half4(v - float4(first));  // the difference is exact
    if (SUMS == 0) return;  // else the columns are a multiple of 32, and every group of 8 lanes is here or not
    float sum = quad_sum(dot(v, 1.0f));
    if (SUMS >= 32) sum += simd_shuffle_xor(sum, ushort(4));
    if (SUMS >= 64) sum += j / 32 * 32 + 32 < s.columns || j % 64 >= 32 ? simd_shuffle_xor(sum, ushort(8)) : 0.0f;
    if (j % max(SUMS, 1) == 0) ((device float*)(out + 2 * plane))[size_t(row) * ((s.columns + SUMS - 1) / max(SUMS, 1)) + j / max(SUMS, 1)] = sum;
}

// ---- Every pick by itself ----

// Four simdgroups take R rows, 8 or 16; 32 / R lanes of each share a row's columns.

inline void weights_of(device const uchar* w, constant MatrixAt& at, int r, int step, thread float4* v) {
    const Group g = group_of(w, at, r, step);
    const uint4 q = load_codes(w + at.codes + size_t(r / 16) * at.steps * (32 * BITS), step, r % 16);
    UNROLL
    for (int c = 0; c < 4; ++c) {
        v[c] = weigh(g, whole<float4>(q[c]));
        if (ROUNDED) v[c] = float4(half4(v[c]));
    }
}
// 16 activations, times the weights of `count` matrices
template <int COUNT>
inline float2 dots(device const float* x, device const half* rounded, size_t i, thread const float4 (&w)[COUNT][4], int count) {
    float2 sum = 0.0f;
    UNROLL
    for (int c = 0; c < 4; ++c) {
        const float4 v = ROUNDED ? float4(((device const packed_half4*)(rounded + i))[c]) : float4(((device const packed_float4*)(x + i))[c]);
        sum.x += dot(w[0][c], v);
        if (COUNT == 2 && count == 2) sum.y += dot(w[COUNT - 1][c], v);
    }
    return sum;
}
// The sums of the lanes with the same row, and of the simdgroups. Returns those of row `lane` in simdgroup 0.
template <int R>
inline float2 add_up(float2 sum, threadgroup float2 (&parts)[4][R], uint sg, uint lane) {
    sum += simd_shuffle_xor(sum, ushort(16));
    if (R <= 8) sum += simd_shuffle_xor(sum, ushort(8));
    if (lane < uint(R)) parts[sg][lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= uint(R)) return 0.0f;
    return (parts[0][lane] + parts[1][lane]) + (parts[2][lane] + parts[3][lane]);
}

template <int R>
kernel void moe_pick_gate_up(constant MoeArgs& a [[buffer(0)]], device const uchar* gate [[buffer(1)]], device const uchar* up [[buffer(2)]],
                             device const int* idx [[buffer(4)]], device const float* x [[buffer(6)]], device float* f [[buffer(8)]],
                             device const half* x_split [[buffer(9)]], device const int* exponents [[buffer(10)]],
                             uint2 at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 parts[4][R];
    const int pair = at.y, expert = idx[pair], r = at.x * R + lane % R, token = pair / a.k;
    if (!exists(a, expert)) return;
    const size_t first = expert * a.in.bytes;
    float2 sum = 0.0f;
    for (int s = 32 / R * sg + lane / R; s < a.in.steps; s += 128 / R) {
        float4 w[2][4];
        weights_of(up + first, a.in, r, s, w[0]);
        if (!SQUARED) weights_of(gate + first, a.in, r, s, w[1]);
        const size_t i = size_t(token) * a.h + s * 16;
        sum += dots<2>(x, x_split, i, w, MATRICES);
    }
    sum = add_up(sum, parts, sg, lane);
    if (sg != 0 || lane >= uint(R)) return;
    if (ROUNDED) sum = times_power(sum, exponents[token]);
    f[size_t(pair) * a.ffn + r] = activation(a, sum);
}

template <int R>
kernel void moe_pick_down(constant MoeArgs& a [[buffer(0)]], device const uchar* down [[buffer(3)]], device const int* idx [[buffer(4)]],
                          device const float* weight [[buffer(5)]], device float* y [[buffer(7)]], device const float* f [[buffer(8)]],
                          device const half* f_split [[buffer(11)]], device const int* exponents [[buffer(12)]],
                          uint2 at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 parts[4][R];
    const int token = at.y, r = at.x * R + lane % R;
    float sum = 0.0f;
    for (int i = 32 / R * sg + lane / R; i < a.k * a.down.steps; i += 128 / R) {  // the lanes share the columns of all picks
        const int pair = token * a.k + i / a.down.steps, s = i % a.down.steps, expert = idx[pair];
        if (!exists(a, expert)) continue;
        float4 w[1][4];
        weights_of(down + expert * a.down.bytes, a.down, r, s, w[0]);
        float part = dots<1>(f, f_split, size_t(pair) * a.ffn + s * 16, w, 1).x;
        if (ROUNDED) part = times_power(part, exponents[pair]);
        sum = fma(weight[pair], part, sum);
    }
    const float all = add_up(sum, parts, sg, lane).x;
    if (sg == 0 && lane < uint(R)) y[size_t(token) * a.h + r] = all;
}

// ---- A batch ----

// An expert finds its pairs: pair_of [slot], slot_of [pair]; the slots go by expert and then by pair.
kernel void moe_group(constant MoeArgs& a [[buffer(0)]], device const int* idx [[buffer(4)]], device int* pair_of [[buffer(14)]],
                      device int* slot_of [[buffer(15)]], device int2* groups [[buffer(16)]],
                      uint expert_ [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int pairs = a.m * a.k, expert = expert_;
    int before = 0, count = 0;
    for (int p = lane; p < pairs; p += 32) {
        before += idx[p] >= 0 && idx[p] < expert;
        count += idx[p] == expert;
    }
    before = simd_sum(before), count = simd_sum(count);
    if (lane == 0) groups[expert] = int2(before, count);
    if (count == 0) return;
    int slot = before;
    for (int p0 = 0; p0 < pairs; p0 += 32) {
        const int p = p0 + lane, mine = p < pairs && idx[p] == expert, at = slot + simd_prefix_exclusive_sum(mine);
        if (mine) pair_of[at] = p, slot_of[p] = at;
        slot += simd_sum(mine);
    }
}

// tiles: {expert, first slot, tokens}
kernel void moe_tiles(constant MoeArgs& a [[buffer(0)]], device const int2* groups [[buffer(16)]], device int4* tiles [[buffer(17)]],
                      device MoeGrids& grids [[buffer(18)]], uint lane [[thread_index_in_simdgroup]]) {
    const int most = 32 * MOE_TOGETHER;
    int total = 0;
    for (int e0 = 0; e0 < a.n; e0 += 32) {
        const int e = e0 + lane;
        const int2 group = e < a.n ? groups[e] : int2(0);
        const int count = (group.y + most - 1) / most, first = total + simd_prefix_exclusive_sum(count);
        for (int i = 0; i < count; ++i) tiles[first + i] = int4(e, group.x + i * most, min(most, group.y - i * most), 0);
        total += simd_sum(count);
    }
    if (lane == 0) grids = {{uint((a.ffn + 31) / 32), uint(total), 1}, {uint((a.h + 31) / 32), uint(total), 1}};
}

typedef dextents<int, 2> Size;
typedef array<int, 2> Stride;
typedef tensor<device half, Size, tensor_inline> Left;
typedef tensor<threadgroup half, Size, tensor_inline> Right;
constant int ROWS = 32;            // of a tile
constant int C = MOE_COLUMNS, UNITS = C / 16, G = MOE_TOGETHER;

template <int COUNT>
struct Memory {
    half4 weights[COUNT][ROWS][C / 4];
    float of_row[COUNT][UNITS][ROWS];  // the scale of each product
    float rests[COUNT][UNITS][ROWS];   // the bias of each SUMS columns
    float of_token[G][UNITS][32];      // the sums of these columns' activations
};

// G simdgroups decode 32 rows by C columns of COUNT matrices together, and each multiplies them with T tokens.
// done(token, row, float2 sums) is called for each result, by the lane that has it.
template <int COUNT, int T, typename Done>
inline void tile(threadgroup Memory<COUNT>& memory, constant MatrixAt& at, device const uchar* const thread* W, int count, int r0,
                 int tokens, device half* x, device const float* x_sums, size_t plane, int sg, int lane, Done done) {
    const int rows = min(ROWS, at.rows - r0), width = min(STEP, C), r = r0 + lane, sums_of_row = (at.columns + SUMS - 1) / max(SUMS, 1);
    constexpr auto shape =
        matmul2d_descriptor(T, ROWS, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    auto sums = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[COUNT][T];
    UNROLL
    for (int i = 0; i < COUNT * T; ++i) total[i / T][i % T] = 0.0f;
    for (int j0 = 0; j0 < at.columns; j0 += C) {
        const int columns = min(C, at.columns - j0);
        if (lane < rows)
            UNROLL
            for (int w = 0; w < COUNT; ++w) {
                if (w >= count) break;
                device const uchar* codes = W[w] + at.codes + size_t(r / 16) * at.steps * (32 * BITS);
                UNROLL
                for (int u = sg; u < UNITS; u += G) {  // 16 columns of a row
                    if (16 * u >= columns) break;
                    const int step = j0 / 16 + u;
                    const uint4 q = load_codes(codes, step, r % 16);
                    Group g = group_of(W[w], at, r, step);
                    threadgroup half4* to = memory.weights[w][lane] + 4 * u;
                    if (ROUNDED) {
                        UNROLL
                        for (int c = 0; c < 4; ++c) to[c] = half4(weigh(g, whole<float4>(q[c])));
                        continue;
                    }
                    g = centred(g);
                    const half zero = half(g.zero), small = half(g.small);
                    UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const half4 v = whole<half4>(q[c]) - zero;
                        to[c] = FOLDED ? small * v : v;
                    }
                    if (16 * u % width == 0) memory.of_row[w][16 * u / width][lane] = FOLDED ? g.large : g.scale;
                    if (SUMS != 0 && 16 * u % max(SUMS, 16) == 0) memory.rests[w][16 * u / max(SUMS, 16)][lane] = g.bias;
                }
            }
        if (SUMS != 0 && lane < tokens)
            UNROLL
            for (int i = 0; i < UNITS; ++i)
                if (i * SUMS < columns) memory.of_token[sg][i][lane] = x_sums[lane * size_t(sums_of_row) + j0 / max(SUMS, 1) + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tokens > 0)
            UNROLL
            for (int w = 0; w < COUNT; ++w) {
                if (w >= count) break;
                for (int c = 0; c < columns; c += width) {
                    const Size size(min(width, columns - c), tokens);
                    Right right((threadgroup half*)memory.weights[w] + c, Size(size.extent(0), rows), Stride({1, C}));
                    UNROLL
                    for (ushort i = 0; i < T; ++i) sums[i] = 0.0f;
                    Left first(x + j0 + c, size, Stride({1, at.columns}));
                    product.run(first, right, sums);
                    if (!ROUNDED) {
                        Left second(x + plane + j0 + c, size, Stride({1, at.columns}));
                        product.run(second, right, sums);
                    }
                    UNROLL
                    for (ushort i = 0; i < T; ++i) {
                        const float scale = ROUNDED ? 1.0f : memory.of_row[w][c / width][sums.get_multidimensional_index(i)[0]];
                        total[w][i] = fma(scale, sums[i], total[w][i]);
                    }
                }
                if (SUMS != 0)
                    UNROLL
                    for (int g = 0; g < UNITS; ++g) {
                        if (g * SUMS >= columns) break;
                        UNROLL
                        for (ushort i = 0; i < T; ++i) {
                            const auto place = sums.get_multidimensional_index(i);
                            total[w][i] = fma(memory.rests[w][g][place[0]], memory.of_token[sg][g][place[1]], total[w][i]);
                        }
                    }
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) done(int(place[1]), r0 + int(place[0]), float2(total[0][i], total[COUNT - 1][i]));
    }
}

kernel void moe_tile_gate_up(constant MoeArgs& a [[buffer(0)]], device const uchar* gate [[buffer(1)]], device const uchar* up [[buffer(2)]],
                             device float* f_all [[buffer(8)]], device half* x_all [[buffer(9)]], device const int* exponents [[buffer(10)]],
                             device const int4* tiles [[buffer(17)]], uint2 at [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Memory<2> memory;
    const int4 t = tiles[at.y];
    const int slot = t.y + 32 * sg, tokens = min(32, t.z - 32 * int(sg));
    const size_t first = t.x * a.in.bytes, plane = size_t(a.m) * a.k * a.h;
    device const uchar* const W[2] = {up + first, gate + first};
    device half* x = x_all + size_t(slot) * a.h;
    device const float* sums = (device const float*)(x_all + 2 * plane) + size_t(slot) * ((a.h + SUMS - 1) / max(SUMS, 1));
    const auto done = [&](int token, int row, float2 v) {
        f_all[size_t(slot + token) * a.ffn + row] = activation(a, times_power(v, exponents[slot + token]));
    };
    if (t.z <= 16) tile<2, 16>(memory, a.in, W, MATRICES, at.x * ROWS, tokens, x, sums, plane, sg, lane, done);
    else tile<2, 32>(memory, a.in, W, MATRICES, at.x * ROWS, tokens, x, sums, plane, sg, lane, done);
}

kernel void moe_tile_down(constant MoeArgs& a [[buffer(0)]], device const uchar* down [[buffer(3)]], device half* f_all [[buffer(11)]],
                          device const int* exponents [[buffer(12)]], device float* out [[buffer(13)]],
                          device const int4* tiles [[buffer(17)]], uint2 at [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Memory<1> memory;
    const int4 t = tiles[at.y];
    const int slot = t.y + 32 * sg, tokens = min(32, t.z - 32 * int(sg));
    const size_t plane = size_t(a.m) * a.k * a.ffn;
    device const uchar* const W[1] = {down + t.x * a.down.bytes};
    device half* f = f_all + size_t(slot) * a.ffn;
    device const float* sums = (device const float*)(f_all + 2 * plane) + size_t(slot) * ((a.ffn + SUMS - 1) / max(SUMS, 1));
    const auto done = [&](int token, int row, float2 v) {
        out[size_t(slot + token) * a.h + row] = times_power(v.x, exponents[slot + token]);
    };
    if (t.z <= 16) tile<1, 16>(memory, a.down, W, 1, at.x * ROWS, tokens, f, sums, plane, sg, lane, done);
    else tile<1, 32>(memory, a.down, W, 1, at.x * ROWS, tokens, f, sums, plane, sg, lane, done);
}

kernel void moe_combine(constant MoeArgs& a [[buffer(0)]], device const int* idx [[buffer(4)]], device const float* weight [[buffer(5)]],
                        device float* y [[buffer(7)]], device const float* out [[buffer(13)]], device const int* slot_of [[buffer(15)]],
                        uint2 at [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (int p = at.y * a.k; p < int(at.y + 1) * a.k; ++p)
        if (exists(a, idx[p])) s = fma(weight[p], out[size_t(slot_of[p]) * a.h + at.x], s);
    y[size_t(at.y) * a.h + at.x] = s;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define PICKS(r) KERNEL("moe_pick_gate_up_" #r, moe_pick_gate_up<r>) KERNEL("moe_pick_down_" #r, moe_pick_down<r>)
PICKS(8) PICKS(16)
