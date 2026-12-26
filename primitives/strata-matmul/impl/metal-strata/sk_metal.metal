// SPDX-License-Identifier: MIT
// Products and routed experts with Strata's S_K weights on Apple GPUs. binding.mm shows how the kernels follow each other.
//
// Ported from Strata (https://github.com/Niko1221/Strata), engine/metal/kernels/q4m_moe.metal and q4m_mm.metal at commit
// 464a7bde8c67caf98a65a971fa8bc9856720941c. impl.json says what was changed.
//
// MIT License
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define SK_TABLE constant
#include "sk_tables.h"
#include "sk_args.h"

#define UNROLL _Pragma("clang loop unroll(full)")

constant int FORMAT [[function_constant(0)]];    // of all matrices, or -1 where they differ
constant int ENTRIES [[function_constant(1)]];   // SK_ONE ..
constant int FORM [[function_constant(2)]];      // of prepared activations: SK_FLOAT ..
constant bool ROTATE [[function_constant(3)]];  // sk_prepare: with the Hadamard matrix
constant bool SCALED [[function_constant(4)]];
constant bool LONG [[function_constant(6)]];    // sk_tile: sums in runs of kRun columns, which longer rows need
constant bool GATHER [[function_constant(5)]];  // sk_prepare: a row for each entry of the experts' tiles, not for each token

constexpr int block_bytes(int c) { return c == 0 ? 48 : c == 1 ? 58 : c <= 6 ? 6 + 32 * c : c == 7 ? 70 : 262; }

// ---- Weights ----

// Shared copy of the table of a format: S1.25, or the digits of S1.5 as five 2-bit fields of a word. That of E8P is read where it is.
constant int kTable = 256;
inline void load_table(int code, threadgroup uint* tab, uint tid, uint threads) {
    if (code == 1) {
        for (uint v = tid; v < 256; v += threads) {
            uint x = 0, t = v;
            UNROLL
            for (int d = 0; d < 5; ++d) x |= (t % 3) << (2 * d), t /= 3;
            tab[v] = x;
        }
    } else if (code == 0) {
        for (uint i = tid; i < 32; i += threads) tab[i] = S125_TABLE[i];
    }
}

inline float4 bits4(uint v, uint mask, uint step) { return float4(uint4(v, v >> step, v >> 2 * step, v >> 3 * step) & mask); }

// Weights j .. j + 3 of a block, j a multiple of 4, as integers: q, or 2 q for S2_K to S6_K, whose q are halves. UNIT is what one is worth.
template <int CODE>
inline float4 weights4(device const uchar* blk, int j, threadgroup const uint* tab) {
    device const uchar* pl = blk + 6;
    if (CODE == 8) return float4(as_type<char4>(uint(*(device const ushort*)(pl + j)) | uint(*(device const ushort*)(pl + j + 2)) << 16));
    if (CODE == 7) {
        const uint pair = *(device const ushort*)(pl + 2 * (j >> 3));
        const float4 v = float4(as_type<uchar4>(uint(E8P_TABLE[pair & 255] >> (32 * ((j >> 2) & 1)))));
        return select(v, -v, bool4(uint4(1, 2, 4, 8) & (pair >> (8 + (j & 4)))));
    }
    if (CODE == 1) {
        const int b = j / 5;
        return bits4((tab[pl[b]] | tab[pl[b + 1]] << 10) >> 2 * (j - 5 * b), 3, 2) - 1.0f;
    }
    if (CODE == 0) {
        const int bit = 5 * (j >> 2);
        const uint v = uint(pl[bit >> 3]) | uint(pl[(bit >> 3) + 1]) << 8;
        return float4(as_type<char4>(tab[(v >> (bit & 7)) & 31]));
    }
    if (CODE == 2) return 2.0f * bits4(pl[j >> 2], 3, 2) - 3.0f;
    const uint upper8 = CODE == 3 ? pl[64 + (j >> 3)] : CODE == 5 ? pl[128 + (j >> 3)] : 0;
    if (CODE == 3) return 2.0f * bits4(pl[j >> 2], 3, 2) + 8.0f * bits4(upper8 >> (j & 4), 1, 1) - 7.0f;
    const float4 low = 2.0f * bits4(*(device const ushort*)(pl + (j >> 1)), 15, 4);
    if (CODE == 5) return low + 32.0f * bits4(upper8 >> (j & 4), 1, 1) - 31.0f;
    if (CODE == 6) return low + 32.0f * bits4(pl[128 + (j >> 2)], 3, 2) - 63.0f;
    return low - 15.0f;
}

// What the integers of group g of a block are worth.
template <int CODE>
inline float group_scale(device const uchar* blk, int g) {
    const float s = float(as_type<half>(*(device const ushort*)blk)) * (float(blk[2 + g]) / 255.0f);
    if (CODE == 0) return s * (0.5f + float((blk[46 + (g >> 1)] >> (4 * (g & 1))) & 15) / 15.0f);
    return CODE >= 2 && CODE <= 6 ? 0.5f * s : s;
}

// The block of columns 64 g .. 64 g + 63 of a row and, in `part`, which of its four groups they are.
template <int CODE>
inline device const uchar* block_of(device const uchar* W, int row, int groups, int g, thread int& part) {
    const size_t at = size_t(row) * groups + g;
    part = at & 3;
    return W + (at >> 2) * block_bytes(CODE);
}

// The matrix, its format and the entries of a tile.
struct Piece {
    device const uchar* W;
    int code, first, count;
};
inline Piece piece_of(constant SkArgs& a, device const uchar* W, device const long* at, device const int* codes, device const int* start,
                      device const int2* tiles, device const int* expert, int number) {
    if (ENTRIES == SK_ONE) return {W, FORMAT, number * a.tile, min(a.tile, a.entries - number * a.tile)};
    int e, first = number, count = 1;
    if (ENTRIES == SK_GROUPED) {
        const int2 t = tiles[number];
        e = t.x, first = start[e] + t.y * a.tile, count = min(a.tile, start[e + 1] - first);
    } else {
        e = expert[number];
    }
    return {W + at[2 * e + a.side], FORMAT < 0 ? codes[2 * e + a.side] : FORMAT, first, count};
}
// The row of the results of entry e.
inline size_t row_to(constant SkArgs& a, device const int* to, int e) { return ENTRIES == SK_GROUPED && a.side ? to[e] : e; }

#define EACH_FORMAT(DO) \
    switch (p.code) { \
    case 0: DO(0) break; \
    case 1: DO(1) break; \
    case 2: DO(2) break; \
    case 3: DO(3) break; \
    case 4: DO(4) break; \
    case 5: DO(5) break; \
    case 6: DO(6) break; \
    case 7: DO(7) break; \
    default: DO(8) break; \
    }

// ---- Few tokens ----

// A simdgroup computes a row for up to four entries. Its lanes stride 256 columns, eight each.
template <int CODE>
inline void few(constant SkArgs& a, Piece p, device const float* x, device const int* from, device const int* to, device float* y, threadgroup const uint* tab, int row,
                uint lane) {
    const int groups = a.k >> 6;
    float sum[4] = {0, 0, 0, 0};
    // Tokens' activations for the first product, entries' for the second.
    device const float4* of[4];
    UNROLL
    for (int i = 0; i < 4; ++i) {
        const int e = p.first + min(i, p.count - 1);
        of[i] = (device const float4*)(x + size_t(a.side || ENTRIES == SK_ONE ? e : ENTRIES == SK_GROUPED ? from[e] : e / a.top) * a.k);
    }
    int part;
    device const uchar* blk = block_of<CODE>(p.W, row, groups, lane >> 3, part);
    const int in = (lane & 7) * 8;
    for (int g = lane >> 3; g < groups; g += 4, blk += block_bytes(CODE)) {
        const float scale = group_scale<CODE>(blk, part);
        const float4 w0 = weights4<CODE>(blk, part * 64 + in, tab), w1 = weights4<CODE>(blk, part * 64 + in + 4, tab);
        UNROLL
        for (int i = 0; i < 4; ++i) {
            if (i >= p.count) continue;
            device const float4* u = of[i] + g * 16 + in / 4;
            sum[i] = fma(scale, dot(w0, u[0]) + dot(w1, u[1]), sum[i]);
        }
    }
    UNROLL
    for (int i = 0; i < 4; ++i) {
        if (i >= p.count) continue;
        const float s = simd_sum(sum[i]);
        const int e = p.first + i;
        if (lane == 0) y[row_to(a, to, e) * a.rows + row] = s;
    }
}
kernel void sk_few(constant SkArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const long* at [[buffer(2)]],
                   device const int* codes [[buffer(3)]], device const int* start [[buffer(4)]], device const int2* tiles [[buffer(5)]],
                   device const int* expert [[buffer(6)]], device const float* x [[buffer(7)]], device const int* to [[buffer(9)]],
                   device float* y [[buffer(10)]], device const int* from [[buffer(11)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[kTable];
    const Piece p = piece_of(a, W, at, codes, start, tiles, expert, tg.y);
    load_table(p.code, tab, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = tg.x * 4 + sg;
    if (row >= a.rows) return;
#define FEW(c) few<c>(a, p, x, from, to, y, tab, row, lane);
    EACH_FORMAT(FEW)
}

// ---- Tiles ----

// A simdgroup computes 32 rows for up to 16 S entries with the matrix units. It decodes 32 by 32 weights at a time straight into the
// operand, as integers in float16, and sums the products of 64 columns, which have one scale.
constant int R = 32, T = 16, C = 32;
constant int kRun = 4096;  // columns whose products one float32 adds up; longer rows add such sums
template <int CODE, int S>
inline void tile(constant SkArgs& a, Piece p, device half* x, device const float* x_scale, device const int* to, device float* y,
                 threadgroup const uint* tab, threadgroup float* of_row, threadgroup float* of_token, int row0, uint lane) {
    const int groups = a.k >> 6;

    constexpr auto shape = matmul2d_descriptor(T, R, C, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device half, dextents<int, 2>, tensor_inline> Rows;
    const Rows upper(x + size_t(p.first) * a.k, dextents<int, 2>(a.k, S * T));
    const Rows lower(x + size_t(p.first + a.pitch) * a.k, dextents<int, 2>(a.k, S * T));
    auto weights = product.template get_right_input_cooperative_tensor<half, half, float>();
    typedef __tensor_ops_detail::__remove_addrspace_t<decltype(upper.template slice<C, T>(0, 0))> Left;
    typedef __tensor_ops_detail::__remove_addrspace_t<decltype(weights)> Right;
    auto part0 = product.template get_destination_cooperative_tensor<Left, Right, float>();  // there are no arrays of them
    auto part1 = part0;
#define EACH_PART(DO) DO(0, part0) DO(1, part1)
    constexpr int kOwn = T * R / 32;  // results of a lane
    float sum[S][kOwn], total[S][kOwn];
    UNROLL
    for (int s = 0; s < S; ++s) {
        UNROLL
        for (int i = 0; i < kOwn; ++i) sum[s][i] = total[s][i] = 0;
    }
    for (int g = 0; g < groups; ++g) {
        {
            int in_block;
            const int row = min(row0 + int(lane), a.rows - 1);
            device const uchar* blk = block_of<CODE>(p.W, row, groups, g, in_block);
            of_row[lane] = group_scale<CODE>(blk, in_block);
            for (int t = lane; t < min(p.count, S * T); t += 32) of_token[t] = x_scale[size_t(p.first + t) * groups + g];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#define CLEAR(s, part) \
    if (s < S) { \
        UNROLL \
        for (ushort i = 0; i < kOwn; ++i) part[i] = 0.0f; \
    }
        EACH_PART(CLEAR)
        UNROLL
        for (int c = 0; c < 64; c += C) {
            // The operand holds, from element to element, four columns of a row, and in its second half the columns 16 further.
            constexpr ushort kHalf = R * C / 32 / 2;
            UNROLL
            for (ushort i = 0; i < kHalf; i += 4) {
                const auto place = weights.get_multidimensional_index(i);
                int in_block;
                device const uchar* blk = block_of<CODE>(p.W, min(row0 + int(place[1]), a.rows - 1), groups, g, in_block);
                const int j = in_block * 64 + c + place[0];
                const half4 v = half4(weights4<CODE>(blk, j, tab)), w = half4(weights4<CODE>(blk, j + 16, tab));
                UNROLL
                for (ushort e = 0; e < 4; ++e) weights[i + e] = v[e], weights[i + kHalf + e] = w[e];
            }
#define RUN(s, part) \
    if (s < S && s * T < p.count) { \
        Left u = upper.template slice<C, T>(g * 64 + c, s * T), l = lower.template slice<C, T>(g * 64 + c, s * T); \
        product.run(u, weights, part); \
        if (FORM == SK_SPLIT) product.run(l, weights, part); \
    }
            EACH_PART(RUN)
        }
#define ADD(s, part) \
    if (s < S && s * T < p.count) { \
        UNROLL \
        for (ushort i = 0; i < kOwn; ++i) { \
            const auto place = part.get_multidimensional_index(i); \
            sum[s % S][i] = fma(of_row[place[0]] * of_token[s % S * T + place[1]], part[i], sum[s % S][i]); \
        } \
    }
        EACH_PART(ADD)
        if (LONG && (g % (kRun / 64) == kRun / 64 - 1 || g + 1 == groups)) {
            UNROLL
            for (int s = 0; s < S; ++s) {
                UNROLL
                for (int i = 0; i < kOwn; ++i) total[s][i] += sum[s][i], sum[s][i] = 0;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    UNROLL
    for (int s = 0; s < S; ++s) {
        UNROLL
        for (ushort i = 0; i < kOwn; ++i) {
            const auto place = part0.get_multidimensional_index(i);
            const int row = row0 + place[0], t = s * T + place[1], e = p.first + t;
            if (row < a.rows && t < p.count) y[row_to(a, to, e) * a.rows + row] = LONG ? total[s][i] : sum[s][i];
        }
    }
}
template <int S>
kernel void sk_tile(constant SkArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const long* at [[buffer(2)]],
                    device const int* codes [[buffer(3)]], device const int* start [[buffer(4)]], device const int2* tiles [[buffer(5)]],
                    device const int* expert [[buffer(6)]], device half* x [[buffer(7)]], device const float* x_scale [[buffer(8)]],
                    device const int* to [[buffer(9)]], device float* y [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[kTable];
    threadgroup float of_row[4][R], of_token[4][S * T];
    const Piece p = piece_of(a, W, at, codes, start, tiles, expert, tg.y);
    load_table(p.code, tab, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row0 = (tg.x * 4 + sg) * R;
    if (row0 >= a.rows) return;
#define TILE(c) tile<c, S>(a, p, x, x_scale, to, y, tab, of_row[sg], of_token[sg], row0, lane);
    EACH_FORMAT(TILE)
}
template [[host_name("sk_tile_1")]] kernel decltype(sk_tile<1>) sk_tile<1>;
template [[host_name("sk_tile_2")]] kernel decltype(sk_tile<2>) sk_tile<2>;

// ---- Activations ----

// One simdgroup is 128 numbers, four to a lane, times the Hadamard matrix and 1 / sqrt(128). The order of the additions is that of SPEC.md.
inline float4 hadamard(float4 v, uint lane) {
    const float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    v = float4(a + c, b + d, a - c, b - d);
    UNROLL
    for (ushort mask = 1; mask <= 16; mask <<= 1) {
        const float4 p = simd_shuffle_xor(v, mask);
        v = lane & mask ? p - v : v + p;
    }
    return v * 0.08838834764831845f;
}

// Writes the lane's four of 128 numbers in the form a product kernel reads. For the two forms with float16, the upper parts or the codes are in
// one matrix, the lower parts in another `pitch` rows further, and each 64 columns have a scale: for the codes the largest / 127, for the parts a
// power of two that brought the largest to 1024 .. 2048.
inline void write_x(constant SkArgs& a, float4 v, int k, size_t row, int at, uint lane, device void* out, device float* scales) {
    const size_t i = row * k + at;
    if (FORM == SK_FLOAT) {
        *(device float4*)((device float*)out + i) = v;
        return;
    }
    float top = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    UNROLL
    for (ushort off = 8; off >= 1; off >>= 1) top = max(top, simd_shuffle_xor(top, off));
    if (FORM == SK_SPLIT) {
        const int e = clamp(int(as_type<uint>(top) >> 23) - 127, -100, 100);
        const float4 u = v * as_type<float>(uint(127 + 10 - e) << 23);
        const half4 high = half4(u);
        *(device half4*)((device half*)out + i) = high;
        *(device half4*)((device half*)out + size_t(a.pitch) * k + i) = half4(u - float4(high));
        if (lane % 16 == 0) scales[i / 64] = as_type<float>(uint(127 + e - 10) << 23);
        return;
    }
    const float inverse = top > 0.0f ? 127.0f / top : 0.0f, scale = top / 127.0f;
    const float4 code = clamp(rint(v * inverse), -127.0f, 127.0f);
    if (FORM == SK_CODES) {
        *(device half4*)((device half*)out + i) = half4(code);
        if (lane % 16 == 0) scales[i / 64] = scale;
    } else {
        *(device float4*)((device float*)out + i) = code * scale;
    }
}

// x of a product. A simdgroup has 128 numbers.
kernel void sk_prepare(constant SkArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const int* from [[buffer(2)]],
                       device void* out [[buffer(3)]], device float* scales [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const int at = (tg.x * 4 + sg) * 128 + lane * 4;
    if (at >= a.k) return;
    float4 v = *(device const float4*)(x + size_t(GATHER ? from[tg.y] : tg.y) * a.k + at);
    if (ROTATE) v = hadamard(v, lane);
    write_x(a, v, a.k, tg.y, at, lane, out, scales);
}

// Between the experts' two products: gu has gate and up of each entry.
kernel void sk_between(constant SkArgs& a [[buffer(0)]], device const float* gu [[buffer(1)]], device const int* expert [[buffer(2)]],
                       device void* out [[buffer(3)]], device float* scales [[buffer(4)]], device const half* s [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const int at = (tg.x * 4 + sg) * 128 + lane * 4;
    if (at >= a.k) return;
    device const float* row = gu + size_t(tg.y) * 2 * a.k + at;
    const float4 gate = *(device const float4*)row, up = *(device const float4*)(row + a.k);
    float4 v = gate / (1.0f + exp(-gate)) * up;
    if (SCALED) v /= float4(*(device const half4*)(s + size_t(expert[tg.y]) * a.k + at));
    write_x(a, hadamard(v, lane), a.k, tg.y, at, lane, out, scales);
}

// y of a token: its experts' results times their weights.
kernel void sk_combine(constant SkArgs& a [[buffer(0)]], device const float4* parts [[buffer(1)]], device const float* weight [[buffer(2)]],
                       device float4* y [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    float4 sum = 0.0f;
    for (int i = 0; i < a.top; ++i) {
        const size_t place = size_t(at.y) * a.top + i;
        sum = fma(weight[place], parts[place * (a.rows >> 2) + at.x], sum);
    }
    y[size_t(at.y) * (a.rows >> 2) + at.x] = sum;
}

// ---- Which entries meet which expert ----

// One threadgroup of 256. Counts the places of each expert, sums the counts up, puts every place into its expert's range and lists the ranges in
// pieces of `tile`. `groups` becomes the size of the dispatches over them, for the gate-and-up and for the down matrices.
kernel void sk_group(constant SkArgs& a [[buffer(0)]], device const int* idx [[buffer(1)]], device int* start [[buffer(2)]],
                     device int* from [[buffer(3)]], device int* to [[buffer(4)]], device int* expert [[buffer(5)]],
                     device int2* tiles [[buffer(6)]], device uint* groups [[buffer(7)]],
                     threadgroup atomic_int* count [[threadgroup(0)]], threadgroup atomic_int* next [[threadgroup(1)]],
                     threadgroup int* one [[threadgroup(2)]], threadgroup int* two [[threadgroup(3)]], uint tid_ [[thread_index_in_threadgroup]]) {
    const int tid = tid_, n = a.n;
    threadgroup int *sum = one, *spare = two;
#define BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)
// sum[i] becomes sum[0] + .. + sum[i]
#define SCAN \
    for (int d = 1; d < n; d *= 2) { \
        for (int i = tid; i < n; i += 256) spare[i] = sum[i] + (i >= d ? sum[i - d] : 0); \
        threadgroup int* t = sum; \
        sum = spare, spare = t; \
        BARRIER; \
    }
    for (int i = tid; i < n; i += 256) atomic_store_explicit(count + i, 0, memory_order_relaxed);
    BARRIER;
    for (int i = tid; i < a.entries; i += 256) atomic_fetch_add_explicit(count + idx[i], 1, memory_order_relaxed);
    BARRIER;
    for (int i = tid; i < n; i += 256) sum[i] = atomic_load_explicit(count + i, memory_order_relaxed);
    BARRIER;
    SCAN
    if (tid == 0) start[0] = 0;
    for (int i = tid; i < n; i += 256) {
        start[i + 1] = sum[i];
        atomic_store_explicit(next + i, sum[i] - atomic_load_explicit(count + i, memory_order_relaxed), memory_order_relaxed);
    }
    BARRIER;
    for (int i = tid; i < a.entries; i += 256) {
        const int e = idx[i], at = atomic_fetch_add_explicit(next + e, 1, memory_order_relaxed);
        from[at] = i / a.top, to[at] = i, expert[at] = e;
    }
    BARRIER;
    for (int i = tid; i < n; i += 256) sum[i] = (atomic_load_explicit(count + i, memory_order_relaxed) + a.tile - 1) / a.tile;
    BARRIER;
    SCAN
    for (int i = tid; i < n; i += 256) {
        const int many = (atomic_load_explicit(count + i, memory_order_relaxed) + a.tile - 1) / a.tile;
        for (int t = 0; t < many; ++t) tiles[sum[i] - many + t] = int2(i, t);
    }
    if (tid < 2) {
        groups[3 * tid] = tid ? a.down_groups : a.up_groups;
        groups[3 * tid + 1] = sum[n - 1];
        groups[3 * tid + 2] = 1;
    }
}
