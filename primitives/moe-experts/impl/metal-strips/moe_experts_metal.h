// The mixture-of-experts step from weights in strips of 16 rows on Metal: the arguments of the kernels in moe_experts.metal and how
// to dispatch them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// `pack` in strips.h writes the strips of gate, up and down once, on the CPU. h and ffn are multiples of 32 (NVFP4: of 16), n is at
// most MOE_POOL, x is finite. Fill MoeArgs with moe_plan. The kernels' function constants come from MoeFormat, once for gate and up
// and once for down (moe_format): 0 (int) bits, 1 (int) code, 2 (bool) is_signed, 3 (int) scale, 4 (int) offset, 5 (int) large,
// 6 (int) step, 7 (int) sums; besides, 8 (bool) whether the operation is experts_f16, 9 (bool) whether a limit is given
// (`act` 1: no gate), 10 (bool) see moe_split, 11 (bool) large_apart, for moe_tile_* only in the second pipeline.
//
// Every kernel but moe_peak and moe_split has the same bindings; pairs = m * k:
//   0 MoeArgs, 1 gate, 2 up, 3 down, 4 idx, 5 weight, 6 x, 7 y, and scratch:
//   8 float f [pairs][ffn], 9 the split x, 10 its MoeRow, 11 the split f, 12 its MoeRow, 13 float [pairs][h],
//   14 int [pairs], 15 int [pairs], 16 int [n][2], 17 int4 [moe_tiles_most], 18 MoeGrids
// moe_split writes activations as float16 numbers times 2^exponent; moe_split_bytes says how many bytes they need. Both kernels have
//   0 MoeArgs, 14, 16, 18, and 19 MoeSplit, 20 the float32 activations, 21 their MoeRow, 22 split, 23 the split one's MoeRow [rows], and
//   behind them uint [rows][MOE_MASKS(columns)]; moe_row_bytes says how many bytes both need
//   moe_peak, threadgroups (count) of 1024 threads
//   moe_split, threadgroups (ceil(columns / 128), rows) of 32 threads
//
// Few pairs for the experts there are (`few`), with a barrier after each:
//   experts_f16 only: moe_peak and moe_split of x, m rows, to 9 and 10
//   moe_pick_gate_up_<pick_rows>, threadgroups (ceil(ffn / pick_rows), pairs) of 128 threads
//   experts_f16 only: moe_peak and moe_split of f, pairs rows, to 11 and 12
//   moe_pick_down_<pick_rows>, threadgroups (ceil(h / pick_rows), m) of 128 threads
// Otherwise, with a barrier after each:
//   moe_group, threadgroups (n) of 32 threads
//   moe_tiles, one threadgroup of 32 threads
//   moe_peak of x, m rows; moe_split of x with constant 10 set, pairs rows, to 9 and 10
//   moe_tile_gate_up, indirect threadgroups at MoeGrids::tiles[0][0], of 32 * MOE_TOGETHER threads, and if large_apart a second
//   pipeline of it with constant 11 set at tiles[0][1]
//   moe_peak and moe_split of f, pairs rows, to 11 and 12
//   moe_tile_down, the same at tiles[1][0] and tiles[1][1]
//   moe_combine, dispatchThreads (h, m) in threadgroups of (128, 1)
#pragma once
#include "strip_codes.h"

#define MOE_POOL 1024   // experts
#define MOE_COLUMNS 64  // that a tile decodes at a time
#define MOE_TOGETHER 4  // simdgroups that share the decoded weights of a tile; each takes up to 32 tokens

struct MoeArgs {
    MatrixAt in, down;  // `in`: gate and up
    int32_t m, n, k, h, ffn;
    int32_t few;
    int32_t pick_rows;  // of a threadgroup for few picks
    float limit;        // of the clamped squared ReLU
};
struct MoeGrids {
    uint32_t tiles[2][2][3];  // [of gate and up, of down][plain, with large activations apart]: one of the two has no threadgroups
};
struct MoeRow {
    int32_t exponent;  // of the power of two that its activations are divided by
    float large;       // activations of this size and more are multiplied apart, in float32; 0 if there are none
};
#define MOE_MASKS(columns) (((columns) + 127) / 128)  // each has a bit for every 16 columns: whether there are such activations
struct MoeSplit {
    int32_t rows, columns, down;  // down: 1 for f, 0 for x
};

#ifndef __METAL_VERSION__
#include <cstddef>

#include "strips.h"

struct MoeFormat {
    int32_t bits, code, scale, offset, large, step, sums;  // step: columns of a product; sums: of a sum of activations, or 0
    bool is_signed;
    bool large_apart;  // whether to look for activations so large that the others would lose digits
};
inline MoeFormat moe_format(const moe_strips::Layout& l, bool rounded) {
    using namespace moe_strips;
    const Strips s(l);
    MoeFormat f{};
    f.bits = s.bits, f.is_signed = s.is_signed;
    f.code = l.type == IQ4_NL ? CODE_IQ4 : l.type == NVFP4 || l.type == MXFP4 ? CODE_E2M1 : is_fp8(l.type) ? CODE_E4M3 : CODE_INTEGER;
    f.scale = s.number, f.offset = s.offset, f.large = s.large;
    // A small scale times a code is a number that float16 holds, but for Q6_K
    const bool folded = s.large != NO_LARGE && l.type != Q6_K;
    const int own = s.group % 64 == 0 || s.group == l.columns ? 64 : s.group % 32 == 0 ? 32 : 16;
    f.step = rounded || folded ? MOE_COLUMNS : own;
    f.large_apart = !rounded;
    f.sums = !rounded && (s.offset == BIASES || s.offset == MINIMA) ? own : 0;
    return f;
}
inline MatrixAt moe_matrix(const moe_strips::Layout& l) {
    const moe_strips::Strips s(l);
    return {s.scales, s.offsets, s.larges, s.large_minima, s.codes, s.bytes, l.rows, l.columns, s.group, s.groups, l.columns / 16, s.sharing, s.add};
}
inline MoeArgs moe_plan(const moe_strips::Weights& w, int m, int n, int k, int h, int ffn, float limit) {
    MoeArgs a{moe_matrix({w, ffn, h}), moe_matrix({w, h, ffn}), m, n, k, h, ffn};
    const int64_t pairs = int64_t(m) * k;
    const int bits = moe_strips::Strips({w, ffn, h}).bits;
    a.few = m == 1 || 2 * pairs <= (bits == 8 ? 3 : 5) * int64_t(n);  // else a batch is faster
    a.pick_rows = int64_t(m) * h * ffn * bits <= 1 << 25 ? 8 : 16;
    a.limit = limit;
    return a;
}
inline size_t moe_tiles_most(const MoeArgs& a) { return size_t(a.m) * a.k / ((32 * MOE_TOGETHER)) + a.n; }
inline size_t moe_row_bytes(size_t rows, int columns) { return rows * (sizeof(MoeRow) + 4 * MOE_MASKS(columns)); }
inline size_t moe_split_bytes(size_t rows, int columns, const MoeFormat& f, bool rounded) {
    return rows * columns * (rounded ? 2 : 4) + (f.sums ? rows * ((columns + f.sums - 1) / f.sums) * 4 : 0);
}
#endif
