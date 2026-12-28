// The gated feed-forward block on Metal: the arguments of the kernels in dense_ffn.metal and how to dispatch them. Both the kernels
// and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// `strips::pack` in strips.h writes each matrix once, at load, on the CPU, aligned to 64 bytes; bfloat16 stays as it is and needs
// 16. x must be finite. Fill FfnArgs with ffn_plan and set the function constants: 0 (int) type, 1 (int) act, 2 (bool) norm,
// 3 (bool) gated, 4 (bool) add, 5 (bool) whether the operation is ffn_bf16, 6 (bool) strips_in_fours,
// 7 (bool) args.normed. Every kernel has the same
// bindings:
//   0 FfnArgs, 1 gate, 2 up, 3 down, 4 x, 5 norm_weight, 6 token_gate, 7 r, 8 y (may be x or r), and scratch:
//   9 float [m][ffn], 10 half, ffn_split_bytes, 11 float2 [m], 12 float, ffn_parts, one value for a few
// Those of 5, 6 and 7 that are not used need some buffer all the same.
//
// A few tokens (`few`), in two dispatches, or three if `normed`, with a barrier after each; <kind> is `strips`, `rows` for Q8_0, or
// `bf16`:
//   if normed: ffn_prepare_x, as below
//   ffn_few_in_<kind>_<m>_<in_rows>, threadgroups (ceil(ffn / in_rows) + gated) of 128 threads
//   ffn_few_down_<kind>_<m>_<down_rows>, threadgroups (ceil(h / down_rows)) of 128
// More, in four, or five if `down` is cut into pieces, with a barrier after each:
//   ffn_prepare_x, threadgroups (m) of 1024 threads
//   ffn_tile_in_<tile>, threadgroups (ceil(ffn / 32), ceil(m / (tokens * together)), 2 in_pieces) of 32 * together, where <tile> is
//     <strips | bf16 | rounded>_<together>_<tokens>
//   ffn_prepare_f, threadgroups (m) of 1024
//   ffn_tile_down_<tile>, the same with h and down_pieces
//   if down_pieces > 1: ffn_join, dispatchThreads (h, m) in threadgroups of (128, 1)
#pragma once
#include "products.h"

struct FfnArgs {
    MatrixAt in, down;  // `in`: gate and up. Their own factors:
    float gate_factor, up_factor;
    int32_t m, h, ffn;
    float eps, limit;
    int32_t few, in_rows, down_rows;                       // rows: of a threadgroup for a few tokens
    int32_t tokens, together;                              // of a simdgroup, and simdgroups that share decoded weights
    int32_t in_piece, in_pieces, down_piece, down_pieces;  // columns of a piece, and pieces of a row
    int32_t normed;                                        // a few tokens: x is normed in a dispatch of its own
};

#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstddef>

enum { FFN_COLUMNS = 128 };  // a piece is a multiple of it
inline int ffn_up(int64_t a, int64_t b) { return int((a + b - 1) / b); }

// Simdgroups wait for memory most of the time, and 80 GPU cores want about 1024 of them.
inline void ffn_pieces(int rows, int columns, int tiles_of_tokens, int32_t& piece, int32_t& pieces) {
    pieces = 1;
    while (pieces < 16 && pieces * 2 <= ffn_up(columns, FFN_COLUMNS) && int64_t(ffn_up(rows, 32)) * tiles_of_tokens * pieces < 1024) pieces *= 2;
    piece = ffn_up(ffn_up(columns, pieces), FFN_COLUMNS) * FFN_COLUMNS;
    pieces = ffn_up(columns, piece);
}
inline void ffn_plan(FfnArgs& a, int type, bool norm, bool rounded) {
    const bool bf16 = type == 30;
    const bool small = int64_t(a.h) * a.ffn <= 1 << 22;  // fewer tiles than cores: what a single one takes decides
    a.few = a.m <= (small ? 8 : type == 100 ? 6 : 7);
    // The norm on the way costs arithmetic for each group of rows again, and a dispatch of its own some microseconds
    a.normed = a.few && norm && a.m > (small ? (type == 8 ? 8 : 6) : bf16 ? 5 : type == 12 ? 2 : 3);
    a.in_rows = few_rows_of(type, a.m, a.ffn);
    a.down_rows = few_rows_of(type, a.m, a.h);
    a.tokens = a.m <= (small ? 128 : bf16 ? 16 : 32) ? 16 : 32;
    // Decoding is work to share, copying bfloat16 is hardly any; the largest matrices are limited by memory
    const bool large = int64_t(a.h) * a.ffn >= 1 << 25, light = bf16 || type == 8;
    a.together = a.m > (large ? 32 : 64) || small || (large && light && a.m <= 16) ? 4 : bf16 && a.m <= 32 ? 1 : 2;
    ffn_pieces(a.ffn, a.h, ffn_up(a.m, a.tokens), a.in_piece, a.in_pieces);
    ffn_pieces(a.h, a.ffn, ffn_up(a.m, a.tokens), a.down_piece, a.down_pieces);
}
inline size_t ffn_split_bytes(const FfnArgs& a) {
    const size_t values = size_t(a.m) * std::max(a.h, a.ffn);
    return values * 4 + values / 32 * 4;
}
// Numbers
inline size_t ffn_parts(const FfnArgs& a) {
    const size_t in = size_t(a.in_pieces) * 2 * a.m * a.ffn, down = a.down_pieces > 1 ? size_t(a.down_pieces) * a.m * a.h : 0;
    return a.few ? 0 : std::max(in, down);
}
#endif
