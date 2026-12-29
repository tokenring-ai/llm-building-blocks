// The gated feed-forward block on Metal: the arguments of the kernels in dense_ffn.metal and how to dispatch them. Both the kernels
// and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// `strips::pack` in strips.h writes each matrix once, at load, on the CPU, aligned to 64 bytes; bfloat16 stays as it is and needs
// 16. x must be finite. Make a plan with ffn_plan, fill in the factors of its args, and set the function constants: 0 (int) type, 1
// (int) act, 2 (bool) norm, 3 (bool) gated, 4 (bool) add, 5 (bool) whether the operation is ffn_bf16, 6 (bool) strips_in_fours, 7
// (bool) normed, 8 (int) h, 9 (int) ffn, 10 (float) eps, 11 (float) limit, 12 (int) in.pieces, 13 (int) down.pieces. So a model
// needs a pipeline for each number of pieces that its batches are cut into: at most five for `in` and five for `down`. Every kernel
// has the same bindings:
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
//   ffn_tile_in_<tile>, threadgroups (ceil(ffn / 32), ceil(m / (tokens * together)), 2 pieces) of 32 * together, with the numbers
//     of `in`, where <tile> is <strips | bf16 | rounded>_<together>_<tokens>
//     If ffn_tokens_first, the first two numbers change places, here and for `down`
//   ffn_prepare_f, threadgroups (m) of 1024
//   ffn_tile_down_<tile>, threadgroups (ceil(h / 32), ceil(m / (tokens * together)), pieces), with those of `down`
//   if down.pieces > 1: ffn_join, dispatchThreads (h, m) in threadgroups of (128, 1)
#pragma once
#include "products.h"

struct FfnArgs {
    float factors[3];  // of gate, up and down: 1, or what NVFP4's codes are multiplied with
    int32_t m;
};
enum { FFN_COLUMNS = 128 };  // a piece of a row has a multiple of these
inline int ffn_up(int64_t a, int64_t b) { return int((a + b - 1) / b); }
// Whether the threadgroups of a tile dispatch are counted along the tokens first, then along the rows. So those that read the same
// weights run together, which gains up to 3% where bfloat16 weights do not stay in the cache; the other types would lose as much.
inline bool ffn_tokens_first(int type, int h, int ffn) { return type == BF16 && int64_t(h) * ffn > 1 << 22; }
inline int ffn_piece(int columns, int pieces) { return ffn_up(ffn_up(columns, pieces), FFN_COLUMNS) * FFN_COLUMNS; }

#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstddef>

// How the product of many tokens is cut into tiles
struct FfnCut {
    int tokens, together;  // of a simdgroup, and simdgroups that share decoded weights
    int pieces;            // of a row
};
// All numbers here are by measurement on 80 GPU cores. Simdgroups wait for memory most of the time, and about 1024 of them are at
// work at once: fewer leave cores idle, and a few more leave them idle at the end. `matrices`: 2 for gate and up, whose products
// are one dispatch.
inline FfnCut ffn_cut(int type, int m, int rows, int columns, int matrices, bool small) {
    const auto tiles = [&](int tokens) { return int64_t(ffn_up(rows, 32)) * ffn_up(m, tokens); };
    const auto cut = [&](int tokens, int together, int64_t tiles, int wanted, int widest) {
        int pieces = 1;
        while (pieces < 16 && (tiles * pieces < wanted || ffn_piece(columns, pieces) > widest)) pieces *= 2;
        const int rest = columns % ffn_piece(columns, pieces);
        if (pieces < 16 && rest && rest * 2 <= ffn_piece(columns, pieces)) pieces *= 2;  // the last would have little to do
        return FfnCut{tokens, together, ffn_up(columns, ffn_piece(columns, pieces))};
    };
    if (type == BF16 && (m <= 32 || int64_t(rows) * columns * matrices <= 1 << 26)) {
        // Each simdgroup reads the weights where they lie. Larger matrices do not stay in the cache from one to the next
        const bool few = m <= 16 || tiles(32) * matrices * std::min(ffn_up(columns, FFN_COLUMNS), 16) <= 768;
        FfnCut a = cut(few ? 16 : 32, 1, tiles(few ? 16 : 32) * matrices, m <= 32 ? 2048 : 768, columns);
        const int64_t all = tiles(a.tokens) * matrices * a.pieces;
        if (m > 192 && ffn_piece(columns, a.pieces) > 2048 && all > 1024 && all < 1792) a = cut(a.tokens, 1, all / a.pieces, int(all) + 1, columns);
        return a;
    }
    if (type == BF16) return cut(32, 4, tiles(32), 1024, columns);
    const int tokens = m <= (small ? 128 : 32) ? 16 : 32;
    // Decoding is work to share
    const bool wide = type == Q8_0 && m <= 16 && int64_t(rows) * columns >= 1 << 25;
    const int together = small || m > (matrices == 2 ? 64 : 32) || wide ? 4 : 2;
    // Narrower pieces are faster themselves, but each has sums to write and to add
    const int widest = matrices == 1 ? 4096 : wide ? 512 : small || m <= 32 ? 1024 : m <= 512 ? 2048 : columns;
    return cut(tokens, together, tiles(tokens) * (tokens == 32 ? matrices : 1), m <= 16 && !wide ? 2048 : 1024, widest);
}
struct FfnPlan {
    FfnArgs args;
    int h, ffn;
    bool few, normed;       // normed: of a few tokens, x is normed in a dispatch of its own
    int in_rows, down_rows;  // of a threadgroup for a few tokens
    FfnCut in, down;         // gate and up, and down
    bool tokens_first;       // ffn_tokens_first
};
// Everything but the factors
inline FfnPlan ffn_plan(int type, int m, int h, int ffn, bool norm, bool rounded) {
    FfnPlan a{};
    a.args.m = m, a.h = h, a.ffn = ffn;
    const bool bf16 = type == 30;
    const bool small = int64_t(h) * ffn <= 1 << 22;  // fewer tiles than cores: what a single one takes decides
    a.few = m <= (small ? 8 : type == 100 ? 6 : 7);
    // The norm on the way costs arithmetic for each group of rows again, and a dispatch of its own some microseconds
    a.normed = a.few && norm && m > (small ? (type == 8 ? 8 : 6) : bf16 ? 5 : type == 12 ? 2 : 3);
    a.in_rows = few_rows_of(type, m, ffn);
    a.down_rows = few_rows_of(type, m, h);
    a.in = ffn_cut(type, m, ffn, h, 2, small);
    a.down = ffn_cut(type, m, h, ffn, 1, small);
    a.tokens_first = ffn_tokens_first(type, h, ffn);
    return a;
}
inline size_t ffn_split_bytes(const FfnPlan& a) { return split_bytes(a.args.m, std::max(a.h, a.ffn)); }
// Numbers
inline size_t ffn_parts(const FfnPlan& a) {
    const size_t m = a.args.m, in = a.in.pieces * 2 * m * a.ffn, down = a.down.pieces > 1 ? a.down.pieces * m * a.h : 0;
    return a.few ? 0 : std::max(in, down);
}
#endif
