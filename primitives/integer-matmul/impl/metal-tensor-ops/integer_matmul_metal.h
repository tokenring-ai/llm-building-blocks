// A matrix of grouped integers (AWQ, GPTQ, compressed-tensors, MLX) times float32 activations on Metal: the arguments of the
// kernels in integer_matmul.metal and how to dispatch them. Both the kernels and the host include this file. Formulas:
// ../../SPEC.md.
//
// The products read packed rows: `pack` in integer_rows.h writes them once, on the CPU. x must be finite.
// Fill IgArgs with ig_plan. Bind
//     0 IgArgs, 1 codes, 2 scales, 3 offsets (for IG_MUL_A8 the sums), 4 order: the sections of the packed rows; 5 x, 6 y [m][n],
//     and scratch: 7 the activations as they are multiplied, ig_value_bytes for each of [m][k], 8 float2 [m], 9 float [pieces][m][n],
//     10 float [m][k / 32]
// Function constants: 0 (int) bits, 1 (int) scale_type, 2 (int) what is added (IgOffset), 3 (bool) whether codes are signed,
//     4 (int) the operation, 5 (bool) whether there is an order, 6 (int) `act` of mul_a8.
// With a barrier after each:
//   IG_MUL_F16 and IG_MUL_A8: ig_peak, threadgroups (m) of 1024 threads.
//   IG_MUL with biases, unless `few`: ig_sums, threadgroups (ceil(k / 128), m) of 32 threads.
//   All but IG_MUL with `few` and no order: ig_prepare, dispatchThreads (k / 4, m).
//   IG_MUL with `few`: ig_rows_<m>, threadgroups (ceil(n / 8)) of 128 threads; with an order bind 7 in place of 5.
//   Else ig_tile_<together> or for IG_MUL_F16 ig_tile_f16_<together>, threadgroups (ceil(n / 32), ceil(m / (32 * together)), pieces) of
//     32 * together threads; or for IG_MUL_A8 ig_bytes, threadgroups (ceil(n / 32), ceil(m / 32), pieces) of 32 threads.
//   With more than one piece bind 9 in place of 6 for these; then ig_add, dispatchThreads (m * n).
#pragma once
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstdint>
typedef uint32_t uint;
#endif

enum IgOperation { IG_MUL, IG_MUL_F16, IG_MUL_A8 };
enum IgOffset { IG_NONE, IG_MIDDLE, IG_ZEROS, IG_BIASES };  // nothing; -s * 2^(bits - 1); -s * (z + zero_add); a bias

struct IgArgs {
    int m, n, k;
    int group, groups;          // columns of a group, and groups of a row
    int row_words, zero_words;  // 32-bit words of a row of codes, and of a row of zero points
    int zero_add;               // 1 for GPTQ, whose zero points are stored one too small
    int few, digits;            // whether ig_rows takes the tokens; bfloat16 numbers an activation is split into, or 0
    int step;                   // columns of a product: they have one scale
    int together;               // simdgroups that share unpacked weights
    int piece, pieces;          // columns of a piece, a multiple of IG_COLUMNS, and pieces of a row
    float x_scale, x_zero;      // mul_a8 with static scales
};

#define IG_COLUMNS 128  // that are unpacked at a time
#define IG_DIGITS 3     // bfloat16 numbers that hold a float32

#ifndef __METAL_VERSION__
#define IG_FEW 8        // tokens up to which ig_rows is faster
#define IG_FLIGHT 1024  // simdgroups wanted, for 80 GPU cores: fewer leave cores waiting for memory
#define IG_PIECES 16    // at most
// few to pieces, from the other fields.
inline void ig_plan(IgArgs& a, IgOperation op) {
    const auto up = [](int x, int y) { return x / y + (x % y != 0); };
    a.few = op == IG_MUL && a.m <= IG_FEW;
    a.digits = op == IG_MUL && !a.few ? IG_DIGITS : 0;
    a.step = a.group % 128 == 0 ? 128 : a.group % 64 == 0 ? 64 : 32;
    a.together = op == IG_MUL_A8 || a.few || a.m <= 32 ? 1 : a.m <= 64 ? 2 : 4;
    a.pieces = 1;
    const int64_t tiles = int64_t(up(a.n, 32)) * up(a.m, 32);
    while (!a.few && a.pieces < IG_PIECES && a.pieces * 2 <= up(a.k, 2 * IG_COLUMNS) && tiles * a.pieces < IG_FLIGHT) a.pieces *= 2;
    a.piece = up(up(a.k, a.pieces), IG_COLUMNS) * IG_COLUMNS;
    a.pieces = a.few ? 1 : up(a.k, a.piece);
}
inline int ig_value_bytes(const IgArgs& a, IgOperation op) { return op == IG_MUL_A8 ? 1 : op == IG_MUL_F16 ? 2 : a.digits ? 2 * a.digits : 4; }
#endif
