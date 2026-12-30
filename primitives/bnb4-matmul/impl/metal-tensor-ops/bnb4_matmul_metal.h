// A matrix in bitsandbytes' 4-bit types (NF4, FP4) times float32 activations on Metal: the arguments of the kernels in
// bnb4_matmul.metal and how to dispatch them. Both the kernels and the host include this file. Formulas: ../../SPEC.md.
//
// The kernels read the checkpoint's bytes as they are. x must be finite.
// Fill BnArgs with bn_plan. Bind
//     0 BnArgs, 1 W, 2 absmax, 3 code, 4 x, 5 y [m][n],
//     and scratch: 6 the activations as they are multiplied, bn_value_bytes for each of [m][k], 7 float [m], 8 float [pieces][m][n]
// Function constant 0 (bool): whether the operation is mul_f16.
// With a barrier after each:
//   mul_f16: bn_peak, threadgroups (m) of 1024 threads.
//   mul_f16, and mul unless `few`: bn_prepare, dispatchThreads (k / 4, m).
//   mul with `few`: bn_rows_<m>, threadgroups (ceil(n / 8)) of 128 threads.
//   Else bn_tile_<together> or for mul_f16 bn_tile_f16_<together>, threadgroups (ceil(n / 32), ceil(m / (32 * together)), pieces) of
//     32 * together threads. With more than one piece bind 8 in place of 5; then bn_add, dispatchThreads (m * n).
#pragma once
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstdint>
#endif

struct BnArgs {
    int m, n, k;
    int block, blocks;  // columns of a block, and blocks of a row
    int few;            // whether bn_rows takes the tokens
    int step;           // columns of a product: they have one scale
    int together;       // simdgroups that share unpacked weights
    int piece, pieces;  // columns of a piece, a multiple of BN_COLUMNS, and pieces of a row
};

#define BN_COLUMNS 128  // that are unpacked at a time
#define BN_DIGITS 3     // bfloat16 numbers that hold a float32

#ifndef __METAL_VERSION__
#define BN_FEW 12  // tokens up to which bn_rows is faster
// blocks to pieces, from the other fields.
inline void bn_plan(BnArgs& a, bool f16) {
    const auto up = [](int x, int y) { return x / y + (x % y != 0); };
    a.blocks = a.k / a.block;
    a.few = !f16 && a.m <= BN_FEW;
    a.step = std::min(a.block, BN_COLUMNS);
    a.together = a.few || a.m <= 32 ? 1 : a.m <= 64 ? 2 : 4;
    a.pieces = 1;
    // Fewer simdgroups than `wanted` leave some of 80 GPU cores waiting for memory.
    const int64_t tiles = int64_t(up(a.n, 32)) * up(a.m, 32), wanted = f16 ? 2048 : 4096;
    while (!a.few && a.pieces < (f16 ? 8 : 32) && a.pieces * 2 <= up(a.k, 2 * BN_COLUMNS) && tiles * a.pieces < wanted) a.pieces *= 2;
    a.piece = up(up(a.k, a.pieces), BN_COLUMNS) * BN_COLUMNS;
    a.pieces = a.few ? 1 : up(a.k, a.piece);
}
inline int bn_value_bytes(bool f16) { return f16 ? 2 : 2 * BN_DIGITS; }
#endif
