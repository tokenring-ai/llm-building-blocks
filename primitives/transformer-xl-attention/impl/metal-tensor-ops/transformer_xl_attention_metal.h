// Attention with Transformer-XL's relative positions on Metal: the arguments of the kernels in transformer_xl_attention.metal and how
// to dispatch them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// Fill TxArgs with tx_plan, which cuts the keys into pieces, and bind
//   0 TxArgs, 1 q, 2 k, 3 v, 4 pos, 5 u, 6 v_bias, 7 y, 8 scratch float [2][n][heads][dim], and only if args.pieces > 1:
//   9 scratch float [pieces][n][heads][dim], 10 scratch TxHead [pieces][n][heads].
// Then, with a barrier before 2. and 3. (a serial encoder has them):
//   1. tx_queries, dispatchThreads(heads * dim, n)
//   2. tx_tile_<J>, J = ceil(dim / 32), threadgroups (pieces, ceil(n / TX_TILE), heads) of 32 threads. Function constant 0: dim.
//   3. if args.pieces > 1: tx_merge, dispatchThreads(dim, heads, n) in threadgroups of (dim, 1, 1).
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define TX_TILE 16  // queries of a threadgroup

struct TxArgs {
    int n, valid, heads, dim;
    float scale;
    int piece, pieces;  // keys in a piece, a multiple of 32
};
struct TxHead {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};

#ifndef __METAL_VERSION__
#define TX_TILES 1280  // threadgroups wanted at a time, for 80 GPU cores
inline int tx_divide_up(int a, int b) { return (a + b - 1) / b; }
// piece and pieces, from n, valid and heads.
inline void tx_plan(TxArgs& a) {
    const int keys = a.valid > 0 ? a.valid : 1;
    const int wanted = tx_divide_up(TX_TILES, tx_divide_up(keys, TX_TILE) * a.heads);
    a.pieces = tx_divide_up(keys, 64);
    if (a.pieces > wanted) a.pieces = wanted;
    a.piece = tx_divide_up(tx_divide_up(keys, a.pieces), 32) * 32;
    a.pieces = tx_divide_up(keys, a.piece);
}
#endif
