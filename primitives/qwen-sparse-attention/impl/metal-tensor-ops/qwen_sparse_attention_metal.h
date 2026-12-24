// Qwen's sparse attention on Metal: the arguments of the kernels in qwen_sparse_attention.metal and how to
// dispatch them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// score and score_bf16, dim = 32 * J, J = 1 .. 8: buffers 0 QsaScore, 1 q, 2 keys, 3 visible, 4 scores.
//   m * heads <= QSA_SCORE_FEW: qsa_score_few_<J>, threadgroups (ceil(blocks / 32), m) of 128 threads. Function constant 0
//     (bool) makes it score_bf16.
//   More: qsa_score_many_<J>, threadgroups (ceil(blocks / 32), ceil(m / tokens)) of 32 threads, tokens = max(1, 32 / heads).
//     For score_bf16, qsa_score_many_bf16_<J> with q and keys as bfloat16. qsa_round makes them, four numbers a thread:
//     0 float32 numbers, 1 bfloat16 ones. A cache would keep its keys rounded.
// select: qsa_select, buffers 0 QsaSelect, 1 scores, 2 visible, 3 idx; m threadgroups of 1024 threads.
// attend: fill QsaAttend with qsa_plan, and bind
//     0 QsaAttend, 1 q, 2 k (or k_codes), 3 k_scales, 4 v (or v_codes), 5 v_scales, 6 idx, 7 y,
//     8 scratch float [pieces][m][heads][dim], 9 scratch QsaHead [pieces][m][heads]
//   qsa_scan_<J>_<R>, J = ceil(dim / 32), R = args.rows, threadgroups (pieces, kv_heads * tiles, m) of 32 * QSA_SHARE threads.
//   Function constants: 1 and 2 (int) the types of keys and values, 3 (bool) whether dim is a multiple of 32.
//   Then, if pieces > 1, a barrier and qsa_merge, threadgroups (J, m * heads) of 32 threads.
// Tensors of float32 and caches start on a 16-byte boundary.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

enum { QSA_F32 = 0, QSA_F16 = 1, QSA_Q8_0 = 8, QSA_BF16 = 30 };  // ggml's numbers
#define QSA_PIECES 128  // of a list, at most
#define QSA_SHARE 4     // simdgroups that share a piece

struct QsaScore {
    int m, blocks, ratio, heads;
    int tokens;  // of a tile of qsa_score_many
};
struct QsaSelect {
    int m, blocks, ratio, k, fill;
};
struct QsaAttend {
    int m, heads, kv_heads, dim, k;
    float scale;
    int rows, tiles;    // query heads of a threadgroup, and how many threadgroups share a head of the cache
    int piece, pieces;  // places of the list in a piece
};
struct QsaHead {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};

#ifndef __METAL_VERSION__
#define QSA_SCORE_FEW 16  // index queries, all heads of all tokens, up to which qsa_score_few is faster
#define QSA_LEAST 64      // places in a piece
#define QSA_GROUPS 640    // threadgroups wanted at a time, for 80 GPU cores
inline int qsa_divide_up(int a, int b) { return (a + b - 1) / b; }
// rows, tiles, piece and pieces, from the other fields.
inline void qsa_plan(QsaAttend& a) {
    const int group = a.heads / a.kv_heads;
    a.rows = group <= 1 ? 1 : group <= 2 ? 2 : group <= 4 || a.dim > 224 ? 4 : 8;  // 8 of 256 channels would not fit into threadgroup memory
    a.tiles = qsa_divide_up(group, a.rows);
    const int side_by_side = qsa_divide_up(QSA_GROUPS, a.m * a.kv_heads * a.tiles);
    a.pieces = qsa_divide_up(a.k, QSA_LEAST);
    if (a.pieces > side_by_side) a.pieces = side_by_side;
    if (a.pieces > QSA_PIECES) a.pieces = QSA_PIECES;
    a.piece = qsa_divide_up(qsa_divide_up(a.k, a.pieces), 32) * 32;
    a.pieces = qsa_divide_up(a.k, a.piece);
}
#endif
