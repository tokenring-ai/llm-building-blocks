// Attention over a window and compressed blocks on Metal: the arguments of the kernels in compressed_attention.metal
// and how to dispatch them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// pool: csa_pool, buffers 0 CsaPool, 1 v, 2 g, 3 norm, 4 turn, 5 c; `blocks` threadgroups of CSA_POOL_THREADS threads.
// candidates: buffers 0 CsaCandidates, 1 scores, 2 visible, 3 scratch uint [m][groups], 4 scratch uchar [m][groups], 5 mask.
//   csa_groups, threads (groups, m); csa_choose, m threadgroups of 1024 threads; csa_mask, threads (ceil(n / 16), m); with barriers.
// score_bf16: csa_round, buffers 0 q, 1 q as bfloat16, four numbers a thread; a barrier; csa_score, buffers 0 CsaScore, 1 q as
//   bfloat16, 2 w, 3 keys, 4 visible, 5 scores; threadgroups (ceil(n / CSA_KEYS), ceil(m / (tokens * tiles))) of 32 threads.
// attend: fill piece and pieces with csa_plan, and bind
//     0 CsaAttend, 1 q, 2 sink, 3 kv (or kv_codes), 4 kv_scales, 5 ckv (or ckv_codes), 6 ckv_scales, 7 span, 8 picks, 9 count,
//     10 turn, 11 y, 12 scratch float [pieces][m][heads][dim], 13 scratch CsaHead [pieces][m][heads]
//   csa_attend_<J>, J = ceil(dim / 32), threadgroups (pieces, ceil(heads / CSA_HEADS), m) of 256 threads; a barrier;
//   csa_combine, threadgroups (J, heads, m) of 32 threads.
//   Function constants: 0 (int) the type of the rows, 1 (bool) whether dim is a multiple of 32.
// attend_bf16: the same with pieces = max(1, parts), walk = (parts == 0), and 14 scratch ushort [m][heads][32 * J], which
//   csa_round_queries fills first, threads (32 * J, m * heads). csa_attend_bf16_<J> has 32 * csa_simdgroups(J) threads.
// Tensors of float32 and caches start on a 16-byte boundary.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

enum { CSA_F32 = 0, CSA_F16 = 1, CSA_Q8_0 = 8, CSA_BF16 = 30 };  // ggml's numbers
#define CSA_PIECES 96  // of a token's rows, at most
#define CSA_KEYS 32    // of a threadgroup of csa_score
#define CSA_POOL_THREADS 512  // of a threadgroup of csa_pool: a quarter of the columns it can take
struct CsaPool {
    int blocks, ratio, dim, overlap, before, rot;
    float eps;
};
struct CsaCandidates {
    int m, n, top, size;
    int groups;  // ceil(n / size)
};
struct CsaScore {
    int m, n, heads, dim;
    float scale;
    int tokens;  // of a tile of queries
    int tiles;   // of queries in a threadgroup
};
struct CsaAttend {
    int m, heads, dim, cap, window, k, rot;
    float scale;
    int piece, pieces;  // rows in a piece
    int walk;           // attend_bf16: whether the running maximum starts at the sink
};
struct CsaHead {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};
#define CSA_HEADS 16  // of a threadgroup of csa_attend
#ifndef __METAL_VERSION__
#define CSA_LEAST 16     // rows in a piece
#define CSA_GROUPS 1024  // threadgroups wanted at a time, for 80 GPU cores
inline int csa_divide_up(int a, int b) { return (a + b - 1) / b; }
// piece and pieces, from the other fields.
inline void csa_plan(CsaAttend& a) {
    const int rows = a.window + a.k, side_by_side = csa_divide_up(CSA_GROUPS, a.m * csa_divide_up(a.heads, CSA_HEADS));
    a.pieces = csa_divide_up(rows, CSA_LEAST);
    if (a.pieces > side_by_side) a.pieces = side_by_side;
    if (a.pieces > CSA_PIECES) a.pieces = CSA_PIECES;
    a.piece = csa_divide_up(csa_divide_up(rows, a.pieces), 8) * 8;
    a.pieces = csa_divide_up(rows, a.piece);
}
// Simdgroups in a threadgroup of csa_attend_bf16_<J>: each has a multiple of 16 columns.
inline int csa_simdgroups(int j) { return j % 2 ? 2 : j % 4 ? 4 : 8; }
#endif
