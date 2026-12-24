// An EXL3 matrix times float32 activations on Metal: the arguments of the kernels in exl3_matmul.metal and how to
// dispatch them. Both the kernels and the host include this file. Formulas and tensors: ../../SPEC.md.
//
// Function constants: 0 (int) twice the bits of a weight, 1 (bool) whether this is mul_f16.
// mul and mul_f16: fill Exl3Args with exl3_plan, and bind
//     0 Exl3Args, 1 tiles (of rows_first), 2 suh, 3 svh, 4 x, 5 y,
//     6 scratch [m][k], float32 or for mul_f16 float16; not for a few tokens, 7 scratch float [pieces][m][n]
//   m <= EXL3_FEW: exl3_few_<tokens>, threadgroups (pieces, n / 128, ceil(m / tokens)) of 256 threads.
//   More: exl3_before, threadgroups (k / 128, m) of 32 threads, a barrier, and exl3_many_<groups>_<tokens> or for mul_f16
//     exl3_many_f16_<groups>_<tokens>, threadgroups (pieces, n / 32, ceil(m / (tokens * groups))) of 32 * groups threads.
//   Then a barrier and exl3_after, threadgroups (n / 128, m) of 32 threads.
// decode: exl3_decode, buffers 0 Exl3Args, 1 trellis, 5 r; threadgroups (n / 16, k / 16) of 32 threads.
// rows_first: exl3_rows_first, buffers 0 Exl3Args, 1 trellis, 5 tiles; dispatchThreads (2 bits, n / 16, k / 16).
// x and the tiles start on a 16-byte boundary.
#pragma once
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstdint>
typedef uint32_t uint;
#endif

struct Exl3Args {
    int m, n, k;
    int tokens, groups;  // tokens of a simdgroup, and simdgroups that share decoded weights
    int piece, pieces;   // inputs in a piece, a multiple of 128, and pieces of a row
};
#define EXL3_BLOCK 128  // of a Hadamard matrix

#ifndef __METAL_VERSION__
#define EXL3_FEW 4          // tokens up to which exl3_few is faster
#define EXL3_FLIGHT 2560    // simdgroups wanted, for 80 GPU cores: enough that all cores end at about the same time
#define EXL3_PIECES 64      // at most
// tokens, groups, piece and pieces, from the other fields.
inline void exl3_plan(Exl3Args& a) {
    const auto up = [](int x, int y) { return (x + y - 1) / y; };
    const bool few = a.m <= EXL3_FEW;
    a.tokens = few ? (a.m <= 2 ? a.m : 4) : a.m <= 16 ? 16 : 32;
    a.groups = few || a.m <= 32 ? 1 : a.m <= 64 ? 2 : 4;
    const int64_t simdgroups = int64_t(a.n) / (few ? 16 : 32) * up(a.m, a.tokens);  // of a piece
    a.pieces = int(std::min<int64_t>((EXL3_FLIGHT + simdgroups - 1) / simdgroups, std::min(up(a.k, few ? 128 : 256), EXL3_PIECES)));
    a.piece = up(up(a.k, a.pieces), EXL3_BLOCK) * EXL3_BLOCK;
    a.pieces = up(a.k, a.piece);
}
#endif
