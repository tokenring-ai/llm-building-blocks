// A float32, float16 or bfloat16 matrix times float32 activations on Metal: the arguments of the kernels in
// dense_matmul.metal and how to dispatch them. Both the kernels and the host include this file. Formulas and byte layouts:
// ../../SPEC.md.
//
// The matrix is read as it lies in the checkpoint; W and x start on a 16-byte boundary, rows may have any length.
// Fill DmArgs with dm_plan, and bind
//     0 DmArgs, 1 W, 2 x, 3 y [m][n], and scratch: 4 bfloat or half [digits][m][k], if `digits` is not 0, 5 float [pieces][m][n],
//     if `pieces` is more than 1, 6 float [m][dm_scales(k)] if DM_HALVES.
//   DM_ROWS: for each 8 tokens and for the rest dm_rows_<f32 | f16 | bf16>_<1 to 8 tokens>, with 2 and 3 bound at the first token,
//     threadgroups (ceil(n / 4) for f32, ceil(n / 8) for the others) of 128 threads. No barrier between them. Function
//     constant 0 (int) is the number of bfloat16 to round an activation to, 0 for mul.
//   DM_HALVES: dm_split_halves, threadgroups (ceil(k / (4 * DM_SUM)), m) of 128 threads; DM_TILES, if `digits` is not 0: dm_split,
//     dispatchThreads (k, m); and a barrier. Then dm_halves_<f16 | bf16>_<tokens>, dm_rounded_<digits> or, without digits,
//     dm_tile_<f32 | bf16>, threadgroups (ceil(n / 32), ceil(m / tokens), pieces) of 32 threads, with scratch 5 at index 3 if there
//     is more than one piece; then a barrier and dm_add, dispatchThreads (m * n).
#pragma once
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstdint>
typedef uint32_t uint;
#endif

struct DmArgs {
    int m, n, k;
    int way;            // DM_ROWS: dm_rows takes them. DM_HALVES: an activation is split into two float16. Else DM_TILES
    int digits;         // numbers an activation is split into, bfloat16 if not DM_HALVES; 0: it stays a float32
    int tokens;         // of a tile
    int piece, pieces;  // columns of a piece, and pieces of a row
};
static_assert(sizeof(DmArgs) == 32, "with more than 32 bytes a small matrix takes 0.3 microseconds longer");

#define DM_SUM 128        // columns after which a new sum begins: one sum over thousands is not accurate enough
#define DM_SUM_FLOAT 64  // the same with float32 activations; a divisor of DM_SUM

inline int dm_scales(int k) { return (k + DM_SUM - 1) / DM_SUM; }

#ifndef __METAL_VERSION__
enum { DM_TILES, DM_ROWS, DM_HALVES };
#define DM_FEW 8        // the most tokens that dm_rows takes
#define DM_FLIGHT 1024  // simdgroups wanted, for 80 GPU cores: fewer leave cores waiting for memory
#define DM_PIECES 16    // at most
enum { DM_F32 = 0, DM_F16 = 1, DM_BF16 = 30 };  // ggml's numbers
// Everything but m, n and k. `rounded`: 0 for mul, 1 for mul_bf16, 2 for mul_bf16x2.
inline void dm_plan(DmArgs& a, int type, int rounded) {
    const auto up = [](int x, int y) { return x / y + (x % y != 0); };
    // The better the tiles, the sooner they are ahead: with bfloat16, with large matrices, and most with activations rounded to it.
    const int64_t size = int64_t(a.n) * a.k;
    bool few;
    if (type == DM_F32) few = a.m <= DM_FEW;
    else if (type == DM_F16) few = a.m <= (size < 6000000 ? DM_FEW : size < 1 << 24 ? 7 : size < 1 << 25 ? 5 : 7);
    else few = a.m <= (rounded ? (size < 1 << 20 ? 4 : 1) : size < 1 << 23 ? 6 : 4);
    // Two products of float16 take less time than one of float32, but have more to read.
    const bool whole = type == DM_F32 || (type == DM_BF16 && (a.m <= 16 ? size < 1 << 24 : a.m <= 32 && size < 1 << 22));
    const bool halves = !few && !rounded && !whole;
    a.way = few ? DM_ROWS : halves ? DM_HALVES : DM_TILES;
    a.digits = few ? 0 : halves ? 2 : rounded;
    a.tokens = halves ? (a.m <= 16 || size < (a.m <= 32 ? 1 << 24 : 1 << 20) ? 16 : 32) : a.digits ? 32 : 16;
    a.pieces = 1;
    const int64_t tiles = int64_t(up(a.n, 32)) * up(a.m, a.tokens), wanted = a.digits || type == DM_F32 ? DM_FLIGHT : 2 * DM_FLIGHT;
    while (!few && a.pieces < DM_PIECES && a.pieces * 2 <= up(a.k, DM_SUM) && tiles * a.pieces < wanted) a.pieces *= 2;
    // A few more simdgroups than fit at a time, each with much to do, would leave most cores idle at the end.
    if (halves && a.m > 192 && a.k / a.pieces > 2048 && tiles * a.pieces > DM_FLIGHT && tiles * a.pieces < DM_FLIGHT * 7 / 4) a.pieces *= 2;
    a.piece = up(up(a.k, a.pieces), DM_SUM) * DM_SUM;
    a.pieces = few ? 1 : up(a.k, a.piece);
}
#endif
