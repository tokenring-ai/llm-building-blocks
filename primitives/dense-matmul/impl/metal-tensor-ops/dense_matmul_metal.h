// A float32, float16 or bfloat16 matrix times float32 activations on Metal: the arguments of the kernels in
// dense_matmul.metal and how to dispatch them. Both the kernels and the host include this file. Formulas and byte layouts:
// ../../SPEC.md.
//
// The matrix is read as it lies in the checkpoint; W and x start on a 16-byte boundary, rows may have any length.
// Fill DmArgs with dm_plan, and bind
//     0 DmArgs, 1 W, 2 x, 3 y [m][n], and scratch: 4 bfloat [digits][m][k], if `digits` is not 0, 5 float [pieces][m][n], if
//     `pieces` is more than 1.
//   `few`: for each 8 tokens and for the rest dm_rows_<f32 | f16 | bf16>_<1 to 8 tokens>, with 2 and 3 bound at the first token,
//     threadgroups (ceil(n / 4) for f32, ceil(n / 8) for the others) of 128 threads. No barrier between them. Function
//     constant 0 (int) is the number of bfloat16 to round an activation to, 0 for mul.
//   Else, if `digits` is not 0: dm_split, dispatchThreads (k, m), and a barrier. Then
//     dm_tile_<f32 | f16 | bf16>_<digits>, threadgroups (ceil(n / 32), ceil(m / tokens), pieces) of 32 threads, with scratch 5 at index
//     3 if there is more than one piece; then a barrier and dm_add, dispatchThreads (m * n).
#pragma once
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstdint>
typedef uint32_t uint;
#endif

struct DmArgs {
    int m, n, k;
    int few;            // whether dm_rows takes them
    int digits;         // bfloat16 numbers an activation is split into; 0: it stays a float32
    int tokens;         // of a tile
    int piece, pieces;  // columns of a piece, and pieces of a row
};

#define DM_SUM 128        // columns after which a new sum begins: one sum over thousands is not accurate enough
#define DM_SUM_FLOAT 64  // the same with float32 activations; a divisor of DM_SUM

#ifndef __METAL_VERSION__
#define DM_FEW 8        // the most tokens that dm_rows takes
#define DM_FLIGHT 1024  // simdgroups wanted, for 80 GPU cores: fewer leave cores waiting for memory
#define DM_PIECES 16    // at most
enum { DM_F32 = 0, DM_F16 = 1, DM_BF16 = 30 };  // ggml's numbers
// Everything but m, n and k. `rounded`: 0 for mul, 1 for mul_bf16, 2 for mul_bf16x2.
inline void dm_plan(DmArgs& a, int type, int rounded) {
    const auto up = [](int x, int y) { return x / y + (x % y != 0); };
    // The better the tiles, the sooner they are ahead: with bfloat16, with large matrices, and most with activations rounded to it.
    const int64_t size = int64_t(a.n) * a.k;
    a.few = a.m <= (type != DM_BF16 ? DM_FEW : rounded ? (size < 1 << 20 ? 4 : 1) : size < 1 << 23 ? 6 : 4);
    // Three bfloat16 hold a float32. Three such products take less time than one of float32, but have more to read.
    a.digits = a.few || type == DM_F32 ? 0 : rounded ? rounded : type == DM_F16 || a.m > 32 ? 3 : 0;
    a.tokens = a.digits ? 32 : 16;
    a.pieces = 1;
    const int64_t tiles = int64_t(up(a.n, 32)) * up(a.m, a.tokens), wanted = a.digits || type == DM_F32 ? DM_FLIGHT : 2 * DM_FLIGHT;
    while (!a.few && a.pieces < DM_PIECES && a.pieces * 2 <= up(a.k, DM_SUM) && tiles * a.pieces < wanted) a.pieces *= 2;
    a.piece = up(up(a.k, a.pieces), DM_SUM) * DM_SUM;
    a.pieces = a.few ? 1 : up(a.k, a.piece);
}
#endif
