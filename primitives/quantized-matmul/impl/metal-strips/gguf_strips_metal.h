// A GGUF matrix in strips of 16 rows times float32 activations on Metal: the arguments of the kernels in gguf_strips.metal and
// how to dispatch them. Both the kernels and the host include this file. Formulas: ../../SPEC.md.
//
// `pack_gguf` in gguf_strips.h writes the strips once, on the CPU. x must be finite.
// Fill GsArgs with gs_plan and set the function constants from GsFormat: 0 (int) bits, 1 (int) code, 2 (bool) is_signed,
// 3 (int) scale, 4 (int) offset, 5 (bool) two_parts, 6 (int) step, 7 (int) sums, 8 (bool) whether the operation is mul_f16,
// 9 (bool) large_apart. Bind
//     0 GsArgs, 1 the strips, 2 x, 3 y [m][n], and scratch: 4 half [digits][m][k] and behind them float [m][k / sums],
//     5 GsToken [m] and behind them uint [m][GS_MASKS(k)], 6 float [pieces][m][n]
// Up to GS_FEW tokens, for mul only (`few`):
//   gs_few_<m>_<rows>, threadgroups (ceil(n / rows)) of 128 threads. No scratch.
// Else, with a barrier after each:
//   gs_peak, threadgroups (m) of 1024 threads.
//   gs_prepare, threadgroups (ceil(k / 128), m) of 32 threads.
//   gs_tile_<together>_<tokens>, threadgroups (ceil(n / 32), ceil(m / (tokens * together)), pieces) of 32 * together.
//   With more than one piece bind 6 in place of 3 for that one; then gs_add, dispatchThreads (m * n).
#pragma once
#include "strip_codes.h"

struct GsArgs {
    MatrixAt w;
    int32_t m, n, k;
    int32_t few, digits;     // whether gs_few takes the tokens; float16 numbers an activation is split into
    int32_t rows;            // of a threadgroup of gs_few
    int32_t tokens;          // of a tile
    int32_t together;        // simdgroups that share decoded weights
    int32_t piece, pieces;   // columns of a piece, a multiple of GS_COLUMNS, and pieces of a row
};

struct GsToken {
    int32_t exponent;  // of the power of two that its activations are divided by
    float large;       // activations of this size and more are multiplied apart, in float32; 0 if there are none
};

#define GS_MASKS(k) (((k) + 127) / 128)  // each has a bit for every 16 columns: whether there are such activations

#define GS_COLUMNS 128  // of a tile at most, the number that is decoded at a time

#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstddef>

#include "gguf_strips.h"

struct GsFormat {
    int32_t bits, code, scale, offset, step, sums;  // step: columns of a product; sums: columns of a sum of activations, or 0
    bool is_signed, two_parts;
    bool large_apart;  // whether to look for activations so large that the others would lose digits
};
inline GsFormat gs_format(int type, bool rounded) {
    using namespace gguf_strips;
    const Format f = format_of(type);
    GsFormat g{};
    g.bits = f.bits;
    g.code = type == IQ4_NL || type == IQ4_XS ? CODE_IQ4 : CODE_INTEGER;
    g.is_signed = type == Q8_0;
    switch (f.scale_bits) {
        case 4: g.scale = SCALE_U4; break;
        case 6: g.scale = f.offset_bits ? SCALE_U6 : SCALE_S6; break;
        case 8: g.scale = SCALE_I8; break;
        default: g.scale = SCALE_F16;
    }
    if (f.offset_bits) g.offset = f.two_parts ? OFFSET_MINIMA : OFFSET_BIASES;
    else g.offset = g.is_signed || g.code == CODE_IQ4 ? OFFSET_NONE : OFFSET_CONSTANT;
    g.two_parts = f.two_parts;
    // A small scale times a code is a whole number up to 2048, which float16 holds, but for two of the formats
    const bool folded = f.two_parts && type != Q6_K && type != IQ4_XS;
    g.step = rounded || folded ? GS_COLUMNS : f.group;
    g.sums = !rounded && f.offset_bits ? f.group : 0;
    g.large_apart = !rounded;
    return g;
}

#define GS_FEW 8        // tokens up to which gs_few is faster
#define GS_FLIGHT 1024  // simdgroups wanted, for 80 GPU cores: fewer leave cores waiting for memory
#define GS_PIECES 16    // at most
inline GsArgs gs_plan(int type, int m, int n, int k, bool rounded) {
    using namespace gguf_strips;
    const auto up = [](int x, int y) { return x / y + (x % y != 0); };
    const Format f = format_of(type);
    const Strips s(f, n, k);
    GsArgs a{};
    a.w = {s.scales, s.offsets, s.large, s.large_offsets, s.codes, s.bytes, f.group, k / f.group, s.steps,
           type == Q4_0 ? 8 : type == Q5_0 ? 16 : type == Q3_K ? 4 : type == Q6_K ? 32 : 0};
    a.m = m, a.n = n, a.k = k;
    a.few = !rounded && m <= GS_FEW;
    a.digits = rounded ? 1 : 2;
    a.tokens = m <= 16 ? 16 : 32;
    a.together = m <= 32 ? 1 : m <= 64 ? 2 : 4;
    // Threadgroups of 8 rows are spread more evenly, those of 16 read less memory twice
    a.rows = m <= 2 && n > 4096 && (f.bits == 8 || s.bytes > size_t(64) << 20) ? 16 : 8;
    a.pieces = 1;
    const int64_t tiles = int64_t(up(n, 32)) * up(m, a.tokens);
    while (a.pieces < GS_PIECES && a.pieces * 2 <= up(k, 2 * GS_COLUMNS) && tiles * a.pieces < GS_FLIGHT) a.pieces *= 2;
    a.piece = up(up(k, a.pieces), GS_COLUMNS) * GS_COLUMNS;
    a.pieces = up(k, a.piece);
    return a;
}
#endif
