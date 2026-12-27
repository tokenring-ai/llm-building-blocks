// The row of a BF16 matrix with the largest product, on Metal. Formulas: ../../SPEC.md, `argmax_f32`. Both the kernels and the host
// include this file.
//
// The matrix is rearranged in place, once: the byte with a weight's sign, exponent and first 2 bits of the mantissa goes apart from the
// byte with the rest. The first bytes give every row an upper bound; the others are read only for the rows that can still win.
//
// It pays for up to 3 tokens if the winners stand out: 60 to 70% of the time of a full product (248,320 x 2,048) on an M5 Ultra. For 8 the
// full product on the tensor units is faster.
//
// Layout: tiles of 64 rows (the last may have fewer), each as many bytes as the same rows had before:
//     high [rows][k]   sign 1 bit, exponent code 5 bits, the mantissa's upper 2 bits
//     low  [rows][k]   escape 3 bits, the mantissa's lower 5 bits
// The exponent is base + code - 1, `base` being the tile's. Code 0 is a weight 2^1 to 2^7 below the others: its exponent is
// base - escape; or, with escape 0, it is a zero. So a tile holds exponents up to 37 apart. Nothing is rounded.
//
// All functions take HeadArgs at 0 and the buffers below, in threadgroups of 256. On a serial encoder, or with a barrier after each step:
// Once for a matrix, tiles = ceil(n / 64):
//     head_base      threadgroups (tiles)     state[0].count must be 0 before and is 1 after if the matrix cannot be packed: then stop
//     head_pack      threadgroups (at most HEAD_PACKERS, or tiles if fewer)
//     head_rows      threadgroups (count)     rows list[..] as float32 to y [count][k], for a model's embeddings
// For each call, at most HEAD_TOKENS tokens, m of them from token `first` on:
//     head_norm      threadgroups (m)
//     head_estimate_<m>  threadgroups (blocks), `blocks` = min(1024, ceil(n / 16)) for m = 1, min(1024, ceil(n / 8)) for more
//     head_bar       threadgroups (m)
//     head_filter    threadgroups (ceil(n / 256), m)
//     head_refine    threadgroups (HEAD_REFINERS, m)
//     head_finish    threadgroups (m)
// Limits: k a multiple of 128.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define HEAD_TOKENS 8
#define HEAD_BLOCKS 1024
#define HEAD_REFINERS 256
#define HEAD_PACKERS 64

struct HeadArgs {
    uint n, k, first, blocks;
};

struct HeadToken {
    float norm, bar;
    uint row;  // whose product is the bar
#ifdef __METAL_VERSION__
    atomic_uint count;  // of the rows to refine
#else
    uint count;
#endif
};

enum {
    HEAD_ARGS,
    HEAD_W,       // the matrix, 16-byte aligned
    HEAD_X,       // float [tokens][k], 16-byte aligned
    HEAD_BASE,    // uchar [tiles]: kept beside the matrix
    HEAD_REST,    // float [n]: kept beside the matrix
    HEAD_ROW,     // uint [tokens]: the result
    // Scratch
    HEAD_STATE,   // HeadToken [HEAD_TOKENS]
    HEAD_Y,       // float [HEAD_TOKENS][n]
    HEAD_LIST,    // uint [HEAD_TOKENS][n]
    HEAD_VALUES,  // float [HEAD_TOKENS][HEAD_BLOCKS]
    HEAD_ROWS,    // uint [HEAD_TOKENS][HEAD_BLOCKS]
    HEAD_COPY,    // for head_pack: [HEAD_PACKERS, or tiles if fewer][64][k][2] bytes
    HEAD_BUFFERS
};
