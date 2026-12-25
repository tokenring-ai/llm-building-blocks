// Attention of a vision encoder on Metal: the arguments of the kernels in encoder_attention.metal and how to dispatch them. Both the
// kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// rotate: ea_rotate, buffers 0 EaRotation, 1 x, 2 pos, 3 freq; threads (ceil(dim / 2 / P), n), where P is the pairs of a thread:
//   4 if H is a multiple of 4, else 1. H: the pairs of a section, dim / (2 sections); if adjacent, those of the head, dim / 2.
//   Function constants: 0 heads, 1 dim / 2, 2 H, 3 adjacent.
//
// attend: fill EaAttend with ea_plan, which cuts what a row sees into pieces, and bind
//   0 EaAttend, 1 q, 2 k, 3 v, 4 begin, 5 end (4 and 5 only if args.ranges), 6 y,
//   7 scratch float [pieces][n][heads][dim], 8 scratch EaHead [pieces][n][heads] (both only if args.pieces > 1).
//   1. ea_tile_<J>, J = ceil(dim / 32), threadgroups (pieces, ceil(n / EA_TILE), heads) of 32 threads. Function constant 4: dim.
//   2. if args.pieces > 1, behind a barrier (a serial encoder has one): ea_merge, dispatchThreads(dim, heads, n) in threadgroups of (dim, 1, 1).
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct EaRotation {
    uint split;  // pairs before this one turn by pos[row][0], the others by pos[row][1]
};

#define EA_TILE 16  // queries of a threadgroup

struct EaAttend {
    int n, heads, dim;
    int ranges;         // whether there are begin and end
    float scale;
    int piece, pieces;  // keys in a piece, a multiple of 32
};
struct EaHead {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};

#ifndef __METAL_VERSION__
#define EA_TILES 1280  // threadgroups wanted at a time, for 80 GPU cores
inline int ea_divide_up(int a, int b) { return (a + b - 1) / b; }
// piece and pieces, from n, heads, and `most`, the most rows that a tile's rows see together (n if not known).
inline void ea_plan(EaAttend& a, int most) {
    const int wanted = ea_divide_up(EA_TILES, ea_divide_up(a.n, EA_TILE) * a.heads);
    a.pieces = ea_divide_up(most, 64);
    if (a.pieces > wanted) a.pieces = wanted;
    if (a.pieces < 1) a.pieces = 1;
    a.piece = ea_divide_up(ea_divide_up(most, a.pieces), 32) * 32;
    if (a.piece < 32) a.piece = 32;
    a.pieces = most > 0 ? ea_divide_up(most, a.piece) : 1;
}
#endif
