// Attention with relative positions on Metal: the arguments of the kernels in relative_attention.metal and how to dispatch
// them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// attend: fill RaArgs with ra_plan and bind
//   0 RaArgs, 1 q, 2 k (or k_codes), 3 k_scales, 4 v (or v_codes), 5 v_scales, 6 y, 7 r, 8 table, 9 sink, 10 gate,
//   11 scratch float [pieces][m][heads][dim], 12 scratch RaHead [pieces][m][heads]
// The caches start on a 16-byte boundary. Function constants: 0, 1 types of keys and values, 2 dim, 3 rel, 4 heads / kv_heads.
//   args.tile == 0:  ra_scan_<J>_<R>, J = ceil(dim / 32), R = args.rows, threadgroups (pieces, args.scans, kv_heads) of 256 threads
//   otherwise:       ra_tile_<J>, threadgroups (pieces, ceil(m / RA_TOKENS), heads) of 32 threads
// Then, if args.pieces > 1, a barrier and ra_merge, dispatchThreads(dim, heads, m) in threadgroups of (dim, 1, 1).
//
// prepare: ra_prepare, RaPrepare at 0, buffers and threadgroups as in binding.mm.
#pragma once
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstdint>
typedef uint32_t uint;
#endif

#define RA_TOKENS 16  // of a tile
enum { RA_F32 = 0, RA_F16 = 1, RA_Q8_0 = 8, RA_BF16 = 30 };  // ggml's numbers

struct RaArgs {
    int m, n;                  // tokens; positions so far, theirs included
    int heads, kv_heads, dim;  // heads a multiple of kv_heads
    int window;                // positions a token sees, its own included; 0: all
    int cap;                   // rows of the cache; position p is in row p % cap
    int rel, extent;           // of the table
    float scale;
    int rows, tile, scans;     // `tile`: use ra_tile; if not, queries of a threadgroup, which share the keys, and threadgroups for all
    int first;                 // the first position any token sees
    int lap;                   // the first position after it that is in row 0
    int base, piece, pieces;   // piece i is `piece` positions from base + i * piece; base <= first
};
struct RaHead {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};
struct RaPrepare {
    int m, n, heads, kv_heads, dim, rel, cap;
    float qk_max, rel_max, norm_eps, log_floor, log_alpha;
};

#ifndef __METAL_VERSION__
inline int ra_divide_up(int a, int b) { return (a + b - 1) / b; }
// What follows `scale`, from the other fields.
inline void ra_plan(RaArgs& a) {
    const int group = a.heads / a.kv_heads;
    a.first = a.window ? std::max(0, a.n - a.m - a.window + 1) : 0;
    a.lap = (a.first / a.cap + 1) * a.cap;
    // A tile's 32 positions must be rows that follow each other, so count them from the lap.
    a.base = a.first - (a.first - a.lap % 32 + 32) % 32;
    a.tile = a.m >= 12;
    const int all = a.m * group, blocks = ra_divide_up(a.dim, 32);
    a.rows = all <= 1 ? 1 : all <= 2 || blocks > 7 ? 2 : all <= 4 || blocks > 3 || group == 3 ? 4 : 8;  // more would not fit into threadgroup memory
    a.scans = group <= a.rows ? ra_divide_up(a.m, a.rows / group) : a.m * ra_divide_up(group, a.rows);
    // A GPU core waits for memory or for a product most of the time, and needs several threadgroups to be busy.
    const int groups = a.tile ? ra_divide_up(a.m, RA_TOKENS) * a.heads : a.scans * a.kv_heads;
    const int wanted = ra_divide_up(a.tile ? 960 : 128, groups), seen = a.n - a.base;
    a.pieces = std::min(wanted, ra_divide_up(seen, a.tile ? 64 : 256));
    a.piece = ra_divide_up(ra_divide_up(seen, a.pieces), 32) * 32;
    a.pieces = ra_divide_up(seen, a.piece);
}
#endif
