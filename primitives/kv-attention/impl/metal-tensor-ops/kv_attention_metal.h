// Attention over a key/value cache on Metal: the arguments of the kernels in kv_attention.metal and how to
// dispatch them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// Queries of `heads / kv_heads` heads share a head of the cache; a head has dim = 32 * J channels, J = 1 .. 8.
// Fill KvaArgs with kva_plan, which cuts the positions into pieces, and bind:
//   0 KvaArgs, 1 q, 2 k (or k_codes), 3 k_scales, 4 v (or v_codes), 5 v_scales, 6 y,
//   7 scratch float [pieces][m][heads][dim], 8 scratch KvaHead [pieces][m][heads]
// The caches start on a 16-byte boundary. The function constants 0 and 1 are the types of keys and values.
//
//   args.tile == 0:  kva_scan_<J>_<R>, R = args.rows, threadgroups (pieces, ceil(m * group / R), kv_heads) of 128 threads
//   otherwise:       kva_tile_<J>_<T>, T = args.tile, threadgroups (pieces, ceil(m / T), heads) of 32 threads
// Then, if args.pieces > 1, a barrier and kva_merge, dispatchThreads(dim, heads, m) in threadgroups of (dim, 1, 1).
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

enum { KVA_F32 = 0, KVA_F16 = 1, KVA_Q8_0 = 8, KVA_BF16 = 30 };  // ggml's numbers

struct KvaArgs {
    int m, n;                  // queries; positions in the cache, theirs included
    int heads, kv_heads, dim;  // heads a multiple of kv_heads
    int window;                // positions a query sees, its own included; 0: all
    float scale;
    int rows, tile;            // queries of a threadgroup: `rows` of all heads that share the keys, or `tile` tokens of a head
    int first, piece, pieces;  // the first position any query sees; positions in a piece
};
struct KvaHead {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};

#ifndef __METAL_VERSION__
#define KVA_TILES_FROM 8  // tokens
#define KVA_TILES 640     // threadgroups wanted at a time, for 80 GPU cores
#define KVA_SCANS 256
inline int kva_divide_up(int a, int b) { return (a + b - 1) / b; }
// rows, tile, first, piece and pieces, from the other fields.
inline void kva_plan(KvaArgs& a) {
    const int group = a.heads / a.kv_heads, all = a.m * group;
    a.first = a.window && a.n - a.m - a.window + 1 > 0 ? a.n - a.m - a.window + 1 : 0;
    a.tile = a.m < KVA_TILES_FROM ? 0 : a.m <= 16 ? 16 : 32;
    a.rows = all <= 1 ? 1 : all <= 2 ? 2 : all <= 4 || a.dim > 224 ? 4 : 8;  // 8 of 256 channels would not fit into threadgroup memory
    // A GPU core waits for memory or for a product most of the time, and needs several threadgroups to be busy.
    const int groups = a.tile ? kva_divide_up(a.m, a.tile) * a.heads : kva_divide_up(all, a.rows) * a.kv_heads;
    const int wanted = kva_divide_up(a.tile ? KVA_TILES : KVA_SCANS, groups), seen = a.n - a.first;
    const int least = a.tile ? 64 : 128;
    a.pieces = kva_divide_up(seen, least);
    if (a.pieces > wanted) a.pieces = wanted;
    a.piece = kva_divide_up(kva_divide_up(seen, a.pieces), 32) * 32;
    a.pieces = kva_divide_up(seen, a.piece);
}
#endif
