// Attention over a shared latent cache with sinks, and the choice of its pooled index, on Metal: the arguments of the
// kernels in pooled_latent_attention.metal and how to dispatch them. Both the kernels and the host include this file.
// Formulas and shapes: ../../SPEC.md.
//
// select: pla_select, buffers 0 PlaSelect, 1 scores, 2 pos, 3 idx; m threadgroups of PLA_THREADS threads.
//
// attend and attend_fp8, latent and rope multiples of 16, any number of heads. Fill the first fields of PlaArgs and call
// pla_plan, which sets the others. Function constants: 0 int = type, 1 bool = whether this is attend_fp8.
// For attend_fp8 first pla_quantize, threadgroups (m * heads) of 32 threads. Then for each batch of a.batch tokens
// (args.token = 0, a.batch, ... below m), with a barrier after every dispatch and tokens = min(a.batch, m - token):
//   for a list (k > 0) pla_gather, threadgroups (tokens * k) of 32 threads;
//   for windows let args.base be the first position that a token of the batch reads, and R the number of positions from there to
//   the last one. If pla_reads_cache, bind c and kr from row base % cap on for all that follows; else pla_gather,
//   threadgroups (R) of 32 threads. After pla_gather, bind scratch 14 and 15 in place of 4 and 6 for the rest of the batch.
//   pla_weigh, threadgroups (a.chunks, tokens * a.tiles) of 32 threads
//   pla_share or for attend_fp8 pla_share_fp8, threadgroups (tokens * heads) of 32 threads
//   pla_sum, threadgroups (latent / 32 rounded up, tokens * a.tiles, a.splits) of 32 threads
//   if a.splits > 1: pla_add, dispatchThreads(tokens * heads * latent) in threadgroups of 128
// Bindings:
//   0 PlaArgs, 1 ql, 2 qr, 3 sink, 4 c or c_codes, 5 c_scales (Q8_0, FP8), 6 kr, 7 idx or span, 8 y,
//   9 scratch of pla_weight_floats, 10 scratch of pla_share_bytes, 11 scratch of pla_part_floats,
//   for attend_fp8 12 scratch half [m][heads][latent] and 13 scratch float [m][heads],
//   and for pla_gather, with G = tokens * k or R rows, 14 scratch [G][latent] of float (half for F16, BF16 and attend_fp8),
//   15 scratch float [G][rope] and 16 scratch float [G].
// Everything but idx and span starts on a 16-byte boundary.
#pragma once
#ifndef __METAL_VERSION__
#include <cstddef>
#include <cstdint>
#endif

enum { PLA_F32 = 0, PLA_F16 = 1, PLA_Q8_0 = 8, PLA_BF16 = 30, PLA_FP8 = 100 };  // ggml's numbers, and FP8
#define PLA_ROWS 32   // rows of the cache in a chunk; the tiles of attend_fp8 have as many
#define PLA_HEADS 32  // of a tile
#define PLA_THREADS 512  // of pla_select

struct PlaSelect {
    int m, n, ratio, top;
};
struct PlaArgs {
    int m, heads, latent, rope, cap, window, k;
    float scale;
    int chunks;  // of the rows a token reads, at most
    int tiles;   // of a token's heads
    int token;   // the first one of this batch
    int batch;   // tokens of a batch, the last one's may be fewer
    int splits;  // of the sum over the rows
    int base;    // of windows: the position at the first row
};
struct PlaShare {  // of a head's chunk
    int exponent;  // attend: the weights are to be multiplied by 2^exponent
    float top;     // attend_fp8: the largest logit
    float factor;  // the sum of the weights, then what the chunk's sum is to be multiplied by
    float unit;    // attend_fp8: of the rounded weights
};

#ifndef __METAL_VERSION__
#define PLA_FLIGHT 640           // threadgroups wanted at a time, for 80 GPU cores
#define PLA_SCRATCH (96u << 20)  // bytes of weights or of gathered rows to keep, if one token's do not take more

inline bool pla_reads_cache(const PlaArgs& a, int type, int rows) {
    return a.k == 0 && (type == PLA_F32 || type == PLA_F16 || type == PLA_BF16) && a.base % a.cap + rows <= a.cap;
}
inline size_t pla_row_bytes(const PlaArgs& a, int type, bool rounded) {  // of a gathered row's latent part
    return size_t(a.latent) * (rounded || type == PLA_F16 || type == PLA_BF16 ? 2 : 4);
}
inline int pla_divide_up(int a, int b) { return (a + b - 1) / b; }
inline void pla_plan(PlaArgs& a, int type, bool rounded) {
    a.chunks = pla_divide_up(a.k ? a.k : a.window, PLA_ROWS);
    a.tiles = pla_divide_up(a.heads, PLA_HEADS);
    const size_t weights = size_t(a.heads) * a.chunks * PLA_ROWS * 4, gathered = size_t(a.k) * (pla_row_bytes(a, type, rounded) + size_t(a.rope) * 4);
    const size_t token = weights > gathered ? weights : gathered;
    a.token = 0;
    a.batch = token > PLA_SCRATCH ? 1 : int(PLA_SCRATCH / token);
    a.batch = a.m < 1 ? 1 : pla_divide_up(a.m, pla_divide_up(a.m, a.batch));  // of even size
    const int groups = a.batch * a.tiles * pla_divide_up(a.latent, 32);
    a.splits = 1;
    while (a.splits < 32 && a.splits * 2 <= a.chunks && groups * a.splits < PLA_FLIGHT) a.splits *= 2;
}
inline size_t pla_weight_floats(const PlaArgs& a) { return size_t(a.batch) * a.heads * a.chunks * PLA_ROWS; }
inline size_t pla_share_bytes(const PlaArgs& a) { return size_t(a.batch) * a.heads * a.chunks * sizeof(PlaShare); }
inline size_t pla_part_floats(const PlaArgs& a) { return a.splits > 1 ? size_t(a.splits) * a.batch * a.heads * a.latent : 1; }
#endif
