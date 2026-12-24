// Multi-head latent attention on Metal: the arguments of the kernels in latent_attention.metal and how to
// dispatch them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// Any latent, rope and heads. Fill the first fields of MlaArgs and call mla_plan, which sets the others; then for
// each batch of a.batch tokens (args.token = 0, a.batch, ... below m), with a barrier after every dispatch:
//   `indexed` only: mla_gather, threadgroups (tokens of the batch * rows) of 32 threads
//   mla_weigh, threadgroups (chunks, tiles) of 32 threads
//   mla_share, threadgroups (queries of the batch) of 32 threads
//   mla_sum, threadgroups (ceil(latent / 32), tiles, splits) of 32 threads
//   if splits > 1: mla_add, dispatchThreads(queries of the batch * latent) in threadgroups of 128
// mla_queries and mla_tiles give the numbers. Bindings:
//   0 MlaArgs, 1 ql, 2 qr, 3 c, 4 kr, 5 idx (`indexed`), 6 y,
//   7 scratch of mla_weight_floats, 8 scratch of mla_share_bytes, 9 scratch of mla_part_floats
// and for `indexed` 10 and 11, the copied rows of c and kr: mla_row_values * latent and * rope values of the cache's
// type. mla_gather reads c and kr; bind the copies in their place, as 3 and 4, for the kernels after it.
// The function constants 0 and 1 are the type of the cache and whether the call is `indexed`.
#pragma once
#ifndef __METAL_VERSION__
#include <cstddef>
#include <cstdint>
#endif

#define MLA_CHUNK 32  // rows of the cache a threadgroup weighs

struct MlaArgs {
    int m, n, heads, latent, rope;
    int rows;     // of the cache for a token at most: n, or the k of `indexed`
    float scale;
    int token;    // the first token of this batch
    int batch;    // tokens of a batch, the last one's may be fewer
    int splits;   // of the sum over the rows
};
struct MlaShare {
    int exponent;  // the weights of the chunk are to be multiplied by 2^exponent,
    float factor;  // or by this, once all chunks are known
};

#ifndef __METAL_VERSION__
#define MLA_FLIGHT 640           // threadgroups wanted at a time, for 80 GPU cores
#define MLA_SCRATCH (64u << 20)  // bytes of weights and copies to keep, if one token's do not take more

inline int mla_divide_up(int a, int b) { return (a + b - 1) / b; }
inline int mla_chunks(const MlaArgs& a) { return mla_divide_up(a.rows, MLA_CHUNK); }
inline int mla_queries(const MlaArgs& a) { return (a.m - a.token < a.batch ? a.m - a.token : a.batch) * a.heads; }
// Tiles of 32 queries. Those of `indexed` are of one token, which has its own rows.
inline int mla_tiles(const MlaArgs& a, bool indexed) {
    return indexed ? mla_queries(a) / a.heads * mla_divide_up(a.heads, 32) : mla_divide_up(mla_queries(a), 32);
}
// value: bytes of one in the cache
inline void mla_plan(MlaArgs& a, bool indexed, int value) {
    const size_t token = size_t(a.heads) * mla_chunks(a) * MLA_CHUNK * 4 +
                         (indexed ? size_t(a.rows) * (a.latent + a.rope) * value : 0);
    a.token = 0;
    a.batch = token > MLA_SCRATCH ? 1 : int(MLA_SCRATCH / token);
    if (a.batch > a.m) a.batch = a.m;
    const int tiles = mla_tiles(a, indexed) * mla_divide_up(a.latent, 32);
    a.splits = 1;
    while (a.splits < 32 && a.splits * 2 <= mla_chunks(a) && tiles * a.splits < MLA_FLIGHT) a.splits *= 2;
}
inline size_t mla_weight_floats(const MlaArgs& a) { return size_t(a.batch) * a.heads * mla_chunks(a) * MLA_CHUNK; }
inline size_t mla_share_bytes(const MlaArgs& a) { return size_t(a.batch) * a.heads * mla_chunks(a) * sizeof(MlaShare); }
inline size_t mla_row_values(const MlaArgs& a) { return size_t(a.batch) * a.rows; }
inline size_t mla_part_floats(const MlaArgs& a) { return a.splits > 1 ? size_t(a.splits) * a.batch * a.heads * a.latent : 1; }
#endif
