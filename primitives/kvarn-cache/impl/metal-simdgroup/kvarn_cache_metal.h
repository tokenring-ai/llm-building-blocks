// The variance-normalised key/value cache (KVarN, kvarn_k4v2_g128) on Metal: the arguments of the kernels in
// kvarn_cache.metal and how to dispatch them. Both the kernels and the host include this file. Formulas, shapes and
// byte layout: ../../SPEC.md.
//
// Copyright 2026 Huawei Technologies Switzerland AG
// Copyright contributors to the vLLM project
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// Modified: written for this repository around code derived from KVarN; see kvarn_cache.metal.
//
// J = dim / 32: 1, 2, 4, 8 or 16. `stride` is kvarn_record_bytes(dim).
// encode: buffers 0 KvarnTiles, 1 k, 2 v, 3 records, 4 scratch half [2][tiles][heads][128][dim].
//   kvarn_rotate_<J>, threadgroups (32, tiles * heads, 2) of 128 threads; a barrier;
//   kvarn_encode_<J>, threadgroups (1, tiles * heads, 2) of 1024 threads.
// decode: buffers 0 KvarnTiles, 1 k, 2 v (float32), 3 records.
//   kvarn_decode_<J>, threadgroups (32 / kvarn_decode_rows(dim), tiles * heads, 2) of 128 threads.
// attend: fill KvarnAttend with kvarn_plan, and bind
//     0 KvarnAttend, 1 q, 2 k, 3 v, 4 records, 5 y,
//     6 scratch float [pieces][m][heads][dim], 7 scratch KvarnHead [pieces][m][heads], both only for pieces > 1
//   kvarn_attend_<J>_<together * tokens>, threadgroups (pieces, grid.heads, grid.batches) of 32 threads.
//   Then, if pieces > 1, a barrier and kvarn_merge, threadgroups (J, m * heads) of 32 threads.
#pragma once
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cstddef>
#include <cstdint>
typedef uint32_t uint;
#endif

#define KVARN_T 128      // positions of a tile
#define KVARN_PIECES 128  // at most
#define KVARN_QUERIES 4  // of a threadgroup of kvarn_attend, at most

struct KvarnTiles {
    int tiles, heads, dim;
    int stride;  // bytes from one record to the next
};
struct KvarnAttend {
    int m, n;             // queries, positions in the cache; the queries are those of the last m
    int heads, kv_heads;  // query heads, heads of the cache
    int dim, window, ring;
    int stride;  // bytes from one record to the next
    float scale;
    int together, tokens;  // a threadgroup has `together` heads of `tokens` positions
    int pieces;            // of the tiles that a query sees
};
struct KvarnHead {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};

#ifndef __METAL_VERSION__
inline size_t kvarn_record_bytes(int dim) {
    const size_t used = size_t(102) * dim + 768;
    if (dim < 256) return (used + 7) & ~size_t(7);
    size_t size = 128;
    while (size < used) size *= 2;
    return size;
}
inline int kvarn_decode_rows(int dim) { return dim <= 128 ? 8 : dim == 256 ? 4 : 2; }  // of a simdgroup

#define KVARN_FLIGHT 1280  // threadgroups of kvarn_attend wanted, for 80 GPU cores
struct KvarnGrid {
    int heads, batches;  // threadgroups of a piece
};
// together, tokens and pieces, from the other fields, and how many threadgroups that makes.
inline KvarnGrid kvarn_plan(KvarnAttend& a) {
    const int group = a.heads / a.kv_heads, first = a.n - a.m;
    a.together = std::min(KVARN_QUERIES, group);
    a.tokens = 1;
    while (a.m > 1 && a.tokens * 2 * a.together <= KVARN_QUERIES) a.tokens *= 2;
    const KvarnGrid grid = {a.kv_heads * ((group + a.together - 1) / a.together), (a.n - 1) / a.tokens - first / a.tokens + 1};
    const int seen = a.window > 0 ? std::max(0, first - a.window + 1) : 0;
    const int64_t tiles = (a.n - 1) / KVARN_T + 1 - seen / KVARN_T, side = int64_t(grid.heads) * grid.batches;
    a.pieces = int(std::min<int64_t>((KVARN_FLIGHT + side - 1) / side, std::min<int64_t>(tiles, KVARN_PIECES)));
    return grid;
}
#endif
