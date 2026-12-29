// Norm, projections to queries, keys and values, norms of the heads and rotation on an M5's GPU. Needs macOS 26.2 and GPU family
// Apple10, and simdgroups of 32.
//
// Lay out the three matrices with strips.h. Make a plan with qkv_plan, fill in the factors of its args, and set the function
// constants: 0 (int) type, 1 (bool) bias, 2 (bool) head_norm, 3 (int) TURN: 0 if rot is 0, 1 for halves, 2 for neighbours, 4 (bool)
// later, 5 (bool) normed, 6 (bool) strips_in_fours, 7 (bool) whether h is odd, 8 (int) h, 9 (int) heads, 10 (int) kv_heads, 11
// (int) dim, 12 (int) rot, 13 (float) eps, 14 (float) head_eps, 15 (int) pieces. So a model needs a pipeline for each number of
// pieces that its batches are cut into: at most five. Every kernel has the same bindings:
//   0 QkvArgs, 1 wq, 2 wk, 3 wv, 4 x, 5 norm, 6 bq, 7 bk, 8 bv, 9 q_norm, 10 k_norm, 11 pos, 12 rope, 13 q, 14 k, 15 v, and scratch:
//   16 half, qkv_split_bytes, 17 float2 [m], 18 float, qkv_parts
// Those of 6 to 12 that are not used need some buffer all the same.
//
// With a barrier after each dispatch:
//   if not `few`, or `normed`: qkv_prepare, threadgroups (m) of 1024 threads
//   if `few`: qkv_few_<kind>_<m>_<few_rows>, threadgroups (qkv_groups(a, 2 few_rows)) of 128, where <kind> is `strips`, `rows` for
//     Q8_0, or `bf16`
//   else: qkv_tile_<strips | bf16>_<together>_<tokens>, threadgroups (qkv_groups(a, 32), ceil(m / (tokens * together)), pieces) of
//     32 * together
//   if `later`: qkv_heads, threadgroups (qkv_heads_of(a), m) of 32
#pragma once
#include "products.h"

struct QkvArgs {
    float factors[3];  // of the matrices: 1, or what NVFP4's codes are multiplied with
    int32_t m;
};

inline int qkv_up(int a, int b) { return (a + b - 1) / b; }
inline int qkv_piece(int h, int pieces) { return qkv_up(qkv_up(h, pieces), 64) * 64; }  // columns of a piece of a row

#ifndef __METAL_VERSION__
#include <algorithm>

struct QkvPlan {
    QkvArgs args;
    int h, heads, kv_heads, dim, rot;
    int stride;            // of the activations taken apart: h, filled up to whole 32
    bool later;            // the heads are finished in a dispatch of their own
    bool few, normed;      // normed: of a few tokens, x is normed in a dispatch of its own
    int few_rows;          // rows of one of a threadgroup's two groups
    int tokens, together;  // of a simdgroup, and simdgroups that share decoded weights
    int pieces;            // of a row
};
inline int qkv_groups(const QkvPlan& a, int rows) { return qkv_up(a.heads * a.dim, rows) + 2 * qkv_up(a.kv_heads * a.dim, rows); }
inline int64_t qkv_rows(const QkvPlan& a) { return int64_t(a.heads + 2 * a.kv_heads) * a.dim; }
// The values are done before, unless pieces must be added
inline int qkv_heads_of(const QkvPlan& a) { return a.heads + (a.pieces > 1 ? 2 : 1) * a.kv_heads; }

// Everything but the factors
inline QkvPlan qkv_plan(int type, int m, int h, int heads, int kv_heads, int dim, int rot, bool head_norm, bool adjacent) {
    QkvPlan a{};
    a.args.m = m, a.h = h, a.heads = heads, a.kv_heads = kv_heads, a.dim = dim, a.rot = rot;
    const bool bf16 = type == 30;
    const int64_t weights = qkv_rows(a) * a.h;
    const bool small = weights <= 1 << 23;
    a.stride = qkv_up(a.h, 32) * 32;
    a.few = m <= (type == 100 && weights > 1 << 24 ? 6 : 8);
    // The norm on the way costs arithmetic for each group of rows again, and a dispatch of its own some microseconds
    a.normed = a.few && (type == 8 ? !small && m > 2 : m > (bf16 || small ? 5 : 3));
    a.few_rows = type == 8 && a.normed ? 1 : few_rows_of(type, m, int(qkv_rows(a)));
    // By measurement on 80 GPU cores. Simdgroups wait for memory most of the time, and about 1024 of them are at work at once:
    // fewer leave cores idle, and a few more leave them idle at the end
    const auto cut = [&](int tokens, int together, int wanted) {
        const int64_t tiles = int64_t(qkv_groups(a, 32)) * qkv_up(m, tokens);
        a.tokens = tokens, a.together = together, a.pieces = 1;
        while (!a.few && a.pieces < 16 && tiles * a.pieces < wanted) a.pieces *= 2;
        a.pieces = qkv_up(h, qkv_piece(h, a.pieces));
        return tiles * a.pieces;
    };
    const int tokens = m <= (weights < 1 << 20 ? m : small ? 256 : 32) ? 16 : 32;
    int64_t tiles = 0;
    if (bf16) tiles = cut(m <= (small ? 64 : 16) ? 16 : 32, 1, 768);  // each reads the weights where they lie
    if (!bf16 || (tiles > 1280 && tiles < 2048)) {
        tiles = cut(tokens, m > 64 || small ? 4 : 2, 1024);  // decoding is work to share
        if (!bf16 && tiles >= 4096 && a.pieces == 1) cut(tokens, 4, int(tiles) + 1);
    }
    // Rows that turn together can be in one threadgroup, unless the head's norm waits for all of its rows
    const bool together = a.rot == 0 || (adjacent ? a.dim % 2 == 0 && a.few_rows > 1 : a.rot == a.dim && a.rot / 2 % a.few_rows == 0);
    a.later = a.few ? head_norm || !together : head_norm || a.rot || a.pieces > 1;
    return a;
}
inline size_t qkv_split_bytes(const QkvPlan& a) { return a.few && !a.normed ? 4 : split_bytes(a.args.m, a.stride); }
inline size_t qkv_parts(const QkvPlan& a) { return a.later ? size_t(a.pieces) * a.args.m * qkv_rows(a) : 1; }  // numbers
#endif
