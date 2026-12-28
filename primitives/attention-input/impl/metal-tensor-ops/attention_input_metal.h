// Norm, projections to queries, keys and values, norms of the heads and rotation on an M5's GPU. Needs macOS 26.2 and GPU family
// Apple10, and simdgroups of 32.
//
// Lay out the three matrices with strips.h. Fill QkvArgs, call qkv_plan, and set the function constants: 0 (int) type, 1 (bool)
// bias, 2 (bool) head_norm, 3 (int) TURN: 0 if rot is 0, 1 for halves, 2 for neighbours, 4 (bool) args.later, 5 (bool)
// args.normed, 6 (bool) strips_in_fours. Every kernel has the same bindings:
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
    MatrixAt q, kv;     // where wq has its sections, and wk and wv
    float factors[3];   // their own
    int32_t m, h, heads, kv_heads, dim, rot;
    float eps, head_eps;
    int32_t stride;              // of the activations taken apart: h, filled up to whole 32
    int32_t later;               // the heads are finished in a dispatch of their own
    int32_t few, few_rows;       // rows of one of a threadgroup's two groups
    int32_t tokens, together;    // of a simdgroup, and simdgroups that share decoded weights
    int32_t piece, pieces;       // columns of a piece, and pieces of a row
    int32_t normed;              // a few tokens: x is normed in a dispatch of its own
};

inline int qkv_up(int a, int b) { return (a + b - 1) / b; }

#ifndef __METAL_VERSION__
#include <algorithm>

inline int qkv_groups(const QkvArgs& a, int rows) { return qkv_up(a.heads * a.dim, rows) + 2 * qkv_up(a.kv_heads * a.dim, rows); }
inline int64_t qkv_rows(const QkvArgs& a) { return int64_t(a.heads + 2 * a.kv_heads) * a.dim; }
// The values are done before, unless pieces must be added
inline int qkv_heads_of(const QkvArgs& a) { return a.heads + (a.pieces > 1 ? 2 : 1) * a.kv_heads; }

inline void qkv_plan(QkvArgs& a, int type, bool head_norm, bool adjacent) {
    const bool bf16 = type == 30;
    const int64_t weights = qkv_rows(a) * a.h;
    const bool small = weights <= 1 << 23;
    a.stride = qkv_up(a.h, 32) * 32;
    a.few = a.m <= (type == 100 && weights > 1 << 24 ? 6 : 8);
    // The norm on the way costs arithmetic for each group of rows again, and a dispatch of its own some microseconds
    a.normed = a.few && (type == 8 ? !small && a.m > 2 : a.m > (bf16 || small ? 5 : 3));
    a.few_rows = type == 8 && a.normed ? 1 : few_rows_of(type, a.m, int(qkv_rows(a)));
    a.tokens = a.m <= (small ? 256 : bf16 ? 16 : 32) ? 16 : 32;
    a.together = a.m > 64 || small ? 4 : bf16 && a.m <= 32 ? 1 : 2;
    // Simdgroups wait for memory most of the time, and 80 GPU cores want about 1024 of them
    a.pieces = 1;
    const int64_t tiles = int64_t(qkv_groups(a, 32)) * qkv_up(a.m, a.tokens);
    while (!a.few && a.pieces < 16 && a.pieces * 2 <= qkv_up(a.h, 64) && tiles * a.pieces < 1024) a.pieces *= 2;
    a.piece = qkv_up(qkv_up(a.h, a.pieces), 64) * 64;
    a.pieces = qkv_up(a.h, a.piece);
    // Rows that turn together can be in one threadgroup, unless the head's norm waits for all of its rows
    const bool together = a.rot == 0 || (adjacent ? a.dim % 2 == 0 && a.few_rows > 1 : a.rot == a.dim && a.rot / 2 % a.few_rows == 0);
    a.later = a.few ? head_norm || !together : head_norm || a.rot || a.pieces > 1;
}
inline size_t qkv_split_bytes(const QkvArgs& a) { return a.few && !a.normed ? 4 : size_t(a.m) * a.stride * 4 + size_t(a.m) * (a.stride / 32) * 4; }
inline size_t qkv_parts(const QkvArgs& a) { return a.later ? size_t(a.pieces) * a.m * qkv_rows(a) : 1; }  // numbers
#endif
