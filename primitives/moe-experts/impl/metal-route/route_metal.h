// Routing to experts on Metal: the arguments of the kernels in route.metal, and how to dispatch them. Both the kernels and the
// host include this file. Formulas and shapes: ../../SPEC.md.
//
// `route`, n up to 1024. Bindings: 0 RouteArgs, 1 logits, 2 bias (anything if BIASED is false), 3 idx, 4 weight. Function constants:
// 0 SCORE (uint, of route_score()), 1 BIASED (bool). One of:
//   route_sort, if route_sorts(): threadgroups (m) of 32 ceil(n / 64) threads
//   route_lanes_<EACH>, EACH = 4, 8, 12, 16 or 32 and at least n / 32: threadgroups (m) of 32 threads
// `route_table`: route_table, SCORE 1 or 2, threadgroups (m) of 32 threads. Bindings: 0 RouteArgs, 1 logits, 2 table, 3 idx, 4 weight,
// 5 tokens. A token outside 0 .. rows - 1 gets idx -1 and weight 0. The entries of `table` must be experts: that is not checked.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
#endif

struct RouteArgs {
    int m, n, k;
    int rows;  // of the table
    int norm;
    float eps, scale;
};

#ifndef __METAL_VERSION__
// SCORE: the case's score, but for a softmax that can be ranked by its logits 4, which leaves out the sum over all experts. That
// is right where the weights are normalised, there is no bias, and `eps` (left out too) is too small to be seen beside that sum.
inline uint32_t route_score(const RouteArgs& a, int score, bool biased) {
    return score == 0 && a.norm && !biased && a.eps * float(a.n) < 1e-9f ? 4 : uint32_t(score);
}
// Small pools, and the softmax of many tokens, are as fast or faster without it. `kind`: of route_score().
inline bool route_sorts(const RouteArgs& a, uint32_t kind) {
    return a.n > 128 && a.n <= 512 && a.k <= 16 && kind != 0 && (kind != 4 || a.m <= 64);
}
#endif
