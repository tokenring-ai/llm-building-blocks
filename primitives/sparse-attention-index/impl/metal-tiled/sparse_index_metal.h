// The sparse attention index on Metal: the arguments of the kernels in sparse_index.metal and how to
// dispatch them. Both the kernels and the host include this file.
//
// Shapes are those of ../../SPEC.md. Function constants of the score kernels: 0 uint = heads, 1 uint = dim.
//
// score: with `whole` = n / 8 * 8 if heads and dim are multiples of 8, else 0, and the buffers of q and keys
//   aligned to 16 bytes:
//   1. index_score, threadgroups (ceil(whole / 32), ceil(m / INDEX_TOKENS)) of 128 threads, if whole > 0;
//   2. index_score_rest, threads (32 * (n - whole), m) in threadgroups of 32, if whole < n; it takes any
//      heads and dim. The two write different scores and need no barrier between them.
// select: index_select, function constant 2 uint = one of the stages below, threadgroups of 1024 threads.
//   Either INDEX_WHOLE, threadgroups (1, m);
//   or INDEX_PARTS, threadgroups (parts, m) with parts = ceil(n / part), a barrier, and INDEX_MERGE,
//   threadgroups (1, m), whose scores and `from` are `best` and `idx` of the parts, m * parts * k each.
//   The second is faster for few tokens and long rows; index_part gives a good `part`, or 0 for the first.
// index: score with `enough` = k into scores[m][n], a barrier, select. `enough` skips the tokens that see at
//   most so many positions: select gives them all of those without a look at the scores if `trusted` is set.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define INDEX_TOKENS 8  // tokens of a threadgroup of index_score

#define INDEX_WHOLE 0
#define INDEX_PARTS 1
#define INDEX_MERGE 2

struct IndexScore {
    uint m, n, whole;
    uint enough;  // 0 to score every token
    float scale;
};

struct IndexSelect {
    uint n, k;
    uint part;     // positions of a part
    uint trusted;  // every visible position is available: true for scores of finite inputs
};

#ifndef __METAL_VERSION__
// A part and what is left for the merge should be of one size: part = (n / part) k.
inline uint index_part(uint m, uint n, uint k) {
    uint part = 4096;
    while (uint64_t(part) * part < uint64_t(n) * k) part *= 2;
    return m <= 16 && part <= n / 3 ? part : 0;
}
#endif
