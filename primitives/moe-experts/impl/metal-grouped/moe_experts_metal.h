// The mixture-of-experts step on Metal: the arguments of the kernels in moe_experts.metal and how to dispatch
// them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// `route`, n up to MOE_POOL: moe_route, threadgroups (m) of 32 threads. Bindings: 0 MoeRoute, 1 logits, 2 bias, 3 idx,
// 4 weight.
//
// `experts`: the weights are read as they lie in the GGUF file and must start on a 4-byte boundary. <F> is ggml's
// number of the format, 8 (Q8_0) or 12 (Q4_K). Every kernel has the same bindings:
//   0 MoeArgs, 1 gate, 2 up, 3 down, 4 idx, 5 weight, 6 x, 7 y, and scratch, with pairs = m * k:
//   8 float [pairs][ffn]
// Few pairs for the experts there are (moe_few), with a barrier in between:
//   moe_pick_gate_up_<F>, threadgroups (ceil(ffn / MOE_ROWS_GATE_UP), pairs) of 32 threads
//   moe_pick_down_<F>, threadgroups (ceil(h / MOE_ROWS_DOWN), m) of 32 threads
// Otherwise n must be up to MOE_POOL, and there is more scratch:
//   9 float [pairs][ffn / 32], 10 float [pairs][h], 11 float [pairs][h / 32], 12 float [pairs][h],
//   13 int [pairs], 14 int [pairs], 15 int [n][2], 16 int4 [pairs / 32 + n], 17 MoeGrids
// and, with a barrier after each:
//   moe_group, threadgroups (n) of 32 threads
//   moe_tiles, one threadgroup of 32 threads
//   moe_pack, threadgroups (ceil(h / 256), pairs) of 32 threads
//   moe_tile_gate_up_<F>, indirect threadgroups at MoeGrids::gate_up, of 32 threads
//   moe_tile_down_<F>, the same at MoeGrids::down
//   moe_combine, dispatchThreads(h, m) in threadgroups of (128, 1)
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
#endif

#define MOE_POOL 1024  // experts
#define MOE_FEW 4      // pairs for each expert of the pool, up to which every pick goes by itself
#define MOE_ROWS_GATE_UP 2  // of a matrix, for a threadgroup of moe_pick_*
#define MOE_ROWS_DOWN 1

struct MoeRoute {
    int m, n, k;
    int score, norm;
    float eps, scale;
};
struct MoeArgs {
    int m, n, k, h, ffn;
};
struct MoeGrids {  // threadgroups, as dispatchThreadgroupsWithIndirectBuffer takes them
    uint32_t gate_up[3], down[3];
};

#ifndef __METAL_VERSION__
inline bool moe_few(const MoeArgs& a) { return a.m == 1 || int64_t(a.m) * a.k <= int64_t(MOE_FEW) * a.n; }
#endif
