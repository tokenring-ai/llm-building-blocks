// The Gated Delta Product recurrence on Metal: the arguments of gated_delta_product in
// gated_delta_product.metal and how to dispatch it. Both the kernel and the host include this file.
//
// All tensors are float32 in the shapes of ../../SPEC.md. With G = gdp_groups(m): dispatchThreadgroups(
// ceil(dv / (4 G)), nv) of 32 G threads, with threadgroup memory 0 of gdp_threadgroup_bytes. No scratch memory. Function
// constants: 0 uint = dk, 1 to 256; 1 uint = nh, 1 to 16; 2 bool = whether dv is no multiple of 4 G; 3 bool = l2norm; 4 uint = G.
// For tokens that come later, call again with all but `state` moved on.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct GatedDeltaProductArgs {
    uint m, nk, nv, dv;
    uint periodic;  // value head h reads key head h % nk; otherwise h / (nv / nk)
    float eps;
};

// Keys and queries that a threadgroup prepares at a time: those of whole tokens, 1 to 8 of them.
#define GDP_ROWS(dk) (((dk) + 31) / 32)  // of the state in a lane
#define GDP_WIDTH(dk, groups) (32 * GDP_ROWS(dk) + 4 * (groups) + 4)  // floats of one, with its values
#define GDP_EACH(dk, groups) ((GDP_ROWS(dk) > 4 ? 4 : 8) * (groups))
#define GDP_ROOM(dk, groups) (GDP_EACH(dk, groups) < 8192 / GDP_WIDTH(dk, groups) ? GDP_EACH(dk, groups) : 8192 / GDP_WIDTH(dk, groups))
#define GDP_FIT(dk, nh, groups) (GDP_ROOM(dk, groups) / ((nh) + 1))
#define GDP_BATCH(dk, nh, groups) (GDP_FIT(dk, nh, groups) > 8 ? 8 : GDP_FIT(dk, nh, groups) < 1 ? 1 : GDP_FIT(dk, nh, groups))

#ifndef __METAL_VERSION__
// Simdgroups that share a threadgroup's preparations: more for a few tokens, for they are most of the work there.
inline uint gdp_groups(uint m) { return m < 80 ? 8 : 4; }
inline uint gdp_threadgroup_bytes(uint dk, uint nh, uint groups) {
    return GDP_BATCH(dk, nh, groups) * (nh + 1) * GDP_WIDTH(dk, groups) * 4;
}
#endif
