// Kimi Delta Attention's recurrence on Metal: the arguments of kda_scan in kda.metal and how to dispatch
// it. Both the kernel and the host include this file.
//
// All tensors are float32 in the shapes of ../../SPEC.md. dispatchThreadgroups(ceil(dv / 32), heads) of
// 128 threads; no scratch memory. Function constants: 0 uint = dk, 1 to 256; 1 bool = whether dv is no
// multiple of 32. For tokens that come later, call again with q, k, v, g, beta and y moved on.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct KdaArgs {
    uint m, heads, dv;
    float qk_eps;
};
