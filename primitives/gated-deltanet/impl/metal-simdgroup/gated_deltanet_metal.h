// The Gated DeltaNet recurrence on Metal: the arguments of gated_deltanet in gated_deltanet.metal and how
// to dispatch it. Both the kernel and the host include this file.
//
// All tensors are float32 in the shapes of ../../SPEC.md. dispatchThreadgroups(ceil(dv / 32), nv) of 128
// threads; no scratch memory. Function constants: 0 uint = dk, 1 to 256; 1 bool = whether dv is no
// multiple of 32; 2 bool = l2norm. For tokens that come later, call again with all but `state` moved on.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct GatedDeltaNetArgs {
    uint m, nk, nv, dv;
    uint periodic;  // value head h reads key head h % nk; otherwise h / (nv / nk)
    float eps;
};
