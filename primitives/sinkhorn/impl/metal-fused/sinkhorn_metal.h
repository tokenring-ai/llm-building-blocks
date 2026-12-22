// The Sinkhorn residual on Metal: the arguments of the kernels in sinkhorn.metal and how to dispatch
// them. Both the kernels and the host include this file.
//
// All tensors are float32 in the shapes of ../../SPEC.md, R = 2 hc + hc^2, k = hc h. Function constants:
//   0 uint: hc, 1 to 8
//   1 uint: sinkhorn_finish: float4 columns a thread owns, ceil(h / (4 T)), at most 8
//   2 bool: whether h is no multiple of 4
//   3 uint: sinkhorn_mix*: columns of a slice, a multiple of 128 up to 1024
//
// split: sinkhorn_split, m * (hc > 4 ? 8 : 4) threads, rounded up to a multiple of 32, in threadgroups
//   of such a multiple.
// post: sinkhorn_post, (ceil(h / 4), m) threads.
// pre, two passes with a barrier between them (a serial encoder has one), and as scratch memory
//   part[m][slices][R + 1], slices = ceil(k / slice):
//   1. sinkhorn_mix, threadgroups (slices, tokens) of 256 threads, for the tokens from `first` on. If hc
//      is even and k a multiple of the slice, sinkhorn_mix_blocks is faster for the first m / 8 * 8
//      tokens: threadgroups (slices, ceil(those / 64), ceil(R / 24)) of 256 threads; it needs streams
//      and W aligned to 16 bytes.
//   2. sinkhorn_finish, m threadgroups of T threads, T a multiple of 32 up to 1024.
// The binding shows sizes that did well on an M5 Ultra.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct SinkhornSplit {
    float scale[3];
    float eps;
    uint m, iters;
};

struct SinkhornMix {
    uint m, k, slices;
    uint first;  // sinkhorn_mix: the token of the first threadgroup
};

struct SinkhornPre {
    SinkhornSplit split;
    uint h, slices;
    float mix_eps, rms_eps;
};

struct SinkhornPost {
    uint h;
    uint dst_stride, src_stride;  // comb[dst * dst_stride + src * src_stride]: (1, hc), or (hc, 1) for the transpose
};
