// Hyper-connections on Metal: the arguments of the kernels in hyper_connections.metal and how to dispatch them. Both
// the kernels and the host include this file.
//
// All tensors have the types and shapes of ../../SPEC.md, k = hc h. Function constants:
//   0 uint: hc, 1 to 8
//   1 uint: V, the float4 columns a thread owns: ceil(h / (4 T)), at most 8, for threadgroups of T threads
//   2 bool: whether h is no multiple of 4
//   3 bool: hc_norm: add gate times `y` to the streams first (post_norm_inject)
//   4 bool: hc_norm, hc_mix: xn (and gates) are bfloat16
//   5 uint: hc_norm_post: P, the threadgroups that share a token's streams
//   6 uint: hc_pre_part: S, the columns of a slice in units of 128, 1 to 4
//
// T is a multiple of 32 up to 1024, and not more than the pipeline's maxTotalThreadsPerThreadgroup. Those kernels take
// T / 32 * G float4 of threadgroup memory at index 0.
//
// pre, many tokens: hc_pre, m threadgroups of T threads, G = ceil(hc / 2) + 2.
// pre, a few: hc_pre_part, threadgroups (slices, m) of 256 threads, slices = ceil(k / (128 S)), with scratch memory
//   part[m][slices][2 hc + 1]; then, behind a barrier (a serial encoder has one), hc_pre_finish, m threadgroups of T threads,
//   G = 1.
// norm_post: hc_norm_post, threadgroups (P, m) of T threads, G = 1.
// norm_inject, post_norm_inject and their _bf16 forms: hc_norm, m threadgroups of T threads, G = hc + 1, or 2 hc + 2 from
//   5 streams on.
// mix, mix_bf16: hc_mix, threads (ceil(h / 4), m). post: hc_post, the same.
//
// Few tokens want large threadgroups, many want small ones: more of them wait side by side on a core. The binding shows
// sizes that did well on an M5 Ultra.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct HcPre {
    float scale[2];
    uint m, h, slices;
    float mix_eps, rms_eps, gate_eps, magnitude;
};

struct HcShape {
    uint m, h;
    float rms_eps;
};
