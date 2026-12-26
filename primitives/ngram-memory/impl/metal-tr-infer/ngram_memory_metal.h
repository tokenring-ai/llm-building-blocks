// N-gram memory on Metal: the arguments of the kernels in ngram_memory.metal and how to dispatch them. Both the kernels and the host
// include this file. All tensors have the types and shapes of ../../SPEC.md.
//
// Function constants:
//   0 uint: kind of ngram_gate: NG_PLAIN for inject, NG_NORMED for inject_norm, NG_ONE for inject_conv of one token, NG_SCALES as the
//           first kernel of inject_conv of more
//   1 uint: V, the float4 of a row that a thread of ngram_gate has: ceil(h / (4 T)) for threadgroups of T threads, at most NG_WIDEST
//   2 bool: whether h is no multiple of 4
//   3 uint: kernel, 4 uint: dilation of inject_conv
//
// ngram_gate: a threadgroup of T threads (a multiple of 32) for each stream of each token: threadgroups (hc, m). For threadgroup
//   memory 0: T / 32 float4.
// inject_conv of more than one token goes on with ngram_filter, threads (ceil(h / 4), hc, m), and then ngram_history, threads
//   (ceil(h / 4), hc). Each needs what the one before it wrote.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define NG_PLAIN 0
#define NG_NORMED 1
#define NG_SCALES 2
#define NG_ONE 3
#define NG_WIDEST 8

struct NgramArgs {
    uint m, hc, h, zero_sign;
    float eps;
};

// Buffers of all kernels; a kernel takes those that its operation has.
enum NgramBuffer {
    NG_ARGS, NG_STREAMS, NG_KEY, NG_VALUE, NG_LIVE, NG_KEY_NORM, NG_QUERY_NORM, NG_KEY_BIAS, NG_VALUE_BIAS,
    NG_GAIN,     // value_gain of inject_norm, conv_norm of inject_conv
    NG_OFFSET, NG_WEIGHT, NG_HISTORY,
    NG_NUMBERS,  // [m][hc][2], left by ngram_gate for the filter
};
