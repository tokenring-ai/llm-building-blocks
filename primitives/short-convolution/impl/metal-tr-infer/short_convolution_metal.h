// Short depthwise convolutions on Metal: the arguments of the kernels in short_convolution.metal and how to dispatch them. Both the
// kernels and the host include this file. All tensors have the types and shapes of ../../SPEC.md.
//
// Function constants:
//   0 uint: taps, 2 to 8 for conv_causal and 1 to 8 for conv_inside
//   1 bool: whether the number of channels is no multiple of 4 (for conv_inside: whether that of a group is none)
//   2 uint: conv_causal: 0 silu, 1 silu_bf16, 2 gated
//
// Threads (ceil(channels / 4), ceil(m / CONV_TOKENS)) of both. The output may not be the same memory as an input.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define CONV_TOKENS 8  // at least taps - 1

struct ConvCausal {
    uint m, channels;
};
struct ConvInside {
    uint m, channels, group, sides, side;
};
