// The scaled causal convolution on Metal: the arguments of the kernel in scaled_convolution.metal.
// Both the kernel and the host include this file.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define SC_TOKENS 8  // that a thread computes, at least taps - 1

struct ScArgs {
    uint m, channels, heads;
    float scale;
};
