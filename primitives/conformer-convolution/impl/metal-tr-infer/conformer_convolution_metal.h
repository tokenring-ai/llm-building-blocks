// The gate and the depthwise convolution of a Conformer layer on Metal: the arguments of the kernels in conformer_convolution.metal and
// how to dispatch them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// gate: cc_gate, buffers 0 CcArgs, 1 x, 2 y; dispatchThreads(ceil(channels / 4), n).
// convolve: cc_convolve_<R>, R = cc_rows(args), the rows that a thread computes together, buffers 0 CcArgs, 1 x, 2 weight, 3 bias, 4 norm_scale, 5 norm_shift (both only with the norm), 6 y;
//   dispatchThreads(ceil(channels / 4), ceil(n / R)).
// Function constants: 0 bool: channels is no multiple of 4; for cc_convolve_<R> also 1 int: taps, 2 bool: norm, 3 bool: silu.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct CcArgs {
    int n, channels;
    int valid;   // gate
    int before;  // convolve
};

#ifndef __METAL_VERSION__
// Eight rows read the input fewer times, which counts once it is too large for the caches; four need fewer registers.
inline int cc_rows(const CcArgs& a) { return int64_t(a.n) * a.channels < 1 << 20 ? 4 : 8; }
#endif
