// The masked 2D convolution of an audio encoder's input on Metal: the arguments of the kernels in conv_subsampling.metal and how to
// dispatch them. Both the kernels and the host include this file. Formulas and shapes: ../../SPEC.md.
//
// Fill in `CsArgs`, the sizes of the output with cs_sizes, and bind 0 CsArgs, 1 x, 2 weight, 3 bias, 4 y. Nothing is to be dispatched if the
// output has no frames or no bins. Function constants: 0 kernel, 1 stride, 2 terms (in kernel^2), 3 relu, 4 whether `to_bins` is no
// multiple of 4.
//
//   depthwise:              cs_each, dispatchThreads(ceil(to_bins / 4), to_frames, out)
//   terms <= CS_FEW:        cs_few, dispatchThreads(ceil(to_bins / 4), to_frames, ceil(out / CS_CHANNELS))
//   else, cs_plain():       cs_tile_plain, threadgroups (ceil(to_frames to_bins / CS_PLACES), ceil(out / 32)) of 32 threads
//   else:                   cs_tile_gather, threadgroups (ceil(to_frames to_bins / CS_PLACES), ceil(out / 128)) of 128 threads
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define CS_FEW 16       // the most terms of a sum that a thread holds
#define CS_CHANNELS 16  // output channels a thread of cs_few computes
#define CS_PLACES 32    // output bins, counted through all frames, of a tile

struct CsArgs {
    int in, out, frames, bins, valid;
    int side, stride, pad, pad_end;     // side: `kernel`, a word of the language
    int to_frames, to_bins, to_valid;  // of the output
};

#ifndef __METAL_VERSION__
inline void cs_sizes(CsArgs& a) {
    const auto length = [&](int size) {
        const int room = size + a.pad + a.pad_end - a.side;
        return room < 0 ? 0 : room / a.stride + 1;
    };
    a.to_frames = length(a.frames), a.to_bins = length(a.bins), a.to_valid = length(a.valid);
    if (a.to_valid > a.to_frames) a.to_valid = a.to_frames;
}
// The kernel sees one number: the input itself is the right side of a matrix product.
inline bool cs_plain(const CsArgs& a) { return a.side == 1 && a.stride == 1 && a.pad == 0 && a.pad_end == 0; }
#endif
