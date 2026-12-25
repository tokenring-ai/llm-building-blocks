// Short depthwise convolutions on CUDA. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// The forms with a history.
struct ShortConvolution {
    int m, channels;      // m at most 524280
    int taps;             // 2 to 8, the token's own included
    const float* weight;  // [channels][taps], the oldest first
};
enum class ShortConvolutionForm { silu, silu_bf16, gated };

// The form with weights of each token, inside its block of tokens.
struct BlockConvolution {
    int m, channels;         // at most 65535 and 32768
    int taps;                // 1 to 8
    int group;               // neighbouring channels that share a number of `own`
    int sides, side;         // `weight` and `own` hold `sides` sets; `side` is used
    const float* weight;     // [sides][taps][channels], by lag, the token's own first
    const float* own;        // [m][sides][taps][channels / group], by lag as well
    const int32_t* segment;  // [m]; where it changes a block begins
};

// Both launch one kernel on `stream` and do not wait. They return 0, or 1 with the reason in short_convolution_cuda_error() (of the calling
// thread). All pointers are to the card's memory.

// in: [m][channels], or for `gated` [m][3][channels]. y: [m][channels], not the same memory.
// history: [taps - 1][channels], the oldest first; replaced by the last inputs.
int short_convolution_cuda(ShortConvolutionForm form, const ShortConvolution& c, const float* in, float* history, float* y, cudaStream_t stream);
// x, y: [m][channels], not the same memory.
int block_convolution_cuda(const BlockConvolution& b, const float* x, float* y, cudaStream_t stream);
const char* short_convolution_cuda_error();
