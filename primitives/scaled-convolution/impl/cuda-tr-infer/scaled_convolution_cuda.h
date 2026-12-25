// The scaled causal convolution with residual on CUDA. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cuda_runtime.h>

struct ScaledConvolution {
    int m, channels;
    int taps;             // 2 to 8, the token's own included
    int heads;            // 0: static weights. Otherwise the channels are split evenly among this many heads with weights of their own
    float scale;
    const float* weight;  // static: [channels][taps], the oldest first; dynamic: [taps][channels], by lag, the token's own first
    const float* own;     // dynamic: [m][heads][taps], by lag; static: not read
};

// x, y: [m][channels], not the same memory. history: [taps - 1][channels], the oldest first; it is replaced by the last inputs.
// Launches on `stream` and does not wait. Returns 0, or 1 with the reason in scaled_convolution_cuda_error() (of the calling thread).
int scaled_convolution_cuda(const ScaledConvolution& c, const float* x, float* history, float* y, cudaStream_t stream);
const char* scaled_convolution_cuda_error();
