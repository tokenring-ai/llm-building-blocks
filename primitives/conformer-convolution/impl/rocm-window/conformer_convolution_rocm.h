// The gate and the depthwise convolution of a Conformer layer on ROCm. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <hip/hip_runtime.h>

// All pointers are to device memory. The functions launch on `stream` and do not wait. They return 0, or 1 with the reason in
// conformer_convolution_rocm_error() (of the calling thread).

// x [n][2 * channels] -> y [n][channels]; the rows from `valid` on become 0.
int conformer_convolution_rocm_gate(int n, int channels, int valid, const float* x, float* y, hipStream_t stream);

struct ConformerConvolution {
    int channels, taps;
    int before;  // taps that lie on earlier rows: 0 to taps - 1
    bool silu;
};
// x, y [n][channels]; weight [channels][taps]; bias, norm_scale, norm_shift [channels]; the last two are null if there is no norm.
int conformer_convolution_rocm_convolve(const ConformerConvolution& c, int n, const float* x, const float* weight, const float* bias,
                                        const float* norm_scale, const float* norm_shift, float* y, hipStream_t stream);
const char* conformer_convolution_rocm_error();
