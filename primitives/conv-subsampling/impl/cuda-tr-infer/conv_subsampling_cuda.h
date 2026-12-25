// A masked 2D convolution of an audio encoder's input on CUDA. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cuda_runtime.h>

struct ConvSubsampling {
    int in, out;       // channels; the same number if depthwise
    int frames, bins;  // of the input
    int valid;         // input frames that count, 1 to `frames`
    int kernel, stride, pad, pad_end;
    bool depthwise, relu;
};
// The output's frames and bins, and how many of the frames count.
struct ConvSubsamplingSize {
    int frames, bins, valid;
};
ConvSubsamplingSize conv_subsampling_cuda_size(const ConvSubsampling& c);
// x [in][frames][bins]; weight [out][in, or 1 if depthwise][kernel][kernel]; bias [out]; y [out][frames'][bins']. All pointers are to device
// memory. Launches on `stream` and does not wait. Returns 0, or 1 with the reason in conv_subsampling_cuda_error() (of the calling thread).
int conv_subsampling_cuda(const ConvSubsampling& c, const float* x, const float* weight, const float* bias, float* y, cudaStream_t stream);
const char* conv_subsampling_cuda_error();
