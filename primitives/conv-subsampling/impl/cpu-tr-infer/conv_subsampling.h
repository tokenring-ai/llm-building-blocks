// A masked 2D convolution of an audio encoder's input on one thread, AVX-512F. No allocation, no global state. Formulas and shapes:
// ../../SPEC.md. To use several threads, give each its own output channels, or its own part of a clip.
#pragma once
#include <cstddef>

namespace conv_subsampling {

bool available();  // this CPU has AVX-512F

struct Convolution {
    int in, out;       // channels; the same number if depthwise
    int frames, bins;  // of the input
    int valid;         // input frames that count, 1 to `frames`
    int kernel, stride, pad, pad_end;
    bool depthwise, relu;
};
// The output's frames and bins, and how many of the frames count.
struct Size {
    int frames, bins, valid;
};
Size size(const Convolution& c);
size_t scratch_bytes(const Convolution& c);
// x [in][frames][bins]; weight [out][in, or 1 if depthwise][kernel][kernel]; bias [out]; y [out][frames'][bins']. Computes the output channels
// first .. first + count - 1 and leaves the others in y alone. `scratch` is aligned to 64 bytes.
void convolve(const Convolution& c, const float* x, const float* weight, const float* bias, float* y, void* scratch, int first, int count);

}  // namespace conv_subsampling
