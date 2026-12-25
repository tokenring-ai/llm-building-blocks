// The gate and the depthwise convolution of a Conformer layer on one thread, AVX-512F. No allocation, no global state. Formulas and shapes:
// ../../SPEC.md. To use several threads, give each its own rows.
#pragma once
#include <cstddef>

namespace conformer_convolution {

bool available();  // this CPU has AVX-512F

// x [n][2 * channels] -> y [n][channels]; the rows from `valid` on become 0. Computes the rows first .. first + count - 1.
void gate(int channels, int valid, const float* x, float* y, int first, int count);

struct Convolution {
    int channels, taps;
    int before;  // taps that lie on earlier rows: 0 to taps - 1
    bool silu;
};
size_t scratch_bytes(const Convolution& c);
// x, y [n][channels]; weight [channels][taps]; bias, norm_scale, norm_shift [channels]; the last two are null if there is no norm. Computes the
// rows first .. first + count - 1 from all of x. `scratch` is aligned to 64 bytes.
void convolve(const Convolution& c, int n, const float* x, const float* weight, const float* bias, const float* norm_scale, const float* norm_shift,
              float* y, void* scratch, int first, int count);

}  // namespace conformer_convolution
