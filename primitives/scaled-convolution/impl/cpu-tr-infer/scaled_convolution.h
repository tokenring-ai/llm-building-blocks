// The scaled causal convolution with residual on a CPU with AVX-512F. Formulas and shapes: ../../SPEC.md.
#pragma once

namespace scaled_convolution {

struct Convolution {
    int m, channels;
    int taps;             // 2 to 8, the token's own included
    int heads;            // 0: static weights. Otherwise the channels are split evenly among this many heads with weights of their own
    float scale;
    const float* weight;  // static: [channels][taps], the oldest first; dynamic: [taps][channels], by lag, the token's own first
    const float* own;     // dynamic: [m][heads][taps], by lag; static: not read
};

bool available();

// x, y: [m][channels], not the same memory. history: [taps - 1][channels], the oldest first; it is replaced by the last inputs.
// Does channels c0 .. c1 - 1: threads take different ones.
void convolve(const Convolution& c, const float* x, float* history, float* y, int c0, int c1);

}  // namespace scaled_convolution
