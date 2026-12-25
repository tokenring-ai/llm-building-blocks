// Short depthwise convolutions on a CPU with AVX-512F. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cstdint>

namespace short_convolution {

bool available();

// The forms with a history. Channels c0 .. c1 - 1 are done: threads take different ones.
struct Convolution {
    int m, channels;
    int taps;             // 2 to 8, the token's own included
    const float* weight;  // [channels][taps], the oldest first
};
enum class Form { silu, silu_bf16, gated };
// in: [m][channels], or for `gated` [m][3][channels]. y: [m][channels], not the same memory.
// history: [taps - 1][channels], the oldest first; replaced by the last inputs. Needs up to 130 KB of stack.
void convolve(Form form, const Convolution& c, const float* in, float* history, float* y, int c0, int c1);

// The form with weights of each token, inside its block of tokens.
struct Block {
    int m, channels;
    int taps;                // 1 to 8
    int group;               // neighbouring channels that share a number of `own`
    int sides, side;         // `weight` and `own` hold `sides` sets; `side` is used
    const float* weight;     // [sides][taps][channels], by lag, the token's own first
    const float* own;        // [m][sides][taps][channels / group], by lag as well
    const int32_t* segment;  // [m]; where it changes a block begins
};
// x, y: [m][channels], not the same memory. Channels c0 .. c1 - 1.
void convolve(const Block& b, const float* x, float* y, int c0, int c1);

}  // namespace short_convolution
