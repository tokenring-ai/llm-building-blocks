// The mixture-of-experts step from weights in strips of 16 rows, on one thread of an Arm CPU with NEON's 8-bit dot products
// (dotprod). Formulas and shapes: ../../SPEC.md. The strips: strips.h; all its types but FP8.
//
// The activations are held as four 8-bit digits, relative to the largest of up to 128 columns that share a scale: one is off by at
// most 2^-31 of that. Values more than 128 times as large as the rest, if they are at most twelve and a quarter of the columns,
// are multiplied by themselves, in float32. x is finite, and a block's largest value zero or between 1e-28 and 1e36.
//
// No allocation, no global state; the caller brings the memory. For several threads, share out the tokens or the experts.
//
// `i8mm`: use the 8-bit matrix products (smmla) too, where an expert has several tokens; only where i8mm_available(). On Apple's M5
// it is up to a fifth faster without.
#pragma once
#include "products.h"

namespace moe_strips {

struct Experts {
    Weights how;
    int n, k, h, ffn;                 // experts, picks of a token, the widths
    const uint8_t *gate, *up, *down;  // the strips, 64-byte aligned; gate is not read if there is a `limit`
    float limit;                      // 0: SwiGLU; else the clamped squared ReLU
};
bool has_products(const Weights& how, int h, int ffn);
size_t scratch_bytes(const Experts& e, int m);  // 64-byte aligned
// y [m][h] from x [m][h] and each token's k experts idx and their weights; an idx outside 0 .. n - 1 adds nothing.
void experts(const Experts& e, const int32_t* idx, const float* weight, const float* x, int m, float* y, void* scratch, bool i8mm);

}  // namespace moe_strips
