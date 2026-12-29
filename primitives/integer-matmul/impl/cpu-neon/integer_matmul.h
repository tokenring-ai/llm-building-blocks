// A matrix of grouped integers (AWQ, GPTQ, compressed-tensors, MLX) times float32 activations, on one thread of an Arm CPU with
// NEON's 8-bit dot products (dotprod). Formulas and the checkpoints' layouts: ../../SPEC.md.
//
// The products read strips, not a checkpoint's bytes: `pack` in strips.h writes them. No allocation, no global state; the
// caller brings the memory. For several threads, pack a part of the rows for each and give each its own scratch.
//
// `i8mm`: use the 8-bit matrix products (smmla) too, from two tokens; only where i8mm_available(). They are twice as fast as the
// dot products on Arm's Neoverse cores. On Apple's the dot products are as fast.
#pragma once
#include "strips.h"

namespace integer_matmul {

bool available();  // this CPU has dotprod
bool i8mm_available();

// y[t][r] for m rows of x [m][k]. `ldy`: floats from one token's outputs to the next, at least n. scratch: aligned to 64 bytes.
size_t scratch_bytes(const Layout& l, int m);

// The activations as four 8-bit digits, relative to the largest of up to 128 columns that share a scale: one is off by at most
// 2^-31 of that. Values more than 128 times as large as the rest, if they are at most twelve and a quarter of the columns,
// are multiplied by themselves, in float32. x is finite, and the largest value zero or between 1e-28 and 1e36.
void mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);

// x rounded to 8-bit digits by 32 columns: one; two; two, the second with a scale of its own; or two of which the weights'
// integers are multiplied by the first only, but the zero points and biases by both.
enum Digits { ONE, TWO, TWO_OWN, ONE_OFFSET };
void mul_q8(const Layout& l, const uint8_t* packed, Digits digits, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);

// x rounded to 8 bits as compressed-tensors does; CT_INT8 with group = k <= 65536 and no zero points.
enum Rounding { DYNAMIC, DYNAMIC_ASYMMETRIC, STATIC, STATIC_ASYMMETRIC };
void mul_a8(const Layout& l, const uint8_t* packed, Rounding act, const float* x, int m, float x_scale, int x_zero, float* y,
            size_t ldy, void* scratch, bool i8mm);

}  // namespace integer_matmul
