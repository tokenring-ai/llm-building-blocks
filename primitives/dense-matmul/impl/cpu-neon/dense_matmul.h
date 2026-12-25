// A float32, float16 or bfloat16 matrix times float32 activations, on one thread of an Arm CPU with NEON. Formulas: ../../SPEC.md.
//
// W is read as it lies in the checkpoint, at any alignment: nothing is repacked or kept between calls. No allocation, no global
// state; the caller brings the scratch memory. For several threads, give each its own rows, y + first, and its own scratch.
//
// `bf16`: with bfloat16 weights, use the CPU's products of such numbers (bfdot, bfmmla), only where bf16_available(). On Arm's
// Neoverse cores bfmmla does four times the products of a float32 instruction, so even mul, with three bfloat16 for an activation,
// gains. On Apple's cores (M5) float32 is faster: pass false.
#pragma once
#include <cstddef>
#include <cstdint>

namespace dense_matmul {

enum Type { F32 = 0, F16 = 1, BF16 = 30 };

struct Matrix {
    Type type;
    int n, k;          // rows (outputs), columns (inputs)
    const uint8_t* W;  // [n][k] numbers
};

bool bf16_available();

size_t scratch_bytes(int k, int m);  // for any of the operations, 64-byte aligned

// y[t][r] for m rows of x [m][k]. `ldy`: floats from one token's outputs to the next, at least n.
void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool bf16);
// BF16 only: with each activation rounded to one bfloat16, or to the sum of two.
void mul_bf16(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool bf16);
void mul_bf16x2(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool bf16);

}  // namespace dense_matmul
