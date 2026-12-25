// A float32, float16 or bfloat16 matrix times float32 activations on one thread, AVX-512 and AMX.
// Formulas and byte layouts: ../../SPEC.md.
//
// W is read as it lies in the checkpoint, at any alignment: nothing is kept between calls. No allocation; the caller
// brings the scratch memory. For several threads, give each its own rows (from a multiple of 16 on), y + first,
// and its own scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace dense_matmul {

enum Type { F32 = 0, F16 = 1, BF16 = 30 };  // ggml's numbers

struct Matrix {
    Type type;
    int n, k;       // rows (outputs) and columns (inputs)
    const void* W;  // [n][k], the checkpoint's bytes
};

// Whether this CPU has AVX-512 F, BW, VL and BF16. Also finds out whether it has AMX-BF16 and asks Linux for the
// permission to use it, which it gives to the process: call it once before anything else and before the threads start.
// Without AMX everything works, large batches of bfloat16 slower.
bool available();

size_t scratch_bytes(const Matrix& w, int m);  // for any operation, 64-byte aligned

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's outputs to the
// next, at least n.
void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch);

// The same with each activation first rounded to one bfloat16, or to the sum of two. For BF16 weights only.
// The instructions used take numbers below 2^-126 as zero.
void mul_bf16(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch);
void mul_bf16x2(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch);

}  // namespace dense_matmul
