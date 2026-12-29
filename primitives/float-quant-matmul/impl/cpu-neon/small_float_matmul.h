// An NVFP4, FP8, MXFP4 or MXFP8 matrix times float32 activations, on one thread of an Arm CPU with NEON's 8-bit dot products
// (dotprod). Formulas and byte layouts: ../../SPEC.md.
//
// W is read as it lies in the checkpoint, at any alignment: nothing is repacked or kept between calls. No allocation, no global
// state but constant tables; the caller brings the scratch memory. For several threads, give each its own rows (for FP8_BLOCK
// from a multiple of 128 on), y + first, and its own scratch.
//
// `i8mm`: use the 8-bit matrix products (smmla) too, which are faster from two tokens; only where i8mm_available().
#pragma once
#include <cstddef>
#include <cstdint>

namespace small_float {

enum Format { NVFP4, FP8_TENSOR, FP8_ROW, FP8_BLOCK, MXFP4, MXFP8 };

struct Matrix {
    Format format;
    int n, k;               // rows (outputs) and columns (inputs); k a multiple of 16 for NVFP4, of 32 for MXFP4 and MXFP8
    const uint8_t* W;       // [n][k / 2] for NVFP4 and MXFP4, else [n][k]
    const uint8_t* scale8;  // NVFP4: [n][k / 16], MXFP4 and MXFP8: [n][k / 32]
    float global_scale;     // NVFP4: divides
    const float* scale;     // FP8: [1], [n] or [ceil(n / 128)][ceil(k / 128)]
};

bool available();  // this CPU has dotprod
bool i8mm_available();

// Bytes of `scratch` for any of the operations, 64-byte aligned.
size_t scratch_bytes(int k, int m);

// All: y[t][r] for m rows of x [m][k]. `ldy`: floats from one token's outputs to the next, at least n.

// mul. 4-bit weights with fewer than four tokens: the activations as three 8-bit digits relative to the largest of each group,
// one off by at most 2^-24 of that. Up to four values of 32 (NVFP4: three of 16) that are more than 32 times as large as the
// rest are multiplied apart, in float32, for the others would lose too much where the weights of these are zero. With more such
// values the digits stay relative to the largest. Everything else is in float32.
void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch);

// The same with x first rounded to NVFP4 or FP8. `x_scale`: the checkpoint's static scale of the activations, for NVFP4
// (input_global_scale) and FP8_TENSOR (input_scale); the others ignore it. Not for MXFP4 and MXFP8.
void mul_quant(const Matrix& w, float x_scale, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);

// MXFP4 and MXFP8: with x rounded to MXFP8.
void mul_mxfp8(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch);

// MXFP4: with x rounded to one 8-bit integer by 256 columns, or to two with a scale each.
void mul_q8x1(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);
void mul_q8x2_own(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);

}  // namespace small_float
