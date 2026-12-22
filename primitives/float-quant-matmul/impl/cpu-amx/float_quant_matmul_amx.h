// An NVFP4 or FP8 matrix times float32 activations on one thread, AMX-BF16.
// Formulas and byte layouts: ../../SPEC.md.
//
// Every weight without its float32 scale is exactly a bfloat16, NVFP4's FP8 scales included. For `mul`
// each activation is split into three bfloat16 whose sum it is exactly; for `mul_quant` a rounded activation is
// one. The rest is AMX's float32 sums of bfloat16 products.
//
// W is read as it lies in the checkpoint, at any alignment: nothing is repacked or kept between
// calls. No allocation; the caller brings the scratch memory. For several threads, give each its own
// rows (for FP8_BLOCK from a multiple of 128 on), y + first, and its own scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace float_quant_matmul_amx {

enum Format { NVFP4, FP8_TENSOR, FP8_ROW, FP8_BLOCK };

struct Matrix {
    Format format;
    int n, k;              // rows (outputs) and columns (inputs); NVFP4: k a multiple of 16
    const uint8_t* W;      // [n][k / 2] or [n][k]
    const uint8_t* scale8; // NVFP4: [n][k / 16]
    float global_scale;    // NVFP4: divides
    const float* scale;    // FP8: [1], [n] or [ceil(n / 128)][ceil(k / 128)]
};

// Whether this CPU has AMX-BF16 and AVX-512 F, BW, DQ, VL, VBMI and BF16. Asks Linux for the permission to use
// AMX, which it gives to the process: call it once before the threads start.
bool available();

size_t scratch_bytes();  // for either operation and any size, 64-byte aligned

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's
// outputs to the next, at least n. AMX takes numbers below 2^-126 as zero: activations below 1e-33
// lose precision. The tile registers are used and released.
void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch);

// The same with x first rounded to NVFP4 or FP8. `x_scale`: the checkpoint's static scale of the
// activations, for NVFP4 (input_global_scale) and FP8_TENSOR (input_scale); the others ignore it.
void mul_quant(const Matrix& w, float x_scale, const float* x, int m, float* y, size_t ldy, void* scratch);

}  // namespace float_quant_matmul_amx
