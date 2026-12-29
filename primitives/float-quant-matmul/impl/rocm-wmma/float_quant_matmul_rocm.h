// An NVFP4, FP8, MXFP4 or MXFP8 matrix times float32 activations on ROCm. Formulas and byte layouts: ../../SPEC.md.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with
// the reason in float_quant_matmul_rocm_error(). Nothing is allocated.
//
// W is read as it lies in the checkpoint, not repacked, and rows may have any length. x and `scratch` must start
// on a 16-byte boundary, float32 scales on a 4-byte one. Two calls that may overlap need two scratch buffers.
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

enum { FQM_NVFP4, FQM_FP8_TENSOR, FQM_FP8_ROW, FQM_FP8_BLOCK, FQM_MXFP4, FQM_MXFP8 };

typedef struct {
    int format, n, k;       // rows (outputs) and columns (inputs); k a multiple of 16 for NVFP4, of 32 for the MX formats
    const uint8_t* W;       // [n][k / 2] for NVFP4 and MXFP4, else [n][k]
    const uint8_t* scale8;  // NVFP4: [n][k / 16]; MXFP4, MXFP8: [n][k / 32]
    float global_scale;     // NVFP4: divides (a host value)
    const float* scale;     // FP8: [1], [n] or [ceil(n / 128)][ceil(k / 128)]
} fqm_matrix;

extern "C" {
const char* float_quant_matmul_rocm_error();  // of the last failed call on this thread

// Bytes of `scratch` for m rows of activations. `quant`: for mul_quant and mul_mxfp8.
size_t float_quant_matmul_rocm_scratch_bytes(const fqm_matrix* w, int m, bool quant);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's
// outputs to the next, at least n.
//
// One token multiplies in float32. Two or more run on the matrix instructions (WMMA, from RDNA3 on): every weight
// is exactly a float16, and every activation the sum of two, relative to the largest of its 128 columns. What the
// two do not hold is below 2^-23 of the activation itself down to 2^-26 of that largest one, and
// below 2^-38 of the largest one beneath that. Where more than half of the 128 are smaller than 2^-20 of the largest,
// the largest are taken out, and their products added in float32.
// Range for two or more tokens: activations below 1e-33 lose precision, and above 1e34 the result may
// not be finite. NaN or infinity in x makes outputs of that token NaN.
int float_quant_matmul_rocm_mul(const fqm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch,
                                hipStream_t stream);

// The same with x first rounded to NVFP4 or FP8. `x_scale` (a host value): the checkpoint's static scale
// of the activations, for NVFP4 (input_global_scale) and FP8_TENSOR (input_scale). A rounded activation is one
// float16, so two or more tokens take half the products of `mul`.
int float_quant_matmul_rocm_mul_quant(const fqm_matrix* w, float x_scale, const float* x, int m, float* y, size_t ldy,
                                      void* scratch, hipStream_t stream);

// For MXFP4 and MXFP8: the same with x first rounded to MXFP8.
int float_quant_matmul_rocm_mul_mxfp8(const fqm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch,
                                      hipStream_t stream);
}
