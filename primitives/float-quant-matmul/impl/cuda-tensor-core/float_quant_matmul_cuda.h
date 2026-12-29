// An NVFP4 or FP8 matrix times float32 activations on CUDA. Formulas and byte layouts: ../../SPEC.md.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with
// the reason in float_quant_matmul_cuda_error(). Nothing is allocated.
//
// W is read as it lies in the checkpoint, not repacked. W, x and `scratch` must start on a 16-byte
// boundary, the scales on a 4-byte one; rows may have any length. Two calls that may overlap need two
// scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { FQM_NVFP4, FQM_FP8_TENSOR, FQM_FP8_ROW, FQM_FP8_BLOCK };

typedef struct {
    int format, n, k;       // rows (outputs) and columns (inputs); NVFP4: k a multiple of 16
    const uint8_t* W;       // [n][k / 2] or [n][k]
    const uint8_t* scale8;  // NVFP4: [n][k / 16]
    float global_scale;     // NVFP4: divides (a host value)
    const float* scale;     // FP8: [1], [n] or [ceil(n / 128)][ceil(k / 128)]
} fqm_matrix;

extern "C" {
const char* float_quant_matmul_cuda_error();  // of the last failed call on this thread

// Bytes of `scratch` for m rows of activations, on the current device. `quant`: for mul_quant.
size_t float_quant_matmul_cuda_scratch_bytes(const fqm_matrix* w, int m, bool quant);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's
// outputs to the next, at least n.
//
// One token multiplies in float32. Two or more run on the tensor cores: every weight is exactly a
// float16, and every activation the sum of two, relative to the largest of its 128 columns. What the
// two do not hold is below 2^-23 of the activation itself down to 2^-26 of that largest one, and
// below 2^-38 of the largest one beneath that. One that is more than 2^20 times as large as most of the
// 128 is multiplied apart, in float32, so that they keep their digits where its weight is zero.
// Range for two or more tokens: activations below 1e-33 lose precision, and above 1e34 the result may
// not be finite. NaN or infinity in x makes outputs of that token NaN.
int float_quant_matmul_cuda_mul(const fqm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch,
                                cudaStream_t stream);

// The same with x first rounded to NVFP4 or FP8. `x_scale` (a host value): the checkpoint's static scale
// of the activations, for NVFP4 (input_global_scale) and FP8_TENSOR (input_scale). Two or more tokens use the
// tensor cores' own FP8 product (compute capability 8.9 and later) and block-scaled FP4 product (sm_120a).
int float_quant_matmul_cuda_mul_quant(const fqm_matrix* w, float x_scale, const float* x, int m, float* y, size_t ldy,
                                      void* scratch, cudaStream_t stream);
}
