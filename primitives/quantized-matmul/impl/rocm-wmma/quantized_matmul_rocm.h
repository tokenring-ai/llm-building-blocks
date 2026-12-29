// A GGUF block-quantized matrix times float32 activations on ROCm. Formulas and block layouts:
// ../../SPEC.md. All pointers are device memory. Each call queues kernels on `stream` and returns:
// 0, or nonzero with the reason in quantized_matmul_rocm_error(). Nothing is allocated.
//
// W is read as it lies in the GGUF file, not repacked, and must start at an even address. `scratch` must
// be aligned to 16 bytes. Two calls that may overlap need two scratch buffers.
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {
const char* quantized_matmul_rocm_error();  // of the last failed call on this thread

// Bytes of `scratch` for m rows of activations. `q8`: for mul_q8.
size_t quantized_matmul_rocm_scratch_bytes(int type, int n, int k, int m, bool q8);

// y[t][r] = sum over j of W[r][j] x[t][j], for m rows of x [m][k] and n rows of W. `type` is ggml's
// number: 8 for Q8_0 (k a multiple of 32), 12 for Q4_K (k a multiple of 256). `ldy`: floats from one
// token's outputs to the next, at least n.
//
// One token multiplies in float32. Two or more run on the matrix instructions (WMMA, from RDNA3 on): each
// 32 activations become 24-bit integers times a power of two, relative to the largest of the 32, and
// their products with the codes of W add up without rounding. An activation is off by at most 2^-23 of
// that largest one. In an output that the largest one takes part in, that is float32 rounding. In an
// output where its weight is zero it is not, so activations more than 32 times as large as most of the 32 are
// taken out, and their products added in float32.
// Range for two or more tokens: activations below 1e-31 lose precision, and above 1e33 the result is
// not finite. NaN or infinity in x makes all of the token's outputs NaN.
int quantized_matmul_rocm_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                              void* scratch, hipStream_t stream);

// The same with x first rounded to 8-bit integers as llama.cpp does on a CPU: faster for batches, and
// less accurate. x must be finite.
int quantized_matmul_rocm_mul_q8(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                                 void* scratch, hipStream_t stream);
}
