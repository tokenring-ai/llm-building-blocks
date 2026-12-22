// A GGUF block-quantized matrix times float32 activations on CUDA. Formulas and block layouts:
// ../../SPEC.md. All pointers are device memory. Each call queues kernels on `stream` and returns:
// 0, or nonzero with the reason in quantized_matmul_cuda_error(). Nothing is allocated.
//
// W is read as it lies in the GGUF file, not repacked; it must start on a 16-byte boundary (GGUF
// aligns tensors to 32). x and `scratch` must be aligned to 16 bytes as well. Two calls that may
// overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* quantized_matmul_cuda_error();  // of the last failed call on this thread

// Bytes of `scratch` for m rows of activations, on the current device. `q8`: for mul_q8.
size_t quantized_matmul_cuda_scratch_bytes(int type, int n, int k, int m, bool q8);

// y[t][r] = sum over j of W[r][j] x[t][j], for m rows of x [m][k] and n rows of W. `type` is ggml's
// number: 8 for Q8_0 (k a multiple of 32), 12 for Q4_K (k a multiple of 256). `ldy`: floats from one
// token's outputs to the next, at least n.
//
// One token multiplies in float32. Two or more run on the integer tensor cores (compute capability 8.0
// and later): each 32 activations become 24-bit integers times a power of two, relative to the largest
// of the 32, and their products with the codes of W add up without rounding. An activation is off by at
// most 2^-23 of that largest one. In an output that the largest one takes part in, that is float32
// rounding. In an output where its weight is zero it is not: measured, with one activation 10^4 times
// the others, such outputs were off by 5e-5 of their size, and 10^6 times by 3e-3.
// Range for two or more tokens: activations below 1e-31 lose precision, and above 1e33 the result is
// not finite. NaN or infinity in x makes all of the token's outputs NaN.
int quantized_matmul_cuda_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                              void* scratch, cudaStream_t stream);

// The same with x first rounded to 8-bit integers as llama.cpp does on a CPU: faster for batches, and
// less accurate. x must be finite.
int quantized_matmul_cuda_mul_q8(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                                 void* scratch, cudaStream_t stream);
}
