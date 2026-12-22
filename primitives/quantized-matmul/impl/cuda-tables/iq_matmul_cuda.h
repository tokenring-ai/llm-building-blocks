// A matrix in one of GGUF's IQ formats times float32 activations on CUDA. Formulas and block layouts:
// ../../SPEC.md. All pointers are device memory. Each call queues kernels on `stream` and returns:
// 0, or nonzero with the reason in iq_matmul_cuda_error(). Nothing is allocated.
//
// W is read as it lies in the GGUF file, not repacked; it must start on a 16-byte boundary (GGUF
// aligns tensors to 32). x and `scratch` must be aligned to 16 bytes as well. Two calls that may
// overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* iq_matmul_cuda_error();  // of the last failed call on this thread

// Bytes of `scratch` for m rows of activations, on the current device. `q8`: for mul_q8.
size_t iq_matmul_cuda_scratch_bytes(int type, int n, int k, int m, bool q8);

// y[t][r] = sum over j of W[r][j] x[t][j], for m rows of x [m][k] and n rows of W. `type` is ggml's
// number: 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS. k: a multiple of 256.
// `ldy`: floats from one token's outputs to the next, at least n.
//
// Each 32 activations become 24-bit integers times a power of two, relative to the largest of the 32,
// and their products with the codes of W add up without rounding. An activation is off by at most 2^-23 of
// that largest one. No code of these formats is zero, so the largest one takes part in every output (but for
// scales that are zero), and the errors stay small beside it: they count at most as much more as the
// largest code of W is larger than the one that meets the largest activation, 5 times for IQ2, 16 for IQ3,
// 127 for IQ4_XS. So a token with one activation hundreds of times larger than its neighbours can, where a
// single row of W dominates its outputs, be off by 1e-6 to 2e-5 of them; so can one whose products cancel
// to a hundredth of their size. Otherwise the error is that of float32.
// Range: activations below 1e-31 lose precision, and above 1e33 the result may not be finite. NaN or
// infinity in x makes all of the token's outputs NaN.
int iq_matmul_cuda_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                       void* scratch, cudaStream_t stream);

// The same with x first rounded to 8-bit integers as llama.cpp does on a CPU: faster for batches, and
// less accurate. x must be finite.
int iq_matmul_cuda_mul_q8(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                          void* scratch, cudaStream_t stream);
}
