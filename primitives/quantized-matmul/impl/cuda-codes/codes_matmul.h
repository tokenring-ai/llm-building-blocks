// A matrix in one of GGUF's block formats times float32 activations on CUDA, the activations rounded to 8 bits, to two 8-bit
// digits, or to float16. What each function computes exactly, and the block layouts: ../../SPEC.md. All pointers are device
// memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the reason in codes_matmul_error(). Nothing
// is allocated.
//
// `type` is ggml's number of the format: 2 Q4_0, 3 Q4_1, 6 Q5_0, 7 Q5_1, 8 Q8_0, 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K,
// 18 IQ3_XXS, 19 IQ1_S, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 29 IQ1_M. k, the columns, is a whole number of blocks.
// W is read as it lies in the GGUF file, not repacked; it must start on a 16-byte boundary (GGUF aligns tensors to 32), and
// up to 15 bytes after its end may be read: they must be part of the allocation. x and `scratch` must be aligned to 16
// bytes. y is [m][n] without gaps. Two calls that may overlap need two scratch buffers. x must be finite.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// Tokens from which codes_matmul_q8x1 uses the integer tensor cores (when k is a multiple of 64).
constexpr int CODES_TILES_FROM = 16;

extern "C" {
const char* codes_matmul_error();  // of the last failed call on this thread

size_t codes_matmul_row_bytes(int type, int k);  // of W; 0 for a type or a k that is not supported

// Bytes of `scratch` for m <= 65528 rows of activations on the current device; 0 and an error for arguments that the call would refuse.
size_t codes_matmul_q8x1_scratch_bytes(int type, int n, int k, int m);
size_t codes_matmul_q8x2_scratch_bytes(int type, int n, int k, int m);
size_t codes_matmul_f16_scratch_bytes(int type, int n, int k, int m);

// The activations as one 8-bit integer each, with a scale for every 32.
int codes_matmul_q8x1(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// The activations as two such digits, about 15 bits. Meant for a few tokens: there is no version of it on the tensor cores.
int codes_matmul_q8x2(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// Weights and activations as float16, summed in float32, on the tensor cores. Meant for 16 tokens and more. Every weight must be
// below 65504 in magnitude, and the largest activation of a token must lie between 1e-33 and 3e38 or be zero.
int codes_matmul_f16(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
}
