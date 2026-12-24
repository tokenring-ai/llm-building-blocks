// A matrix in one of GGUF's block formats times float32 activations on CUDA, the weights decoded to float32 and every product
// and sum in float32. The formula and the block layouts: ../../SPEC.md. All pointers are device memory. The call queues one
// kernel on `stream` and returns: 0, or nonzero with the reason in rows_matmul_error(). Nothing is allocated, and there is no
// scratch memory.
//
// `type` is ggml's number of the format: 2 Q4_0, 3 Q4_1, 6 Q5_0, 7 Q5_1, 8 Q8_0, 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K,
// 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 19 IQ1_S, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 29 IQ1_M. k, the columns, is a whole
// number of blocks. W is read as it lies in the GGUF file, not repacked; W and x must start on a 16-byte boundary. y is [m][n]
// without gaps.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* rows_matmul_error();  // of the last failed call on this thread

size_t rows_matmul_row_bytes(int type, int k);  // of W; 0 for a type or a k that is not supported

int rows_matmul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, cudaStream_t stream);
}
