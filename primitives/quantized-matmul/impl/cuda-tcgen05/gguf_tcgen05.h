// A matrix in one of GGUF's block formats times activations, both as float16, on the tensor cores of NVIDIA Thor
// (sm_110a). What it computes exactly (`mul_f16`) and the block layouts: ../../SPEC.md.
// Measured on Thor, it takes less time than ../cuda-codes for this operation from 128 tokens on (from 512 on, about half, for
// Q6_K 0.7 and for Q8_0 0.2 to 0.4), and mostly for fewer; Q4_K, IQ3_XXS and IQ4_XS with many more rows than columns are the
// exception, up to 64 tokens. For one token, that one's `mul_q8x1` takes about a quarter of either's time.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the reason in
// gguf_tcgen05_error(). Nothing is allocated.
//
// `type` is ggml's number of the format: 2 Q4_0, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 18 IQ3_XXS, 20 IQ4_NL,
// 21 IQ3_S, 23 IQ4_XS. k, the columns, is a whole number of blocks.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* gguf_tcgen05_error();  // of the last failed call on this thread

// Whether the current device and this binary have the instructions.
bool gguf_tcgen05_available();

size_t gguf_tcgen05_row_bytes(int type, int k);  // of W; 0 for a type or a k that is not supported

// Bytes of `scratch` for m rows of activations on the current device; 0 and an error for arguments that the call would refuse.
size_t gguf_tcgen05_scratch_bytes(int type, int n, int k, int m);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. W is read as it lies in the GGUF file, up to the end of the
// 16-byte word that holds its last byte. `ldy`: floats from one token's outputs to the next, at least n. W, x and `scratch` on
// a 16-byte boundary; two calls that may overlap need two scratch buffers. Every weight must be below 65504 in magnitude, and
// the largest activation of a token must lie between 1e-33 and 3e38 or be zero.
int gguf_tcgen05_mul_f16(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);
}
