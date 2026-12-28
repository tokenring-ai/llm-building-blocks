// A matrix in one of GGUF's formats, laid out anew in strips of 16 rows, times activations, both as float16, on the tensor cores
// of NVIDIA Thor (sm_110a). What it computes exactly (`mul_f16`) and the file's block layouts: ../../SPEC.md.
//
// `pack_gguf` in gguf_strips.h writes the strips, on the CPU; copy them to the card as they are. All pointers here are device
// memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the reason in gguf_tcgen05_strips_error().
// Nothing is allocated.
//
// `type` is ggml's number of the format: 2 Q4_0, 3 Q4_1, 6 Q5_0, 7 Q5_1, 8 Q8_0, 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K,
// 20 IQ4_NL, 23 IQ4_XS. k, the columns, is a whole number of blocks.
#pragma once
#include <cuda_runtime.h>

#include "gguf_strips.h"

extern "C" {
const char* gguf_tcgen05_strips_error();  // of the last failed call on this thread

// Whether the current device and this binary have the instructions.
bool gguf_tcgen05_strips_available();

// Bytes of `scratch` for m rows of activations on the current device; 0 and an error for arguments that the call would refuse.
size_t gguf_tcgen05_strips_scratch_bytes(int type, int n, int k, int m);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's outputs to the next, at least
// n. `packed` on a 64-byte boundary, x and `scratch` on one of 16; two calls that may overlap need two scratch buffers. Every
// weight must be below 65504 in magnitude, and the largest activation of a token must lie between 1e-33 and 3e38 or be zero.
int gguf_tcgen05_strips_mul_f16(int type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);
}
