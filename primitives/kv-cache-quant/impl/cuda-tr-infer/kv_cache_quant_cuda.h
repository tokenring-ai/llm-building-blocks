// The rotated, block-quantized key/value cache on CUDA. All pointers are device memory, contiguous, in
// the shapes of ../../SPEC.md. Each call queues one kernel on `stream` and returns: 0, or nonzero with
// the reason in kv_cache_quant_cuda_error(). Nothing is allocated and no scratch is needed.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* kv_cache_quant_cuda_error();  // of the last failed call on this thread

// x [m][n] in place; n is a power of two from 2 to 1024.
int kv_cache_quant_cuda_hadamard(float* x, int m, int n, cudaStream_t stream);

// x [m][n] -> codes [m][n * bits / 8], scales [m][n / 32] (float16 bits). n is a multiple of 32, bits is
// 8 or 4, rot is 0 or a power of two from 32 to 1024 that divides n.
int kv_cache_quant_cuda_encode(const float* x, int m, int n, int bits, int rot, uint8_t* codes, uint16_t* scales,
                               cudaStream_t stream);

// The way back.
int kv_cache_quant_cuda_decode(const uint8_t* codes, const uint16_t* scales, int m, int n, int bits, int rot, float* x,
                               cudaStream_t stream);
}
