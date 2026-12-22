// The rotated, block-quantized key/value cache on ROCm. All pointers are device memory, contiguous, in
// the shapes of ../../SPEC.md. Each call queues one kernel on `stream` and returns: 0, or nonzero with
// the reason in kv_cache_quant_rocm_error(). Nothing is allocated and no scratch is needed.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

extern "C" {
const char* kv_cache_quant_rocm_error();  // of the last failed call on this thread

// x [m][n] in place; n is a power of two from 2 to 4096.
int kv_cache_quant_rocm_hadamard(float* x, int m, int n, hipStream_t stream);

// x [m][n] -> codes [m][n * bits / 8], scales [m][n / 32] (float16 bits). n is a multiple of 32, bits is
// 8 or 4, rot is 0 or a power of two from 32 to 4096 that divides n.
int kv_cache_quant_rocm_encode(const float* x, int m, int n, int bits, int rot, uint8_t* codes, uint16_t* scales,
                               hipStream_t stream);

// The way back.
int kv_cache_quant_rocm_decode(const uint8_t* codes, const uint16_t* scales, int m, int n, int bits, int rot, float* x,
                               hipStream_t stream);
}
