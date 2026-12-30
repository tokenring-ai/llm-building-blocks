// A LoRA adapter beside one matrix on AMD GPUs with waves of 32 lanes (RDNA): what it adds to any product. Formulas and layouts: ../../SPEC.md (`add`).
//
// All pointers are device memory. The call queues two kernels on `stream` and returns: 0, or nonzero with the reason in
// lora_add_rocm_error(). Nothing is allocated. Two calls that may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <hip/hip_runtime.h>

extern "C" {
const char* lora_add_rocm_error();  // of the last failed call on this thread

// Bytes of `scratch` for m tokens.
size_t lora_add_rocm_scratch_bytes(int m, int r);

// y[t] = y0[t] + b (scale * (a x[t])). y may be y0.
// `type`: 0 float32, 1 float16, 30 bfloat16. a: [r][k], b: [n][r], both as the checkpoint has them; scale: [r]; x: [m][k];
// y0, y: [m][n]. k: a multiple of 8. a, b, x and `scratch` are aligned to 16 bytes. An r that is a multiple of 4 is faster.
int lora_add_rocm(int type, const void* a, const void* b, const float* scale, int r, int n, int k, const float* x, int m, const float* y0, float* y,
                  void* scratch, hipStream_t stream);
}
