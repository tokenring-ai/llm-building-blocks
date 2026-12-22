// Kimi Delta Attention's recurrence on ROCm. All pointers are device memory, float32, contiguous, in
// the shapes of ../../SPEC.md. The call queues one kernel on `stream` and returns: 0, or nonzero with
// the reason in kda_rocm_error(). Nothing is allocated and no scratch is needed.
// Calls that split a sequence differ from one call by rounding.
#pragma once
#include <hip/hip_runtime.h>

extern "C" {
const char* kda_rocm_error();  // of the last failed call on this thread

// m tokens of `heads` heads. state [heads][dk][dv] is read and written; y [m][heads][dv] is written.
// q, k, g [m][heads][dk], v [m][heads][dv], beta [m][heads]. dk 1 to 256, heads and dv at least 1.
// Fastest when dv is a multiple of 64.
int kda_rocm_scan(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta,
                  float* y, int m, int heads, int dk, int dv, float qk_eps, hipStream_t stream);
}
