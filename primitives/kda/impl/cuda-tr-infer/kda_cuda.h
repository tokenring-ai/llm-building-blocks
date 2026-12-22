// Kimi Delta Attention's recurrence on CUDA. All pointers are device memory, float32, contiguous, in
// the shapes of ../../SPEC.md. The call queues one kernel on `stream` and returns: 0, or nonzero with
// the reason in kda_cuda_error(). Nothing is allocated and no scratch is needed.
// Calls that split a sequence at multiples of four tokens give the same bits as one call; other splits
// differ by rounding.
#pragma once
#include <cuda_runtime.h>

extern "C" {
const char* kda_cuda_error();  // of the last failed call on this thread

// m tokens of `heads` heads. state [heads][dk][dv] is read and written; y [m][heads][dv] is written.
// q, k, g [m][heads][dk], v [m][heads][dv], beta [m][heads]. dk 1 to 256, heads and dv at least 1;
// heads and dv / 32 at most 65,535. Fastest when dk is a multiple of 32.
int kda_cuda_scan(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta,
                  float* y, int m, int heads, int dk, int dv, float qk_eps, cudaStream_t stream);
}
