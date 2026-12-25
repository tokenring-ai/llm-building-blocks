// The wide residual on ROCm. All pointers are device memory in the shapes of ../../SPEC.md, aligned to 4 bytes. Each call queues one
// kernel on `stream` and returns 0, or nonzero with the reason in wide_residual_rocm_error(). hc is 1 to 8.
#pragma once
#include <hip/hip_runtime.h>

struct WideResidualRocmRead {
    const float* weights;  // [hc], before the sigmoid
    const float* norm;     // [h]
    float* x;              // [m][h]
};

extern "C" {
const char* wide_residual_rocm_error();  // of the last failed call on this thread

// `read` of m tokens with 1 or 2 reads; with `rows`, of the tokens rows[0 .. m - 1] (`read_rows`).
int wide_residual_rocm_read(const float* streams, const int* rows, int m, int hc, int h, const WideResidualRocmRead* reads,
                            int n_reads, float eps, hipStream_t stream);

// `write` (n_reads = 0) or `write_read`. y2: the second addend, or null.
int wide_residual_rocm_write_read(float* streams, const float* y, const float* y2, const float* write, const float* retain,
                                  float max_forget, int m, int hc, int h, const WideResidualRocmRead* reads, int n_reads,
                                  float eps, hipStream_t stream);
}
