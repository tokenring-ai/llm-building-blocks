// The wide residual on CUDA. Shapes and formulas: ../../SPEC.md. All pointers are device memory; rows whose length is a multiple
// of 4 and that are aligned to 16 bytes are read faster. Each call queues one kernel on `stream` and returns 0, or nonzero
// with the reason in wide_residual_cuda_error(). Nothing is allocated and no scratch memory is needed.
// hc is 1 to 8, and m (n of `read_rows`) at most 65,535.
#pragma once
#include <cuda_runtime.h>

extern "C" {
const char* wide_residual_cuda_error();  // of the last failed call on this thread

// One read: `weights` [hc] before the sigmoid, `norm` [h], and where the result goes, `x` [tokens][h].
typedef struct {
    const float *weights, *norm;
    float* x;
} WideResidualCudaRead;

// `read` with n_reads 1 or 2. With `rows` not null, m rows of x: that of token rows[0], rows[1], ... (`read_rows`).
int wide_residual_cuda_read(const float* streams, const int* rows, int m, int hc, int h, const WideResidualCudaRead* reads,
                            int n_reads, float eps, cudaStream_t stream);
// `write` with n_reads 0, `write_read` with 1 or 2. `streams` [m][hc][h] is changed in place. `y` and, unless null, `y2`
// are [m][h]; `write` and `retain` [hc] are before the sigmoid. x must not overlap streams, y or y2.
int wide_residual_cuda_write_read(float* streams, const float* y, const float* y2, const float* write, const float* retain,
                                  float max_forget, int m, int hc, int h, const WideResidualCudaRead* reads, int n_reads,
                                  float eps, cudaStream_t stream);
}
