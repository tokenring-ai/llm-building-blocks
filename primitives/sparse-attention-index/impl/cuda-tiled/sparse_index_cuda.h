// The sparse attention index on CUDA. All pointers are device memory in the shapes of ../../SPEC.md:
// q [m][heads][dim], w [m][heads], keys [n][dim], scores [m][n], visible [m], idx [m][k]. q and keys
// start at a multiple of 16 bytes. Each call queues kernels on `stream` and returns: 0, or nonzero with
// the reason in sparse_index_cuda_error(). Nothing is allocated.
//
// Limits: heads 1 to 64, dim a multiple of 4 up to 256, m at most 65,535. n and k have none.
#pragma once
#include <cuda_runtime.h>

extern "C" {
const char* sparse_index_cuda_error();  // of the last failed call on this thread

int sparse_index_cuda_score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads,
                            int dim, float scale, float* scores, cudaStream_t stream);

int sparse_index_cuda_select(const float* scores, const int* visible, int m, int n, int k, int* idx, cudaStream_t stream);

// Both. `scratch` is [m][n] floats: the scores, but only of tokens that see more than k positions, and
// only of positions they see. The rest is left as it was.
int sparse_index_cuda_index(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads,
                            int dim, int k, float scale, float* scratch, int* idx, cudaStream_t stream);
}
