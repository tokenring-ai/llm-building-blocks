// The sparse attention index on ROCm. All pointers are device memory in the shapes of ../../SPEC.md:
// q [m][heads][dim], w [m][heads], keys [n][dim], scores [m][n], visible [m], idx [m][k]; 4-byte
// alignment is enough. Each call queues kernels on `stream` and returns: 0, or nonzero with the reason in
// sparse_index_rocm_error(). Nothing is allocated.
//
// Limits: dim up to 256. Fastest when dim is a multiple of 4 and heads one of 8. More than 64 heads, or
// more than 32 of over 128 values, take a pass over the keys for each 64 or 32.
#pragma once
#include <hip/hip_runtime.h>

extern "C" {
const char* sparse_index_rocm_error();  // of the last failed call on this thread

int sparse_index_rocm_score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads,
                            int dim, float scale, float* scores, hipStream_t stream);

int sparse_index_rocm_select(const float* scores, const int* visible, int m, int n, int k, int* idx, hipStream_t stream);

// Both. `scratch` is [m][n] floats: the scores, but only of tokens that see more than k positions, and
// only of positions they see. The rest is left as it was.
int sparse_index_rocm_index(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads,
                            int dim, int k, float scale, float* scratch, int* idx, hipStream_t stream);
}
