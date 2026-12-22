// The Sinkhorn residual on ROCm. All pointers are device memory, float32, in the shapes of
// ../../SPEC.md. Each call queues kernels on `stream` and returns 0, or nonzero with the reason in
// sinkhorn_rocm_error(). Nothing is allocated.
#pragma once
#include <hip/hip_runtime.h>

extern "C" {
const char* sinkhorn_rocm_error();  // of the last failed call on this thread

// hc 1 to 8. The matrix is read as comb[dst * dst_stride + src * src_stride]: (1, hc) as split stores
// it, (hc, 1) for its transpose.
int sinkhorn_rocm_post(float* streams, const float* y, const float* post, const float* comb, int hc, int h,
                       int dst_stride, int src_stride, int m, hipStream_t stream);
}
