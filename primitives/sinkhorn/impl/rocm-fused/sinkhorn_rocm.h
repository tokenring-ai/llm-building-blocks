// The Sinkhorn residual on ROCm. All pointers are device memory, float32, in the shapes of
// ../../SPEC.md; 4-byte alignment is enough. Each call queues kernels on `stream` and returns 0, or
// nonzero with the reason in sinkhorn_rocm_error(). Nothing is allocated; the caller brings the scratch.
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>

extern "C" {
const char* sinkhorn_rocm_error();  // of the last failed call on this thread

// hc 1 to 8. `ldm`: floats from one token's mixes to the next.
int sinkhorn_rocm_split(const float* mixes, int ldm, float* pre, float* post, float* comb, int m, int hc, int iters,
                        float eps, const float* scale, const float* base, hipStream_t stream);

// Floats of the scratch buffer of sinkhorn_rocm_pre.
size_t sinkhorn_rocm_scratch_floats(int m, int hc, int h);

// hc 1 to 8, any h. `scratch` must be all zero bytes before its first use. A call leaves the part that
// has to be zero as it found it, so the buffer can be used again, also with other m, hc and h, by one
// call at a time.
int sinkhorn_rocm_pre(const float* streams, const float* W, int hc, int h, int m, float mix_eps, const float* scale,
                      const float* base, int iters, float split_eps, const float* norm, float rms_eps, float* scratch,
                      float* pre, float* post, float* comb, float* x, hipStream_t stream);

// hc 1 to 8. The matrix is read as comb[dst * dst_stride + src * src_stride]: (1, hc) as split stores
// it, (hc, 1) for its transpose.
int sinkhorn_rocm_post(float* streams, const float* y, const float* post, const float* comb, int hc, int h,
                       int dst_stride, int src_stride, int m, hipStream_t stream);
}
