// The Sinkhorn residual on CUDA. All pointers are device memory, float32, in the shapes of
// ../../SPEC.md, with rows aligned to 16 bytes. Each call queues kernels on `stream` and returns:
// 0, or nonzero with the reason in sinkhorn_cuda_error(). Nothing is allocated; the caller brings
// the scratch buffers. m is at most 65,535.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

extern "C" {
const char* sinkhorn_cuda_error();  // of the last failed call on this thread

// Floats of the scratch buffer `part` for `m` tokens of `rows` mixes over `k` columns.
size_t sinkhorn_cuda_part_floats(int m, int rows, int k);

// hc 1 to 8. `ldm`: floats from one token's mixes to the next.
int sinkhorn_cuda_split(const float* mixes, int ldm, float* pre, float* post, float* comb, int m, int hc, int iters,
                        float eps, const float* scale, const float* base, cudaStream_t stream);

// hc 1 to 8, h a multiple of 4. `ld`: floats from one token's streams to the next, which must be
// hc * h. Scratch: `part` of sinkhorn_cuda_part_floats(m, 2 hc + hc^2, hc h), `mixes` [m][2 hc + hc^2].
int sinkhorn_cuda_pre(const float* streams, int ld, const float* W, int hc, int h, int m, float mix_eps,
                      const float* scale, const float* base, int iters, float split_eps, const float* norm,
                      float rms_eps, float* part, float* mixes, float* pre, float* post, float* comb, float* x,
                      cudaStream_t stream);

// hc 1 to 8. The matrix is read as comb[dst * dst_stride + src * src_stride]: (1, hc) as split stores
// it, (hc, 1) for its transpose.
int sinkhorn_cuda_post(float* streams, int ld, const float* y, const float* post, const float* comb, int hc, int h,
                       int dst_stride, int src_stride, int m, cudaStream_t stream);
}
