// Multi-head latent attention on CUDA. Formulas and shapes: ../../SPEC.md. All pointers are device memory
// at a multiple of 16 bytes. Each call queues kernels on `stream` and returns: 0, or nonzero with the
// reason in latent_attention_cuda_error(). Nothing is allocated.
//
// `cache` says what c and kr hold: 0 float32, 1 float16, 2 bfloat16. Limits: latent a multiple of 8 up to
// 512, rope a multiple of 8 up to 64 (0 is allowed), m * heads up to 1,048,576.
//
// A float16 or bfloat16 cache is multiplied on the tensor cores as it is. The float32 queries and weights are
// split without loss into two float16 or three bfloat16 numbers for that, so that results are as
// accurate as with float32 throughout. A float32 cache is multiplied in float32.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

extern "C" {
const char* latent_attention_cuda_error();  // of the last failed call on this thread

// Bytes of `scratch` on the current device. k: the length of the lists, or 0 for `dense`. Two calls that
// may overlap need two scratch buffers.
size_t latent_attention_cuda_scratch_bytes(int m, int n, int k, int heads, int latent, int rope, int cache);

// ql [m][heads][latent], qr [m][heads][rope], c [n][latent], kr [n][rope]; y [m][heads][latent].
// Token t is position n - m + t and reads the rows up to its own.
int latent_attention_cuda_dense(const float* ql, const float* qr, const void* c, const void* kr, int cache, int m, int n,
                                int heads, int latent, int rope, float scale, float* y, void* scratch, cudaStream_t stream);

// The same, but token t reads the rows idx[t][0 .. k-1], up to the first negative entry.
int latent_attention_cuda_indexed(const float* ql, const float* qr, const void* c, const void* kr, int cache, const int* idx,
                                  int m, int k, int heads, int latent, int rope, float scale, float* y, void* scratch,
                                  cudaStream_t stream);
}
