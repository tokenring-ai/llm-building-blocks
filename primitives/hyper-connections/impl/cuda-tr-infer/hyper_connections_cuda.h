// Hyper-connections on CUDA. All pointers are device memory in the shapes of ../../SPEC.md; rows aligned to 16
// bytes are read faster. Each call queues kernels on `stream` and returns 0, or nonzero with the reason in
// hyper_connections_cuda_error(). Nothing is allocated; the caller brings the scratch memory.
// m is at most 65,535, hc 1 to 8.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

extern "C" {
const char* hyper_connections_cuda_error();  // of the last failed call on this thread

// Bytes of `scratch` for calls of up to `m` tokens. Set them to zero ONCE, when they are allocated (cudaMemset): they hold
// counters, which each call leaves at zero. Calls that may run at the same time need scratch memory of their own.
size_t hyper_connections_cuda_scratch(int m, int hc, int h);

// ---- scalar gates (Hy4-flash)

// h at most 8192.
int hyper_connections_cuda_pre(const float* streams, const float* W, const float* scale, const float* base, const float* norm,
                               int m, int hc, int h, float mix_eps, float rms_eps, float gate_eps, float magnitude, float* x,
                               float* post, void* scratch, cudaStream_t stream);
int hyper_connections_cuda_norm_post(float* streams, const float* y, const float* post, const float* norm, int m, int hc, int h,
                                     float rms_eps, cudaStream_t stream);

// ---- channel gates (Qwen3.8-Flash-Next)

// post_norm_inject; with y and post null, norm_inject. `xn` is float32, or bfloat16 if xn_bf16 is not 0.
// next_post must not be the same memory as post.
int hyper_connections_cuda_norm_inject(float* streams, const float* y, const float* post, const float* norms, const float* inject,
                                       int m, int hc, int h, float rms_eps, void* xn, int xn_bf16, float* next_post,
                                       void* scratch, cudaStream_t stream);
// `xn` and `gates` are float32, or both bfloat16 if bf16 is not 0.
int hyper_connections_cuda_mix(const void* xn, const void* gates, int bf16, int m, int hc, int h, float* x, cudaStream_t stream);
int hyper_connections_cuda_post(float* streams, const float* y, const float* post, int m, int hc, int h, cudaStream_t stream);
}
