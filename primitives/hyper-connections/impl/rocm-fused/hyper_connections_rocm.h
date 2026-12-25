// Hyper-connections on ROCm. All pointers are device memory in the shapes of ../../SPEC.md, aligned to 4 bytes. Each call
// queues one kernel on `stream` and returns 0, or nonzero with the reason in hyper_connections_rocm_error(). hc is 1 to 8,
// h at most 16384.
#pragma once
#include <hip/hip_runtime.h>

extern "C" {
const char* hyper_connections_rocm_error();  // of the last failed call on this thread

// ---- scalar gates (Hy4-flash)

int hyper_connections_rocm_pre(const float* streams, const float* W, const float* scale, const float* base, const float* norm,
                               int m, int hc, int h, float mix_eps, float rms_eps, float gate_eps, float magnitude, float* x,
                               float* post, hipStream_t stream);
int hyper_connections_rocm_norm_post(float* streams, const float* y, const float* post, const float* norm, int m, int hc, int h,
                                     float rms_eps, hipStream_t stream);

// ---- channel gates (Qwen3.8-Flash-Next)

// post_norm_inject; with y and post null, norm_inject. `xn` is float32, or bfloat16 if xn_bf16 is not 0.
// next_post must not be the same memory as post.
int hyper_connections_rocm_norm_inject(float* streams, const float* y, const float* post, const float* norms, const float* inject,
                                       int m, int hc, int h, float rms_eps, void* xn, int xn_bf16, float* next_post,
                                       hipStream_t stream);
// `xn` and `gates` are float32, or both bfloat16 if bf16 is not 0.
int hyper_connections_rocm_mix(const void* xn, const void* gates, int bf16, int m, int hc, int h, float* x, hipStream_t stream);
int hyper_connections_rocm_post(float* streams, const float* y, const float* post, int m, int hc, int h, hipStream_t stream);
}
