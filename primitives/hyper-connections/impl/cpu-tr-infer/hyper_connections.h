// Hyper-connections on one CPU thread. Shapes: ../../SPEC.md. hc is 1 to 8. No alignment is needed and nothing past the
// end of a row is touched. The caller checks available() first.
#pragma once
#include <cstdint>

namespace hyper_connections_cpu {

constexpr int MAX_HC = 8;

bool available();  // AVX-512F

// ---- scalar gates (Hy4-flash)

struct PreEps {
    float mix_eps, rms_eps, gate_eps, magnitude;
};
void pre(const float* streams, const float* W, const float* scale, const float* base, const float* norm, int m, int hc, int h,
         const PreEps& eps, float* x, float* post);
void norm_post(float* streams, const float* y, const float* post, const float* norm, int m, int hc, int h, float rms_eps);

// ---- channel gates (Qwen3.8-Flash-Next)

// post_norm_inject; with y and post null, norm_inject, which only reads the streams. xn is float32 or, as uint16_t,
// bfloat16. next_post must not be the same memory as post.
template <class T>
void norm_inject(float* streams, const float* y, const float* post, const float* norms, const float* inject, int m, int hc, int h,
                 float rms_eps, T* xn, float* next_post);
// float32, or both inputs bfloat16 as uint16_t
template <class T>
void mix(const T* xn, const T* gates, int m, int hc, int h, float* x);
void post(float* streams, const float* y, const float* post, int m, int hc, int h);

}  // namespace hyper_connections_cpu
