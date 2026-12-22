// The Sinkhorn residual for one token on one thread, AVX-512F. No allocation, no global state.
// Shapes and formulas: ../../SPEC.md. Callers split tokens over their own threads.
#pragma once

namespace sinkhorn_avx512 {

constexpr int MAX_HC = 8;

bool available();  // this CPU has AVX-512F

void split(const float* mixes, const float* scale, const float* base, int hc, int iters, float eps, float* pre,
           float* post, float* comb);

// streams [hc][h], W [2 hc + hc^2][hc * h], norm [h]; x [h], pre and post [hc], comb [hc * hc]
void pre(const float* streams, const float* W, const float* scale, const float* base, const float* norm, int hc, int h,
         int iters, float mix_eps, float split_eps, float rms_eps, float* x, float* pre, float* post, float* comb);

// streams [hc][h] in place; comb[dst + src * hc]
void post(float* streams, const float* y, const float* post, const float* comb, int hc, int h);

}  // namespace sinkhorn_avx512
