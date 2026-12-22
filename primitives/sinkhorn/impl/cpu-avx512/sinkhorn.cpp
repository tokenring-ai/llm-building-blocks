#include "sinkhorn.h"

#include <cmath>
#include <immintrin.h>
#include <limits>

#define AVX512 __attribute__((target("avx512f")))

namespace sinkhorn_avx512 {
namespace {

inline __mmask16 tail(int n) { return __mmask16((1u << n) - 1); }

AVX512 float dot(const float* a, const float* b, int n) {
    __m512 s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    int i = 0;
    for (; i + 64 <= n; i += 64)
        for (int j = 0; j < 4; ++j)
            s[j] = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16 * j), _mm512_loadu_ps(b + i + 16 * j), s[j]);
    for (; i + 16 <= n; i += 16) s[0] = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s[0]);
    if (i < n) {
        const __mmask16 k = tail(n - i);
        s[1] = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(k, a + i), _mm512_maskz_loadu_ps(k, b + i), s[1]);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}

// Divide each of hc groups by its sum plus eps. Member i of group g is comb[g * group + i * step].
inline void normalise(float* comb, int hc, int group, int step, float eps) {
    for (int g = 0; g < hc; ++g) {
        float sum = eps;
        for (int i = 0; i < hc; ++i) sum += comb[g * group + i * step];
        const float inv = 1.f / sum;
        for (int i = 0; i < hc; ++i) comb[g * group + i * step] *= inv;
    }
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void split(const float* mixes, const float* scale, const float* base, int hc, int iters, float eps, float* pre,
           float* post, float* comb) {
    const auto sigmoid = [](float z) { return 1.f / (1.f + std::exp(-z)); };
    for (int i = 0; i < hc; ++i) {
        pre[i] = sigmoid(mixes[i] * scale[0] + base[i]) + eps;
        post[i] = 2.f * sigmoid(mixes[hc + i] * scale[1] + base[hc + i]);
    }
    for (int i = 0; i < hc * hc; ++i) comb[i] = mixes[2 * hc + i] * scale[2] + base[2 * hc + i];
    for (int src = 0; src < hc; ++src) {  // softmax over dst
        float* row = comb + src * hc;
        float max = -std::numeric_limits<float>::infinity(), sum = 0.f;
        for (int i = 0; i < hc; ++i) max = std::fmax(max, row[i]);
        for (int i = 0; i < hc; ++i) sum += row[i] = std::exp(row[i] - max);
        const float inv = 1.f / sum;
        for (int i = 0; i < hc; ++i) row[i] = row[i] * inv + eps;
    }
    normalise(comb, hc, 1, hc, eps);  // over src
    for (int it = 1; it < iters; ++it) {
        normalise(comb, hc, hc, 1, eps);  // over dst
        normalise(comb, hc, 1, hc, eps);
    }
}

AVX512 void pre(const float* streams, const float* W, const float* scale, const float* base, const float* norm, int hc,
                int h, int iters, float mix_eps, float split_eps, float rms_eps, float* x, float* pre, float* post,
                float* comb) {
    const int k = hc * h, rows = 2 * hc + hc * hc;
    float mixes[2 * MAX_HC + MAX_HC * MAX_HC];
    const float inv = 1.f / std::sqrt(dot(streams, streams, k) / float(k) + mix_eps);
    for (int r = 0; r < rows; ++r) mixes[r] = dot(W + size_t(r) * k, streams, k) * inv;
    split(mixes, scale, base, hc, iters, split_eps, pre, post, comb);

    __m512 gate[MAX_HC], sum = _mm512_setzero_ps();
    for (int s = 0; s < hc; ++s) gate[s] = _mm512_set1_ps(pre[s]);
    for (int d = 0; d < h; d += 16) {
        const __mmask16 mask = h - d >= 16 ? __mmask16(0xffff) : tail(h - d);
        __m512 acc = _mm512_setzero_ps();
        for (int s = 0; s < hc; ++s)
            acc = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, streams + size_t(s) * h + d), gate[s], acc);
        _mm512_mask_storeu_ps(x + d, mask, acc);
        sum = _mm512_fmadd_ps(acc, acc, sum);
    }
    const __m512 rms = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(sum) / float(h) + rms_eps));
    for (int d = 0; d < h; d += 16) {
        const __mmask16 mask = h - d >= 16 ? __mmask16(0xffff) : tail(h - d);
        const __m512 v = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, x + d), rms);
        _mm512_mask_storeu_ps(x + d, mask, _mm512_mul_ps(v, _mm512_maskz_loadu_ps(mask, norm + d)));
    }
}

// Column by column: all streams are read before any is written, so no copy of them is needed.
AVX512 void post(float* streams, const float* y, const float* post, const float* comb, int hc, int h) {
    __m512 gate[MAX_HC], mix[MAX_HC][MAX_HC], in[MAX_HC];
    for (int dst = 0; dst < hc; ++dst) {
        gate[dst] = _mm512_set1_ps(post[dst]);
        for (int src = 0; src < hc; ++src) mix[dst][src] = _mm512_set1_ps(comb[dst + src * hc]);
    }
    for (int d = 0; d < h; d += 16) {
        const __mmask16 mask = h - d >= 16 ? __mmask16(0xffff) : tail(h - d);
        const __m512 v = _mm512_maskz_loadu_ps(mask, y + d);
        for (int src = 0; src < hc; ++src) in[src] = _mm512_maskz_loadu_ps(mask, streams + size_t(src) * h + d);
        for (int dst = 0; dst < hc; ++dst) {
            __m512 acc = _mm512_mul_ps(v, gate[dst]);
            for (int src = 0; src < hc; ++src) acc = _mm512_fmadd_ps(in[src], mix[dst][src], acc);
            _mm512_mask_storeu_ps(streams + size_t(dst) * h + d, mask, acc);
        }
    }
}

}  // namespace sinkhorn_avx512
