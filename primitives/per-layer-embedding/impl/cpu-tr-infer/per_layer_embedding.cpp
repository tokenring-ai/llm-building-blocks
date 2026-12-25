#include "per_layer_embedding.h"

#include <cmath>
#include <cstddef>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))
#define AVX512_INLINE __attribute__((target("avx512f"), always_inline)) inline

namespace per_layer_embedding_cpu {
namespace {

AVX512_INLINE __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : __mmask16((1u << n) - 1); }
AVX512_INLINE __m512 load(__mmask16 k, const float* p) { return _mm512_maskz_loadu_ps(k, p); }

// exp(x), x cut to [-87.3, 88.3].
AVX512_INLINE __m512 exp512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
    return _mm512_scalef_ps(_mm512_add_ps(p, _mm512_set1_ps(1.f)), n);
}
// Every CHUNK numbers the sum is put aside: a float32 sum of thousands of numbers in a row loses too much.
constexpr int CHUNK = 1024;
AVX512_INLINE float sumsq(const float* v, int n) {
    __m512 total = _mm512_setzero_ps();
    for (int c = 0; c < n;) {
        const int end = n - c < CHUNK ? n : c + CHUNK;
        __m512 a[4];
#pragma GCC unroll 4
        for (int u = 0; u < 4; ++u) a[u] = _mm512_setzero_ps();
        const auto one = [&](__mmask16 m, int at, __m512& s) __attribute__((target("avx512f"), always_inline)) {
            const __m512 x = load(m, v + at);
            s = _mm512_fmadd_ps(x, x, s);
        };
        for (; c + 64 <= end; c += 64)
#pragma GCC unroll 4
            for (int u = 0; u < 4; ++u) one(0xffff, c + 16 * u, a[u]);
#pragma GCC unroll 4
        for (int u = 0; u < 3; ++u)
            if (c + 16 <= end) one(0xffff, c, a[u]), c += 16;
        if (c < end) one(first(end - c), c, a[3]);
        c = end;
        total = _mm512_add_ps(total, _mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
    }
    return _mm512_reduce_add_ps(total);
}

// f(mask, column) over n columns.
template <class F>
AVX512_INLINE void each(int n, F&& f) {
    int c = 0;
    for (; c + 16 <= n; c += 16) f(__mmask16(0xffff), c);
    if (c < n) f(first(n - c), c);
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

AVX512 void inputs(const float* projected, const float* rows, const float* gain, int m, int layers, int dim, int hidden, float eps, float* out) {
    const float inv = 1.f / float(hidden);  // the projection's scale 1 / sqrt(hidden), squared
    const __m512 table = _mm512_set1_ps(std::sqrt(float(dim) * 0.5f)), half = _mm512_set1_ps(0.70710678118654752f);
    for (size_t row = 0; row < size_t(m) * layers; ++row, projected += dim, out += dim) {
        const float r = std::sqrt(inv) / std::sqrt(sumsq(projected, dim) * inv / float(dim) + eps);
        const __m512 by = _mm512_mul_ps(_mm512_set1_ps(r), rows ? half : _mm512_set1_ps(1.f));
        if (rows) {
            each(dim, [=](__mmask16 k, int c) __attribute__((target("avx512f"), always_inline)) {
                const __m512 p = _mm512_mul_ps(_mm512_mul_ps(load(k, projected + c), by), load(k, gain + c));
                _mm512_mask_storeu_ps(out + c, k, _mm512_fmadd_ps(load(k, rows + c), table, p));
            });
            rows += dim;
        } else {
            each(dim, [=](__mmask16 k, int c) __attribute__((target("avx512f"), always_inline)) {
                _mm512_mask_storeu_ps(out + c, k, _mm512_mul_ps(_mm512_mul_ps(load(k, projected + c), by), load(k, gain + c)));
            });
        }
    }
}

AVX512 void gate(const float* a, const float* inputs, int m, int layers, int dim, int layer, float* out) {
    const __m512 one = _mm512_set1_ps(1.f), cube = _mm512_set1_ps(0.044715f), twice = _mm512_set1_ps(-2 * 0.7978845608028654f);
    for (int t = 0; t < m; ++t, a += dim, out += dim) {
        const float* in = inputs + (size_t(t) * layers + layer) * dim;
        each(dim, [=](__mmask16 k, int c) __attribute__((target("avx512f"), always_inline)) {
            // x / 2 * (1 + tanh(u)) = x / (1 + exp(-2 u))
            const __m512 x = load(k, a + c), u = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_mul_ps(x, x), x), cube, x);
            const __m512 y = _mm512_div_ps(x, _mm512_add_ps(one, exp512(_mm512_mul_ps(u, twice))));
            _mm512_mask_storeu_ps(out + c, k, _mm512_mul_ps(y, load(k, in + c)));
        });
    }
}

AVX512 void add(float* x, const float* y, const float* norm, int m, int h, float eps, float scale) {
    const __m512 s = _mm512_set1_ps(scale);
    for (int t = 0; t < m; ++t, x += h, y += h) {
        const __m512 r = _mm512_set1_ps(1.f / std::sqrt(sumsq(y, h) / float(h) + eps));
        each(h, [=](__mmask16 k, int c) __attribute__((target("avx512f"), always_inline)) {
            const __m512 v = _mm512_fmadd_ps(_mm512_mul_ps(load(k, y + c), r), load(k, norm + c), load(k, x + c));
            _mm512_mask_storeu_ps(x + c, k, _mm512_mul_ps(v, s));
        });
    }
}

}  // namespace per_layer_embedding_cpu
