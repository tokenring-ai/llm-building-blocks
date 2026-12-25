#include "hyper_connections.h"

#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <vector>

#define AVX512 __attribute__((target("avx512f")))
#define AVX512_INLINE __attribute__((target("avx512f"), always_inline)) inline

namespace hyper_connections_cpu {
namespace {

AVX512_INLINE __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : __mmask16((1u << n) - 1); }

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
AVX512_INLINE __m512 sigmoid512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

AVX512_INLINE __m512 load(__mmask16 k, const float* p) { return _mm512_maskz_loadu_ps(k, p); }
AVX512_INLINE __m512 load(__mmask16 k, const uint16_t* p) {  // bfloat16
    // a full vector needs no mask, and a shorter one must not read past its end
    alignas(32) uint16_t part[16] = {};
    if (k != 0xffff) {
        for (int i = 0; k >> i & 1; ++i) part[i] = p[i];
        p = part;
    }
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}
AVX512_INLINE void store(__mmask16 k, float* p, __m512 v) { _mm512_mask_storeu_ps(p, k, v); }
AVX512_INLINE void store(__mmask16 k, uint16_t* p, __m512 v) {  // the nearest bfloat16, halves to even
    const __m512i b = _mm512_castps_si512(v), odd = _mm512_and_epi32(_mm512_srli_epi32(b, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(b, _mm512_set1_epi32(0x7fff)), odd), 16);
    _mm512_mask_cvtepi32_storeu_epi16(p, k, r);
}

// The rows of 4 streams are long: every CHUNK columns the sums are put aside, as a float32 sum of thousands of numbers in
// a row loses too much.
constexpr int CHUNK = 1024;
AVX512 float sumsq(const float* x, int n) {
    __m512 total = _mm512_setzero_ps();
    for (int i = 0; i < n;) {
        const int end = n - i < CHUNK ? n : i + CHUNK;
        __m512 s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (; i + 64 <= end; i += 64)
            for (int j = 0; j < 4; ++j) {
                const __m512 v = _mm512_loadu_ps(x + i + 16 * j);
                s[j] = _mm512_fmadd_ps(v, v, s[j]);
            }
        for (; i < end; i += 16) {
            const __m512 v = load(first(end - i), x + i);
            s[0] = _mm512_fmadd_ps(v, v, s[0]);
        }
        i = end;
        total = _mm512_add_ps(total, _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
    }
    return _mm512_reduce_add_ps(total);
}

// total[t][j] += x[t] . w[j] over n columns, for M rows of x and N of w that are k numbers apart: M * N sums in
// registers, U vectors each.
using Totals = __m512[4][2 * MAX_HC];
template <int M, int N, int U>
AVX512 void add_dots(const float* x, const float* w, size_t k, int n, int row, Totals& total) {
    __m512 acc[M][N][U];
#pragma GCC unroll 4
    for (int t = 0; t < M; ++t)
#pragma GCC unroll 4
        for (int j = 0; j < N; ++j)
#pragma GCC unroll 4
            for (int u = 0; u < U; ++u) acc[t][j][u] = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 * U <= n; i += 16 * U)
#pragma GCC unroll 4
        for (int u = 0; u < U; ++u) {
            __m512 v[N];
#pragma GCC unroll 4
            for (int j = 0; j < N; ++j) v[j] = _mm512_loadu_ps(w + j * k + i + 16 * u);
#pragma GCC unroll 4
            for (int t = 0; t < M; ++t) {
                const __m512 a = _mm512_loadu_ps(x + t * k + i + 16 * u);
#pragma GCC unroll 4
                for (int j = 0; j < N; ++j) acc[t][j][u] = _mm512_fmadd_ps(a, v[j], acc[t][j][u]);
            }
        }
    for (; i < n; i += 16) {
        const __mmask16 mask = first(n - i);
        for (int t = 0; t < M; ++t)
            for (int j = 0; j < N; ++j)
                acc[t][j][0] = _mm512_fmadd_ps(load(mask, x + t * k + i), load(mask, w + j * k + i), acc[t][j][0]);
    }
    for (int t = 0; t < M; ++t)
        for (int j = 0; j < N; ++j) {
            for (int u = 1; u < U; ++u) acc[t][j][0] = _mm512_add_ps(acc[t][j][0], acc[t][j][u]);
            total[t][row + j] = _mm512_add_ps(total[t][row + j], acc[t][j][0]);
        }
}

// y[t][j] = x[t] . w[j] for M (1 to 4) rows of x and n of w, all of k numbers. All rows of w go over CHUNK columns before
// the next ones, so that x is brought in once.
template <int M>
AVX512 void dots_rows(const float* x, const float* w, int n, int k, float* y) {
    Totals total;
    for (int t = 0; t < M; ++t)
        for (int j = 0; j < n; ++j) total[t][j] = _mm512_setzero_ps();
    for (int c = 0; c < k; c += CHUNK) {
        const int columns = k - c < CHUNK ? k - c : CHUNK;
        int j = 0;
        for (; j + 4 <= n; j += 4) add_dots<M, 4, M == 1 ? 4 : M == 2 ? 2 : 1>(x + c, w + size_t(j) * k + c, k, columns, j, total);
        for (; j < n; ++j) add_dots<M, 1, 4>(x + c, w + size_t(j) * k + c, k, columns, j, total);
    }
    for (int t = 0; t < M; ++t)
        for (int j = 0; j < n; ++j) y[t * n + j] = _mm512_reduce_add_ps(total[t][j]);
}
void dots(const float* x, int m, const float* w, int n, int k, float* y) {
    switch (m) {
        case 1: return dots_rows<1>(x, w, n, k, y);
        case 2: return dots_rows<2>(x, w, n, k, y);
        case 3: return dots_rows<3>(x, w, n, k, y);
        default: return dots_rows<4>(x, w, n, k, y);
    }
}

// out = x * r * w
template <class T>
AVX512 void scale(const float* x, float r, const float* w, int n, T* out, float* copy) {
    const __m512 vr = _mm512_set1_ps(r);
    for (int i = 0; i < n; i += 16) {
        const __mmask16 k = first(n - i);
        const __m512 v = _mm512_mul_ps(_mm512_mul_ps(load(k, x + i), vr), load(k, w + i));
        store(k, out + i, v);
        if (copy) store(k, copy + i, v);
    }
}

// streams[s] += post[s] * y, or with a norm * (y * r * norm), in one pass over y
template <bool NORM>
AVX512 void add(float* streams, const float* y, const float* post, float r, const float* norm, int hc, int h) {
    __m512 g[MAX_HC];
    for (int s = 0; s < hc; ++s) g[s] = _mm512_set1_ps(post[s]);
    const __m512 vr = _mm512_set1_ps(r);
    for (int i = 0; i < h; i += 16) {
        const __mmask16 k = first(h - i);
        __m512 v = load(k, y + i);
        if (NORM) v = _mm512_mul_ps(_mm512_mul_ps(v, vr), load(k, norm + i));
        for (int s = 0; s < hc; ++s) {
            float* p = streams + size_t(s) * h + i;
            store(k, p, _mm512_fmadd_ps(v, g[s], load(k, p)));
        }
    }
}

// x += g * y; returns the sum of the squares of the new x
AVX512 float add_sumsq(float* x, const float* y, float g, int n) {
    const __m512 vg = _mm512_set1_ps(g);
    __m512 s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    int j = 0;
    for (int i = 0; i < n; i += 16, j = (j + 1) & 3) {
        const __mmask16 k = first(n - i);
        const __m512 v = _mm512_fmadd_ps(load(k, y + i), vg, load(k, x + i));
        store(k, x + i, v);
        s[j] = _mm512_fmadd_ps(v, v, s[j]);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}

// z = g * x, or z += g * x
template <bool FIRST>
AVX512 void mix_in(float* z, const float* x, float g, int n) {
    const __m512 vg = _mm512_set1_ps(g);
    for (int i = 0; i < n; i += 16) {
        const __mmask16 k = first(n - i);
        const __m512 v = load(k, x + i);
        store(k, z + i, FIRST ? _mm512_mul_ps(v, vg) : _mm512_fmadd_ps(v, vg, load(k, z + i)));
    }
}

// x = sum over s of xn[s] * sigmoid(gates[s]) / hc, for one token
template <class T>
AVX512 void mix_gated(const T* xn, const T* gates, int hc, int h, float* x) {
    const __m512 inv = _mm512_set1_ps(1.f / float(hc));
    for (int i = 0; i < h; i += 16) {
        const __mmask16 k = first(h - i);
        __m512 v = _mm512_setzero_ps();
        for (int s = 0; s < hc; ++s)
            v = _mm512_fmadd_ps(load(k, xn + size_t(s) * h + i), sigmoid512(load(k, gates + size_t(s) * h + i)), v);
        store(k, x + i, _mm512_mul_ps(v, inv));
    }
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void pre(const float* streams, const float* W, const float* scale_, const float* base, const float* norm, int m, int hc, int h,
         const PreEps& eps, float* x, float* post) {
    const int k = hc * h;
    // The row is mixed here and written to x once. Mixed in x and then gone over again, with x at the start of a cache line,
    // `pre` takes up to twice as long for 64 tokens and more; with other rows it makes no difference.
    static thread_local std::vector<float> row;
    if (row.size() < size_t(h)) row.resize(h);
    for (int t0 = 0; t0 < m; t0 += 4) {
        const int n = m - t0 < 4 ? m - t0 : 4;
        float mixes[4 * 2 * MAX_HC];
        dots(streams + size_t(t0) * k, n, W, 2 * hc, k, mixes);
        for (int t = t0; t < t0 + n; ++t) {
            const float *s = streams + size_t(t) * k, *q = mixes + (t - t0) * 2 * hc;
            const float r = 1.f / std::sqrt(sumsq(s, k) / float(k) + eps.mix_eps);
            float gate[MAX_HC] = {};
            for (int i = 0; i < hc; ++i) {
                gate[i] = sigmoid(q[i] * r * scale_[0] + base[i]) + eps.gate_eps;
                post[size_t(t) * hc + i] = eps.magnitude * sigmoid(q[hc + i] * r * scale_[1] + base[hc + i]) + eps.gate_eps;
            }
            mix_in<true>(row.data(), s, gate[0], h);
            for (int i = 1; i < hc; ++i) mix_in<false>(row.data(), s + size_t(i) * h, gate[i], h);
            scale(row.data(), 1.f / std::sqrt(sumsq(row.data(), h) / float(h) + eps.rms_eps), norm, h, x + size_t(t) * h, nullptr);
        }
    }
}

void norm_post(float* streams, const float* y, const float* post, const float* norm, int m, int hc, int h, float rms_eps) {
    for (int t = 0; t < m; ++t) {
        const float* row = y + size_t(t) * h;
        add<true>(streams + size_t(t) * hc * h, row, post + size_t(t) * hc, 1.f / std::sqrt(sumsq(row, h) / float(h) + rms_eps), norm, hc, h);
    }
}

void post(float* streams, const float* y, const float* post, int m, int hc, int h) {
    for (int t = 0; t < m; ++t) add<false>(streams + size_t(t) * hc * h, y + size_t(t) * h, post + size_t(t) * hc, 1.f, nullptr, hc, h);
}

template <class T>
void norm_inject(float* streams, const float* y, const float* post, const float* norms, const float* inject, int m, int hc, int h,
                 float rms_eps, T* xn, float* next_post) {
    constexpr bool ROUNDED = sizeof(T) == 2;
    const int k = hc * h;
    // The gates are taken from the numbers before they are rounded: those of four tokens stay in the cache.
    static thread_local std::vector<float> exact;
    if (ROUNDED && exact.size() < size_t(4) * k) exact.resize(size_t(4) * k);
    for (int t0 = 0; t0 < m; t0 += 4) {
        const int n = m - t0 < 4 ? m - t0 : 4;
        const float* rows = nullptr;
        if constexpr (ROUNDED) rows = exact.data();
        else rows = xn + size_t(t0) * k;
        for (int t = t0; t < t0 + n; ++t)
            for (int s = 0; s < hc; ++s) {
                float* row = streams + (size_t(t) * hc + s) * h;
                const float ss = y ? add_sumsq(row, y + size_t(t) * h, post[size_t(t) * hc + s], h) : sumsq(row, h);
                scale(row, 1.f / std::sqrt(ss / float(h) + rms_eps), norms + size_t(s) * h, h, xn + (size_t(t) * hc + s) * h,
                      ROUNDED ? exact.data() + (size_t(t - t0) * hc + s) * h : nullptr);
            }
        float* q = next_post + size_t(t0) * hc;
        dots(rows, n, inject, hc, k, q);
        for (int i = 0; i < n * hc; ++i) q[i] = 2.f * sigmoid(q[i] / float(hc));
    }
}

template <class T>
void mix(const T* xn, const T* gates, int m, int hc, int h, float* x) {
    for (int t = 0; t < m; ++t) mix_gated(xn + size_t(t) * hc * h, gates + size_t(t) * hc * h, hc, h, x + size_t(t) * h);
}

template void norm_inject(float*, const float*, const float*, const float*, const float*, int, int, int, float, float*, float*);
template void norm_inject(float*, const float*, const float*, const float*, const float*, int, int, int, float, uint16_t*, float*);
template void mix(const float*, const float*, int, int, int, float*);
template void mix(const uint16_t*, const uint16_t*, int, int, int, float*);

}  // namespace hyper_connections_cpu
