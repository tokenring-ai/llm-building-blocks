#include "ngram_memory.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))
#define AVX512_INLINE __attribute__((target("avx512f"), always_inline)) inline

namespace ngram_memory_cpu {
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
AVX512_INLINE __m512 silu512(__m512 x) {
    return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.f), exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

// Every CHUNK columns the sums are put aside: a float32 sum of thousands of numbers in a row loses too much.
constexpr int CHUNK = 1024;

// Sums over n columns of f(mask, column), which adds to its N sums.
template <int N, class F>
AVX512_INLINE void sums(int n, float (&out)[N], F&& f) {
    __m512 total[N];
#pragma GCC unroll 4
    for (int i = 0; i < N; ++i) total[i] = _mm512_setzero_ps();
    for (int c = 0; c < n;) {
        const int end = n - c < CHUNK ? n : c + CHUNK;
        __m512 a[4][N];
#pragma GCC unroll 4
        for (int u = 0; u < 4; ++u)
#pragma GCC unroll 4
            for (int i = 0; i < N; ++i) a[u][i] = _mm512_setzero_ps();
        for (; c + 64 <= end; c += 64) {
            f(__mmask16(0xffff), c, a[0]);
            f(__mmask16(0xffff), c + 16, a[1]);
            f(__mmask16(0xffff), c + 32, a[2]);
            f(__mmask16(0xffff), c + 48, a[3]);
        }
#pragma GCC unroll 4
        for (int u = 0; u < 3; ++u)
            if (c + 16 <= end) f(__mmask16(0xffff), c, a[u]), c += 16;
        if (c < end) f(first(end - c), c, a[3]);
        c = end;
#pragma GCC unroll 4
        for (int i = 0; i < N; ++i) {
            const __m512 all = _mm512_add_ps(_mm512_add_ps(a[0][i], a[1][i]), _mm512_add_ps(a[2][i], a[3][i]));
            total[i] = n <= CHUNK ? all : _mm512_add_ps(total[i], all);
        }
    }
    for (int i = 0; i < N; ++i) out[i] = _mm512_reduce_add_ps(total[i]);
}

float gate(float match, int zero_sign) {
    const float root = std::sqrt(std::fmax(std::fabs(match), 1e-6f));
    return 1.f / (1.f + std::exp(match > 0.f ? -root : match < 0.f ? root : zero_sign ? -root : 0.f));
}

// The gate of one stream: x and k (plus `bias` if BIAS) are [h], as are the two weights.
template <bool BIAS>
AVX512 float gate_of(const float* x, const float* k, const float* bias, const float* key_norm, const float* query_norm, int h, const Gate& g) {
    float s[3];
    sums(h, s, [=](__mmask16 m, int c, __m512* a) __attribute__((target("avx512f"), always_inline)) {
        const __m512 xv = load(m, x + c);
        __m512 kv = load(m, k + c);
        if (BIAS) kv = _mm512_add_ps(kv, load(m, bias + c));
        a[0] = _mm512_fmadd_ps(xv, xv, a[0]);
        a[1] = _mm512_fmadd_ps(kv, kv, a[1]);
        a[2] = _mm512_fmadd_ps(_mm512_mul_ps(xv, _mm512_mul_ps(load(m, key_norm + c), load(m, query_norm + c))), kv, a[2]);
    });
    const float n = float(h);
    return gate(s[2] / std::sqrt(s[0] / n + g.eps) / std::sqrt(s[1] / n + g.eps) / std::sqrt(n), g.zero_sign);
}

// One stream of one token: adds the gated value and what the filter makes of it. Tap k reads line[k]: for k < old a row of the
// history, else a token's value, which times by[k] and the norm is that token's row.
template <int KERNEL>  // 0: any
AVX512 void conv_stream(float* x, const float* const* line, const float* by, int old, const float* norm, const float* w, int kernel, int h, float gate) {
    if (KERNEL) kernel = KERNEL;
    const __m512 g = _mm512_set1_ps(gate);
    const float* value = line[kernel - 1];
    const __m512i at = _mm512_mullo_epi32(_mm512_set1_epi32(kernel), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    const __m512i low = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
    const __m512i high = _mm512_setr_epi32(2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31);
    __m512 scale[MAX_KERNEL];
    for (int k = old; k < kernel; ++k) scale[k] = _mm512_set1_ps(by[k]);
    for (int c = 0; c < h; c += 16) {
        const __mmask16 m = first(h - c);
        const float* wc = w + size_t(c) * kernel;
        __m512 seen = _mm512_setzero_ps(), past = _mm512_setzero_ps();  // the sum over values, still without the norm, and over the history
        const auto add = [&](int k, __m512 tap) __attribute__((target("avx512f"), always_inline)) {
            const __m512 v = load(m, line[k] + c);
            if (k < old) past = _mm512_fmadd_ps(tap, v, past);
            else seen = _mm512_fmadd_ps(_mm512_mul_ps(tap, v), scale[k], seen);
        };
        if (KERNEL == 4 && m == 0xffff) {  // 64 weights in four loads, turned into one vector a tap
            const __m512 a = _mm512_loadu_ps(wc), b = _mm512_loadu_ps(wc + 16), d = _mm512_loadu_ps(wc + 32), e = _mm512_loadu_ps(wc + 48);
            const __m512 ab01 = _mm512_permutex2var_ps(a, low, b), de01 = _mm512_permutex2var_ps(d, low, e);
            const __m512 ab23 = _mm512_permutex2var_ps(a, high, b), de23 = _mm512_permutex2var_ps(d, high, e);
            add(0, _mm512_shuffle_f32x4(ab01, de01, 0x44));
            add(1, _mm512_shuffle_f32x4(ab01, de01, 0xee));
            add(2, _mm512_shuffle_f32x4(ab23, de23, 0x44));
            add(3, _mm512_shuffle_f32x4(ab23, de23, 0xee));
        } else {
            for (int k = 0; k < kernel; ++k) add(k, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, at, wc + k, 4));
        }
        const __m512 filtered = silu512(_mm512_fmadd_ps(seen, load(m, norm + c), past));
        _mm512_mask_storeu_ps(x + c, m, _mm512_add_ps(load(m, x + c), _mm512_fmadd_ps(load(m, value + c), g, filtered)));
    }
}

AVX512_INLINE float sumsq(const float* v, const float* bias, int n) {
    float s[1];
    sums(n, s, [=](__mmask16 m, int c, __m512* a) __attribute__((target("avx512f"), always_inline)) {
        __m512 x = load(m, v + c);
        if (bias) x = _mm512_add_ps(x, load(m, bias + c));
        a[0] = _mm512_fmadd_ps(x, x, a[0]);
    });
    return s[0];
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void hash(const Hash& p, const int32_t* tokens, int past, int m, int32_t* rows, uint8_t* live) {
    const int cols = (p.ngram - 1) * p.heads;
    for (int i = 0; i < m; ++i) {
        const int at = past + i;
        int32_t* out = rows + size_t(i) * cols;
        bool blocked = false;
        uint64_t mixed = 0;
        for (int back = 0; back < p.ngram; ++back) {
            const int32_t token = back <= at ? tokens[at - back] : -1;
            const bool dead = token < 0 || (back && token == p.stop);
            blocked = dead || (blocked && p.sticky);
            const int64_t id = blocked ? p.fill : token < p.vocab ? p.token_map[token] : token;
            mixed ^= uint64_t(id) * uint64_t(p.mult[back]);
            if (!back) continue;
            for (int head = 0; head < p.heads; ++head) {
                const int c = (back - 1) * p.heads + head;
                out[c] = int32_t(mixed % uint64_t(p.sizes[c]) + uint64_t(p.offsets[c]));
            }
        }
        if (live) live[i] = tokens[at] >= 0;
    }
}

AVX512 void lookup_norm(const float* rows, const float* weight, int m, int cols, int dim, float eps, float* out) {
    const int full = dim / 16 * 16;
    const __mmask16 rest = first(dim - full);
    for (int i = 0; i < m; ++i)
        for (int col = 0; col < cols; ++col, rows += dim, out += dim) {
            const __m512 r = _mm512_set1_ps(1.f / std::sqrt(sumsq(rows, nullptr, dim) / float(dim) + eps));
            const float* w = weight + size_t(col) * dim;
            for (int c = 0; c < full; c += 16) _mm512_storeu_ps(out + c, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(rows + c), r), _mm512_loadu_ps(w + c)));
            if (rest) _mm512_mask_storeu_ps(out + full, rest, _mm512_mul_ps(_mm512_mul_ps(load(rest, rows + full), r), load(rest, w + full)));
        }
}

AVX512 void inject(float* streams, const float* key, const float* value, const uint8_t* live, int m, int hc, int h, const Gate& g) {
    for (int t = 0; t < m; ++t) {
        if (live && !live[t]) continue;
        const float* v = value + size_t(t) * h;
        for (int s = 0; s < hc; ++s) {
            const size_t own = size_t(s) * h, at = size_t(t) * hc * h + own;
            float* x = streams + at;
            const __m512 by = _mm512_set1_ps(gate_of<false>(x, key + at, nullptr, g.key_norm + own, g.query_norm + own, h, g));
            for (int c = 0; c < h; c += 16) {
                const __mmask16 k = first(h - c);
                _mm512_mask_storeu_ps(x + c, k, _mm512_fmadd_ps(by, load(k, v + c), load(k, x + c)));
            }
        }
    }
}

AVX512 void inject_norm(float* streams, const float* key, const float* value, const uint8_t* live, int m, int hc, int h, const Gate& g, const Normed& n) {
    for (int t = 0; t < m; ++t) {
        if (live && !live[t]) continue;
        const float* v = value + size_t(t) * h;
        const __m512 r = _mm512_set1_ps(1.f / std::sqrt(sumsq(v, n.value_bias, h) / float(h) + g.eps));
        for (int s = 0; s < hc; ++s) {
            const size_t own = size_t(s) * h, at = size_t(t) * hc * h + own;
            float* x = streams + at;
            const __m512 by = _mm512_set1_ps(gate_of<true>(x, key + at, n.key_bias + own, g.key_norm + own, g.query_norm + own, h, g));
            for (int c = 0; c < h; c += 16) {
                const __mmask16 k = first(h - c);
                const __m512 signal = _mm512_mul_ps(_mm512_mul_ps(_mm512_add_ps(load(k, v + c), load(k, n.value_bias + c)), r), load(k, n.value_gain + c));
                _mm512_mask_storeu_ps(x + c, k, _mm512_fmadd_ps(signal, _mm512_add_ps(by, load(k, n.offset + own + c)), load(k, x + c)));
            }
        }
    }
}

AVX512 void inject_conv(float* streams, const float* key, const float* value, int m, int hc, int h, const Gate& g, const Conv& c, float* scratch) {
    const size_t width = size_t(hc) * h;
    const int past = (c.kernel - 1) * c.dilation;
    for (int t = 0; t < m; ++t) {
        const float square = sumsq(value + size_t(t) * h, nullptr, h) / float(h);
        for (int s = 0; s < hc; ++s) {
            const size_t own = size_t(s) * h, at = size_t(t) * width + own;
            const float by = gate_of<false>(streams + at, key + at, nullptr, g.key_norm + own, g.query_norm + own, h, g);
            scratch[size_t(t) * hc + s] = by / std::sqrt(by * by * square + g.eps);
            const float* line[MAX_KERNEL];
            float scale[MAX_KERNEL] = {};
            int old = 0;
            for (int k = 0; k < c.kernel; ++k) {
                const int from = t - (c.kernel - 1 - k) * c.dilation;
                if (from < 0) line[k] = c.history + size_t(past + from) * width + own, old = k + 1;
                else line[k] = value + size_t(from) * h, scale[k] = scratch[size_t(from) * hc + s];
            }
            const auto run = c.kernel == 4 ? conv_stream<4> : conv_stream<0>;
            run(streams + at, line, scale, old, c.norm + own, c.weight + own * c.kernel, c.kernel, h, by);
        }
    }
    const int kept = m < past ? past - m : 0;
    if (kept) std::memmove(c.history, c.history + size_t(m) * width, kept * width * 4);
    for (int row = kept; row < past; ++row) {
        const int t = m - past + row;
        const float* v = value + size_t(t) * h;
        for (int s = 0; s < hc; ++s) {
            const size_t own = size_t(s) * h;
            const __m512 by = _mm512_set1_ps(scratch[size_t(t) * hc + s]);
            float* to = c.history + size_t(row) * width + own;
            for (int i = 0; i < h; i += 16) {
                const __mmask16 k = first(h - i);
                _mm512_mask_storeu_ps(to + i, k, _mm512_mul_ps(_mm512_mul_ps(load(k, v + i), by), load(k, c.norm + own + i)));
            }
        }
    }
}

}  // namespace ngram_memory_cpu
