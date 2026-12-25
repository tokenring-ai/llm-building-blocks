// rotate: sine and cosine of a row's angles once, then all heads.
//
// attend, for one head after the other: its keys and values are copied together, the keys transposed in panels of 64. Then, for a few
// rows that see about the same keys at a time:
//
//   1. the logits of all keys, 6 queries by 64 keys at a time;
//   2. for each query their maximum, the exponentials relative to it, and their sum;
//   3. weights times values, 6 queries by up to 64 channels and 64 keys at a time, divided by the sum at the end.
#include "encoder_attention.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE AVX512 __attribute__((always_inline)) inline

namespace encoder_attention {
namespace {

constexpr int PANEL = 64;                   // keys, and values, taken together
constexpr int TILE = 6;                     // queries of a tile
constexpr int TOGETHER = 8 * TILE;          // rows, at most,
constexpr size_t LOGITS = size_t(1) << 17;  // and as few as keep their logits within about this many
constexpr int MOST_DIM = 1024;

size_t padded(size_t n, size_t to = 16) { return (n + to - 1) / to * to; }
INLINE __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : n <= 0 ? __mmask16(0) : __mmask16((1u << n) - 1); }

// ---- Rotation ----

INLINE void sine_cosine(__m512 x, __m512* sine, __m512* cosine) {
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(0x1.45f306p-1f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.921fb6p+0f), x);  // pi / 2 in three parts
    r = _mm512_fnmadd_ps(k, _mm512_set1_ps(-0x1.777a5cp-25f), r);
    r = _mm512_fnmadd_ps(k, _mm512_set1_ps(-0x1.ee59dap-50f), r);
    const __m512 z = _mm512_mul_ps(r, r);
    __m512 s = _mm512_set1_ps(1.f / 362880.f), c = _mm512_set1_ps(-1.f / 3628800.f);
    s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(-1.f / 5040.f));
    s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(1.f / 120.f));
    s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(-1.f / 6.f));
    s = _mm512_fmadd_ps(_mm512_mul_ps(s, z), r, r);
    c = _mm512_fmadd_ps(c, z, _mm512_set1_ps(1.f / 40320.f));
    c = _mm512_fmadd_ps(c, z, _mm512_set1_ps(-1.f / 720.f));
    c = _mm512_fmadd_ps(c, z, _mm512_set1_ps(1.f / 24.f));
    c = _mm512_fmadd_ps(c, z, _mm512_set1_ps(-0.5f));
    c = _mm512_fmadd_ps(c, z, _mm512_set1_ps(1.f));
    // A quarter turn swaps the two, and two of them change the signs.
    const __m512i q = _mm512_cvtps_epi32(k), one = _mm512_set1_epi32(1);
    const __mmask16 swap = _mm512_test_epi32_mask(q, one);
    const __m512i s_sign = _mm512_slli_epi32(_mm512_srli_epi32(q, 1), 31);
    const __m512i c_sign = _mm512_slli_epi32(_mm512_srli_epi32(_mm512_add_epi32(q, one), 1), 31);
    *sine = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(_mm512_mask_blend_ps(swap, s, c)), s_sign));
    *cosine = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(_mm512_mask_blend_ps(swap, c, s)), c_sign));
}

// (a, b) -> (a cos - b sin, a sin + b cos) for `count` pairs, a's and b's apart.
INLINE void turn(float* a, float* b, const float* sine, const float* cosine, int count) {
    for (int i = 0; i < count; i += 16) {
        const __mmask16 mask = first(count - i);
        const __m512 u = _mm512_maskz_loadu_ps(mask, a + i), v = _mm512_maskz_loadu_ps(mask, b + i);
        const __m512 s = _mm512_loadu_ps(sine + i), c = _mm512_loadu_ps(cosine + i);
        _mm512_mask_storeu_ps(a + i, mask, _mm512_fmsub_ps(u, c, _mm512_mul_ps(v, s)));
        _mm512_mask_storeu_ps(b + i, mask, _mm512_fmadd_ps(u, s, _mm512_mul_ps(v, c)));
    }
}
// The same for neighbours; sine and cosine hold every number twice.
INLINE void turn_adjacent(float* x, const float* sine, const float* cosine, int dim) {
    for (int i = 0; i < dim; i += 16) {
        const __mmask16 mask = first(dim - i);
        const __m512 v = _mm512_maskz_loadu_ps(mask, x + i);
        const __m512 other = _mm512_mul_ps(_mm512_permute_ps(v, 0xb1), _mm512_loadu_ps(sine + i));
        _mm512_mask_storeu_ps(x + i, mask, _mm512_fmaddsub_ps(v, _mm512_loadu_ps(cosine + i), other));
    }
}

// ---- Copies of keys and values ----

INLINE void transpose(__m512 (&a)[16]) {
    __m512 b[16];
#pragma GCC unroll 8
    for (int i = 0; i < 16; i += 2) {
        b[i] = _mm512_unpacklo_ps(a[i], a[i + 1]);
        b[i + 1] = _mm512_unpackhi_ps(a[i], a[i + 1]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 16; i += 4)
#pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            const __m512d x = _mm512_castps_pd(b[i + k]), y = _mm512_castps_pd(b[i + k + 2]);
            a[i + 2 * k] = _mm512_castpd_ps(_mm512_unpacklo_pd(x, y));
            a[i + 2 * k + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(x, y));
        }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const __m512 p = _mm512_shuffle_f32x4(a[i], a[i + 4], 0x88), q = _mm512_shuffle_f32x4(a[i], a[i + 4], 0xdd);
        const __m512 r = _mm512_shuffle_f32x4(a[i + 8], a[i + 12], 0x88), s = _mm512_shuffle_f32x4(a[i + 8], a[i + 12], 0xdd);
        b[i] = _mm512_shuffle_f32x4(p, r, 0x88);
        b[i + 8] = _mm512_shuffle_f32x4(p, r, 0xdd);
        b[i + 4] = _mm512_shuffle_f32x4(q, s, 0x88);
        b[i + 12] = _mm512_shuffle_f32x4(q, s, 0xdd);
    }
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) a[i] = b[i];
}

// x [n][..stride..] -> out [panel][dim][PANEL], zeros where there is no row.
AVX512 void to_panels(const float* x, size_t stride, int n, int dim, float* out) {
    for (int j = 0; j < int(padded(n, PANEL)); j += 16) {
        float* to = out + size_t(j / PANEL) * PANEL * dim + j % PANEL;
        for (int c = 0; c < dim; c += 16) {
            __m512 a[16];
            for (int i = 0; i < 16; ++i) a[i] = j + i < n ? _mm512_maskz_loadu_ps(first(dim - c), x + size_t(j + i) * stride + c) : _mm512_setzero_ps();
            transpose(a);
            for (int i = 0; i < std::min(16, dim - c); ++i) _mm512_store_ps(to + size_t(c + i) * PANEL, a[i]);
        }
    }
}
// x [n][..stride..] -> out [n][width]
AVX512 void to_rows(const float* x, size_t stride, int n, int dim, float* out) {
    const size_t width = padded(dim);
    for (int j = 0; j < n; ++j)
        for (int c = 0; c < dim; c += 16) _mm512_store_ps(out + j * width + c, _mm512_maskz_loadu_ps(first(dim - c), x + j * stride + c));
}

// ---- 1. Logits ----

// s[r][0 .. 63] = q[r] . key, for R queries `apart` numbers from each other.
template <int R>
AVX512 void logits(const float* q, size_t apart, const float* keys, int dim, float* s, size_t stride) {
    __m512 a[R][4];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) a[r][i] = _mm512_setzero_ps();
    for (int c = 0; c < dim; ++c) {
        __m512 k[4];
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) k[i] = _mm512_load_ps(keys + size_t(c) * PANEL + 16 * i);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m512 x = _mm512_set1_ps(q[r * apart + c]);
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) a[r][i] = _mm512_fmadd_ps(x, k[i], a[r][i]);
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) _mm512_store_ps(s + r * stride + 16 * i, a[r][i]);
}

// ---- 2. Weights ----

// e^x for x <= 0, 0 where it is below float32's smallest normal number.
INLINE __m512 exponential(__m512 x) {
    const __mmask16 some = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.3f), _CMP_GE_OQ);
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.62e4p-1f), x);  // ln 2 in two parts, the first with few bits
    f = _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.7f7d1cp-20f), f);
    __m512 y = _mm512_set1_ps(1.f / 5040.f);
#pragma GCC unroll 8
    for (int j = 0; j < 7; ++j) {
        constexpr float c[7] = {1.f / 720.f, 1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f, 1.f, 1.f};
        y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(c[j]));
    }
    return _mm512_maskz_scalef_ps(some, y, k);
}

// Dot products s [n], n a multiple of 16, of which lo .. hi - 1 count -> weights relative to the largest, 0 for the others. Returns
// one over their sum; 0 if there is none.
AVX512 float weights(float* s, int n, int lo, int hi, float scale) {
    const __m512 by = _mm512_set1_ps(scale);
    const auto counted = [&](int j) __attribute__((target("avx512f"), always_inline)) { return __mmask16(first(hi - j) & ~first(lo - j)); };
    __m512 top = _mm512_set1_ps(-INFINITY);
    for (int j = 0; j < n; j += 16) {
        const __mmask16 mask = counted(j);
        const __m512 x = _mm512_mask_mul_ps(_mm512_set1_ps(-INFINITY), mask, _mm512_load_ps(s + j), by);
        _mm512_store_ps(s + j, x);
        top = _mm512_max_ps(top, x);
    }
    const float most = _mm512_reduce_max_ps(top);
    if (most == -INFINITY) {
        std::fill(s, s + n, 0.f);
        return 0.f;
    }
    top = _mm512_set1_ps(most);
    double sum = 0;  // in parts: over many rows that rounds less
    for (int j = 0; j < n; j += 1024) {
        __m512 part = _mm512_setzero_ps();
        for (int i = j; i < std::min(n, j + 1024); i += 16) {
            const __m512 w = exponential(_mm512_sub_ps(_mm512_load_ps(s + i), top));
            _mm512_store_ps(s + i, w);
            part = _mm512_add_ps(part, w);
        }
        sum += _mm512_reduce_add_ps(part);
    }
    return float(1 / sum);
}

// ---- 3. Weights times values ----

// y[r][0 .. 16 V) += sum over j < count of w[r][j] v[j], for R queries.
template <int R, int V>
AVX512 void values(const float* w, size_t stride, const float* v, size_t width, int count, float* y) {
    __m512 a[R][V];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) a[r][i] = _mm512_setzero_ps();  // y is added at the end: over many rows that rounds less
    for (int j = 0; j < count; ++j) {
        __m512 x[V];
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) x[i] = _mm512_load_ps(v + j * width + 16 * i);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m512 p = _mm512_set1_ps(w[r * stride + j]);
#pragma GCC unroll 4
            for (int i = 0; i < V; ++i) a[r][i] = _mm512_fmadd_ps(p, x[i], a[r][i]);
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) _mm512_store_ps(y + r * width + 16 * i, _mm512_add_ps(_mm512_load_ps(y + r * width + 16 * i), a[r][i]));
}
template <int R>
AVX512 void values(const float* w, size_t stride, const float* v, size_t width, int count, float* y) {
    size_t c = 0;
    for (; c + 64 <= width && width - c != 80; c += 64) values<R, 4>(w, stride, v + c, width, count, y + c);
    if (width - c == 80) {  // not 64 and 16: one vector a query is too few to keep both multipliers busy
        values<R, 3>(w, stride, v + c, width, count, y + c);
        c += 48;
    }
    if (width - c == 48) values<R, 3>(w, stride, v + c, width, count, y + c);
    if (width - c == 32) values<R, 2>(w, stride, v + c, width, count, y + c);
    if (width - c == 16) values<R, 1>(w, stride, v + c, width, count, y + c);
}

template <class F>
void tiles(int rows, F&& f) {
    int r = 0;
    for (; r + TILE <= rows; r += TILE) f(std::integral_constant<int, TILE>(), r);
    switch (rows - r) {
        case 1: return f(std::integral_constant<int, 1>(), r);
        case 2: return f(std::integral_constant<int, 2>(), r);
        case 3: return f(std::integral_constant<int, 3>(), r);
        case 4: return f(std::integral_constant<int, 4>(), r);
        case 5: return f(std::integral_constant<int, 5>(), r);
    }
}

int rows_together(int seen) { return int(std::max<size_t>(1, std::min<size_t>(TOGETHER / TILE, LOGITS / TILE / padded(std::max(seen, 1), PANEL)))) * TILE; }

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

AVX512 void rotate(const Rotation& r, int n, int heads, const int32_t* pos, const float* freq, float* x) {
    alignas(64) float sine[MOST_DIM + 16], cosine[MOST_DIM + 16];
    const int pairs = r.dim / 2, half = r.dim / r.sections / 2;
    for (int row = 0; row < n; ++row) {
        const __m512 p0 = _mm512_set1_ps(float(pos[2 * row])), p1 = _mm512_set1_ps(float(pos[2 * row + 1]));
        for (int j = 0; j < pairs; j += 16) {
            const __m512 angle = _mm512_mul_ps(_mm512_mask_blend_ps(first(r.split - j), p1, p0), _mm512_maskz_loadu_ps(first(pairs - j), freq + j));
            __m512 s, c;
            sine_cosine(angle, &s, &c);
            if (r.adjacent) {
                const __m512i low = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0), high = _mm512_add_epi32(low, _mm512_set1_epi32(8));
                _mm512_store_ps(sine + 2 * j, _mm512_permutexvar_ps(low, s));
                _mm512_store_ps(cosine + 2 * j, _mm512_permutexvar_ps(low, c));
                if (pairs - j <= 8) break;
                _mm512_store_ps(sine + 2 * j + 16, _mm512_permutexvar_ps(high, s));
                _mm512_store_ps(cosine + 2 * j + 16, _mm512_permutexvar_ps(high, c));
            } else {
                _mm512_store_ps(sine + j, s);
                _mm512_store_ps(cosine + j, c);
            }
        }
        for (int h = 0; h < heads; ++h) {
            float* head = x + (size_t(row) * heads + h) * r.dim;
            if (r.adjacent) turn_adjacent(head, sine, cosine, r.dim);
            else
                for (int j = 0; j < pairs; j += half) turn(head + 2 * j, head + 2 * j + half, sine + j, cosine + j, half);
        }
    }
}

size_t scratch_bytes(const Shape& s) {
    const size_t rows = padded(s.n, PANEL);
    return 4 * (rows * padded(s.dim) + rows * padded(s.dim) + std::max(LOGITS, TILE * rows) + TOGETHER * padded(s.dim));
}

AVX512 void attend(const Shape& s, const float* q, const float* k, const float* v, const int32_t* begin, const int32_t* end, float* y, void* scratch,
                   int first_head, int count) {
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);  // flush to zero, denormals are zero: small weights make subnormal products, which are slow
    const size_t stride = size_t(s.heads) * s.dim, width = padded(s.dim), all = padded(s.n, PANEL);
    float* const keys = static_cast<float*>(scratch);
    float* const rows = keys + all * width;
    float* const score = rows + all * width;
    float* const out = score + std::max(LOGITS, TILE * all);
    const auto from = [&](int r) { return begin ? begin[r] : 0; };
    const auto to = [&](int r) { return end ? end[r] : s.n; };
    for (int h = first_head; h < first_head + count; ++h) {
        to_panels(k + size_t(h) * s.dim, stride, s.n, s.dim, keys);
        to_rows(v + size_t(h) * s.dim, stride, s.n, s.dim, rows);
        for (int row = 0, have; row < s.n; row += have) {
            // Rows whose ranges lie almost on each other go together.
            int lo = from(row), hi = to(row), least = hi - lo;
            const int most = rows_together(hi - lo + (hi - lo) / 4 + PANEL);
            for (have = 1; have < most && row + have < s.n; ++have) {
                const int a = from(row + have), b = to(row + have), low = std::min(lo, a), high = std::max(hi, b);
                least = std::min(least, b - a);
                if (high - low > least + least / 4) break;
                lo = low, hi = high;
            }
            std::fill(out, out + have * width, 0.f);
            float inverse[TOGETHER] = {};
            if (lo < hi) {
                lo = lo / PANEL * PANEL;
                const int n = int(padded(hi - lo));
                const size_t line = padded(hi - lo, PANEL);
                const float* query = q + size_t(row) * stride + size_t(h) * s.dim;
                for (int j = lo; j < hi; j += PANEL)
                    tiles(have, [&](auto R, int r) { logits<R()>(query + r * stride, stride, keys + size_t(j) * s.dim, s.dim, score + r * line + (j - lo), line); });
                for (int r = 0; r < have; ++r) inverse[r] = weights(score + r * line, n, from(row + r) - lo, to(row + r) - lo, s.scale);
                for (int j = lo; j < hi; j += PANEL)
                    tiles(have, [&](auto R, int r) { values<R()>(score + r * line + (j - lo), line, rows + j * width, width, std::min(PANEL, hi - j), out + r * width); });
            }
            for (int r = 0; r < have; ++r) {
                const __m512 by = _mm512_set1_ps(inverse[r]);
                float* store = y + size_t(row + r) * stride + size_t(h) * s.dim;
                for (int c = 0; c < s.dim; c += 16) _mm512_mask_storeu_ps(store + c, first(s.dim - c), _mm512_mul_ps(_mm512_load_ps(out + r * width + c), by));
            }
        }
    }
    _mm_setcsr(csr);
}

}  // namespace encoder_attention
