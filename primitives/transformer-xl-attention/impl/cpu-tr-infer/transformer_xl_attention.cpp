// For one head after the other, its keys and values and the rows of `pos` are copied together, keys and positions transposed in panels of 64.
// Then, for up to 48 rows at a time:
//
//   1. queries with the bias u times keys, 6 queries by 64 keys at a time;
//   2. queries with the bias v times the rows of `pos` that any of the 6 queries needs, in the same tiles. The sum for query r and key j lies
//      in place (n - 1 - r + j), so each query reads its line of them from another place on;
//   3. for each query the logits, their maximum, the exponentials relative to it, and their sum;
//   4. weights times values, 6 queries by up to 64 channels and 64 keys at a time, divided by the sum at the end.
#include "transformer_xl_attention.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <type_traits>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE AVX512 __attribute__((always_inline)) inline

namespace transformer_xl_attention {
namespace {

constexpr int PANEL = 64;                   // keys, positions and values, taken together
constexpr int TILE = 6;                     // queries of a tile
constexpr int TOGETHER = 8 * TILE;          // rows, at most,
constexpr size_t LOGITS = size_t(1) << 17;  // and as few as keep their logits within about this many

size_t padded(size_t n, size_t to = 16) { return (n + to - 1) / to * to; }
INLINE __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : n <= 0 ? __mmask16(0) : __mmask16((1u << n) - 1); }

// ---- Copies ----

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

// x [n][..stride..] + bias [dim] -> out [n][width]
AVX512 void add_bias(const float* x, size_t stride, const float* bias, int n, int dim, float* out) {
    const size_t width = padded(dim);
    for (int j = 0; j < n; ++j)
        for (int c = 0; c < dim; c += 16) {
            const __mmask16 mask = first(dim - c);
            _mm512_store_ps(out + j * width + c, _mm512_maskz_add_ps(mask, _mm512_maskz_loadu_ps(mask, x + j * stride + c), _mm512_maskz_loadu_ps(mask, bias + c)));
        }
}

// ---- Products of queries with keys or positions ----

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

// ---- Weights ----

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

// s [n] and position [n], the two halves of the logits -> in s the weights relative to the largest. Returns one over their sum. Writes s up to
// the next multiple of 16, zeros past n.
AVX512 float weights(float* s, const float* position, int n, float scale) {
    const __m512 by = _mm512_set1_ps(scale);
    __m512 top = _mm512_set1_ps(-INFINITY);
    for (int j = 0; j < n; j += 16) {
        const __m512 sum = _mm512_add_ps(_mm512_load_ps(s + j), _mm512_loadu_ps(position + j));
        const __m512 x = _mm512_mask_mul_ps(_mm512_set1_ps(-INFINITY), first(n - j), sum, by);
        _mm512_store_ps(s + j, x);
        top = _mm512_max_ps(top, x);
    }
    top = _mm512_set1_ps(_mm512_reduce_max_ps(top));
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

// ---- Weights times values ----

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

int rows_together(int valid) { return int(std::max<size_t>(1, std::min<size_t>(TOGETHER / TILE, LOGITS / TILE / padded(std::max(valid, 1), PANEL)))) * TILE; }
// What a line of the products with positions may take: `valid` of them, shifted by up to TILE - 1 rows and to the start of a panel.
size_t position_line(int valid) { return padded(valid + TILE, PANEL) + PANEL; }

struct Parts {
    size_t keys, positions, rows, score, relative, with_u, with_v, out, end;  // in floats
    explicit Parts(const Shape& s) {
        const size_t width = padded(s.dim), valid = padded(s.valid, PANEL), rows_at_a_time = rows_together(s.valid);
        keys = 0;
        positions = keys + valid * width;
        rows = positions + padded(2 * size_t(s.valid), PANEL) * width;
        score = rows + valid * width;
        relative = score + rows_at_a_time * valid;
        with_u = relative + rows_at_a_time * position_line(s.valid);
        with_v = with_u + rows_at_a_time * width;
        out = with_v + rows_at_a_time * width;
        end = out + rows_at_a_time * width;
    }
};

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

size_t scratch_bytes(const Shape& s) { return 4 * Parts(s).end; }

AVX512 void attend(const Shape& s, const float* q, const float* k, const float* v, const float* pos, const float* u, const float* v_bias, float* y,
                   void* scratch, int first_head, int count) {
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);  // flush to zero, denormals are zero: small weights make subnormal products, which are slow
    const size_t stride = size_t(s.heads) * s.dim, width = padded(s.dim);
    const size_t line = padded(s.valid, PANEL), long_line = position_line(s.valid);
    const Parts part(s);
    float* const base = static_cast<float*>(scratch);
    float *const keys = base + part.keys, *const positions = base + part.positions, *const rows = base + part.rows, *const score = base + part.score;
    float *const relative = base + part.relative, *const with_u = base + part.with_u, *const with_v = base + part.with_v, *const out = base + part.out;
    const int together = rows_together(s.valid), distances = 2 * s.valid - 1;
    for (int h = first_head; h < first_head + count; ++h) {
        const size_t at = size_t(h) * s.dim;
        for (int r = s.valid; r < s.n; ++r) std::fill_n(y + r * stride + at, s.dim, 0.f);
        if (s.valid < 1) continue;
        to_panels(k + at, stride, s.valid, s.dim, keys);
        to_panels(pos + (s.n - s.valid) * stride + at, stride, distances, s.dim, positions);  // from here on, distance d is in row valid - 1 - d
        to_rows(v + at, stride, s.valid, s.dim, rows);
        for (int row = 0; row < s.valid; row += together) {
            const int have = std::min(together, s.valid - row);
            add_bias(q + row * stride + at, stride, u + at, have, s.dim, with_u);
            add_bias(q + row * stride + at, stride, v_bias + at, have, s.dim, with_v);
            for (int j = 0; j < s.valid; j += PANEL)
                tiles(have, [&](auto R, int r) { logits<R()>(with_u + r * width, width, keys + size_t(j) * s.dim, s.dim, score + r * line + j, line); });
            // The tile of the queries from row + r on needs the rows from low(r, R) on, and as many as there are keys, and R - 1 more.
            const auto low = [&](int r, int R) { return s.valid - 1 - (row + r + R - 1); };
            for (int j = low(0, have) / PANEL * PANEL; j < s.valid - row + s.valid - 1; j += PANEL)
                tiles(have, [&](auto R, int r) {
                    const int from = low(r, R()), start = from / PANEL * PANEL;
                    if (j >= start && j < from + R() - 1 + s.valid)
                        logits<R()>(with_v + r * width, width, positions + size_t(j) * s.dim, s.dim, relative + r * long_line + (j - start), long_line);
                });
            float inverse[TOGETHER];
            tiles(have, [&](auto R, int r) {
                const int start = low(r, R()) / PANEL * PANEL;
                for (int i = r; i < r + R(); ++i) inverse[i] = weights(score + i * line, relative + i * long_line + (s.valid - 1 - (row + i) - start), s.valid, s.scale);
            });
            std::fill_n(out, have * width, 0.f);
            for (int j = 0; j < s.valid; j += PANEL)
                tiles(have, [&](auto R, int r) { values<R()>(score + r * line + j, line, rows + j * width, width, std::min(PANEL, s.valid - j), out + r * width); });
            for (int r = 0; r < have; ++r) {
                const __m512 by = _mm512_set1_ps(inverse[r]);
                float* store = y + size_t(row + r) * stride + at;
                for (int c = 0; c < s.dim; c += 16) _mm512_mask_storeu_ps(store + c, first(s.dim - c), _mm512_mul_ps(_mm512_load_ps(out + r * width + c), by));
            }
        }
    }
    _mm_setcsr(csr);
}

}  // namespace transformer_xl_attention
