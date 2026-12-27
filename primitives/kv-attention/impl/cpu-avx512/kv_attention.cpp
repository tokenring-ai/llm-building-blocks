// The cache is walked once, 64 positions at a time, for up to about 1 MB of outputs together. For each
// 64 positions and head of the cache:
//
//   1. the logits: 6 queries by 64 keys at a time from a transposed copy of the keys, or, for a few
//      queries, plain dot products straight from the cache;
//   2. their exponentials, as e^s = 2^i e^f. A row of outputs has a power of two in front, which grows
//      with the largest i seen so far. Growing it multiplies by a power of two, which is exact, so the
//      order in which the logits rise costs no accuracy;
//   3. weights times values, 6 queries by 64 channels at a time.
//
// The outputs are divided by the sum of the weights at the end.
#include "kv_attention.h"

#include <algorithm>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE AVX512 __attribute__((always_inline)) inline

namespace kv_attention_avx512 {
namespace {

constexpr int STEP = 64;      // positions taken together
constexpr int FEW = 8;        // up to this many queries a cache head: dot products from the cache
constexpr int NEAR = 16;      // for few queries: positions of all heads that are read before the next ones
constexpr int AHEAD = 16;     // and how far ahead they are fetched
constexpr int NOTHING = -(1 << 28);  // the exponent of a row that has seen nothing yet

int padded(int dim) { return (dim + 15) & ~15; }
int tokens_together(const Shape& s) {
    const size_t token = size_t(s.heads) * padded(s.dim) * 4;
    return int(std::max<size_t>(1, std::min<size_t>(size_t(s.m), (size_t(1) << 20) / token)));
}

INLINE __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : n <= 0 ? __mmask16(0) : __mmask16((1u << n) - 1); }

// ---- Reading the cache ----

struct Row {
    const void* p;
    const uint16_t* scales;
};

// Q8_0: the scale of channel c's block, and codes c .. c + 15 as float32.
INLINE __m512 scale_of(const Row& r, int c) { return _mm512_cvtph_ps(_mm256_set1_epi16(short(r.scales[c / 32]))); }
INLINE __m512 codes_of(const Row& r, int c) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const int8_t*>(r.p) + c))));
}

// Channels c .. c + 15 of a row; those outside `mask` are not read.
template <int T>
INLINE __m512 load(const Row& r, int c, __mmask16 mask) {
    if (T == F32) return _mm512_maskz_loadu_ps(mask, static_cast<const float*>(r.p) + c);
    if (T == Q8_0) return _mm512_mul_ps(codes_of(r, c), scale_of(r, c));
    const uint16_t* p = static_cast<const uint16_t*>(r.p) + c;
    __m256i h;
    if (mask == 0xffff) {
        h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    } else {
        alignas(32) uint16_t tail[16] = {};
        for (int i = 0; mask >> i; ++i) tail[i] = p[i];
        h = _mm256_load_si256(reinterpret_cast<const __m256i*>(tail));
    }
    if (T == F16) return _mm512_cvtph_ps(h);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}

// One head of the cache.
struct Head {
    const char* p;
    const uint16_t* scales;
    size_t stride, scale_stride;  // bytes and scales from one position to the next
    int bytes;                    // of a row
    Row row(int j) const { return {p + size_t(j) * stride, scales ? scales + size_t(j) * scale_stride : nullptr}; }
    // The same head some positions later: the hardware does not follow rows that are this far apart.
    void prefetch(int j, int n) const {
        if (j >= n) return;
        for (int b = 0; b < bytes; b += 64) _mm_prefetch(p + size_t(j) * stride + b, _MM_HINT_T1);
        if (scales) _mm_prefetch(reinterpret_cast<const char*>(scales + size_t(j) * scale_stride), _MM_HINT_T1);
    }
};
Head head_of(const Cache& c, const Shape& s, int kv) {
    const int size = c.type == F32 ? 4 : c.type == Q8_0 ? 1 : 2;
    Head h;
    h.bytes = s.dim * size;
    h.stride = size_t(s.kv_heads) * h.bytes;
    h.p = static_cast<const char*>(c.data) + size_t(kv) * h.bytes;
    h.scale_stride = size_t(s.kv_heads) * (s.dim / 32);
    h.scales = c.type == Q8_0 ? c.scales + size_t(kv) * (s.dim / 32) : nullptr;
    return h;
}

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

// Keys j0 .. j0 + count - 1 -> out [dim][64], zeros where there is no key.
template <int T>
AVX512 void transposed(const Head& k, int j0, int count, int n, int dim, float* out) {
    for (int j = 0; j < count; ++j) k.prefetch(j0 + j + STEP, n);
    for (int g = 0; g < STEP; g += 16)
        for (int c = 0; c < dim; c += 16) {
            __m512 a[16];
            for (int i = 0; i < 16; ++i) a[i] = g + i < count ? load<T>(k.row(j0 + g + i), c, first(dim - c)) : _mm512_setzero_ps();
            transpose(a);
            for (int i = 0; i < std::min(16, dim - c); ++i) _mm512_store_ps(out + (c + i) * STEP + g, a[i]);
        }
}

// Values as float32, [count][padded dim].
template <int T>
AVX512 void decoded(const Head& v, int j0, int count, int n, int dim, float* out) {
    for (int j = 0; j < count; ++j) {
        v.prefetch(j0 + j + STEP, n);
        const Row r = v.row(j0 + j);
        for (int c = 0; c < dim; c += 16) _mm512_store_ps(out + j * padded(dim) + c, load<T>(r, c, first(dim - c)));
    }
}

// ---- 1. Logits ----

// s[r][0..63] = q[r] . key for R queries.
template <int R>
AVX512 void logits_tile(const float* const* q, const float* keys, int dim, float* s) {
    __m512 a[R][4];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) a[r][i] = _mm512_setzero_ps();
    for (int d = 0; d < dim; ++d) {
        __m512 k[4];
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) k[i] = _mm512_load_ps(keys + d * STEP + 16 * i);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m512 x = _mm512_set1_ps(q[r][d]);
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) a[r][i] = _mm512_fmadd_ps(x, k[i], a[r][i]);
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) _mm512_store_ps(s + r * STEP + 16 * i, a[r][i]);
}

// The 16 sums of 16 vectors.
INLINE __m512 sums(__m512 (&a)[16]) {
    __m512 b[8], c[4];
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) b[i] = _mm512_add_ps(_mm512_unpacklo_ps(a[2 * i], a[2 * i + 1]), _mm512_unpackhi_ps(a[2 * i], a[2 * i + 1]));
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const __m512d x = _mm512_castps_pd(b[2 * i]), y = _mm512_castps_pd(b[2 * i + 1]);
        c[i] = _mm512_add_ps(_mm512_castpd_ps(_mm512_unpacklo_pd(x, y)), _mm512_castpd_ps(_mm512_unpackhi_pd(x, y)));
    }
    // c[i] holds, four times over, parts of the sums 4 i .. 4 i + 3
    const __m512 p = _mm512_add_ps(_mm512_shuffle_f32x4(c[0], c[1], 0x88), _mm512_shuffle_f32x4(c[0], c[1], 0xdd));
    const __m512 q = _mm512_add_ps(_mm512_shuffle_f32x4(c[2], c[3], 0x88), _mm512_shuffle_f32x4(c[2], c[3], 0xdd));
    return _mm512_add_ps(_mm512_shuffle_f32x4(p, q, 0x88), _mm512_shuffle_f32x4(p, q, 0xdd));
}

// The same for R <= 4 queries (padded to whole vectors), straight from the cache.
template <int T, int R>
AVX512 void logits_dot(const float* const* q, const Head& k, int j0, int count, int n, int dim, float* s) {
    constexpr int K = R == 1 ? 16 : R == 2 ? 8 : 4;
    for (int g = 0; g < count; g += K) {
        const int have = std::min(K, count - g);
        __m512 a[16];
#pragma GCC unroll 16
        for (int i = 0; i < 16; ++i) a[i] = _mm512_setzero_ps();
        Row row[K];
        for (int i = 0; i < K; ++i) {
            row[i] = k.row(j0 + g + std::min(i, have - 1));
            k.prefetch(j0 + g + i + AHEAD, n);
        }
        if constexpr (T == Q8_0) {  // the scale of 32 channels is read once
            for (int c = 0; c < dim; c += 32) {
                __m512 x[R][2];
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) x[r][0] = _mm512_load_ps(q[r] + c), x[r][1] = _mm512_load_ps(q[r] + c + 16);
#pragma GCC unroll 16
                for (int i = 0; i < K; ++i) {
                    const __m512 d = scale_of(row[i], c);
#pragma GCC unroll 2
                    for (int h = 0; h < 2; ++h) {
                        const __m512 key = _mm512_mul_ps(codes_of(row[i], c + 16 * h), d);
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r) a[r * K + i] = _mm512_fmadd_ps(key, x[r][h], a[r * K + i]);
                    }
                }
            }
        } else {
            for (int c = 0; c < dim; c += 16) {
                const __mmask16 mask = first(dim - c);
                __m512 x[R];
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) x[r] = _mm512_load_ps(q[r] + c);
#pragma GCC unroll 16
                for (int i = 0; i < K; ++i) {
                    const __m512 key = load<T>(row[i], c, mask);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r) a[r * K + i] = _mm512_fmadd_ps(key, x[r], a[r * K + i]);
                }
            }
        }
        alignas(64) float t[16];
        _mm512_store_ps(t, sums(a));
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < have; ++i) s[r * STEP + g + i] = t[r * K + i];
    }
}

// ---- 2. Weights ----

// One row of 64 logits, visible from `lo` to before `hi`, -> weights times 2^-exponent; adds them to `sum`.
AVX512 void weights(float* s, int lo, int hi, float scale, float* out, int width, float* sum, int* exponent) {
    __m512 p[4];
    __m512i e[4];
    __mmask16 seen[4];
    __m512i top = _mm512_set1_epi32(NOTHING);
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        seen[i] = __mmask16(first(hi - 16 * i) & ~first(lo - 16 * i));
        const __m512 x = _mm512_mul_ps(_mm512_maskz_load_ps(seen[i], s + 16 * i), _mm512_set1_ps(scale));
        const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 f = _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.62e4p-1f), x);  // ln 2 in two parts, the first with few bits
        f = _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.7f7d1cp-20f), f);
        __m512 y = _mm512_set1_ps(1.f / 5040.f);
#pragma GCC unroll 8
        for (int j = 0; j < 7; ++j) {
            constexpr float c[7] = {1.f / 720.f, 1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f, 1.f, 1.f};
            y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(c[j]));
        }
        p[i] = y;
        e[i] = _mm512_cvtps_epi32(k);
        top = _mm512_mask_max_epi32(top, seen[i], top, e[i]);
    }
    const int largest = _mm512_reduce_max_epi32(top);
    if (largest > *exponent) {
        const __m512 down = _mm512_set1_ps(float(*exponent - largest));
        for (int c = 0; c < width; c += 16) _mm512_store_ps(out + c, _mm512_scalef_ps(_mm512_load_ps(out + c), down));
        *sum = _mm512_cvtss_f32(_mm512_scalef_ps(_mm512_set1_ps(*sum), down));
        *exponent = largest;
    }
    __m512 total = _mm512_setzero_ps();
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const __m512 w = _mm512_maskz_scalef_ps(seen[i], p[i], _mm512_cvtepi32_ps(_mm512_sub_epi32(e[i], _mm512_set1_epi32(*exponent))));
        _mm512_store_ps(s + 16 * i, w);
        total = _mm512_add_ps(total, w);
    }
    *sum += _mm512_reduce_add_ps(total);
}

// ---- 3. Weights times values ----

// y[r][0 .. 16 V) += sum over j of w[r][j] * value j, for R queries.
template <int T, int R, int V>
AVX512 void values_tile(const float* w, const Row* values, int c, int count, int dim, float* const* y) {
    __m512 a[R][V];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) a[r][i] = _mm512_setzero_ps();  // y is added at the end: over a long cache that rounds less
    const __mmask16 last = first(dim - c - 16 * (V - 1));
    for (int j = 0; j < count; ++j) {
        __m512 v[V];
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) v[i] = load<T>(values[j], c + 16 * i, i == V - 1 ? last : __mmask16(0xffff));
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m512 x = _mm512_set1_ps(w[r * STEP + j]);
#pragma GCC unroll 4
            for (int i = 0; i < V; ++i) a[r][i] = _mm512_fmadd_ps(x, v[i], a[r][i]);
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) _mm512_store_ps(y[r] + c + 16 * i, _mm512_add_ps(_mm512_load_ps(y[r] + c + 16 * i), a[r][i]));
}

// The same for Q8_0, where the scale of 32 channels is read once: it goes into the weight of one query or
// two, and into the values for more.
template <int R, int V>
AVX512 void values_codes(const float* w, const Row* values, int c, int count, float* const* y) {
    __m512 a[R][V];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) a[r][i] = _mm512_setzero_ps();
    for (int j = 0; j < count; ++j)
#pragma GCC unroll 2
        for (int b = 0; b < V; b += 2) {
            const __m512 d = scale_of(values[j], c + 16 * b);
            __m512 x[R], v[2];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r) {
                x[r] = _mm512_set1_ps(w[r * STEP + j]);
                if (R <= 2) x[r] = _mm512_mul_ps(x[r], d);
            }
#pragma GCC unroll 2
            for (int i = 0; i < 2; ++i) {
                v[i] = codes_of(values[j], c + 16 * (b + i));
                if (R > 2) v[i] = _mm512_mul_ps(v[i], d);
            }
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
#pragma GCC unroll 2
                for (int i = 0; i < 2; ++i) a[r][b + i] = _mm512_fmadd_ps(x[r], v[i], a[r][b + i]);
        }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) _mm512_store_ps(y[r] + c + 16 * i, _mm512_add_ps(_mm512_load_ps(y[r] + c + 16 * i), a[r][i]));
}

template <int T, int R>
AVX512 void values_rows(const float* w, const Row* values, int count, int dim, float* const* y) {
    int c = 0;
    if constexpr (T == Q8_0) {
        for (; c + 64 <= dim; c += 64) values_codes<R, 4>(w, values, c, count, y);
        if (c < dim) values_codes<R, 2>(w, values, c, count, y);
        return;
    }
    for (; c + 48 < dim; c += 64) values_tile<T, R, 4>(w, values, c, count, dim, y);
    if (dim - c > 32) values_tile<T, R, 3>(w, values, c, count, dim, y);
    else if (dim - c > 16) values_tile<T, R, 2>(w, values, c, count, dim, y);
    else if (dim - c > 0) values_tile<T, R, 1>(w, values, c, count, dim, y);
}

// ---- One step of the cache ----

struct Work {
    float* y;       // [token][heads][padded dim]
    float* q;       // the same, only for few queries
    float* sum;     // [token][heads]
    int* exponent;  // [token][heads]
    float* keys;    // [dim][64]
    float* values;  // [64][padded dim]
    float* s;       // [queries of a cache head][64]; for few queries [kv_heads][FEW][64]
};

// Tokens t0 .. t1 - 1 of the ones taken together all see some of the positions j0 .. j0 + count - 1.
struct Span {
    int first_token;  // of the ones taken together
    int j0, count, t0, t1;
    int first_kv, count_kv;
};

// The place in Work of query r of a cache head.
inline int place(const Shape& s, const Span& at, int kv, int r) {
    const int group = s.heads / s.kv_heads;
    return (at.t0 + r / group) * s.heads + kv * group + r % group;
}

void all_weights(const Shape& s, const Span& at, int kv, const Work& w, float* logits) {
    const int group = s.heads / s.kv_heads, width = padded(s.dim);
    for (int r = 0; r < (at.t1 - at.t0) * group; ++r) {
        const int position = s.n - s.m + at.first_token + at.t0 + r / group, i = place(s, at, kv, r);
        const int lo = s.window ? position - s.window + 1 - at.j0 : 0;
        weights(logits + r * STEP, lo, position + 1 - at.j0, s.scale, w.y + size_t(i) * width, width, w.sum + i, w.exponent + i);
    }
}

template <int K, int V>
AVX512 void step_many(const Shape& s, const float* q, const Cache& ks, const Cache& vs, const Span& at, const Work& w) {
    const int rows = (at.t1 - at.t0) * (s.heads / s.kv_heads), width = padded(s.dim);
    for (int kv = at.first_kv; kv < at.first_kv + at.count_kv; ++kv) {
        const Head k = head_of(ks, s, kv), v = head_of(vs, s, kv);
        transposed<K>(k, at.j0, at.count, s.n, s.dim, w.keys);
        for (int r = 0; r < rows; r += 6) {
            const int tile = std::min(6, rows - r);
            const float* in[6];
            for (int i = 0; i < tile; ++i) in[i] = q + (size_t(at.first_token) * s.heads + place(s, at, kv, r + i)) * s.dim;
            float* out = w.s + r * STEP;
            if (tile == 1) logits_tile<1>(in, w.keys, s.dim, out);
            else if (tile == 2) logits_tile<2>(in, w.keys, s.dim, out);
            else if (tile == 3) logits_tile<3>(in, w.keys, s.dim, out);
            else if (tile == 4) logits_tile<4>(in, w.keys, s.dim, out);
            else if (tile == 5) logits_tile<5>(in, w.keys, s.dim, out);
            else logits_tile<6>(in, w.keys, s.dim, out);
        }
        all_weights(s, at, kv, w, w.s);
        decoded<V>(v, at.j0, at.count, s.n, s.dim, w.values);
        Row row[STEP];
        for (int j = 0; j < at.count; ++j) row[j] = {w.values + j * width, nullptr};
        for (int r = 0; r < rows; r += 6) {
            const int tile = std::min(6, rows - r);
            float* out[6];
            for (int i = 0; i < tile; ++i) out[i] = w.y + size_t(place(s, at, kv, r + i)) * width;
            const float* weight = w.s + r * STEP;
            if (tile == 1) values_rows<F32, 1>(weight, row, at.count, width, out);
            else if (tile == 2) values_rows<F32, 2>(weight, row, at.count, width, out);
            else if (tile == 3) values_rows<F32, 3>(weight, row, at.count, width, out);
            else if (tile == 4) values_rows<F32, 4>(weight, row, at.count, width, out);
            else if (tile == 5) values_rows<F32, 5>(weight, row, at.count, width, out);
            else values_rows<F32, 6>(weight, row, at.count, width, out);
        }
    }
}

// For a few queries reading the cache takes most of the time. All heads of 16 positions are read before
// the next 16, so that the reads follow each other in memory.
template <int K, int V>
AVX512 void step_few(const Shape& s, const float*, const Cache& ks, const Cache& vs, const Span& at, const Work& w) {
    const int rows = (at.t1 - at.t0) * (s.heads / s.kv_heads), width = padded(s.dim), end = at.j0 + at.count;
    const auto logits = [&](int kv) { return w.s + size_t(kv) * FEW * STEP; };
    for (int j = at.j0; j < end; j += NEAR)
        for (int kv = at.first_kv; kv < at.first_kv + at.count_kv; ++kv) {
            const Head k = head_of(ks, s, kv);
            const int count = std::min(NEAR, end - j);
            for (int r = 0; r < rows; r += 4) {
                const int tile = std::min(4, rows - r);
                const float* in[4];
                for (int i = 0; i < tile; ++i) in[i] = w.q + size_t(place(s, at, kv, r + i)) * width;
                float* out = logits(kv) + r * STEP + (j - at.j0);
                if (tile == 1) logits_dot<K, 1>(in, k, j, count, s.n, s.dim, out);
                else if (tile == 2) logits_dot<K, 2>(in, k, j, count, s.n, s.dim, out);
                else if (tile == 3) logits_dot<K, 3>(in, k, j, count, s.n, s.dim, out);
                else logits_dot<K, 4>(in, k, j, count, s.n, s.dim, out);
            }
        }
    for (int kv = at.first_kv; kv < at.first_kv + at.count_kv; ++kv) all_weights(s, at, kv, w, logits(kv));
    for (int j = at.j0; j < end; j += NEAR)
        for (int kv = at.first_kv; kv < at.first_kv + at.count_kv; ++kv) {
            const Head v = head_of(vs, s, kv);
            const int count = std::min(NEAR, end - j);
            Row row[NEAR];
            for (int i = 0; i < count; ++i) {
                row[i] = v.row(j + i);
                v.prefetch(j + i + AHEAD, s.n);
            }
            for (int r = 0; r < rows; r += 4) {
                const int tile = std::min(4, rows - r);
                float* out[4];
                for (int i = 0; i < tile; ++i) out[i] = w.y + size_t(place(s, at, kv, r + i)) * width;
                const float* weight = logits(kv) + r * STEP + (j - at.j0);
                if (tile == 1) values_rows<V, 1>(weight, row, count, s.dim, out);
                else if (tile == 2) values_rows<V, 2>(weight, row, count, s.dim, out);
                else if (tile == 3) values_rows<V, 3>(weight, row, count, s.dim, out);
                else values_rows<V, 4>(weight, row, count, s.dim, out);
            }
        }
}

using Step = void (*)(const Shape&, const float*, const Cache&, const Cache&, const Span&, const Work&);
template <int K, int V>
Step step_of(bool few) {
    return few ? step_few<K, V> : step_many<K, V>;
}
template <int K>
Step step_of(Type v, bool few) {
    return v == F32 ? step_of<K, F32>(few) : v == F16 ? step_of<K, F16>(few) : v == BF16 ? step_of<K, BF16>(few) : step_of<K, Q8_0>(few);
}
Step step_of(Type k, Type v, bool few) {
    return k == F32 ? step_of<F32>(v, few) : k == F16 ? step_of<F16>(v, few) : k == BF16 ? step_of<BF16>(v, few) : step_of<Q8_0>(v, few);
}

size_t lines(size_t floats) { return (floats + 15) & ~size_t(15); }

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

size_t scratch_bytes(const Shape& s) {
    const size_t rows = size_t(tokens_together(s)) * s.heads, width = padded(s.dim);
    return 4 * (2 * rows * width + 2 * lines(rows) + 2 * STEP * width + std::max(rows / s.kv_heads, size_t(s.kv_heads) * FEW) * STEP);
}

AVX512 void attend(const Shape& s, const float* q, const Cache& k, const Cache& v, float* y, void* scratch, int first_kv, int count_kv) {
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);  // flush to zero, denormals are zero: weights fade into the subnormals, which are slow
    const int together = tokens_together(s), width = padded(s.dim), group = s.heads / s.kv_heads;
    const size_t rows = size_t(together) * s.heads;
    Work w;
    w.y = static_cast<float*>(scratch);
    w.q = w.y + rows * width;
    w.sum = w.q + rows * width;
    w.exponent = reinterpret_cast<int*>(w.sum + lines(rows));
    w.keys = w.sum + 2 * lines(rows);
    w.values = w.keys + STEP * width;
    w.s = w.values + STEP * width;

    for (int t = 0; t < s.m; t += together) {
        const int tokens = std::min(together, s.m - t), position = s.n - s.m + t;  // of the first token
        const bool few = tokens * group <= FEW;
        const Step run = step_of(k.type, v.type, few);
        const auto each_row = [&](auto&& f) {
            for (int i = 0; i < tokens; ++i)
                for (int h = first_kv * group; h < (first_kv + count_kv) * group; ++h) f(size_t(i) * s.heads + h);
        };
        each_row([&](size_t r) __attribute__((target("avx512f"))) {
            w.sum[r] = 0.f;
            w.exponent[r] = NOTHING;
            const float* in = q + (size_t(t) * s.heads + r) * s.dim;
            for (int c = 0; c < width; c += 16) {
                _mm512_store_ps(w.y + r * width + c, _mm512_setzero_ps());
                if (few) _mm512_store_ps(w.q + r * width + c, _mm512_maskz_loadu_ps(first(s.dim - c), in + c));
            }
        });
        const int end = position + tokens;
        for (int j = s.window ? std::max(0, position - s.window + 1) : 0; j < end; j += STEP) {
            const int count = std::min(STEP, end - j);
            // A token sees some of these positions if its own is not before them and its window reaches them.
            const int t0 = std::max(0, j - position), t1 = s.window ? std::min(tokens, j + count - 1 + s.window - position) : tokens;
            run(s, q, k, v, {t, j, count, t0, t1, first_kv, count_kv}, w);
        }
        each_row([&](size_t r) __attribute__((target("avx512f"))) {
            const __m512 total = _mm512_set1_ps(w.sum[r]);
            float* out = y + (size_t(t) * s.heads + r) * s.dim;
            for (int c = 0; c < s.dim; c += 16)
                _mm512_mask_storeu_ps(out + c, first(s.dim - c), _mm512_div_ps(_mm512_load_ps(w.y + r * width + c), total));
        });
    }
    _mm_setcsr(csr);
}

}  // namespace kv_attention_avx512
