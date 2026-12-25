// For a head of the cache and a few tokens at a time:
//
//   1. the logits of all positions: dot products of up to 4 queries with 4 to 16 keys at a time;
//   2. for each query its bias profile over the distance, bias(d) = sum over j of r[j] table[j][d], added to the logits; their
//      maximum; the exponentials relative to it, and their sum;
//   3. weights times values, up to 6 queries at a time.
//
// The sink joins at the end, then the gate. Up to 8 queries read the cache as it is; for more, 32 positions at a time are converted
// to float32 once for all of them.
#include "relative_attention.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE AVX512 __attribute__((always_inline)) inline

namespace relative_attention {
namespace {

constexpr int STEP = 32;    // positions taken together
constexpr int FEW = 8;      // up to this many queries read the cache itself
constexpr int NEAR = 16;    // positions of all heads that are read before the next ones then
constexpr int AHEAD = 16;   // and how far ahead they are fetched
constexpr int TOGETHER = 32;             // tokens, at most,
constexpr size_t LOGITS = size_t(1) << 18;  // and as few as keep their logits within about this many
constexpr float CLIP_EPS = 1e-6f;

INLINE __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : n <= 0 ? __mmask16(0) : __mmask16((1u << n) - 1); }
int padded(int n) { return (n + 15) & ~15; }

// ---- The cache ----

struct Row {
    const void* p;
    const uint16_t* scales;
};

// Channels c .. c + 15 of a row; those outside `mask` are not read.
template <int T>
INLINE __m512 load(const Row& r, int c, __mmask16 mask) {
    if (T == F32) return _mm512_maskz_loadu_ps(mask, static_cast<const float*>(r.p) + c);
    if (T == Q8_0) {
        const __m512 d = _mm512_cvtph_ps(_mm256_set1_epi16(short(r.scales[c / 32])));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const int8_t*>(r.p) + c));
        return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), d);
    }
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
    char* p;
    uint16_t* scales;
    size_t stride, scale_stride;  // bytes and scales from one row to the next
    int bytes, cap;               // of a row; rows
    size_t row_of(int position) const { return size_t(position < cap ? position : position % cap); }
    Row row(int position) const {
        const size_t j = row_of(position);
        return {p + j * stride, scales ? scales + j * scale_stride : nullptr};
    }
    // The hardware does not follow rows that are this far apart.
    void prefetch(int position, int end) const {
        if (position >= end) return;
        const Row r = row(position);
        for (int b = 0; b < bytes; b += 64) _mm_prefetch(static_cast<const char*>(r.p) + b, _MM_HINT_T1);
        if (scales) _mm_prefetch(reinterpret_cast<const char*>(r.scales), _MM_HINT_T1);
    }
};
Head head_of(const Cache& c, const Shape& s, int kv) {
    Head h;
    h.cap = s.cap;
    h.bytes = s.dim * (c.type == F32 ? 4 : c.type == Q8_0 ? 1 : 2);
    h.stride = size_t(s.kv_heads) * h.bytes;
    h.p = static_cast<char*>(c.data) + size_t(kv) * h.bytes;
    h.scale_stride = size_t(s.kv_heads) * (s.dim / 32);
    h.scales = c.type == Q8_0 ? c.scales + size_t(kv) * (s.dim / 32) : nullptr;
    return h;
}

template <int T>
AVX512 void decoded(const Head& h, int position, int count, int end, int dim, float* out) {
    for (int j = 0; j < count; ++j) {
        h.prefetch(position + j + STEP, end);
        const Row r = h.row(position + j);
        for (int c = 0; c < dim; c += 16) _mm512_store_ps(out + j * padded(dim) + c, load<T>(r, c, first(dim - c)));
    }
}

// Whether to go from the last vector to the first. A load waits for an earlier store whose address has the same lower 12 bits: if y lies
// a little behind x by these bits, going forward every load would wait for the store just before it.
inline bool backwards(const float* x, const float* y) {
    const size_t behind = (reinterpret_cast<uintptr_t>(y) - reinterpret_cast<uintptr_t>(x)) & 4095;
    return behind > 0 && behind < 2048;
}

// x [dim] times f as a row of the cache.
AVX512 void encode(const Cache& c, const Head& h, int position, const float* x, float f, int dim) {
    const size_t j = h.row_of(position);
    char* p = h.p + j * h.stride;
    const __m512 by = _mm512_set1_ps(f), sign = _mm512_set1_ps(-0.f);
    if (c.type == Q8_0) {
        for (int b = 0; b < dim; b += 32) {
            const __m512 y[2] = {_mm512_mul_ps(_mm512_loadu_ps(x + b), by), _mm512_mul_ps(_mm512_loadu_ps(x + b + 16), by)};
            const float d = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(y[0]), _mm512_abs_ps(y[1]))) / 127.f;
            const __m512 inverse = _mm512_set1_ps(d < 0x1p-126f ? 0.f : 1.f / d);
            for (int i = 0; i < 2; ++i) {  // halves away from zero: add the largest number below one half, then cut
                const __m512 v = _mm512_mul_ps(y[i], inverse);
                const __m512 half = _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_castps_si512(sign), _mm512_castps_si512(v), _mm512_castps_si512(_mm512_set1_ps(0x1.fffffep-2f)), 0xea));
                const __m512i code = _mm512_cvttps_epi32(_mm512_add_ps(v, half));
                const __m512i most = _mm512_set1_epi32(127);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(p + b + 16 * i), _mm512_cvtepi32_epi8(_mm512_max_epi32(_mm512_min_epi32(code, most), _mm512_sub_epi32(_mm512_setzero_si512(), most))));
            }
            h.scales[j * h.scale_stride + b / 32] = uint16_t(_mm256_extract_epi16(_mm512_cvtps_ph(_mm512_set1_ps(d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0));
        }
        return;
    }
    const bool back = c.type == F32 && backwards(x, reinterpret_cast<const float*>(p));
    for (int e = 0; e < dim; e += 16) {
        const int i = back ? padded(dim) - 16 - e : e;
        const __mmask16 mask = first(dim - i);
        const __m512 y = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, x + i), by);
        if (c.type == F32) {
            _mm512_mask_storeu_ps(reinterpret_cast<float*>(p) + i, mask, y);
            continue;
        }
        __m512i bits;
        if (c.type == F16) {
            bits = _mm512_cvtepu16_epi32(_mm512_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        } else {  // to the nearest, halves to even
            const __m512i u = _mm512_castps_si512(y), odd = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
            bits = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff))), 16);
        }
        _mm512_mask_cvtepi32_storeu_epi16(reinterpret_cast<uint16_t*>(p) + i, mask, bits);
    }
}

// ---- Vectors ----

// e^x for x <= 88, 0 where it is below float32's smallest normal number.
INLINE __m512 exponential(__m512 x) {
    const __mmask16 some = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.3f), _CMP_GE_OQ);
    x = _mm512_maskz_mov_ps(some, x);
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

// The sum of (x[i] by[i])^2; by may be null.
AVX512 float squares(const float* x, const float* by, int n) {
    __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int i = 0; i < n; i += 16) {
        __m512 v = _mm512_maskz_loadu_ps(first(n - i), x + i);
        if (by) v = _mm512_mul_ps(v, _mm512_maskz_loadu_ps(first(n - i), by + i));
        a[i / 16 % 4] = _mm512_fmadd_ps(v, v, a[i / 16 % 4]);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
}
// y = x by f
AVX512 void scaled(const float* x, const float* by, float f, int n, float* y) {
    const __m512 all = _mm512_set1_ps(f);
    const bool back = backwards(x, y);
    for (int j = 0; j < n; j += 16) {
        const int i = back ? padded(n) - 16 - j : j;
        const __mmask16 mask = first(n - i);
        const __m512 v = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, x + i), _mm512_maskz_loadu_ps(mask, by + i));
        _mm512_mask_storeu_ps(y + i, mask, _mm512_mul_ps(v, all));
    }
}
AVX512 void sigmoid(const float* x, int n, float* y) {
    const __m512 one = _mm512_set1_ps(1.f);
    const bool back = backwards(x, y);
    for (int j = 0; j < n; j += 16) {
        const int i = back ? padded(n) - 16 - j : j;
        const __mmask16 mask = first(n - i);
        const __m512 v = _mm512_max_ps(_mm512_maskz_loadu_ps(mask, x + i), _mm512_set1_ps(-88.f));  // e^-x stays finite
        _mm512_mask_storeu_ps(y + i, mask, _mm512_div_ps(one, _mm512_add_ps(one, exponential(_mm512_sub_ps(_mm512_setzero_ps(), v)))));
    }
}
float clip(float length2, float most) { return std::min(1.f, most / (std::sqrt(length2) + CLIP_EPS)); }

// ---- 1. Logits ----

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

// s[r][j] = q[r] . key j for R <= 4 queries, which are padded to whole vectors.
template <int T, int R>
AVX512 void dots(const float* const* q, const Row* keys, int count, int dim, float* s, size_t stride) {
    constexpr int K = R == 1 ? 16 : R == 2 ? 8 : 4;
    for (int g = 0; g < count; g += K) {
        const int have = std::min(K, count - g);
        __m512 a[16];
#pragma GCC unroll 16
        for (int i = 0; i < 16; ++i) a[i] = _mm512_setzero_ps();
        for (int c = 0; c < dim; c += 16) {
            const __mmask16 mask = first(dim - c);
            __m512 x[R];
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r) x[r] = _mm512_load_ps(q[r] + c);
#pragma GCC unroll 16
            for (int i = 0; i < K; ++i) {
                const __m512 key = load<T>(keys[g + std::min(i, have - 1)], c, mask);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) a[r * K + i] = _mm512_fmadd_ps(key, x[r], a[r * K + i]);
            }
        }
        alignas(64) float t[16];
        _mm512_store_ps(t, sums(a));
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < have; ++i) s[r * stride + g + i] = t[r * K + i];
    }
}

// ---- 2. Weights ----

// bias[d] = sum over j of r[j] table[j][d], d < count
AVX512 void profile(const float* r, const float* table, int rel, int extent, int count, float* bias) {
    for (int d = 0; d < count; d += 64) {
        __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        __mmask16 mask[4];
        for (int i = 0; i < 4; ++i) mask[i] = first(count - d - 16 * i);
        for (int j = 0; j < rel; ++j) {
            const __m512 x = _mm512_set1_ps(r[j]);
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) a[i] = _mm512_fmadd_ps(x, _mm512_maskz_loadu_ps(mask[i], table + size_t(j) * extent + d + 16 * i), a[i]);
        }
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) _mm512_mask_storeu_ps(bias + d + 16 * i, mask[i], a[i]);
    }
}

// Dot products s [n] with the keys up to the token's own, the last -> weights relative to the largest logit, *most. Returns their sum.
AVX512 float weights(float* s, int n, float scale, const float* bias, int near, float* most) {
    const __m512 by = _mm512_set1_ps(scale);
    const __m512i backwards = _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512 top = _mm512_set1_ps(-INFINITY);
    int d = 0;  // the distance
    for (; d + 16 <= near; d += 16) {
        float* p = s + n - 16 - d;
        const __m512 x = _mm512_fmadd_ps(_mm512_loadu_ps(p), by, _mm512_permutexvar_ps(backwards, _mm512_loadu_ps(bias + d)));
        _mm512_storeu_ps(p, x);
        top = _mm512_max_ps(top, x);
    }
    float largest = _mm512_reduce_max_ps(top);
    for (; d < near; ++d) {
        float& x = s[n - 1 - d];
        x = std::fma(x, scale, bias[d]);
        largest = std::max(largest, x);
    }
    top = _mm512_set1_ps(largest);
    for (int j = 0; j < n - near; j += 16) {
        const __mmask16 mask = first(n - near - j);
        const __m512 x = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, s + j), by);
        _mm512_mask_storeu_ps(s + j, mask, x);
        top = _mm512_mask_max_ps(top, mask, top, x);
    }
    *most = _mm512_reduce_max_ps(top);
    top = _mm512_set1_ps(*most);
    __m512 sum = _mm512_setzero_ps();
    for (int j = 0; j < n; j += 1024) {  // in parts: over a long text that rounds less
        __m512 part = _mm512_setzero_ps();
        for (int i = j; i < std::min(n, j + 1024); i += 16) {
            const __mmask16 mask = first(n - i);
            const __m512 w = _mm512_maskz_mov_ps(mask, exponential(_mm512_sub_ps(_mm512_maskz_loadu_ps(mask, s + i), top)));
            _mm512_mask_storeu_ps(s + i, mask, w);
            part = _mm512_add_ps(part, w);
        }
        sum = _mm512_add_ps(sum, part);
    }
    return _mm512_reduce_add_ps(sum);
}

// ---- 3. Weights times values ----

// y[r][0 .. 16 V) += sum over j of w[r][j] * value j, for R queries.
template <int T, int R, int V>
AVX512 void values_tile(const float* w, size_t stride, const Row* values, int c, int count, int dim, float* const* y) {
    __m512 a[R][V];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) a[r][i] = _mm512_setzero_ps();  // y is added at the end: over a long text that rounds less
    const __mmask16 last = first(dim - c - 16 * (V - 1));
    for (int j = 0; j < count; ++j) {
        __m512 v[V];
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) v[i] = load<T>(values[j], c + 16 * i, i == V - 1 ? last : __mmask16(0xffff));
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m512 x = _mm512_set1_ps(w[r * stride + j]);
#pragma GCC unroll 4
            for (int i = 0; i < V; ++i) a[r][i] = _mm512_fmadd_ps(x, v[i], a[r][i]);
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) _mm512_store_ps(y[r] + c + 16 * i, _mm512_add_ps(_mm512_load_ps(y[r] + c + 16 * i), a[r][i]));
}
template <int T, int R>
AVX512 void add_values(const float* w, size_t stride, const Row* values, int count, int dim, float* const* y) {
    int c = 0;
    for (; c + 48 < dim; c += 64) values_tile<T, R, 4>(w, stride, values, c, count, dim, y);
    if (dim - c > 32) values_tile<T, R, 3>(w, stride, values, c, count, dim, y);
    else if (dim - c > 16) values_tile<T, R, 2>(w, stride, values, c, count, dim, y);
    else if (dim - c > 0) values_tile<T, R, 1>(w, stride, values, c, count, dim, y);
}

// ---- All of them ----

// The heads of the cache first .. first + count - 1, taken together. What belongs to query i of head h is at (h - first) * queries + i.
struct Span {
    int first, count, queries;
};
struct Work {
    float* logits;  // [head][query][padded positions]
    float* q;       // [head][query][padded dim]
    float* sums;    // the same
    float* bias;    // [extent]
    float* rows;    // [STEP][padded dim]
};

int tokens_together(const Shape& s, const Scores& a) {
    const size_t seen = size_t(a.window ? std::min(a.window, s.n) : s.n);
    return int(std::max<size_t>(1, std::min<size_t>({size_t(s.m), size_t(TOGETHER), LOGITS / (seen * (s.heads / s.kv_heads))})));
}
size_t positions_together(const Shape& s, const Scores& a) {
    return size_t(padded(std::min(s.n, a.window ? a.window + tokens_together(s, a) - 1 : s.n)));
}
// For a few queries reading the cache takes most of the time: all heads of 16 positions are read before the next 16, so that the reads
// follow each other in memory.
bool is_few(int queries) { return queries <= FEW; }

template <int T>
void all_logits(const Cache& cache, const Shape& s, const Span& at, int begin, int end, const Work& w, size_t stride) {
    const int width = padded(s.dim), step = is_few(at.queries) ? NEAR : STEP;
    for (int j = begin; j < end; j += step)
        for (int kv = 0; kv < at.count; ++kv) {
            const Head h = head_of(cache, s, at.first + kv);
            const int count = std::min(step, end - j);
            Row row[STEP];
            if (is_few(at.queries)) {
                for (int i = 0; i < count; ++i) row[i] = h.row(j + i), h.prefetch(j + i + AHEAD, end);
            } else {
                decoded<T>(h, j, count, end, s.dim, w.rows);
                for (int i = 0; i < count; ++i) row[i] = {w.rows + i * width, nullptr};
            }
            for (int r = 0; r < at.queries; r += 4) {
                const float* q[4];
                const int tile = std::min(4, at.queries - r), first_query = kv * at.queries + r;
                for (int i = 0; i < tile; ++i) q[i] = w.q + size_t(first_query + i) * width;
                float* out = w.logits + first_query * stride + (j - begin);
                if (is_few(at.queries)) {
                    if (tile == 1) dots<T, 1>(q, row, count, s.dim, out, stride);
                    else if (tile == 2) dots<T, 2>(q, row, count, s.dim, out, stride);
                    else if (tile == 3) dots<T, 3>(q, row, count, s.dim, out, stride);
                    else dots<T, 4>(q, row, count, s.dim, out, stride);
                } else {
                    if (tile == 1) dots<F32, 1>(q, row, count, width, out, stride);
                    else if (tile == 2) dots<F32, 2>(q, row, count, width, out, stride);
                    else if (tile == 3) dots<F32, 3>(q, row, count, width, out, stride);
                    else dots<F32, 4>(q, row, count, width, out, stride);
                }
            }
        }
}

template <int T>
void all_values(const Cache& cache, const Shape& s, const Span& at, int begin, int end, const Work& w, size_t stride) {
    const int width = padded(s.dim), step = is_few(at.queries) ? NEAR : STEP, most = is_few(at.queries) ? 4 : 6;
    for (int j = begin; j < end; j += step)
        for (int kv = 0; kv < at.count; ++kv) {
            const Head h = head_of(cache, s, at.first + kv);
            const int count = std::min(step, end - j);
            Row row[STEP];
            if (is_few(at.queries)) {
                for (int i = 0; i < count; ++i) row[i] = h.row(j + i), h.prefetch(j + i + AHEAD, end);
            } else {
                decoded<T>(h, j, count, end, s.dim, w.rows);
                for (int i = 0; i < count; ++i) row[i] = {w.rows + i * width, nullptr};
            }
            for (int r = 0; r < at.queries; r += most) {
                float* y[6];
                const int tile = std::min(most, at.queries - r), first_query = kv * at.queries + r;
                for (int i = 0; i < tile; ++i) y[i] = w.sums + size_t(first_query + i) * width;
                const float* in = w.logits + first_query * stride + (j - begin);
                if (is_few(at.queries)) {
                    if (tile == 1) add_values<T, 1>(in, stride, row, count, s.dim, y);
                    else if (tile == 2) add_values<T, 2>(in, stride, row, count, s.dim, y);
                    else if (tile == 3) add_values<T, 3>(in, stride, row, count, s.dim, y);
                    else add_values<T, 4>(in, stride, row, count, s.dim, y);
                } else {
                    if (tile == 1) add_values<F32, 1>(in, stride, row, count, width, y);
                    else if (tile == 2) add_values<F32, 2>(in, stride, row, count, width, y);
                    else if (tile == 3) add_values<F32, 3>(in, stride, row, count, width, y);
                    else if (tile == 4) add_values<F32, 4>(in, stride, row, count, width, y);
                    else if (tile == 5) add_values<F32, 5>(in, stride, row, count, width, y);
                    else add_values<F32, 6>(in, stride, row, count, width, y);
                }
            }
        }
}

using Pass = void (*)(const Cache&, const Shape&, const Span&, int, int, const Work&, size_t);
Pass logits_pass(Type t) { return t == F32 ? all_logits<F32> : t == F16 ? all_logits<F16> : t == BF16 ? all_logits<BF16> : all_logits<Q8_0>; }
Pass values_pass(Type t) { return t == F32 ? all_values<F32> : t == F16 ? all_values<F16> : t == BF16 ? all_values<BF16> : all_values<Q8_0>; }

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void prepare(const Shape& s, const Prologue& a, const float* q, const float* r, const float* gate, const float* k_new, const float* v_new,
             float* q_out, float* r_out, float* gate_out, const Cache& k, const Cache& v, int first_kv, int count_kv) {
    const int group = s.heads / s.kv_heads;
    for (int t = 0; t < s.m; ++t) {
        const int position = s.n - s.m + t;
        for (int kv = first_kv; kv < first_kv + count_kv; ++kv) {
            const size_t at = (size_t(t) * s.kv_heads + kv) * s.dim;
            encode(k, head_of(k, s, kv), position, k_new + at, clip(squares(k_new + at, nullptr, s.dim), a.qk_max), s.dim);
            encode(v, head_of(v, s, kv), position, v_new + at, 1.f / std::sqrt(squares(v_new + at, nullptr, s.dim) / float(s.dim) + a.norm_eps), s.dim);
        }
        const float tau = 1.f + a.log_alpha * std::log(std::max(float(position + 1) / a.log_floor, 1.f));
        for (int h = first_kv * group; h < (first_kv + count_kv) * group; ++h) {
            const size_t out = size_t(t) * s.heads + h;
            const float *qs = a.q_scale + size_t(h) * s.dim, *rs = a.r_scale + size_t(h) * s.rel;
            scaled(q + out * s.dim, qs, clip(squares(q + out * s.dim, qs, s.dim), a.qk_max) * tau, s.dim, q_out + out * s.dim);
            scaled(r + out * s.rel, rs, clip(squares(r + out * s.rel, rs, s.rel), a.rel_max) * tau, s.rel, r_out + out * s.rel);
            sigmoid(gate + out * s.dim, s.dim, gate_out + out * s.dim);
        }
    }
}

size_t scratch_bytes(const Shape& s, const Scores& a) {
    const int queries = tokens_together(s, a) * (s.heads / s.kv_heads);
    const size_t rows = size_t(queries) * (is_few(queries) ? s.kv_heads : 1), width = size_t(padded(s.dim));
    return 4 * (rows * (positions_together(s, a) + 2 * width) + size_t(padded(a.extent)) + STEP * width);
}

AVX512 void attend(const Shape& s, const Scores& a, const float* q, const float* r, const float* sink, const float* gate, const Cache& k,
                   const Cache& v, float* y, void* scratch, int first_kv, int count_kv) {
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);  // flush to zero, denormals are zero: tiny weights times values are slow otherwise
    const int together = tokens_together(s, a), group = s.heads / s.kv_heads, width = padded(s.dim);
    const int most_heads = is_few(together * group) ? count_kv : 1;
    const size_t stride = positions_together(s, a), rows = size_t(most_heads) * together * group;
    Work w;
    w.logits = static_cast<float*>(scratch);
    w.q = w.logits + rows * stride;
    w.sums = w.q + rows * width;
    w.bias = w.sums + rows * width;
    w.rows = w.bias + padded(a.extent);
    const auto start = [&](int position) { return a.window ? std::max(0, position - a.window + 1) : 0; };
    for (int kv = first_kv; kv < first_kv + count_kv; kv += most_heads)
        for (int t = 0; t < s.m; t += together) {
            const int tokens = std::min(together, s.m - t), position = s.n - s.m + t;  // of the first token
            const Span at = {kv, most_heads, tokens * group};
            const int begin = start(position), end = position + tokens, all = at.count * at.queries;
            const auto output = [&](int i) {
                const int h = i / at.queries, j = i % at.queries;
                return size_t(t + j / group) * s.heads + (kv + h) * group + j % group;
            };
            for (int i = 0; i < all; ++i)
                for (int c = 0; c < width; c += 16) {
                    _mm512_store_ps(w.q + size_t(i) * width + c, _mm512_maskz_loadu_ps(first(s.dim - c), q + output(i) * s.dim + c));
                    _mm512_store_ps(w.sums + size_t(i) * width + c, _mm512_setzero_ps());
                }
            logits_pass(k.type)(k, s, at, begin, end, w, stride);
            for (int i = 0; i < all; ++i) {
                const int own = position + i % at.queries / group, from = start(own), near = std::min(a.extent, own + 1 - from);
                const size_t out = output(i);
                float *row = w.logits + i * stride, most;
                profile(r + out * s.rel, a.table, s.rel, a.extent, near, w.bias);
                const float sum = weights(row + (from - begin), own + 1 - from, a.scale, w.bias, near, &most);
                std::fill(row, row + (from - begin), 0.f);
                std::fill(row + (own + 1 - begin), row + (end - begin), 0.f);
                // The sink joins the sum of the weights. What the values' sum is to be multiplied by waits in the place of the query.
                const float top = std::max(most, sink[out]), e = std::exp(most - top);
                w.q[size_t(i) * width] = e / (sum * e + std::exp(sink[out] - top));
            }
            values_pass(v.type)(v, s, at, begin, end, w, stride);
            for (int i = 0; i < all; ++i) {
                const float* sums = w.sums + size_t(i) * width;
                const size_t out = output(i) * s.dim;
                const __m512 f = _mm512_set1_ps(w.q[size_t(i) * width]);
                for (int c = 0; c < s.dim; c += 16) {
                    const __mmask16 mask = first(s.dim - c);
                    _mm512_mask_storeu_ps(y + out + c, mask, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(sums + c), f), _mm512_maskz_loadu_ps(mask, gate + out + c)));
                }
            }
        }
    _mm_setcsr(csr);
}

}  // namespace relative_attention
