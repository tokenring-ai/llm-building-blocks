// The variance-normalised key/value cache (KVarN, kvarn_k4v2_g128) with AVX-512. Formulas, shapes and byte
// layout: ../../SPEC.md; interface: kvarn_cache.h.
//
// Copyright 2026 Huawei Technologies Switzerland AG
// Copyright contributors to the vLLM project
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// MODIFIED FILE. The record layout and the variance normalisation derive from KVarN
// (https://github.com/huawei-csl/KVarN at 7586257f, Apache-2.0). tr-infer rewrote them in Rust
// (crates/tr-kernels/src/kvarn.rs and kvarn/dense.rs at f79563350); encode and decode here are that code in
// C++, vectorised. encode multiplies by the reciprocals of the scales where tr-infer divides by the scales, which
// changes last bits; decode has tr-infer's bits. attend is new; see there.
#include "kvarn_cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

// Products and sums are only fused where this file says so: decode keeps tr-infer's bits.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#define AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,f16c,fma")))
#define INLINE AVX512 __attribute__((always_inline)) inline

namespace kvarn_cache_avx512 {
namespace {

constexpr int T = 128;  // positions of a tile
constexpr int ITERATIONS = 8;
constexpr int W = 16;  // float32 in a register

constexpr int padded(int n) { return n < W ? W : n; }
constexpr size_t key_bytes(int d) { return size_t(T) * d / 2 + 4 * d + 2 * T; }
constexpr size_t used_bytes(int d) { return key_bytes(d) + size_t(T) * d / 4 + 2 * d + 4 * T; }

INLINE __m512 load_half(const void* p) { return _mm512_cvtph_ps(_mm256_loadu_si256(static_cast<const __m256i*>(p))); }
INLINE __m256i to_half(__m512 x) { return _mm512_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }

// Up to 16 float16 numbers; the lanes from n on are 0.
INLINE __m512 load_halves(const void* p, int n) {
    if (n >= W) return load_half(p);
    alignas(32) uint16_t x[W] = {};
    std::memcpy(x, p, size_t(n) * 2);
    return load_half(x);
}
INLINE void store_halves(void* p, __m512 x, int n) {
    alignas(32) uint16_t h[W];
    _mm256_store_si256(reinterpret_cast<__m256i*>(h), to_half(x));
    std::memcpy(p, h, size_t(std::min(n, W)) * 2);
}
INLINE __mmask16 first(int n) { return n >= W ? __mmask16(0xffff) : n <= 0 ? __mmask16(0) : __mmask16((1u << n) - 1); }

// --- exponential and logarithm ---

// e^x for x <= 88; 0 below -87.
INLINE __m512 exponential(__m512 x) {
    const __mmask16 live = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.f), _CMP_GE_OQ);
    const __m512 i = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 0x08);
    __m512 r = _mm512_fnmadd_ps(i, _mm512_set1_ps(0.693145752f), x);
    r = _mm512_fnmadd_ps(i, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    for (const float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f})
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
    return _mm512_maskz_scalef_ps(live, _mm512_add_ps(p, _mm512_set1_ps(1.f)), i);
}

// The natural logarithm of normal positive numbers (Cephes' polynomial).
INLINE __m512 logarithm(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.f);
    const __m512 m = _mm512_getmant_ps(x, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_src);
    const __m512 e = _mm512_getexp_ps(_mm512_div_ps(x, m)), f = _mm512_sub_ps(m, one), z = _mm512_mul_ps(f, f);
    __m512 p = _mm512_set1_ps(7.0376836292e-2f);
    for (const float c : {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f,
                          2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f})
        p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(c));
    p = _mm512_mul_ps(_mm512_mul_ps(p, f), z);
    p = _mm512_fmadd_ps(e, _mm512_set1_ps(-2.12194440e-4f), p);
    p = _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z, p);
    return _mm512_fmadd_ps(e, _mm512_set1_ps(0.693359375f), _mm512_add_ps(f, p));
}

// --- the Hadamard transform ---

INLINE __m512 stage(__m512 v, __m512 other, __mmask16 minus) {
    return _mm512_mask_sub_ps(_mm512_add_ps(v, other), minus, other, v);
}
INLINE __m512 butterflies(__m512 x, int n) {  // the stages below distance 16
    x = stage(x, _mm512_permute_ps(x, 0xB1), 0xAAAA);
    x = stage(x, _mm512_permute_ps(x, 0x4E), 0xCCCC);
    if (n >= 8) x = stage(x, _mm512_shuffle_f32x4(x, x, 0xB1), 0xF0F0);
    if (n >= 16) x = stage(x, _mm512_shuffle_f32x4(x, x, 0x4E), 0xFF00);
    return x;
}

// The transform of v[0 .. n - 1] with a factor. v has room for 16 numbers.
AVX512 void transform(float* v, int n, float factor) {
    const __m512 f = _mm512_set1_ps(factor);
    if (n <= W) {
        _mm512_storeu_ps(v, _mm512_mul_ps(butterflies(_mm512_loadu_ps(v), n), f));
        return;
    }
    for (int i = 0; i < n; i += W) _mm512_storeu_ps(v + i, butterflies(_mm512_loadu_ps(v + i), W));
    for (int h = W; h < n; h *= 2) {
        const __m512 s = 2 * h == n ? f : _mm512_set1_ps(1.f);
        for (int g = 0; g < n; g += 2 * h)
            for (int i = g; i < g + h; i += W) {
                const __m512 a = _mm512_loadu_ps(v + i), b = _mm512_loadu_ps(v + i + h);
                _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_add_ps(a, b), s));
                _mm512_storeu_ps(v + i + h, _mm512_mul_ps(_mm512_sub_ps(a, b), s));
            }
    }
}

// 16 rows of 16 -> columns.
INLINE void transpose16(const float* in, size_t from, float* out, size_t to) {
    __m512 r[16], t[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm512_loadu_ps(in + i * from);
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int i = 0; i < 16; i += 4)
        for (int j = 0; j < 2; ++j) {
            const __m512d a = _mm512_castps_pd(t[i + j]), b = _mm512_castps_pd(t[i + j + 2]);
            r[i + 2 * j] = _mm512_castpd_ps(_mm512_unpacklo_pd(a, b));
            r[i + 2 * j + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(a, b));
        }
    for (int i = 0; i < 4; ++i) {
        const __m512 a = _mm512_shuffle_f32x4(r[i], r[i + 4], 0x88), b = _mm512_shuffle_f32x4(r[i], r[i + 4], 0xDD);
        const __m512 c = _mm512_shuffle_f32x4(r[i + 8], r[i + 12], 0x88), d = _mm512_shuffle_f32x4(r[i + 8], r[i + 12], 0xDD);
        _mm512_storeu_ps(out + i * to, _mm512_shuffle_f32x4(a, c, 0x88));
        _mm512_storeu_ps(out + (i + 4) * to, _mm512_shuffle_f32x4(b, d, 0x88));
        _mm512_storeu_ps(out + (i + 8) * to, _mm512_shuffle_f32x4(a, c, 0xDD));
        _mm512_storeu_ps(out + (i + 12) * to, _mm512_shuffle_f32x4(b, d, 0xDD));
    }
}
AVX512 void transpose(const float* in, int rows, int cols, float* out) {  // multiples of 16
    for (int i = 0; i < rows; i += W)
        for (int j = 0; j < cols; j += W) transpose16(in + size_t(i) * cols + j, cols, out + size_t(j) * rows + i, rows);
}

// --- encode ---

// A plane, keys or values of one head in one tile, is balanced along two axes in turns. The axis that is scaled
// first (the tokens for keys, the channels for values) is F here, the other one S. The plane is kept twice:
// `by_f` [F][S] and `by_s` [S][F], so that the sums of the deviations of S run down the rows of the one and those
// of F down the rows of the other. Sixteen sums run side by side, each in the order of a plain loop.
struct Plane {
    int nf, ns;                    // sizes of the axes
    int wf, ws;                    // padded to whole registers
    const float *by_f, *by_s;      // [nf][ws], [ns][wf]
    float* half_way;               // [nf][ws]: by_f with the scales of F taken out
    float *f, *s, *best_f, *best_s, *sd_f, *sd_s;
    float *inv_f, *inv_s;  // 1 / f, 1 / s
};

constexpr int STRIP = 8;  // registers side by side
constexpr int GUESS = 8;  // rows whose mean stands in for the mean of all
constexpr int BLOCK = 32;  // rows whose sums are finished before they are added up: the bytes need them this accurate

template <bool ByRow, int N>
INLINE void deviations_of(const float* x, size_t cols, int rows, const float* row_factor, const float* col_factor, float* keep,
                          float* sd) {
    const auto row_of = [&](int r) __attribute__((always_inline)) { return row_factor ? row_factor[r] : 1.f; };
    __m512 guess[N], sum[N], square[N], factor[N];
    for (int i = 0; i < N; ++i) {
        guess[i] = sum[i] = square[i] = _mm512_setzero_ps();
        factor[i] = col_factor ? _mm512_loadu_ps(col_factor + i * W) : _mm512_set1_ps(1.f);
    }
    const auto number = [&](int r, int i, __m512 rf, __m512& half) __attribute__((always_inline, target("avx512f"))) {
        const __m512 v = _mm512_loadu_ps(x + r * cols + i * W);
        half = _mm512_mul_ps(v, ByRow ? rf : factor[i]);
        return _mm512_mul_ps(half, ByRow ? factor[i] : rf);
    };
    __m512 half;
    const int some = std::min(rows, GUESS);
    for (int r = 0; r < some; ++r)
        for (int i = 0; i < N; ++i) guess[i] = _mm512_add_ps(guess[i], number(r, i, _mm512_set1_ps(row_of(r)), half));
    for (int i = 0; i < N; ++i) guess[i] = _mm512_mul_ps(guess[i], _mm512_set1_ps(1.f / some));
    for (int from = 0; from < rows; from += BLOCK) {
        __m512 s1[N], s2[N];
        for (int i = 0; i < N; ++i) s1[i] = s2[i] = _mm512_setzero_ps();
        for (int r = from; r < std::min(rows, from + BLOCK); ++r) {
            const __m512 rf = _mm512_set1_ps(row_of(r));
            for (int i = 0; i < N; ++i) {
                const __m512 e = _mm512_sub_ps(number(r, i, rf, half), guess[i]);
                if (keep) _mm512_storeu_ps(keep + r * cols + i * W, half);
                s1[i] = _mm512_add_ps(s1[i], e);
                s2[i] = _mm512_fmadd_ps(e, e, s2[i]);
            }
        }
        for (int i = 0; i < N; ++i) {
            sum[i] = _mm512_add_ps(sum[i], s1[i]);
            square[i] = _mm512_add_ps(square[i], s2[i]);
        }
    }
    for (int i = 0; i < N; ++i) {
        const __m512 off = _mm512_mul_ps(_mm512_mul_ps(sum[i], sum[i]), _mm512_set1_ps(1.f / rows));
        const __m512 left = _mm512_max_ps(_mm512_sub_ps(square[i], off), _mm512_setzero_ps());
        _mm512_storeu_ps(sd + i * W, _mm512_sqrt_ps(_mm512_mul_ps(left, _mm512_set1_ps(1.f / (rows - 1)))));
    }
}

// The deviation of each column of x [rows][cols], every number first multiplied by its row's and its column's
// factors (null: none), the row's first if `ByRow`. `keep` takes the numbers after the first of the two.
// The sums are of the distances from a guess of the mean, the mean of the first rows; it is at most
// sqrt(rows / 8) deviations off, so little cancels when it is put right at the end.
template <bool ByRow>
AVX512 void deviations(const float* x, int rows, int cols, const float* row_factor, const float* col_factor, float* keep, float* sd) {
    int c = 0;
    const auto at = [&](const float* p) { return p ? p + c : nullptr; };
    for (; c + STRIP * W <= cols; c += STRIP * W)
        deviations_of<ByRow, STRIP>(x + c, cols, rows, row_factor, at(col_factor), keep ? keep + c : nullptr, sd + c);
    for (; c < cols; c += W) deviations_of<ByRow, 1>(x + c, cols, rows, row_factor, at(col_factor), keep ? keep + c : nullptr, sd + c);
}

float spread(const float* sd, int n) {
    float low = INFINITY, high = 0.f;
    for (int i = 0; i < n; ++i) {
        low = std::min(low, sd[i]);
        high = std::max(high, sd[i]);
    }
    return high / std::max(low, 1e-8f);
}

AVX512 void update(float* scale, float* inverse, const float* sd, int n) {
    for (int i = 0; i < n; i += W) {
        const __m512 d = _mm512_min_ps(_mm512_max_ps(_mm512_loadu_ps(sd + i), _mm512_set1_ps(1e-3f)), _mm512_set1_ps(1e3f));
        const __m512 l = _mm512_add_ps(logarithm(_mm512_loadu_ps(scale + i)), logarithm(d));
        const __m512 s = exponential(_mm512_min_ps(_mm512_max_ps(l, _mm512_set1_ps(-0.3f)), _mm512_set1_ps(10.f)));
        _mm512_storeu_ps(scale + i, s);
        _mm512_storeu_ps(inverse + i, _mm512_div_ps(_mm512_set1_ps(1.f), s));
    }
}

void balance(const Plane& p) {
    std::fill(p.f, p.f + p.wf, 1.f);
    std::fill(p.s, p.s + p.ws, 1.f);
    std::fill(p.inv_f, p.inv_f + p.wf, 1.f);
    std::fill(p.inv_s, p.inv_s + p.ws, 1.f);
    const auto keep = [&] {
        std::copy(p.f, p.f + p.wf, p.best_f);
        std::copy(p.s, p.s + p.ws, p.best_s);
    };
    keep();
    deviations<false>(p.by_s, p.ns, p.wf, nullptr, nullptr, nullptr, p.sd_f);
    deviations<true>(p.by_f, p.nf, p.ws, nullptr, nullptr, nullptr, p.sd_s);
    float best = spread(p.sd_f, p.nf) + spread(p.sd_s, p.ns);
    for (int i = 0; i < ITERATIONS; ++i) {
        update(p.f, p.inv_f, p.sd_f, p.wf);
        deviations<true>(p.by_f, p.nf, p.ws, p.inv_f, p.inv_s, p.half_way, p.sd_s);
        update(p.s, p.inv_s, p.sd_s, p.ws);
        deviations<false>(p.by_s, p.ns, p.wf, p.inv_s, p.inv_f, nullptr, p.sd_f);
        deviations<true>(p.half_way, p.nf, p.ws, nullptr, p.inv_s, nullptr, p.sd_s);
        const float score = spread(p.sd_f, p.nf) + spread(p.sd_s, p.ns);
        if (score <= best) {
            best = score;
            keep();
        }
    }
}

// Sixteen codes in 32-bit lanes -> 8 bytes (4 bits each) or 4 bytes (2 bits each).
template <int BITS>
INLINE void pack(__m512i codes, uint8_t* out, int bytes) {
    __m128i b = _mm512_cvtepi32_epi8(codes);
    b = _mm_maddubs_epi16(b, _mm_set1_epi16(short(1 | 1 << (8 + BITS))));  // pairs: a + b * 2^BITS
    if (BITS == 2) b = _mm_madd_epi16(b, _mm_set1_epi32(1 | 16 << 16));
    b = BITS == 4 ? _mm_cvtepi16_epi8(b) : _mm_cvtepi32_epi8(b);
    uint8_t all[16];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(all), b);
    std::memcpy(out, all, size_t(bytes));
}

// Codes, steps and lowest values of the lines, one for each number of S and running along F.
template <int BITS>
AVX512 void quantize(const Plane& p, uint8_t* codes, uint8_t* steps, uint8_t* lows) {
    constexpr int TOP = (1 << BITS) - 1;
    alignas(64) float low[MAX_DIM], step[MAX_DIM];
    for (int i = 0; i < p.wf; ++i) p.inv_f[i] = 1.f / p.best_f[i];
    for (int i = 0; i < p.ws; ++i) p.inv_s[i] = 1.f / p.best_s[i];
    for (int c = 0; c < p.ws; c += W) {
        __m512 lo = _mm512_set1_ps(INFINITY), hi = _mm512_set1_ps(-INFINITY);
        const __m512 s = _mm512_loadu_ps(p.best_s + c), inverse = _mm512_loadu_ps(p.inv_s + c);
        for (int r = 0; r < p.nf; ++r) {
            const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p.by_f + size_t(r) * p.ws + c), _mm512_set1_ps(p.inv_f[r])), inverse);
            lo = _mm512_min_ps(lo, v);
            hi = _mm512_max_ps(hi, v);
        }
        const __m512 d = _mm512_max_ps(_mm512_div_ps(_mm512_sub_ps(hi, lo), _mm512_set1_ps(float(TOP))), _mm512_set1_ps(1e-10f));
        _mm512_store_ps(low + c, lo);
        _mm512_store_ps(step + c, d);
        store_halves(steps + 2 * c, _mm512_mul_ps(s, d), p.ns - c);
        store_halves(lows + 2 * c, _mm512_mul_ps(s, lo), p.ns - c);
    }
    const size_t line = size_t(p.nf) * BITS / 8;
    for (int r = 0; r < p.ns; ++r) {
        const __m512 inverse = _mm512_set1_ps(p.inv_s[r]), lo = _mm512_set1_ps(low[r]), d = _mm512_set1_ps(step[r]);
        for (int c = 0; c < p.nf; c += W) {
            const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p.by_s + size_t(r) * p.wf + c), _mm512_loadu_ps(p.inv_f + c)), inverse);
            __m512 q = _mm512_roundscale_ps(_mm512_div_ps(_mm512_sub_ps(v, lo), d), 0x08);  // halves to even
            q = _mm512_min_ps(_mm512_max_ps(q, _mm512_setzero_ps()), _mm512_set1_ps(float(TOP)));
            pack<BITS>(_mm512_maskz_cvtps_epi32(first(p.nf - c), q), codes + r * line + c * BITS / 8, std::min(p.nf - c, W) * BITS / 8);
        }
    }
}

// float16 rows -> rotated rows, rounded to float16 again, [T][padded(d)].
AVX512 void rotated_rows(const uint16_t* x, size_t stride, int d, float* out) {
    const int w = padded(d);
    const float norm = 1.f / std::sqrt(float(d));
    // KVarN multiplies by a matrix of float16 numbers, so the factor is rounded too.
    const float rounded = _cvtsh_ss(_cvtss_sh(norm, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m512 correction = _mm512_set1_ps(rounded / norm);
    for (int t = 0; t < T; ++t) {
        float* row = out + size_t(t) * w;
        for (int c = 0; c < d; c += W) _mm512_storeu_ps(row + c, load_halves(x + t * stride + c, d - c));
        transform(row, d, norm);
        for (int c = 0; c < w; c += W)
            _mm512_storeu_ps(row + c, _mm512_cvtph_ps(to_half(_mm512_mul_ps(_mm512_loadu_ps(row + c), correction))));
    }
}

float* take(float*& p, size_t n) {
    float* at = p;
    p += (n + W - 1) / W * W;
    return at;
}

AVX512 void store_scales(uint8_t* out, const float* scale, int n) {
    for (int c = 0; c < n; c += W) store_halves(out + 2 * c, _mm512_loadu_ps(scale + c), n - c);
}

// --- reading a record ---

// The parts of a record, to read or to write.
template <class Byte>
struct Parts {
    Byte *k_codes, *k_step, *k_low, *k_token, *v_codes, *v_channel, *v_step, *v_low;
    Parts(Byte* r, int d)
        : k_codes(r), k_step(r + size_t(T) * d / 2), k_low(k_step + 2 * d), k_token(k_low + 2 * d), v_codes(r + key_bytes(d)),
          v_channel(v_codes + size_t(T) * d / 4), v_step(v_channel + 2 * d), v_low(v_step + 2 * T) {}
};
using Record = Parts<const uint8_t>;

// Eight bytes hold the 4-bit codes of 16 tokens. Lane 2 i of the result has that of token i, lane 2 i + 1
// that of token 8 + i, as float32: the shuffle looks only at the lowest 4 bits.
INLINE __m512 codes4(const uint8_t* p) {
    int64_t b;
    std::memcpy(&b, p, 8);
    const __m512i shift = _mm512_setr_epi32(0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28);
    const __m512 number = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    return _mm512_permutexvar_ps(_mm512_srlv_epi32(_mm512_set1_epi64(b), shift), number);
}
INLINE __m512 in_order(__m512 x) {
    return _mm512_permutexvar_ps(_mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15), x);
}
// Four bytes (or fewer) hold the 2-bit codes of 16 channels, here in order.
INLINE __m512 codes2(const uint8_t* p, int bytes) {
    int32_t b = 0;
    if (bytes >= 4) std::memcpy(&b, p, 4);
    else std::memcpy(&b, p, size_t(bytes));
    const __m512i shift = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512 number = _mm512_setr_ps(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
    return _mm512_permutevar_ps(number, _mm512_srlv_epi32(_mm512_set1_epi32(b), shift));
}

float half_at(const uint8_t* p, int i) AVX512;
float half_at(const uint8_t* p, int i) {
    uint16_t h;
    std::memcpy(&h, p + 2 * i, 2);
    return _cvtsh_ss(h);
}

void store_row(float* out, const float* x, int d) { std::memcpy(out, x, size_t(d) * 4); }

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma");
}

size_t record_bytes(int d) {
    const size_t used = used_bytes(d);
    if (d < 256) return (used + 7) & ~size_t(7);
    size_t size = T;
    while (size < used) size *= 2;
    return size;
}

size_t encode_scratch_bytes(int d) { return (3 * size_t(T) * padded(d) + 4 * size_t(T + padded(d))) * 4; }
size_t decode_scratch_bytes(int d) { return 2 * size_t(T) * padded(d) * 4; }

AVX512 void encode(const uint16_t* k, const uint16_t* v, size_t stride, int d, uint8_t* record, void* scratch) {
    const int w = padded(d);
    for (const bool key : {true, false}) {
        float* at = static_cast<float*>(scratch);
        float *rows = take(at, size_t(T) * w), *cols = take(at, size_t(T) * w), *half_way = take(at, size_t(T) * w);
        rotated_rows(key ? k : v, stride, d, rows);
        transpose(rows, T, w, cols);
        const int nf = key ? T : d, ns = key ? d : T, wf = padded(nf), ws = padded(ns);
        Plane p = {};
        p.nf = nf, p.ns = ns, p.wf = wf, p.ws = ws;
        p.by_f = key ? rows : cols, p.by_s = key ? cols : rows, p.half_way = half_way;
        p.f = take(at, wf), p.best_f = take(at, wf), p.sd_f = take(at, wf), p.inv_f = take(at, wf);
        p.s = take(at, ws), p.best_s = take(at, ws), p.sd_s = take(at, ws), p.inv_s = take(at, ws);
        balance(p);
        const Parts<uint8_t> r(record, d);
        if (key) {
            quantize<4>(p, r.k_codes, r.k_step, r.k_low);
            store_scales(r.k_token, p.best_f, T);
        } else {
            quantize<2>(p, r.v_codes, r.v_step, r.v_low);
            store_scales(r.v_channel, p.best_f, d);
        }
    }
    std::memset(record + used_bytes(d), 0, record_bytes(d) - used_bytes(d));
}

AVX512 void decode(const uint8_t* record, int d, float* k, float* v, size_t stride, void* scratch) {
    const int w = padded(d);
    const Record r(record, d);
    const float norm = 1.f / std::sqrt(float(d));
    float *cols = static_cast<float*>(scratch), *rows = cols + size_t(T) * w;
    // The keys' codes lie channel by channel.
    for (int c = 0; c < w; ++c) {
        if (c >= d) {
            std::memset(cols + size_t(c) * T, 0, T * 4);
            continue;
        }
        const __m512 step = _mm512_set1_ps(half_at(r.k_step, c)), low = _mm512_set1_ps(half_at(r.k_low, c));
        for (int t = 0; t < T; t += W) {
            const __m512 x = _mm512_add_ps(_mm512_mul_ps(codes4(r.k_codes + (size_t(c) * T + t) / 2), step), low);
            _mm512_storeu_ps(cols + size_t(c) * T + t, _mm512_mul_ps(in_order(x), load_half(r.k_token + 2 * t)));
        }
    }
    transpose(cols, w, T, rows);
    for (int t = 0; t < T; ++t) {
        transform(rows + size_t(t) * w, d, norm);
        store_row(k + t * stride, rows + size_t(t) * w, d);
    }
    alignas(64) float row[MAX_DIM];
    for (int t = 0; t < T; ++t) {
        const __m512 step = _mm512_set1_ps(half_at(r.v_step, t)), low = _mm512_set1_ps(half_at(r.v_low, t));
        for (int c = 0; c < d; c += W) {
            const __m512 q = codes2(r.v_codes + (size_t(t) * d + c) / 4, (d - c) / 4);
            _mm512_store_ps(row + c, _mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(q, step), low), load_halves(r.v_channel + 2 * c, d - c)));
        }
        transform(row, d, norm);
        store_row(v + t * stride, row, d);
    }
}

// --- attention ---
//
// tr-infer's host attends row by row: it decodes a key, rotates it back, multiplies it with the query, and does
// the same for every query again. Its CUDA kernels rotate the query instead and take the sums straight from the
// record. This does the latter, for up to eight queries at a time, a tile at a time:
//
//   logits:  token[t] * (sum over c of q[c] low[c]  +  sum over c of (q[c] step[c]) code[c][t])
//   values:  channel[c] * (sum over t of w[t] low[t]  +  sum over t of (w[t] step[t]) code[t][c])
//
// so that a code is only ever multiplied once for a query. Sums are finished for 32 positions, then for a
// tile, before they are added to the rest: flat weights over a long cache need that.
namespace {

constexpr int TOGETHER = 8;  // queries
constexpr int PART = 32;     // positions whose weighted values are summed before they are added to the rest
constexpr int TOKENS = 32;   // tokens of one tile whose queries go over the cache together

struct Block {              // up to TOGETHER queries over some positions of one tile
    const float* q[TOGETHER];   // rotated for a sealed tile
    float* y[TOGETHER];
    int from[TOGETHER], to[TOGETHER];  // what each sees of the tile
    int lo, hi;                        // what any of them sees
};

template <int N>
AVX512 void sealed_logits(const Block& b, const Record& r, int d, float scale, float (*out)[T]) {
    alignas(64) float a[TOGETHER][MAX_DIM], base[TOGETHER];
    for (int i = 0; i < N; ++i) {
        __m512 z = _mm512_setzero_ps();
        for (int c = 0; c < d; c += W) {
            const __m512 q = _mm512_loadu_ps(b.q[i] + c);
            _mm512_store_ps(a[i] + c, _mm512_mul_ps(q, load_halves(r.k_step + 2 * c, d - c)));
            z = _mm512_fmadd_ps(q, load_halves(r.k_low + 2 * c, d - c), z);
        }
        base[i] = _mm512_reduce_add_ps(z);
    }
    for (int t = b.lo & -32; t < b.hi; t += 32) {
        __m512 s0[N], s1[N];
        for (int i = 0; i < N; ++i) s0[i] = s1[i] = _mm512_setzero_ps();
        const uint8_t* codes = r.k_codes + t / 2;
        for (int c = 0; c < d; ++c, codes += T / 2) {
            const __m512 c0 = codes4(codes), c1 = codes4(codes + 8);
            for (int i = 0; i < N; ++i) {
                const __m512 f = _mm512_set1_ps(a[i][c]);
                s0[i] = _mm512_fmadd_ps(f, c0, s0[i]);
                s1[i] = _mm512_fmadd_ps(f, c1, s1[i]);
            }
        }
        const __m512 f = _mm512_set1_ps(scale), t0 = _mm512_mul_ps(load_half(r.k_token + 2 * t), f),
                     t1 = _mm512_mul_ps(load_half(r.k_token + 2 * t + 32), f);
        for (int i = 0; i < N; ++i) {
            _mm512_store_ps(out[i] + t, _mm512_mul_ps(_mm512_add_ps(in_order(s0[i]), _mm512_set1_ps(base[i])), t0));
            _mm512_store_ps(out[i] + t + W, _mm512_mul_ps(_mm512_add_ps(in_order(s1[i]), _mm512_set1_ps(base[i])), t1));
        }
    }
}

template <int N>
AVX512 void sealed_values(const Block& b, const Record& r, int d, const float (*w)[T]) {
    alignas(64) float f[TOGETHER][T];
    __m512 base[N];
    for (int i = 0; i < N; ++i) {
        __m512 z = _mm512_setzero_ps();
        for (int t = b.lo & -W; t < b.hi; t += W) {
            const __mmask16 seen = first(b.hi - t) & ~first(b.lo - t);
            const __m512 x = _mm512_maskz_loadu_ps(seen, w[i] + t);
            _mm512_store_ps(f[i] + t, _mm512_maskz_mul_ps(seen, x, load_half(r.v_step + 2 * t)));
            z = _mm512_mask3_fmadd_ps(x, load_half(r.v_low + 2 * t), z, seen);
        }
        base[i] = _mm512_set1_ps(_mm512_reduce_add_ps(z));
    }
    const int regs = d >= 32 ? 2 : 1;
    for (int c = 0; c < d; c += regs * W) {
        alignas(64) __m512 all0[N], all1[N];
        for (int i = 0; i < N; ++i) all0[i] = all1[i] = base[i];
        const uint8_t* codes = r.v_codes + (size_t(b.lo) * d + c) / 4;
        for (int from = b.lo; from < b.hi; from += PART) {
            __m512 s0[N], s1[N];
            for (int i = 0; i < N; ++i) s0[i] = s1[i] = _mm512_setzero_ps();
            for (int t = from; t < std::min(b.hi, from + PART); ++t, codes += d / 4) {
                const __m512 c0 = codes2(codes, d / 4), c1 = regs == 2 ? codes2(codes + 4, 4) : c0;
                for (int i = 0; i < N; ++i) {
                    const __m512 x = _mm512_set1_ps(f[i][t]);
                    s0[i] = _mm512_fmadd_ps(x, c0, s0[i]);
                    s1[i] = _mm512_fmadd_ps(x, c1, s1[i]);
                }
            }
            for (int i = 0; i < N; ++i) {
                all0[i] = _mm512_add_ps(all0[i], s0[i]);
                all1[i] = _mm512_add_ps(all1[i], s1[i]);
            }
        }
        const __m512 h0 = load_halves(r.v_channel + 2 * c, d - c), h1 = regs == 2 ? load_half(r.v_channel + 2 * c + 32) : h0;
        for (int i = 0; i < N; ++i) {
            _mm512_storeu_ps(b.y[i] + c, _mm512_fmadd_ps(all0[i], h0, _mm512_loadu_ps(b.y[i] + c)));
            if (regs == 2) _mm512_storeu_ps(b.y[i] + c + W, _mm512_fmadd_ps(all1[i], h1, _mm512_loadu_ps(b.y[i] + c + W)));
        }
    }
}

// Rows of float16, `stride` numbers apart.
template <int N>
AVX512 void plain_logits(const Block& b, const uint16_t* k, size_t stride, int d, float scale, float (*out)[T]) {
    for (int t = b.lo; t < b.hi; t += 2) {
        const uint16_t *r0 = k + t * stride, *r1 = t + 1 < b.hi ? r0 + stride : r0;
        __m512 s0[N], s1[N];
        for (int i = 0; i < N; ++i) s0[i] = s1[i] = _mm512_setzero_ps();
        for (int c = 0; c < d; c += W) {
            const __m512 k0 = load_halves(r0 + c, d - c), k1 = load_halves(r1 + c, d - c);
            for (int i = 0; i < N; ++i) {
                const __m512 q = _mm512_loadu_ps(b.q[i] + c);
                s0[i] = _mm512_fmadd_ps(q, k0, s0[i]);
                s1[i] = _mm512_fmadd_ps(q, k1, s1[i]);
            }
        }
        for (int i = 0; i < N; ++i) {
            out[i][t] = _mm512_reduce_add_ps(s0[i]) * scale;
            if (t + 1 < b.hi) out[i][t + 1] = _mm512_reduce_add_ps(s1[i]) * scale;
        }
    }
}

template <int N>
AVX512 void plain_values(const Block& b, const uint16_t* v, size_t stride, int d, const float (*w)[T]) {
    const int regs = d >= 32 ? 2 : 1;
    for (int c = 0; c < d; c += regs * W) {
        for (int from = b.lo; from < b.hi; from += PART) {
            __m512 s0[N], s1[N];
            for (int i = 0; i < N; ++i) s0[i] = s1[i] = _mm512_setzero_ps();
            for (int t = from; t < std::min(b.hi, from + PART); ++t) {
                const uint16_t* row = v + t * stride + c;
                const __m512 v0 = load_halves(row, d - c), v1 = regs == 2 ? load_half(row + W) : v0;
                for (int i = 0; i < N; ++i) {
                    const __m512 x = _mm512_set1_ps(w[i][t]);
                    s0[i] = _mm512_fmadd_ps(x, v0, s0[i]);
                    s1[i] = _mm512_fmadd_ps(x, v1, s1[i]);
                }
            }
            for (int i = 0; i < N; ++i) {
                _mm512_storeu_ps(b.y[i] + c, _mm512_add_ps(s0[i], _mm512_loadu_ps(b.y[i] + c)));
                if (regs == 2) _mm512_storeu_ps(b.y[i] + c + W, _mm512_add_ps(s1[i], _mm512_loadu_ps(b.y[i] + c + W)));
            }
        }
    }
}

// Logits -> weights relative to the largest logit so far; what was summed before is scaled down to it. `other` is
// the query's second sum, of the other kind of positions.
AVX512 void weigh(float* s, int from, int to, int lo, int hi, float& peak, float& sum, float* y, float* other, int w) {
    __m512 top = _mm512_set1_ps(peak);
    const int start = lo & -W;
    for (int t = start; t < hi; t += W) {
        const __mmask16 seen = first(to - t) & ~first(from - t);
        top = _mm512_mask_max_ps(top, seen, top, _mm512_loadu_ps(s + t));
    }
    const float now = _mm512_reduce_max_ps(top);
    if (now > peak) {
        const __m512 f = exponential(_mm512_set1_ps(peak - now));
        sum *= _mm512_cvtss_f32(f);
        for (int c = 0; c < w; c += W) {
            _mm512_storeu_ps(y + c, _mm512_mul_ps(_mm512_loadu_ps(y + c), f));
            _mm512_storeu_ps(other + c, _mm512_mul_ps(_mm512_loadu_ps(other + c), f));
        }
        peak = now;
    }
    __m512 total = _mm512_setzero_ps();
    for (int t = start; t < hi; t += W) {
        const __mmask16 seen = first(to - t) & ~first(from - t);
        const __m512 e = _mm512_maskz_mov_ps(seen, exponential(_mm512_sub_ps(_mm512_loadu_ps(s + t), _mm512_set1_ps(peak))));
        _mm512_storeu_ps(s + t, e);
        total = _mm512_add_ps(total, e);
    }
    sum += _mm512_reduce_add_ps(total);
}

#define BY_COUNT(F, ...)                   \
    switch (count) {                       \
        case 1: F<1>(__VA_ARGS__); break;  \
        case 2: F<2>(__VA_ARGS__); break;  \
        case 3: F<3>(__VA_ARGS__); break;  \
        case 4: F<4>(__VA_ARGS__); break;  \
        case 5: F<5>(__VA_ARGS__); break;  \
        case 6: F<6>(__VA_ARGS__); break;  \
        case 7: F<7>(__VA_ARGS__); break;  \
        default: F<8>(__VA_ARGS__); break; \
    }

}  // namespace

size_t attend_scratch_bytes(const Shape& s) {
    const size_t queries = size_t(std::min(s.m, TOKENS)) * (s.heads / s.kv_heads);
    return (queries * 4 * padded(s.dim) + 2 * ((queries + W - 1) / W * W)) * 4;
}

AVX512 void attend(const Shape& s, const float* q, const uint16_t* k, const uint16_t* v, const uint8_t* records, float* y,
                   void* scratch, int first_kv, int count_kv) {
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);  // subnormal numbers count as zero
    const int d = s.dim, w = padded(d), group = s.heads / s.kv_heads;
    const size_t stride = size_t(s.kv_heads) * d, size = record_bytes(d);
    const float norm = 1.f / std::sqrt(float(d));
    alignas(64) float logits[TOGETHER][T];
    for (int g = first_kv; g < first_kv + count_kv; ++g)
        for (int token = 0, tokens; token < s.m; token += tokens) {
            // Tokens whose own positions are in one tile read every position from the same place.
            const int position = s.n - s.m + token, own = position / T;
            tokens = std::min(std::min(TOKENS, s.m - token), (own + 1) * T - position);
            const int queries = tokens * group;
            float* at = static_cast<float*>(scratch);
            float *plain_q = take(at, size_t(queries) * w), *sealed_q = take(at, size_t(queries) * w);
            float *plain_y = take(at, size_t(queries) * w), *sealed_y = take(at, size_t(queries) * w);
            float *peak = take(at, queries), *sum = take(at, queries);
            std::memset(plain_q, 0, size_t(queries) * w * 4 * 4);
            for (int i = 0; i < queries; ++i) {
                const float* from = q + (size_t(token + i / group) * s.heads + g * group + i % group) * d;
                std::memcpy(plain_q + size_t(i) * w, from, size_t(d) * 4);
                std::memcpy(sealed_q + size_t(i) * w, from, size_t(d) * 4);
                transform(sealed_q + size_t(i) * w, d, norm);
                peak[i] = -INFINITY;
                sum[i] = 0.f;
            }
            const auto first_seen = [&](int p) { return s.window > 0 ? std::max(0, p - s.window + 1) : 0; };
            for (int tile = first_seen(position) / T; tile <= own; ++tile) {
                const bool sealed = tile > 0 && tile < own;
                const uint8_t* record = sealed ? records + (size_t(tile - 1) * s.kv_heads + g) * size : nullptr;
                const size_t row = tile == 0 ? 0 : T + size_t(tile - 1) * T % s.ring;
                for (int i0 = 0; i0 < queries; i0 += TOGETHER) {
                    const int count = std::min(TOGETHER, queries - i0);
                    Block b;
                    b.lo = T, b.hi = 0;
                    for (int i = 0; i < count; ++i) {
                        const int p = position + (i0 + i) / group;
                        b.from[i] = std::min(T, std::max(0, first_seen(p) - tile * T));
                        b.to[i] = std::min(T, p + 1 - tile * T);
                        b.lo = std::min(b.lo, b.from[i]);
                        b.hi = std::max(b.hi, b.to[i]);
                        b.q[i] = (sealed ? sealed_q : plain_q) + size_t(i0 + i) * w;
                        b.y[i] = (sealed ? sealed_y : plain_y) + size_t(i0 + i) * w;
                    }
                    if (b.lo >= b.hi) continue;
                    if (sealed) {
                        BY_COUNT(sealed_logits, b, Record(record, d), d, s.scale, logits)
                    } else {
                        BY_COUNT(plain_logits, b, k + row * stride + size_t(g) * d, stride, d, s.scale, logits)
                    }
                    for (int i = 0; i < count; ++i)
                        weigh(logits[i], b.from[i], b.to[i], b.lo, b.hi, peak[i0 + i], sum[i0 + i], b.y[i],
                              (sealed ? plain_y : sealed_y) + size_t(i0 + i) * w, w);
                    if (sealed) {
                        BY_COUNT(sealed_values, b, Record(record, d), d, logits)
                    } else {
                        BY_COUNT(plain_values, b, v + row * stride + size_t(g) * d, stride, d, logits)
                    }
                }
            }
            for (int i = 0; i < queries; ++i) {
                float *a = plain_y + size_t(i) * w, *b = sealed_y + size_t(i) * w;
                transform(b, d, norm);
                const __m512 f = _mm512_set1_ps(1.f / sum[i]);
                for (int c = 0; c < w; c += W)
                    _mm512_storeu_ps(a + c, _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(a + c), _mm512_loadu_ps(b + c)), f));
                std::memcpy(y + (size_t(token + i / group) * s.heads + g * group + i % group) * d, a, size_t(d) * 4);
            }
        }
    _mm_setcsr(csr);
}

}  // namespace kvarn_cache_avx512
