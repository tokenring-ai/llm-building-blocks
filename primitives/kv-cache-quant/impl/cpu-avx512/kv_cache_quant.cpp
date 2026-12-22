#include "kv_cache_quant.h"

#include <cfloat>
#include <cmath>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))

namespace kv_cache_quant_avx512 {
namespace {

// Negate the lanes in m.
AVX512 inline __m512 flip(__m512 v, __mmask16 m) {
    const __m512i i = _mm512_castps_si512(v);
    return _mm512_castsi512_ps(_mm512_mask_xor_epi32(i, m, i, _mm512_set1_epi32(INT32_MIN)));
}

// The butterflies of distance 1, 2, 4 and 8, inside one register.
AVX512 inline __m512 butterfly16(__m512 x) {
    x = _mm512_add_ps(flip(x, 0xaaaa), _mm512_permute_ps(x, 0xb1));
    x = _mm512_add_ps(flip(x, 0xcccc), _mm512_permute_ps(x, 0x4e));
    x = _mm512_add_ps(flip(x, 0xf0f0), _mm512_shuffle_f32x4(x, x, 0xb1));
    return _mm512_add_ps(flip(x, 0xff00), _mm512_shuffle_f32x4(x, x, 0x4e));
}

// All butterflies among R registers of consecutive values, then a factor.
template <int R>
AVX512 inline void transform(float* x, __m512 factor) {
    __m512 r[R];
    for (int i = 0; i < R; ++i) r[i] = butterfly16(_mm512_loadu_ps(x + 16 * i));
    for (int h = 1; h < R; h *= 2)
        for (int i = 0; i < R; ++i)
            if (!(i & h)) {
                const __m512 a = r[i], b = r[i + h];
                r[i] = _mm512_add_ps(a, b);
                r[i + h] = _mm512_sub_ps(a, b);
            }
    for (int i = 0; i < R; ++i) _mm512_storeu_ps(x + 16 * i, _mm512_mul_ps(r[i], factor));
}

// One block of 32 values -> its codes and scale.
template <int BITS>
AVX512 inline void encode_block(const float* x, uint8_t* codes, uint16_t* scale) {
    const __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
    const __m512 abs_a = _mm512_abs_ps(a), abs_b = _mm512_abs_ps(b);
    const float peak = _mm512_reduce_max_ps(_mm512_max_ps(abs_a, abs_b));
    float d = peak / 127.f;
    if (BITS == 4) {  // the first value of that magnitude, with its sign
        const __m512 p = _mm512_set1_ps(peak);
        const unsigned at = _mm512_cmpeq_ps_mask(abs_a, p) | unsigned(_mm512_cmpeq_ps_mask(abs_b, p)) << 16;
        d = (peak > 0.f ? x[__builtin_ctz(at | 1u << 31)] : 0.f) / -8.f;
    }
    *scale = uint16_t(_mm_cvtsi128_si32(_mm256_castsi256_si128(
        _mm512_cvtps_ph(_mm512_set1_ps(d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
    const __m512 inv = _mm512_set1_ps(std::fabs(d) >= FLT_MIN ? 1.f / d : 0.f);
    const auto quantize = [&](__m512 v) AVX512 {
        const __m512 y = _mm512_mul_ps(v, inv);
        if (BITS == 4)
            return _mm512_min_epi32(_mm512_cvttps_epi32(_mm512_add_ps(y, _mm512_set1_ps(8.5f))), _mm512_set1_epi32(15));
        // Halves away from zero: add the float below one half, with y's sign, and truncate. Adding one
        // half itself would round 0.49999997 up.
        const __m512i sign = _mm512_and_si512(_mm512_castps_si512(y), _mm512_set1_epi32(INT32_MIN));
        const __m512i half = _mm512_or_si512(sign, _mm512_castps_si512(_mm512_set1_ps(0x1.fffffep-2f)));
        return _mm512_cvttps_epi32(_mm512_add_ps(y, _mm512_castsi512_ps(half)));
    };
    const __m512i qa = quantize(a), qb = quantize(b);
    if (BITS == 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(codes), _mm512_cvtepi32_epi8(qa));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(codes + 16), _mm512_cvtepi32_epi8(qb));
    } else {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(codes),
                         _mm512_cvtepi32_epi8(_mm512_or_si512(qa, _mm512_slli_epi32(qb, 4))));
    }
}

template <int BITS>
AVX512 inline void decode_block(const uint8_t* codes, uint16_t scale, float* x) {
    const __m512 d = _mm512_cvtph_ps(_mm256_set1_epi16(int16_t(scale)));
    __m512i a, b;
    if (BITS == 8) {
        a = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes)));
        b = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16)));
    } else {
        const __m512i q = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes)));
        const __m512i eight = _mm512_set1_epi32(8);
        a = _mm512_sub_epi32(_mm512_and_si512(q, _mm512_set1_epi32(15)), eight);
        b = _mm512_sub_epi32(_mm512_srli_epi32(q, 4), eight);
    }
    _mm512_storeu_ps(x, _mm512_mul_ps(_mm512_cvtepi32_ps(a), d));
    _mm512_storeu_ps(x + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(b), d));
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

AVX512 void hadamard(float* x, int n) {
    const float factor = 1.f / std::sqrt(float(n));
    if (n < 16) {
        for (int h = 1; h < n; h *= 2)
            for (int i = 0; i < n; ++i)
                if (!(i & h)) {
                    const float a = x[i], b = x[i + h];
                    x[i] = a + b;
                    x[i + h] = a - b;
                }
        for (int i = 0; i < n; ++i) x[i] *= factor;
        return;
    }
    const __m512 f = _mm512_set1_ps(factor), one = _mm512_set1_ps(1.f);
    switch (n) {
    case 16: return transform<1>(x, f);
    case 32: return transform<2>(x, f);
    case 64: return transform<4>(x, f);
    case 128: return transform<8>(x, f);
    }
    for (int i = 0; i < n; i += 128) transform<8>(x + i, one);
    for (int h = 128; h < n; h *= 2) {
        const __m512 last = 2 * h == n ? f : one;
        for (int g = 0; g < n; g += 2 * h)
            for (int i = g; i < g + h; i += 16) {
                const __m512 a = _mm512_loadu_ps(x + i), b = _mm512_loadu_ps(x + i + h);
                _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_add_ps(a, b), last));
                _mm512_storeu_ps(x + i + h, _mm512_mul_ps(_mm512_sub_ps(a, b), last));
            }
    }
}

AVX512 void encode(const float* x, int n, int bits, int rot, uint8_t* codes, uint16_t* scales, float* scratch) {
    const int span = rot ? rot : n;
    for (int at = 0; at < n; at += span) {
        const float* y = x + at;
        if (rot) {
            for (int i = 0; i < rot; i += 16) _mm512_storeu_ps(scratch + i, _mm512_loadu_ps(y + i));
            hadamard(scratch, rot);
            y = scratch;
        }
        for (int i = 0; i < span; i += 32) {
            const int b = (at + i) / 32;
            if (bits == 8)
                encode_block<8>(y + i, codes + 32 * size_t(b), scales + b);
            else
                encode_block<4>(y + i, codes + 16 * size_t(b), scales + b);
        }
    }
}

AVX512 void decode(const uint8_t* codes, const uint16_t* scales, int n, int bits, int rot, float* x) {
    const int span = rot ? rot : n;
    for (int at = 0; at < n; at += span) {
        for (int i = at; i < at + span; i += 32) {
            const int b = i / 32;
            if (bits == 8)
                decode_block<8>(codes + 32 * size_t(b), scales[b], x + i);
            else
                decode_block<4>(codes + 16 * size_t(b), scales[b], x + i);
        }
        if (rot) hadamard(x + at, rot);
    }
}

}  // namespace kv_cache_quant_avx512
