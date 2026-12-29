// See gguf_strips.h and strips.h: the products. One kernel for all operations: they differ only in how many 8-bit digits stand
// for an activation, and in how those are found.
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstring>

#include "strips.h"

#define AMX __attribute__((target(TARGET ",amx-tile,amx-int8")))

namespace gguf_strips {
namespace {

constexpr int LINES = 96;       // of digits at once, one for each token and digit; with their sums they stay in the L1 cache
// The lines from which on tiles are faster than registers, as measured on a Xeon Max 9470.
template <Type T>
constexpr int TILES_FROM = T == Q6_K ? 28 : T == Q8_0 || T == Q2_K || T == Q3_K ? 12 : 14;

// ---- Activations: 32 columns of a token

// What a token's 32 columns bring to the sums besides their digits.
struct alignas(64) Token {
    float scale;         // of the last digit; each digit counts 256 times the next one
    float sum[3];        // scale * the sum of the whole numbers: first 16 columns, second 16, all; for the offsets
    int32_t less[4];     // what the codes' ZERO brought too much, see `whole`
    int32_t pair[2][4];  // for each 16 columns and digit, minus a quarter of ZERO * the digits' sum, twice as int16; for SCALED
};

// The digits lie as [blocks of 32 columns][tokens][digits][32], tokens as [blocks][tokens].

// How products with the codes become sums that share one scale.
//   FLAT: codes, or codes times their 16 columns' small scale where that fits in 8 bits (Q2_K, Q3_K): vpdpbusd
//   SCALED: vpmaddubsw, then vpdpwssd by the small scales of 16 columns
//   PLANES: Q6_K on tiles: codes times scales have 14 bits, so they are two bytes and take two products
enum Form { FLAT, SCALED, PLANES };

// What is added to a code (times its scale) to make it unsigned.
template <Type T, Form FORM>
constexpr int MORE = FORM == PLANES ? 4096 : FORM == SCALED || T == Q2_K ? 0 : T == Q3_K ? 124 : Format<T>::ZERO;

// Completes a token from the sums of its digits, half[16 columns][digit].
template <Type T, int DIGITS>
INLINE void finish(Token& to, const int (&half)[2][DIGITS], float scale) {
    using F = Format<T>;
    int64_t all[2] = {};
    for (int h = 0; h < 2; ++h)
        for (int d = 0; d < DIGITS; ++d) all[h] = 256 * all[h] + half[h][d];
    to.scale = scale;
    to.sum[0] = scale * float(all[0]), to.sum[1] = scale * float(all[1]), to.sum[2] = scale * float(all[0] + all[1]);
    int s[4] = {};
    for (int d = 0; d < DIGITS; ++d) s[d] = half[0][d] + half[1][d];
    if constexpr (T == Q6_K) {
        for (int d = 0; d < 4; ++d) to.less[d] = MORE<T, PLANES> * s[d];
        if (DIGITS == 4) to.less[0] = int(256u * unsigned(to.less[0]) + unsigned(to.less[1]));  // modulo 2^32, as the sums it is taken from
    } else {
        to.less[0] = MORE<T, FLAT> * (DIGITS == 1 ? s[0] : 256 * s[0] + s[1]);
        to.less[1] = MORE<T, FLAT> * (256 * s[2] + s[3]);
    }
    if constexpr (F::BY16)
        for (int h = 0; h < 2; ++h)
            for (int d = 0; d < DIGITS; ++d) to.pair[h][d] = int32_t(uint32_t(-(F::ZERO / 4) * half[h][d] & 0xffff) * 0x10001u);
}

// Writes 16 columns of digits and gives their sums. The integers are the digits themselves with one or two of them, else a
// whole number that is cut into them.
VNNI INLINE void put(int8_t* q, __m512i v) { _mm_store_si128(reinterpret_cast<__m128i*>(q), _mm512_cvtsepi32_epi8(v)); }

VNNI INLINE float largest(__m512 a, __m512 b) { return _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b))); }

template <Rounding R>
constexpr int DIGITS_OF = R == MUL ? 4 : R == Q8X2 ? 2 : 1;

// The few activations of 32 beside which the others would lose digits: 0 in `v` then, and `add_large` multiplies them. While more than half of
// those that are not 0 are less than a 128th of the largest, it is taken out with what is close to it. (With 29 bits, a 128th still has 22.)
// Only if no more than 4 reach a 32nd of the largest: beside numbers that are nearly nothing the ordinary ones are no outliers.
// Returns which ones, one bit each, and the largest of the others in `peak`.
VNNI INLINE uint32_t take_large(__m512 (&v)[2], float& peak) {
    uint32_t taken = 0;
    while (true) {
        const __m512 a[2] = {_mm512_abs_ps(v[0]), _mm512_abs_ps(v[1])}, zero = _mm512_setzero_ps(), small = _mm512_set1_ps(peak * 0x1p-7f);
        const uint32_t some = _cvtmask16_u32(_mm512_cmp_ps_mask(a[0], zero, _CMP_GT_OQ)) | _cvtmask16_u32(_mm512_cmp_ps_mask(a[1], zero, _CMP_GT_OQ)) << 16;
        const uint32_t less = _cvtmask16_u32(_mm512_cmp_ps_mask(a[0], small, _CMP_LT_OQ)) | _cvtmask16_u32(_mm512_cmp_ps_mask(a[1], small, _CMP_LT_OQ)) << 16;
        if (__builtin_expect(2 * __builtin_popcount(some & less) <= __builtin_popcount(some), 1)) return taken;
        const __m512 near = _mm512_set1_ps(peak * 0x1p-5f), close = _mm512_set1_ps(peak * 0.125f);
        const int beside = __builtin_popcount(_cvtmask16_u32(_mm512_cmp_ps_mask(a[0], near, _CMP_GE_OQ)) | _cvtmask16_u32(_mm512_cmp_ps_mask(a[1], near, _CMP_GE_OQ)) << 16);
        if (beside > 4) return taken;
        const __mmask16 these[2] = {_mm512_cmp_ps_mask(a[0], close, _CMP_GE_OQ), _mm512_cmp_ps_mask(a[1], close, _CMP_GE_OQ)};
        for (int h = 0; h < 2; ++h) v[h] = _mm512_mask_mov_ps(v[h], these[h], zero), taken |= _cvtmask16_u32(these[h]) << 16 * h;
        peak = largest(v[0], v[1]);
    }
}

// 32 columns for all operations but Q8 of the formats of 256 columns, whose scale they all share: see `round256`. Returns which columns are not in it: `take_large`.
template <Type T, Rounding R>
VNNI INLINE uint32_t round32(const float* x, int8_t* q, Token& to) {
    constexpr int DIGITS = DIGITS_OF<R>;
    __m512 v[2] = {_mm512_loadu_ps(x), _mm512_loadu_ps(x + 16)};
    float peak = largest(v[0], v[1]);
    const uint32_t taken = R == MUL ? take_large(v, peak) : 0;
    int half[2][DIGITS];
    float scale;
    if constexpr (R == MUL) {
        // A whole number times a power of two, which loses nothing: the largest from 2^28 to 2^29.
        const int up = peak > 0 ? 28 - _mm_cvtss_si32(_mm_getexp_ss(_mm_setzero_ps(), _mm_set_ss(peak))) : 0;
        const float inverse = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1), _mm_set_ss(float(up))));
        scale = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1), _mm_set_ss(float(-up))));
        // Adding 128 to all digits but the first carries into the next one what makes them signed.
        const __m512i carry = _mm512_set1_epi32(0x808080);
        const __m512i order = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
        for (int h = 0; h < 2; ++h) {
            const __m512i whole = _mm512_cvtps_epi32(_mm512_mul_ps(v[h], _mm512_set1_ps(inverse)));
            __m512i b = _mm512_xor_si512(_mm512_add_epi32(whole, carry), carry);
            // The lowest bytes of 16 columns together, then the next ones.
            b = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), _mm512_shuffle_epi8(b, order));
            __m128i each[4] = {_mm512_castsi512_si128(b), _mm512_extracti32x4_epi32(b, 1), _mm512_extracti32x4_epi32(b, 2), _mm512_extracti32x4_epi32(b, 3)};
            UNROLL for (int d = 0; d < DIGITS; ++d) {
                const __m128i digit = each[3 - d];
                _mm_store_si128(reinterpret_cast<__m128i*>(q + BLOCK * d + STEP * h), digit);
                const __m128i sums = _mm_sad_epu8(_mm_xor_si128(digit, _mm_set1_epi8(-128)), _mm_setzero_si128());
                half[h][d] = _mm_cvtsi128_si32(sums) + _mm_extract_epi16(sums, 4) - 128 * STEP;
            }
        }
    } else if constexpr (R == Q8) {  // Q8_0's rounding: a float16 scale, halves away from zero
        const float d = peak / 127.f;
        const __m512 inverse = _mm512_set1_ps(d != 0 ? 1.f / d : 0.f);
        scale = _cvtsh_ss(_cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT));
        UNROLL for (int h = 0; h < 2; ++h) {
            const __m512 r = _mm512_mul_ps(v[h], inverse), low = _mm512_roundscale_ps(r, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __mmask16 up = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_sub_ps(r, low)), _mm512_set1_ps(0.5f), _CMP_GE_OQ);
            const __m512 one = _mm512_or_ps(_mm512_and_ps(r, _mm512_set1_ps(-0.f)), _mm512_set1_ps(1.f));
            const __m512i c = _mm512_cvtps_epi32(_mm512_mask_add_ps(low, up, low, one));
            put(q + STEP * h, c);
            half[h][0] = _mm512_reduce_add_epi32(c);
        }
    } else {
        const float inverse = peak > 0 ? 127.f / peak : 0.f, s = peak / 127.f;
        scale = R == Q8X2 ? s / 256 : s;
        UNROLL for (int h = 0; h < 2; ++h) {
            const __m512i top = _mm512_set1_epi32(127), c = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v[h], _mm512_set1_ps(inverse))), _mm512_set1_epi32(-127)), top);
            put(q + STEP * h, c);
            half[h][0] = _mm512_reduce_add_epi32(c);
            if constexpr (R == Q8X2) {
                const __m512 rest = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(c), _mm512_set1_ps(s), v[h]);
                const __m512i e = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(rest, _mm512_set1_ps(256 * inverse))), _mm512_set1_epi32(-128)), top);
                put(q + BLOCK + STEP * h, e);
                half[h][1] = _mm512_reduce_add_epi32(e);
            }
        }
    }
    finish<T, DIGITS>(to, half, scale);
    return taken;
}

// Q8_K's rounding: a scale from the first of the largest of 256 columns, with its sign; halves to even.
VNNI INLINE float inverse256(const float* x) {
    __m512 most = _mm512_setzero_ps();
    for (int j = 0; j < 256; j += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_loadu_ps(x + j)));
    const float peak = _mm512_reduce_max_ps(most);
    if (peak == 0) return 0;
    for (int j = 0;; j += 16) {
        const __mmask16 at = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(x + j)), _mm512_set1_ps(peak), _CMP_EQ_OQ);
        if (at) return -127.f / x[j + __builtin_ctz(at)];
    }
}
template <Type T>
VNNI INLINE void round256(const float* x, float inverse, int8_t* q, Token& to) {
    int half[2][1];
    UNROLL for (int h = 0; h < 2; ++h) {
        const __m512i c = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + STEP * h), _mm512_set1_ps(inverse)));
        put(q + STEP * h, c);
        half[h][0] = _mm512_reduce_add_epi32(c);
    }
    finish<T, 1>(to, half, inverse != 0 ? 1.f / inverse : 0.f);
}

// taken [blocks][tokens]: for MUL, which columns are not in the digits. Returns whether there are any.
template <Type T, Rounding R>
VNNI bool round_all(const float* x, int m, int k, int8_t* q, Token* to, uint32_t* taken) {
    uint32_t any = 0;
    constexpr int DIGITS = DIGITS_OF<R>;
    for (int t = 0; t < m; ++t, x += k) {
        float inverse = 0;
        for (int b = 0; b < k / BLOCK; ++b) {
            int8_t* line = q + (size_t(b) * m + t) * DIGITS * BLOCK;
            Token& token = to[size_t(b) * m + t];
            if constexpr (R == Q8 && Format<T>::SUPER) {
                if (b % 8 == 0) inverse = inverse256(x + b * BLOCK);
                round256<T>(x + b * BLOCK, inverse, line, token);
            } else {
                const uint32_t these = round32<T, R>(x + b * BLOCK, line, token);
                if constexpr (R == MUL) any |= these, taken[size_t(b) * m + t] = these;
            }
        }
    }
    return any != 0;
}

// ---- A strip's scales

VNNI INLINE __m128i load16(const uint8_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
VNNI INLINE __m512 halves(const uint8_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))); }
VNNI INLINE __m512i six(const uint8_t* p) {  // 16 numbers of 6 bits from 12 bytes (16 are read)
    const __m512i pairs = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(load16(p)),
                                              _mm512_setr_epi32(0x80800100, 0x80800100, 0x80800201, 0x80800302, 0x80800403, 0x80800403, 0x80800504, 0x80800605,
                                                                0x80800706, 0x80800706, 0x80800807, 0x80800908, 0x80800a09, 0x80800a09, 0x80800b0a, 0x80800c0b));
    const __m512i shifts = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 6, 4, 2));
    return _mm512_and_si512(_mm512_srlv_epi32(pairs, shifts), _mm512_set1_epi32(63));
}

// The small scales of 16 columns, of the formats that have them, as 32-bit integers; h: which of a block's 16 columns.
template <Type T>
VNNI INLINE __m512i small16(const uint8_t* p, int h) {
    if constexpr (T == Q3_K) return _mm512_sub_epi32(six(p + 12 * h), _mm512_set1_epi32(32));
    else if constexpr (T == Q6_K) return _mm512_cvtepi8_epi32(load16(p + 16 * h));
    else return _mm512_and_si512(_mm512_cvtepu8_epi32(load16(p + 16 * h)), _mm512_set1_epi32(15));
}

// Scale and offsets of 32 columns. Their products are exact, numbers of 11 bits by some of 7; a moved offset is rounded once.
template <Type T>
struct Scales {
    using F = Format<T>;
    __m512 whole, minimum, scale, offset[2];
    VNNI INLINE void load256(const uint8_t* p) {
        if constexpr (F::SUPER) {
            whole = halves(p);
            if constexpr (F::MINIMUM) minimum = _mm512_xor_ps(halves(p + 32), _mm512_set1_ps(-0.f));
        }
    }
    VNNI INLINE void load(const uint8_t* p) {
        if constexpr (F::BY16) {
            scale = whole;
            if constexpr (T == Q2_K) {
                UNROLL for (int h = 0; h < 2; ++h)
                    offset[h] = _mm512_mul_ps(minimum, _mm512_cvtepi32_ps(_mm512_srli_epi32(_mm512_cvtepu8_epi32(load16(p + 16 * h)), 4)));
            }
        } else if constexpr (F::SUPER) {
            const __m512i s = six(p);
            scale = _mm512_mul_ps(whole, _mm512_cvtepi32_ps(T == IQ4_XS ? _mm512_sub_epi32(s, _mm512_set1_epi32(32)) : s));
            if constexpr (F::MINIMUM) offset[0] = _mm512_fmadd_ps(scale, _mm512_set1_ps(F::ZERO), _mm512_mul_ps(minimum, _mm512_cvtepi32_ps(six(p + 12))));
        } else {
            scale = halves(p);
            if constexpr (F::BIAS) offset[0] = _mm512_fmadd_ps(scale, _mm512_set1_ps(F::ZERO), halves(p + 32));
        }
    }
};

// ---- Codes

// 16 columns, a register for each four: row r, columns 0 .. 3 in bytes 4 r + 0 .. 3.
struct Codes {
    __m512i q[4];
};

template <Type T>
VNNI INLINE Codes unpack(const uint8_t* p) {
    constexpr int BITS = Format<T>::BITS;
    const __m512i a = _mm512_loadu_si512(p);
    Codes c;
    if constexpr (BITS == 8) {
        return {{a, _mm512_loadu_si512(p + 64), _mm512_loadu_si512(p + 128), _mm512_loadu_si512(p + 192)}};
    } else if constexpr (BITS >= 4) {
        const __m512i low = _mm512_set1_epi8(15), b = _mm512_loadu_si512(p + 64);
        c = {{_mm512_and_si512(a, low), _mm512_and_si512(_mm512_srli_epi16(a, 4), low), _mm512_and_si512(b, low),
              _mm512_and_si512(_mm512_srli_epi16(b, 4), low)}};
        if constexpr (BITS == 6) {
            const __m512i high = _mm512_set1_epi8(48), h = _mm512_loadu_si512(p + 128);  // 0xf8: a | b & c
            c.q[0] = _mm512_ternarylogic_epi64(c.q[0], _mm512_slli_epi16(h, 4), high, 0xf8);
            c.q[1] = _mm512_ternarylogic_epi64(c.q[1], _mm512_slli_epi16(h, 2), high, 0xf8);
            c.q[2] = _mm512_ternarylogic_epi64(c.q[2], h, high, 0xf8);
            c.q[3] = _mm512_ternarylogic_epi64(c.q[3], _mm512_srli_epi16(h, 2), high, 0xf8);
        }
    } else {
        const __m512i low = _mm512_set1_epi8(3);
        c = {{_mm512_and_si512(a, low), _mm512_and_si512(_mm512_srli_epi16(a, 2), low), _mm512_and_si512(_mm512_srli_epi16(a, 4), low),
              _mm512_and_si512(_mm512_srli_epi16(a, 6), low)}};
    }
    if constexpr (BITS == 5 || BITS == 3) {
        const __m512i high = _mm512_set1_epi8(1 << (BITS - 1));
        const auto* mask = reinterpret_cast<const __mmask64*>(p + 32 * (BITS - 1));
        UNROLL for (int i = 0; i < 4; ++i) c.q[i] = _mm512_mask_add_epi8(c.q[i], mask[i], c.q[i], high);
    }
    if constexpr (Format<T>::TABLE) {
        const __m512i values = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 23, 44, 62, 78, 92, 105, 117, -128, -116, -104, -91, -76, -60, -40, -16));
        UNROLL for (int i = 0; i < 4; ++i) c.q[i] = _mm512_shuffle_epi8(values, c.q[i]);
    }
    return c;
}

// The same as FLAT products take them. Of Q2_K the codes times their scales, at most 45. Of Q3_K (code - 4) * scale + 124,
// from 0 to 252. `p`: of the step, `s`: scales of the block, h: which of its two steps.
template <Type T>
VNNI INLINE Codes flat(const uint8_t* p, const uint8_t* s, int h) {
    if constexpr (T != Q2_K && T != Q3_K) {
        return unpack<T>(p);
    } else {
        const __m512i a = _mm512_loadu_si512(p);
        const __m512i four = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0x04040404, 0x08080808, 0x0c0c0c0c));
        const __m512i one = _mm512_shuffle_epi8(small16<T>(s, h), four), two = _mm512_add_epi8(one, one), fourth = _mm512_add_epi8(two, two);
        const __m512i start = T == Q3_K ? _mm512_sub_epi8(_mm512_set1_epi8(124), fourth) : _mm512_setzero_si512();
        const auto* mask = reinterpret_cast<const __mmask64*>(p + 64);
        Codes c;
        UNROLL for (int i = 0; i < 4; ++i) {
            c.q[i] = _mm512_mask_add_epi8(start, _mm512_test_epi8_mask(a, _mm512_set1_epi8(char(1 << 2 * i))), start, one);
            c.q[i] = _mm512_mask_add_epi8(c.q[i], _mm512_test_epi8_mask(a, _mm512_set1_epi8(char(2 << 2 * i))), c.q[i], two);
            if constexpr (T == Q3_K) c.q[i] = _mm512_mask_add_epi8(c.q[i], mask[i], c.q[i], fourth);
        }
        return c;
    }
}

VNNI INLINE __m512i words(__m512i v) { return _mm512_shuffle_epi8(v, _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13))); }

// ---- From integer sums to results

// The whole number that a block's sums stand for, as float32. With FLAT and ZERO's share off, two digits fit in 32 bits. The
// others are added as floats, which are exact up to there for Q2_K and Q3_K: so the choice of a form does not change the result.
// LESS: ZERO's share is still in the sums.
template <Type T, int DIGITS, Form FORM, bool LESS>
VNNI INLINE __m512 whole(const __m512i* v, const Token& x) {
    const auto less = [&](__m512i a, int i) __attribute__((always_inline, target(TARGET))) {
        return LESS && MORE<T, FORM> ? _mm512_sub_epi32(a, _mm512_set1_epi32(x.less[i])) : a;
    };
    const auto two = [&](int i) __attribute__((always_inline, target(TARGET))) { return _mm512_add_epi32(_mm512_slli_epi32(v[i], 8), v[i + 1]); };
    if constexpr (FORM == FLAT) {
        if constexpr (DIGITS == 1) return _mm512_cvtepi32_ps(less(v[0], 0));
        else if constexpr (DIGITS == 2) return _mm512_cvtepi32_ps(less(two(0), 0));
        else return _mm512_fmadd_ps(_mm512_cvtepi32_ps(less(two(0), 0)), _mm512_set1_ps(65536), _mm512_cvtepi32_ps(less(two(2), 1)));
    } else {
        // A code times its scale has 13 bits, so two digits may take more than 32. The first two of MUL do not: see `round32`.
        const auto one = [&](int i) __attribute__((always_inline, target(TARGET))) { return _mm512_cvtepi32_ps(less(v[i], i)); };
        const auto pair = [&](int i) __attribute__((always_inline, target(TARGET))) { return _mm512_fmadd_ps(one(i), _mm512_set1_ps(256), one(i + 1)); };
        if constexpr (DIGITS == 1) return one(0);
        else if constexpr (DIGITS == 2) return pair(0);
        else return _mm512_fmadd_ps(_mm512_cvtepi32_ps(less(two(0), 0)), _mm512_set1_ps(65536), pair(2));
    }
}

template <Type T, int DIGITS, Form FORM, bool LESS>
VNNI INLINE __m512 add_block(const Scales<T>& s, const __m512i* v, const Token& x, __m512 sum) {
    // (In this order, for the product of two small scales might lose digits.)
    sum = _mm512_fmadd_ps(_mm512_mul_ps(whole<T, DIGITS, FORM, LESS>(v, x), _mm512_set1_ps(x.scale)), s.scale, sum);
    if constexpr (T == Q2_K) sum = _mm512_fmadd_ps(s.offset[1], _mm512_set1_ps(x.sum[1]), _mm512_fmadd_ps(s.offset[0], _mm512_set1_ps(x.sum[0]), sum));
    else if constexpr (Format<T>::MINIMUM || Format<T>::BIAS) sum = _mm512_fmadd_ps(s.offset[0], _mm512_set1_ps(x.sum[2]), sum);
    return sum;
}

VNNI INLINE void store(float* y, int rows, __m512 v) {
    if (rows >= ROWS) _mm512_storeu_ps(y, v);
    else _mm512_mask_storeu_ps(y, __mmask16((1u << rows) - 1), v);
}

struct Matrix {
    const uint8_t* packed;
    int n, k;
    int strips() const { return (n + ROWS - 1) / ROWS; }
    template <Type T>
    Strip strip(int s) const {
        const uint8_t* p = packed + s * Format<T>::strip(k);
        return {p, p + Format<T>::codes(k), p + Format<T>::codes(k) + Format<T>::scales(k)};
    }
};
struct Digits {  // of `all` tokens, from one of them on
    const int8_t* q;
    const Token* tokens;
    int all;
};

// After so many blocks a new float32 sum begins, for one sum over a long row would lose digits. The parts are added in turn.
constexpr int PART = 32;

// ---- A few tokens: M of them by N strips

template <Type T, int DIGITS, Form FORM, int M, int N>
VNNI INLINE void few(const Matrix& w, int first, const Digits& x, float* y, size_t ldy) {
    using F = Format<T>;
    constexpr int A = M * DIGITS * N <= 2 ? 2 : 1;  // sums of each kind, so that enough products are in flight
    // How many blocks ahead to prefetch codes and scales; past the strip's end, those of the next strips.
    constexpr int BYTES = 2 * F::STEP_BYTES, AHEAD = ((T != Q8_0 ? 1024 : N == 4 ? 2048 : 3072) + BYTES - 1) / BYTES, SCALES_AHEAD = 16;
    const int blocks = w.k / BLOCK;
    Strip at[N], next[N];
    Scales<T> s[N] = {};
    __m512 sum[N][M], total[N][M];
    UNROLL for (int i = 0; i < N; ++i) {
        at[i] = w.strip<T>(first + i), next[i] = w.strip<T>(first + N + i);
        next[i].codes -= size_t(blocks) * BYTES, next[i].scales -= size_t(blocks) * F::SCALE_BYTES;
        UNROLL for (int t = 0; t < M; ++t) sum[i][t] = total[i][t] = _mm512_setzero_ps();
    }
    const int8_t* q = x.q;
    const Token* tokens = x.tokens;
    for (int b = 0; b < blocks; ++b, q += size_t(x.all) * DIGITS * BLOCK, tokens += x.all) {
        UNROLL for (int i = 0; i < N; ++i) {
            const uint8_t* p = b + AHEAD < blocks ? at[i].codes + AHEAD * BYTES : next[i].codes + size_t(b + AHEAD) * BYTES;
            UNROLL for (int line = 0; line < BYTES; line += 64) _mm_prefetch(p + line, _MM_HINT_T0);
            _mm_prefetch((b + SCALES_AHEAD < blocks ? at[i].scales : next[i].scales + size_t(b) * F::SCALE_BYTES) + SCALES_AHEAD * F::SCALE_BYTES, _MM_HINT_T0);
            if (F::SUPER && b % 8 == 0) _mm_prefetch(at[i].whole + 128, _MM_HINT_T0);
        }
        __m512i v[N][M][DIGITS][A];
        UNROLL for (int i = 0; i < N; ++i)
            UNROLL for (int t = 0; t < M; ++t)
                UNROLL for (int d = 0; d < DIGITS; ++d)
                    UNROLL for (int a = 0; a < A; ++a) {
                        const int less = DIGITS == 1 ? 0 : d % 2 ? d / 2 : -1;  // which part of ZERO's share comes off this digit's sum
                        v[i][t][d][a] = MORE<T, FORM> && less >= 0 && a == 0 ? _mm512_set1_epi32(int32_t(0u - unsigned(tokens[t].less[less]))) : _mm512_setzero_si512();
                    }
        UNROLL for (int e = 0; e < BLOCK / STEP; ++e) {
            UNROLL for (int i = 0; i < N; ++i) {
                const uint8_t* p = at[i].codes;
                const Codes c = FORM == SCALED ? unpack<T>(p) : flat<T>(p, at[i].scales, e);
                __m512i scale;
                if constexpr (FORM == SCALED) {
                    scale = words(small16<T>(at[i].scales, e));
                    if constexpr (F::ZERO != 0) {
                        const __m512i twice = _mm512_add_epi16(scale, scale);
                        UNROLL for (int t = 0; t < M; ++t)
                            UNROLL for (int d = 0; d < DIGITS; ++d) v[i][t][d][0] = _mm512_dpwssd_epi32(v[i][t][d][0], twice, _mm512_set1_epi32(tokens[t].pair[e][d]));
                    }
                }
                UNROLL for (int c4 = 0; c4 < 4; ++c4)
                    UNROLL for (int t = 0; t < M; ++t)
                        UNROLL for (int d = 0; d < DIGITS; ++d) {
                            int32_t four;
                            std::memcpy(&four, q + (t * DIGITS + d) * BLOCK + e * STEP + 4 * c4, 4);
                            __m512i& to = v[i][t][d][c4 % A];
                            if constexpr (FORM == SCALED) to = _mm512_dpwssd_epi32(to, _mm512_maddubs_epi16(c.q[c4], _mm512_set1_epi32(four)), scale);
                            else to = _mm512_dpbusd_epi32(to, c.q[c4], _mm512_set1_epi32(four));
                        }
                at[i].codes = p + F::STEP_BYTES;
            }
        }
        UNROLL for (int i = 0; i < N; ++i) {
            if constexpr (F::SUPER) {
                if (b % 8 == 0) s[i].load256(at[i].whole), at[i].whole += F::WHOLE_BYTES;
            }
            s[i].load(at[i].scales);
            at[i].scales += F::SCALE_BYTES;
            UNROLL for (int t = 0; t < M; ++t) {
                __m512i all[DIGITS];
                UNROLL for (int d = 0; d < DIGITS; ++d) {
                    all[d] = v[i][t][d][0];
                    if constexpr (A == 2) all[d] = _mm512_add_epi32(all[d], v[i][t][d][1]);
                }
                sum[i][t] = add_block<T, DIGITS, FORM, false>(s[i], all, tokens[t], sum[i][t]);
            }
        }
        if ((b + 1) % PART == 0 || b + 1 == blocks)
            UNROLL for (int i = 0; i < N; ++i)
                UNROLL for (int t = 0; t < M; ++t) total[i][t] = _mm512_add_ps(total[i][t], sum[i][t]), sum[i][t] = _mm512_setzero_ps();
    }
    UNROLL for (int i = 0; i < N; ++i)
        UNROLL for (int t = 0; t < M; ++t) store(y + t * ldy + (first + i) * ROWS, w.n - (first + i) * ROWS, total[i][t]);
}

template <Type T, int DIGITS, int M, int N>
VNNI void few_tokens(const Matrix& w, int first, const Digits& x, float* y, size_t ldy) {
    // Multiplying the scales into the codes costs time once, and saves some for every digit.
    constexpr Form FORM = T == Q6_K || ((T == Q2_K || T == Q3_K) && M * DIGITS < 4) ? SCALED : FLAT;
    few<T, DIGITS, FORM, M, N>(w, first, x, y, ldy);
}

template <Type T, int DIGITS, int M, int N>
VNNI INLINE void up_to(const Matrix& w, int strip, const Digits& x, int m, float* y, size_t ldy) {
    if (m == M) few_tokens<T, DIGITS, M, N>(w, strip, x, y, ldy);
    else if constexpr (M > 1) up_to<T, DIGITS, M - 1, N>(w, strip, x, m, y, ldy);
}

template <Type T, int DIGITS>
VNNI void by_registers(const Matrix& w, const Digits& x, float* y, size_t ldy) {
    constexpr int MOST = DIGITS == 1 ? 8 : DIGITS == 2 ? 6 : 3, PAIRS = 4 / DIGITS;
    int s = 0;
    // For few tokens two strips at once, or four, which reads memory faster.
    if constexpr (T == Q8_0 && DIGITS == 1)
        if (x.all <= PAIRS)
            for (; s + 4 <= w.strips(); s += 4) up_to<T, DIGITS, PAIRS, 4>(w, s, x, x.all, y, ldy);
    if (x.all <= PAIRS)
        for (; s + 2 <= w.strips(); s += 2) up_to<T, DIGITS, PAIRS, 2>(w, s, x, x.all, y, ldy);
    for (; s < w.strips(); ++s)
        for (int t = 0; t < x.all; t += MOST)
            up_to<T, DIGITS, MOST, 1>(w, s, {x.q + size_t(t) * DIGITS * BLOCK, x.tokens + t, x.all}, least(MOST, x.all - t), y + t * ldy, ldy);
}

// ---- Many tokens on AMX tiles: 0 to 3 are sums, 4 and 5 digits, 6 and 7 codes of two strips, or two planes of one

struct alignas(64) TileConfig {
    uint8_t palette = 1, start = 0, reserved[14] = {};
    uint16_t bytes[16] = {};
    uint8_t rows[16] = {};
    explicit TileConfig(int lines) {
        for (int i = 0; i < 8; ++i) bytes[i] = i == 4 || i == 5 ? BLOCK : 64, rows[i] = uint8_t(i < 6 ? lines : BLOCK / 4);
    }
};

struct alignas(64) TileCodes {
    uint8_t at[BLOCK / 4][64];  // four columns a line
};

// 32 columns as a tile wants them. Codes of 8 bits lie so in the strip.
template <Type T>
VNNI INLINE const void* tile_codes(const uint8_t* p, const uint8_t* s, TileCodes& to) {
    if constexpr (T == Q8_0) return p;
    UNROLL for (int e = 0; e < BLOCK / STEP; ++e) {
        const Codes c = flat<T>(p + e * Format<T>::STEP_BYTES, s, e);
        UNROLL for (int i = 0; i < 4; ++i) _mm512_store_si512(to.at[4 * e + i], c.q[i]);
    }
    return &to;
}
// Q6_K: (code - 32) * scale + 4096, from 32 to 8192, as its low 7 bits and the others.
VNNI INLINE void two_planes(const uint8_t* p, const uint8_t* s, TileCodes& high, TileCodes& low) {
    UNROLL for (int e = 0; e < BLOCK / STEP; ++e) {
        const Codes c = unpack<Q6_K>(p + e * Format<Q6_K>::STEP_BYTES);
        const __m512i scale = words(small16<Q6_K>(s, e)), start = _mm512_sub_epi16(_mm512_set1_epi16(4096), _mm512_slli_epi16(scale, 5));
        const __m512i seven = _mm512_set1_epi16(127);
        UNROLL for (int i = 0; i < 4; ++i) {
            const __m512i a = _mm512_add_epi16(_mm512_mullo_epi16(_mm512_and_si512(c.q[i], _mm512_set1_epi16(255)), scale), start);
            const __m512i b = _mm512_add_epi16(_mm512_mullo_epi16(_mm512_srli_epi16(c.q[i], 8), scale), start);
            _mm512_store_si512(low.at[4 * e + i], _mm512_or_si512(_mm512_and_si512(a, seven), _mm512_slli_epi16(_mm512_and_si512(b, seven), 8)));
            _mm512_store_si512(high.at[4 * e + i], _mm512_or_si512(_mm512_srli_epi16(a, 7), _mm512_slli_epi16(_mm512_srli_epi16(b, 7), 8)));
        }
    }
}

template <Type T, int DIGITS>
AMX void by_tiles(const Matrix& w, const Digits& x, float* y, size_t ldy) {
    using F = Format<T>;
    constexpr bool TWO_PLANES = T == Q6_K;
    constexpr int N = TWO_PLANES ? 1 : 2;  // strips at once
    const int lines = x.all * DIGITS, tiles = (lines + 15) / 16, height = (lines + tiles - 1) / tiles;  // the last tile may take lines past the end
    const TileConfig config(height);
    _tile_loadconfig(&config);
    for (int first = 0; first < w.strips(); first += N) {
        const int count = least(N, w.strips() - first);
        const bool second = TWO_PLANES || count == 2;
        Strip at[N];
        Scales<T> s[N] = {};
        for (int i = 0; i < count; ++i) at[i] = w.strip<T>(first + i);
        alignas(64) float sum[N][LINES / DIGITS][ROWS], total[N][LINES / DIGITS][ROWS];
        for (int i = 0; i < count; ++i) std::memset(sum[i], 0, size_t(x.all) * 64), std::memset(total[i], 0, size_t(x.all) * 64);
        const int8_t* q = x.q;
        const Token* tokens = x.tokens;
        for (int b = 0; b < w.k / BLOCK; ++b, q += size_t(lines) * BLOCK, tokens += x.all) {
            alignas(64) int32_t v[2][LINES + 16][ROWS];
            for (int i = 0; i < count; ++i)
                UNROLL for (int line = 0; line < 2 * F::STEP_BYTES; line += 64) _mm_prefetch(at[i].codes + 2048 + line, _MM_HINT_T0);
            TileCodes buffer[2];
            if constexpr (TWO_PLANES) {
                two_planes(at[0].codes, at[0].scales, buffer[0], buffer[1]);
                _tile_loadd(6, &buffer[0], 64);
                _tile_loadd(7, &buffer[1], 64);
            } else {
                _tile_loadd(6, tile_codes<T>(at[0].codes, at[0].scales, buffer[0]), 64);
                if (second) _tile_loadd(7, tile_codes<T>(at[N - 1].codes, at[N - 1].scales, buffer[1]), 64);
            }
            UNROLL for (int i = 0; i < N; ++i) {
                if (i >= count) break;
                if constexpr (F::SUPER) {
                    if (b % 8 == 0) s[i].load256(at[i].whole), at[i].whole += F::WHOLE_BYTES;
                }
                s[i].load(at[i].scales);
                at[i].scales += F::SCALE_BYTES, at[i].codes += 2 * F::STEP_BYTES;
            }
            for (int a = 0; a < tiles; a += 2) {
                const bool more = a + 1 < tiles;
                _tile_zero(0);
                _tile_loadd(4, q + size_t(a) * height * BLOCK, BLOCK);
                _tile_dpbsud(0, 4, 6);
                if (second) {
                    _tile_zero(1);
                    _tile_dpbsud(1, 4, 7);
                }
                if (more) {
                    _tile_zero(2);
                    _tile_loadd(5, q + size_t(a + 1) * height * BLOCK, BLOCK);
                    _tile_dpbsud(2, 5, 6);
                    if (second) {
                        _tile_zero(3);
                        _tile_dpbsud(3, 5, 7);
                    }
                }
                _tile_stored(0, v[0][a * height], 64);
                if (second) _tile_stored(1, v[1][a * height], 64);
                if (more) _tile_stored(2, v[0][(a + 1) * height], 64);
                if (more && second) _tile_stored(3, v[1][(a + 1) * height], 64);
            }
            UNROLL for (int i = 0; i < N; ++i) {
                if (i >= count) break;
                for (int t = 0; t < x.all; ++t) {
                    __m512i each[DIGITS];
                    UNROLL for (int d = 0; d < DIGITS; ++d) {
                        each[d] = _mm512_load_si512(v[i][t * DIGITS + d]);
                        if constexpr (TWO_PLANES) each[d] = _mm512_add_epi32(_mm512_slli_epi32(each[d], 7), _mm512_load_si512(v[1][t * DIGITS + d]));
                    }
                    _mm512_store_ps(sum[i][t], add_block<T, DIGITS, TWO_PLANES ? PLANES : FLAT, true>(s[i], each, tokens[t], _mm512_load_ps(sum[i][t])));
                }
            }
            if ((b + 1) % PART == 0 || b + 1 == w.k / BLOCK)
                for (int i = 0; i < count; ++i)
                    for (int t = 0; t < x.all; ++t) {
                        _mm512_store_ps(total[i][t], _mm512_add_ps(_mm512_load_ps(total[i][t]), _mm512_load_ps(sum[i][t])));
                        _mm512_store_ps(sum[i][t], _mm512_setzero_ps());
                    }
        }
        for (int i = 0; i < count; ++i)
            for (int t = 0; t < x.all; ++t) store(y + t * ldy + (first + i) * ROWS, w.n - (first + i) * ROWS, _mm512_load_ps(total[i][t]));
    }
    _tile_release();
}

// ---- Activations that are not in the digits

// Adds their products to y, in float32. x: [m][w.k].
template <Type T>
VNNI void add_large(const Matrix& w, const float* x, int m, const uint32_t* taken, float* y, size_t ldy) {
    using F = Format<T>;
    const int blocks = w.k / BLOCK;
    for (int b = 0; b < blocks; ++b) {
        const uint32_t* of = taken + size_t(b) * m;
        uint32_t any = 0;
        for (int t = 0; t < m; ++t) any |= of[t];
        if (!any) continue;
        for (int s = 0; s < w.strips(); ++s) {
            const Strip at = w.strip<T>(s);
            const __mmask16 rows = __mmask16((1u << least(ROWS, w.n - s * ROWS)) - 1);
            Scales<T> scales;
            const uint8_t* small = at.scales + size_t(b) * F::SCALE_BYTES;
            if constexpr (F::SUPER) scales.load256(at.whole + size_t(b / 8) * F::WHOLE_BYTES);
            scales.load(small);
            for (int h = 0; h < 2; ++h) {
                if (!(any >> STEP * h & 0xffff)) continue;
                const Codes c = unpack<T>(at.codes + size_t(2 * b + h) * F::STEP_BYTES);
                for (uint32_t left = any >> STEP * h & 0xffff; left; left &= left - 1) {
                    const int j = __builtin_ctz(left), column = b * BLOCK + h * STEP + j;
                    const __m512i code = _mm512_and_si512(_mm512_srl_epi32(c.q[j / 4], _mm_cvtsi32_si128(j % 4 * 8)), _mm512_set1_epi32(255));
                    __m512i whole = _mm512_sub_epi32(code, _mm512_set1_epi32(F::ZERO));
                    if constexpr (F::BY16) whole = _mm512_mullo_epi32(whole, small16<T>(small, h));
                    __m512 weight = _mm512_mul_ps(_mm512_cvtepi32_ps(whole), scales.scale);
                    if constexpr (F::MINIMUM || F::BIAS) weight = _mm512_add_ps(weight, scales.offset[F::BY16 ? h : 0]);
                    for (int t = 0; t < m; ++t) {
                        if (!(of[t] >> (STEP * h + j) & 1)) continue;
                        float* to = y + t * ldy + s * ROWS;
                        _mm512_mask_storeu_ps(to, rows, _mm512_fmadd_ps(weight, _mm512_set1_ps(x[size_t(t) * w.k + column]), _mm512_maskz_loadu_ps(rows, to)));
                    }
                }
            }
        }
    }
}

// ---- All of it

// Tokens at once: as many as fill whole tiles, but no small rest at the end. Of long rows fewer, so that the digits stay in the L2
// cache (measured with 4096 and 12288 columns); not for Q6_K, whose codes take longer to unpack.
template <Type T>
constexpr int most_tokens(int digits, int k) { return digits == 4 ? 24 : digits == 2 || (k > 8192 && T != Q6_K) ? 32 : 64; }

template <Type T, Rounding R>
void run(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    constexpr int DIGITS = DIGITS_OF<R>;
    const int most = most_tokens<T>(DIGITS, w.k);
    for (int t = 0, parts = (m + most - 1) / most; parts > 0; --parts) {
        const int count = parts == 1 ? m - t : least(most, ((m - t + parts - 1) / parts + 15) & ~15);
        auto* tokens = static_cast<Token*>(scratch);
        auto* q = reinterpret_cast<int8_t*>(tokens + size_t(w.k / BLOCK) * count);
        auto* taken = reinterpret_cast<uint32_t*>(q + (size_t(w.k / BLOCK) * count * DIGITS + 16) * BLOCK);
        const bool large = round_all<T, R>(x + size_t(t) * w.k, count, w.k, q, tokens, taken);
        const Digits all{q, tokens, count};
        if (amx && count * DIGITS >= TILES_FROM<T>) by_tiles<T, DIGITS>(w, all, y + t * ldy, ldy);
        else by_registers<T, DIGITS>(w, all, y + t * ldy, ldy);
        if constexpr (R == MUL)
            if (large) add_large<T>(w, x + size_t(t) * w.k, count, taken, y + t * ldy, ldy);
        t += count;
    }
}

template <Type T>
void with_rounding(Rounding r, const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    switch (r) {
        case MUL: return run<T, MUL>(w, x, m, y, ldy, scratch, amx);
        case Q8: return run<T, Q8>(w, x, m, y, ldy, scratch, amx);
        case Q8X1: return run<T, Q8X1>(w, x, m, y, ldy, scratch, amx);
        case Q8X2: return run<T, Q8X2>(w, x, m, y, ldy, scratch, amx);
    }
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
}

bool amx_available() {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d >> 24 & 1) || !(d >> 25 & 1)) return false;  // AMX-TILE, AMX-INT8
    return syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
}

size_t scratch_bytes(int k, int m) {
    // 64 bytes for a token's 32 columns, and 32 for each digit; the last tile may reach 15 lines past the last block.
    // 4 bytes for which columns are not in the digits.
    const size_t blocks = size_t(k) / BLOCK, tokens = size_t(m) < 64 ? size_t(m) : 64;
    const size_t digits = 4 * tokens < size_t(LINES) ? 4 * tokens : size_t(LINES);
    return aligned(blocks * (tokens * (sizeof(Token) + sizeof(uint32_t)) + digits * BLOCK) + 16 * BLOCK);
}

void multiply(Rounding rounding, Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    const Matrix w{packed, n, k};
    switch (type) {
#define CASE(T) \
    case T: return with_rounding<T>(rounding, w, x, m, y, ldy, scratch, amx);
        EACH_TYPE(CASE)
#undef CASE
    }
}

}  // namespace gguf_strips
