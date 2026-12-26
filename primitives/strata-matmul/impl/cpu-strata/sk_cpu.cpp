// SPDX-License-Identifier: MIT
// MIT License
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// The full text of the licence is in LICENSE beside this file.
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67, engine/src/q4lite/q4_moe_cpu_rdna23_avx512.cpp: the product for one
// to four tokens (decode(), dot_rows(), transpose()) and rotate(); the exponential is that of engine/src/q4lite/q4_codec.hpp.
// Changed for llm-building-blocks: S1.25 is new, rows may begin in the middle of a block, tables are computed here. Written for this
// repository: decode_row(), the product for more tokens, and everything for 8-bit activations. See impl.json.
#include "sk_cpu.h"

#include "sk_tables.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#define AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512vbmi,fma,f16c,bmi2")))
#define AVX512_INLINE __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512vbmi,fma,f16c,bmi2"), always_inline)) inline
#define AMX __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512vbmi,fma,f16c,bmi2,amx-tile,amx-int8")))

namespace strata_sk {
namespace {

enum { S1_25, S1_5, S2, S3, S4, S5, S6, S2_E8P, S8 };
constexpr int kBytes[9] = {48, 58, 70, 102, 134, 166, 198, 70, 262};
// Decoded weights are first unsigned bytes, q + kOffset2 / 2.
constexpr int kOffset2[9] = {4, 2, 3, 7, 15, 31, 63, 8, 256};
constexpr int kFew = 5;    // fewer tokens than this: Strata's product straight from the blocks
constexpr int kAhead = 3072;  // bytes to fetch ahead
constexpr int kBatch = 64;  // tokens of an expert computed at a time

// The number of tokens from which Strata's product is the faster one, up to kFew. For fewer, a row is first decoded to bytes in their order.
constexpr int kTransposed[9] = {9, 9, 1, 1, 1, 3, 3, 9, 1};

struct Floats {  // the activations of a token, as they are and transposed
    const float *x, *turned;
};

struct Tables {
    float over255[256];
    uint64_t trits[256];  // the five weights of a byte of S1.5
    float fine[16];
    Tables() {
        for (int i = 0; i < 256; ++i) {
            over255[i] = float(i) / 255.0f;
            trits[i] = 0;
            for (int j = 0, v = i; j < 5; ++j, v /= 3) trits[i] |= uint64_t(uint8_t(v % 3 - 1)) << 8 * j;
        }
        for (int i = 0; i < 16; ++i) fine[i] = 0.5f + float(i) / 15.0f;
    }
};
const Tables tab;

// The four scales of a block.
AVX512_INLINE __m128 block_scales(int code, const uint8_t* b) {
    uint16_t d;
    std::memcpy(&d, b, 2);
    __m128 s = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(d)), _mm_setr_ps(tab.over255[b[2]], tab.over255[b[3]], tab.over255[b[4]], tab.over255[b[5]]));
    if (code == S1_25) s = _mm_mul_ps(s, _mm_setr_ps(tab.fine[b[46] & 15], tab.fine[b[46] >> 4], tab.fine[b[47] & 15], tab.fine[b[47] >> 4]));
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Strata's product. Lane l of 32 has the weights 8 l .. 8 l + 7 of a block, so that the j-th weights of all lanes come out of the
// packed words with one shift and one mask. The activations are transposed to match: out[j][l] = x[8 l + j].

AVX512 void transpose(const float* x, int blocks, float* out) {
    for (int part = 0; part < 4 * blocks; ++part) {  // 8 lanes each
        const float* p = x + part * 64;
        float* o = out + part / 4 * 256 + part % 4 * 8;
        __m256 r[8], t[8], u[8];
        for (int i = 0; i < 8; ++i) r[i] = _mm256_loadu_ps(p + 8 * i);
        for (int i = 0; i < 4; ++i) {
            t[2 * i] = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]);
            t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]);
        }
        for (int i = 0; i < 2; ++i) {
            u[4 * i] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0x44);
            u[4 * i + 1] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0xEE);
            u[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44);
            u[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
        }
        for (int i = 0; i < 4; ++i) {
            _mm256_store_ps(o + i * 32, _mm256_permute2f128_ps(u[i], u[i + 4], 0x20));
            _mm256_store_ps(o + (i + 4) * 32, _mm256_permute2f128_ps(u[i], u[i + 4], 0x31));
        }
    }
}

// q[j] has the j-th weights of lanes 0 to 15 and q[8 + j] of lanes 16 to 31.
template <int C>
AVX512_INLINE void decode(const uint8_t* b, __m512 q[16]) {
    if constexpr (C == S8) {
        const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        for (int h = 0; h < 2; ++h) {
            const __m512i a = _mm512_loadu_si512(b + 128 * h), c = _mm512_loadu_si512(b + 128 * h + 64);
            const __m512i w[2] = {_mm512_permutex2var_epi32(a, even, c), _mm512_permutex2var_epi32(a, odd, c)};
            for (int j = 0; j < 8; ++j) q[8 * h + j] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w[j / 4], 24 - 8 * (j % 4)), 24));
        }
    } else if constexpr (C == S4 || C == S5 || C == S6) {
        const __m512i low = _mm512_set1_epi32(15);
        const __m512 centre = _mm512_set1_ps(0.5f * kOffset2[C]);
        for (int h = 0; h < 2; ++h) {
            const __m512i r = _mm512_loadu_si512(b + 64 * h);
            __m512i high = _mm512_setzero_si512(), mask = high;
            if constexpr (C == S5) {
                high = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(b + 128 + 16 * h))), 4);
                mask = _mm512_set1_epi32(16);
            } else if constexpr (C == S6) {
                high = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b + 128 + 32 * h))), 4);
                mask = _mm512_set1_epi32(48);
            }
            for (int j = 0; j < 8; ++j) {
                __m512i v = _mm512_and_si512(j ? _mm512_srli_epi32(r, 4 * j) : r, low);
                if constexpr (C == S5) v = _mm512_ternarylogic_epi32(v, _mm512_srli_epi32(high, j), mask, 0xF8);
                if constexpr (C == S6) v = _mm512_ternarylogic_epi32(v, _mm512_srli_epi32(high, 2 * j), mask, 0xF8);
                q[8 * h + j] = _mm512_sub_ps(_mm512_cvtepi32_ps(v), centre);
            }
        }
    } else if constexpr (C == S2 || C == S3) {
        const __m512i low = _mm512_set1_epi32(3), mask = _mm512_set1_epi32(4);
        const __m512 centre = _mm512_set1_ps(0.5f * kOffset2[C]);
        for (int h = 0; h < 2; ++h) {
            const __m512i r = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b + 32 * h)));
            __m512i high = _mm512_setzero_si512();
            if constexpr (C == S3) high = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(b + 64 + 16 * h))), 2);
            for (int j = 0; j < 8; ++j) {
                __m512i v = _mm512_and_si512(j ? _mm512_srli_epi32(r, 2 * j) : r, low);
                if constexpr (C == S3) v = _mm512_ternarylogic_epi32(v, _mm512_srli_epi32(high, j), mask, 0xF8);
                q[8 * h + j] = _mm512_sub_ps(_mm512_cvtepi32_ps(v), centre);
            }
        }
    } else {
        alignas(64) uint64_t bytes[32];  // through the layout of S8
        if constexpr (C == S2_E8P) {
            for (int l = 0; l < 32; ++l) {
                const uint64_t m = E8P_TABLE[b[2 * l]];
                const uint64_t n = _pdep_u64(b[2 * l + 1], 0x0101010101010101ull) * 255;  // 255 where the weight is negative
                const uint64_t v = m ^ n;                                                 // and one is added to those bytes
                bytes[l] = ((v | 0x8080808080808080ull) - (n & 0x7F7F7F7F7F7F7F7Full)) ^ ((v ^ ~n) & 0x8080808080808080ull);
            }
        } else if constexpr (C == S1_5) {
            for (int l = 0; l < 32; ++l) {
                const int first = 8 * l / 5, skip = 8 * l % 5;
                const uint64_t u1 = tab.trits[b[first + 1]];
                const uint64_t lo = tab.trits[b[first]] | u1 << 40, hi = u1 >> 24 | tab.trits[b[first + 2]] << 16;
                bytes[l] = lo >> 8 * skip | hi << (63 - 8 * skip) << 1;
            }
        } else {
            for (int g = 0; g < 8; ++g) {
                uint64_t word = 0;
                std::memcpy(&word, b + 5 * g, 5);
                for (int i = 0; i < 4; ++i, word >>= 10) bytes[4 * g + i] = S125_TABLE[word & 31] | uint64_t(S125_TABLE[word >> 5 & 31]) << 32;
            }
        }
        decode<S8>(reinterpret_cast<const uint8_t*>(bytes), q);
    }
}

// Reads ahead: rows of a large matrix come from memory faster than the hardware fetches them by itself.
AVX512_INLINE void fetch(const uint8_t* b, int bytes) {
    for (int i = 0; i < bytes; i += 64) _mm_prefetch(reinterpret_cast<const char*>(b) + kAhead + i, _MM_HINT_T0);
}

// x[t]: transposed activations. A row has `blocks` blocks, the first and last of which may belong to its neighbours too: x is zero there.
template <int C, int T>
AVX512 void dot_row(const uint8_t* b, int blocks, const float* const* x, float* y, size_t ldy) {
    const __m512i groups_lo = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m512i groups_hi = _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    __m512 lo[T], hi[T];
    for (int t = 0; t < T; ++t) lo[t] = hi[t] = _mm512_setzero_ps();
    for (int i = 0; i < blocks; ++i, b += kBytes[C]) {
        const __m512 s = _mm512_castps128_ps512(block_scales(C, b));
        const __m512 s_lo = _mm512_permutexvar_ps(groups_lo, s), s_hi = _mm512_permutexvar_ps(groups_hi, s);
        __m512 q[16];
        fetch(b, kBytes[C]);
        decode<C>(b + 6, q);
        for (int t = 0; t < T; ++t) {
            const float* p = x[t] + size_t(i) * 256;
            __m512 a = _mm512_mul_ps(q[0], _mm512_load_ps(p)), c = _mm512_mul_ps(q[8], _mm512_load_ps(p + 16));
            for (int j = 1; j < 8; ++j) {
                a = _mm512_fmadd_ps(q[j], _mm512_load_ps(p + 32 * j), a);
                c = _mm512_fmadd_ps(q[8 + j], _mm512_load_ps(p + 32 * j + 16), c);
            }
            lo[t] = _mm512_fmadd_ps(s_lo, a, lo[t]);
            hi[t] = _mm512_fmadd_ps(s_hi, c, hi[t]);
        }
    }
    for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(lo[t], hi[t]));
}

// The transposed activations of a token: `padded` floats for rows that begin at the start of a block, and the same again for those that
// begin in its middle.
int padded(int k) { return k % 256 ? k + 128 : k; }
size_t transposed_size(int k) { return size_t(padded(k)) * (k % 256 ? 2 : 1); }

AVX512 void transpose_token(const float* x, int k, float* out) {
    if (k % 256 == 0) return transpose(x, k / 256, out);
    const int whole = k / 256, size = padded(k);
    alignas(64) float edge[256];
    transpose(x, whole, out);
    std::memcpy(edge, x + 256 * whole, 512);
    std::memset(edge + 128, 0, 512);
    transpose(edge, 1, out + 256 * whole);
    std::memset(edge, 0, 512);
    std::memcpy(edge + 128, x, 512);
    transpose(edge, 1, out + size);
    transpose(x + 128, whole, out + size + 256);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Decoding a row in its order

// Weights 64 g .. 64 g + 63 of a block as unsigned bytes, q + kOffset2 / 2. b: after the header.
template <int C>
AVX512_INLINE __m512i decode_group(const uint8_t* b, int g) {
    if constexpr (C == S8) {
        return _mm512_xor_si512(_mm512_loadu_si512(b + 64 * g), _mm512_set1_epi8(-128));
    } else if constexpr (C == S4 || C == S5 || C == S6) {
        const __m512i v = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(b + 32 * g)));
        __m512i u = _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi16(v, 4)), _mm512_set1_epi8(15));
        if constexpr (C == S5) {
            uint64_t bits;
            std::memcpy(&bits, b + 128 + 8 * g, 8);
            u = _mm512_mask_add_epi8(u, bits, u, _mm512_set1_epi8(16));
        } else if constexpr (C == S6) {  // two bytes of high bits to every 8 weights, then a field for each, moved up by 4
            const __m512i h = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i*)(b + 128 + 16 * g)));
            const __m512i f = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0A0806040200FEFCll), h);
            u = _mm512_ternarylogic_epi32(u, f, _mm512_set1_epi8(48), 0xF8);
        }
        return u;
    } else if constexpr (C == S2 || C == S3) {
        const __m512i h = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i*)(b + 16 * g)));
        __m512i u = _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0E0C0A0806040200ll), h), _mm512_set1_epi8(3));
        if constexpr (C == S3) {
            uint64_t bits;
            std::memcpy(&bits, b + 64 + 8 * g, 8);
            u = _mm512_mask_add_epi8(u, bits, u, _mm512_set1_epi8(4));
        }
        return u;
    } else if constexpr (C == S2_E8P) {
        const __m128i pairs = _mm_loadu_si128((const __m128i*)(b + 16 * g));
        const __m128i apart = _mm_shuffle_epi8(pairs, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15));
        const __m512i v = _mm512_i64gather_epi64(_mm512_cvtepu8_epi64(apart), E8P_TABLE, 8);
        const __m512i four = _mm512_set1_epi8(4);
        return _mm512_mask_sub_epi8(_mm512_add_epi8(four, v), uint64_t(_mm_extract_epi64(apart, 1)), four, v);
    } else if constexpr (C == S1_25) {
        // 8 weights are two fields of 5 bits of a 40-bit word: fields * 4 + 0 .. 3 are places in the table of 128 bytes
        uint64_t word[2];
        std::memcpy(&word[0], b + 10 * g, 8);
        std::memcpy(&word[1], b + 10 * g + 2, 8);
        word[1] >>= 24;
        const __m512i w = _mm512_inserti64x4(_mm512_set1_epi64(int64_t(word[0] << 2)), _mm256_set1_epi64x(int64_t(word[1] << 2)), 1);
        const __m512i bit = _mm512_setr_epi64(0x0505050500000000ll, 0x0F0F0F0F0A0A0A0All, 0x1919191914141414ll, 0x232323231E1E1E1Ell,
                                               0x0505050500000000ll, 0x0F0F0F0F0A0A0A0All, 0x1919191914141414ll, 0x232323231E1E1E1Ell);
        const __m512i f = _mm512_and_si512(_mm512_multishift_epi64_epi8(bit, w), _mm512_set1_epi8(0x7C));
        const __m512i place = _mm512_or_si512(f, _mm512_set1_epi32(0x03020100));
        return _mm512_add_epi8(_mm512_permutex2var_epi8(_mm512_loadu_si512(S125_TABLE), place, _mm512_loadu_si512(S125_TABLE + 16)), _mm512_set1_epi8(2));
    } else {
        // Digit j of a byte v below 243 is floor(3 frac(v / 3^(j + 1))). With 16 bits after the point and the factor rounded up, the
        // error stays below 243 / 65536 < 1 / 243.
        struct Digits {
            alignas(64) uint8_t place[4][2][64];
            alignas(64) uint16_t factor[4][2][32];
            int from[4];
            Digits() {
                const int power[5] = {3, 9, 27, 81, 243};
                for (int g = 0; g < 4; ++g) {
                    from[g] = std::min(64 * g / 5, 36);  // 16 bytes from here have the group and stay inside the block
                    for (int i = 0; i < 64; ++i) {
                        const int w = 64 * g + i;  // even weights in one register, odd ones in the other
                        place[g][i % 2][i / 2 * 2] = uint8_t(w / 5 - from[g]);
                        place[g][i % 2][i / 2 * 2 + 1] = 63;  // a zero
                        factor[g][i % 2][i / 2] = uint16_t((65536 + power[w % 5] - 1) / power[w % 5]);
                    }
                }
            }
        };
        static const Digits digits;
        const __m512i v = _mm512_zextsi128_si512(_mm_loadu_si128((const __m128i*)(b + digits.from[g])));
        const __m512i three = _mm512_set1_epi16(3);
        const __m512i even = _mm512_mullo_epi16(_mm512_permutexvar_epi8(_mm512_load_si512(digits.place[g][0]), v), _mm512_load_si512(digits.factor[g][0]));
        const __m512i odd = _mm512_mullo_epi16(_mm512_permutexvar_epi8(_mm512_load_si512(digits.place[g][1]), v), _mm512_load_si512(digits.factor[g][1]));
        return _mm512_or_si512(_mm512_mulhi_epu16(even, three), _mm512_slli_epi16(_mm512_mulhi_epu16(odd, three), 8));
    }
}

// Row r: its k weights as unsigned bytes in u, or doubled and centred as signed ones (S8, S1.5, S1.25 and S2_E8P not doubled), and
// a scale for every 64 of them, which already has the half of the doubling.
template <int C, bool Signed>
AVX512 void decode_row(const uint8_t* W, size_t r, int k, uint8_t* u, float* scale) {
    constexpr bool Halves = kOffset2[C] % 2;
    const size_t first = r * (k / 64), last = first + k / 64;
    const __m512i offset = _mm512_set1_epi8(char(Halves ? kOffset2[C] : kOffset2[C] / 2));
    const __m128 half = _mm_set1_ps(Halves ? 0.5f : 1.0f);
    for (size_t g = first; g < last;) {
        const uint8_t* b = W + g / 4 * kBytes[C];
        fetch(b, kBytes[C]);
        alignas(16) float s[4];
        _mm_store_ps(s, _mm_mul_ps(block_scales(C, b), half));
        do {
            __m512i v = decode_group<C>(b + 6, int(g % 4));
            if constexpr (Signed) v = _mm512_sub_epi8(Halves ? _mm512_add_epi8(v, v) : v, offset);
            _mm512_storeu_si512(u, v);
            u += 64;
            *scale++ = s[g % 4];
        } while (++g % 4 && g < last);
    }
}

template <int T>
AVX512 void dot_bytes(const int8_t* w, const float* scale, int groups, const Floats* x, float* y, size_t ldy) {
    __m512 a[T], total[T];
    for (int t = 0; t < T; ++t) a[t] = total[t] = _mm512_setzero_ps();
    for (int g = 0; g < groups; ++g) {
        if (g && g % 64 == 0)
            for (int t = 0; t < T; ++t) total[t] = _mm512_add_ps(total[t], a[t]), a[t] = _mm512_setzero_ps();
        __m512 q[4], s[T];
        for (int i = 0; i < 4; ++i) q[i] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*)(w + 64 * g + 16 * i))));
        for (int t = 0; t < T; ++t) s[t] = _mm512_mul_ps(q[0], _mm512_loadu_ps(x[t].x + 64 * g));
        for (int i = 1; i < 4; ++i)
            for (int t = 0; t < T; ++t) s[t] = _mm512_fmadd_ps(q[i], _mm512_loadu_ps(x[t].x + 64 * g + 16 * i), s[t]);
        for (int t = 0; t < T; ++t) a[t] = _mm512_fmadd_ps(_mm512_set1_ps(scale[g]), s[t], a[t]);
    }
    for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(total[t], a[t]));
}

// One to four tokens. scratch: 2 k bytes
template <int C>
void few(const uint8_t* W, int n, int k, const Floats* x, int m, float* y, size_t ldy, uint8_t* scratch) {
    if (m >= kTransposed[C]) {
        const int blocks = padded(k) / 256;
        for (int r = 0; r < n; ++r) {
            const size_t first = size_t(r) * k;
            const uint8_t* row = W + first / 256 * kBytes[C];
            const float* at[kFew];
            for (int t = 0; t < m; ++t) at[t] = x[t].turned + (first % 256 ? padded(k) : 0);
            if (m == 1) dot_row<C, 1>(row, blocks, at, y + r, ldy);
            else if (m == 2) dot_row<C, 2>(row, blocks, at, y + r, ldy);
            else if (m == 3) dot_row<C, 3>(row, blocks, at, y + r, ldy);
            else dot_row<C, 4>(row, blocks, at, y + r, ldy);
        }
    } else {
        const int8_t* w = reinterpret_cast<const int8_t*>(scratch);
        float* scale = reinterpret_cast<float*>(scratch + k);
        for (int r = 0; r < n; ++r) {
            decode_row<C, true>(W, size_t(r), k, scratch, scale);
            if (m == 1) dot_bytes<1>(w, scale, k / 64, x, y + r, ldy);
            else if (m == 2) dot_bytes<2>(w, scale, k / 64, x, y + r, ldy);
            else if (m == 3) dot_bytes<3>(w, scale, k / 64, x, y + r, ldy);
            else dot_bytes<4>(w, scale, k / 64, x, y + r, ldy);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// float32 activations, five tokens or more: 32 rows are decoded to float32 once, then multiplied four rows by six tokens at a time

constexpr int kRows = 32;
constexpr int kApart = 64;     // bytes between decoded rows: with 4096 columns all would share a few places of the cache
constexpr int kColumns = 1024;  // of a partial sum: a single one over many columns would lose precision

template <int C>
AVX512 void decode_floats(const uint8_t* W, size_t r, int k, float* w, uint8_t* bytes, float* scale) {
    decode_row<C, true>(W, r, k, bytes, scale);
    for (int i = 0; i < k; i += 16)
        _mm512_store_ps(w + i, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*)(bytes + i)))), _mm512_set1_ps(scale[i / 64])));
}

template <int T>
AVX512 void tile(const float* w, size_t line, int from, int to, const Floats* x, __m512* sums) {
    __m512 a[4][T];
#pragma GCC unroll 4
    for (int r = 0; r < 4; ++r)
#pragma GCC unroll 6
        for (int t = 0; t < T; ++t) a[r][t] = _mm512_setzero_ps();
    for (int i = from; i < to; i += 16) {
        const __m512 w0 = _mm512_load_ps(w + i), w1 = _mm512_load_ps(w + line + i), w2 = _mm512_load_ps(w + 2 * line + i), w3 = _mm512_load_ps(w + 3 * line + i);
#pragma GCC unroll 6
        for (int t = 0; t < T; ++t) {
            const __m512 v = _mm512_loadu_ps(x[t].x + i);
            a[0][t] = _mm512_fmadd_ps(w0, v, a[0][t]);
            a[1][t] = _mm512_fmadd_ps(w1, v, a[1][t]);
            a[2][t] = _mm512_fmadd_ps(w2, v, a[2][t]);
            a[3][t] = _mm512_fmadd_ps(w3, v, a[3][t]);
        }
    }
#pragma GCC unroll 4
    for (int r = 0; r < 4; ++r)
#pragma GCC unroll 6
        for (int t = 0; t < T; ++t) sums[r * 6 + t] = _mm512_add_ps(sums[r * 6 + t], a[r][t]);
}

// scratch: 32 (k + 16) floats and 3 k bytes
template <int C>
AVX512 void many(const uint8_t* W, int n, int k, const Floats* x, int m, float* y, size_t ldy, float* scratch) {
    const size_t line = size_t(k) + kApart / 4;
    float *w = scratch, *scale = w + kRows * line;
    uint8_t* bytes = reinterpret_cast<uint8_t*>(scale + k / 16);
    static constexpr decltype(&tile<1>) tiles[7] = {nullptr, tile<1>, tile<2>, tile<3>, tile<4>, tile<5>, tile<6>};
    for (int r0 = 0; r0 < n; r0 += kRows) {
        const int rows = std::min(kRows, n - r0), full = (rows + 3) & ~3;
        for (int r = 0; r < rows; ++r) decode_floats<C>(W, size_t(r0) + r, k, w + r * line, bytes, scale);
        std::memset(w + rows * line, 0, (full - rows) * line * 4);
        for (int t = 0; t < m; t += 6) {
            const int tokens = std::min(6, m - t);
            __m512 sums[kRows / 4][24];
            for (auto& s : sums)
                for (auto& v : s) v = _mm512_setzero_ps();
            for (int from = 0; from < k; from += kColumns)
                for (int r = 0; r < full; r += 4) tiles[tokens](w + r * line, line, from, std::min(k, from + kColumns), x + t, sums[r / 4]);
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < tokens; ++i) y[(t + i) * ldy + r0 + r] = _mm512_reduce_add_ps(sums[r / 4][r % 4 * 6 + i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// 8-bit activations

// p: the codes; step: [k / 64], what a code stands for; sums: [k / 4], of four codes each
AVX512 void round_token(const float* x, int k, int8_t* p, float* step, int32_t* sums) {
    const __m512i low = _mm512_set1_epi32(-127), high = _mm512_set1_epi32(127), ones = _mm512_set1_epi8(1);
    for (int g = 0; g < k / 64; ++g) {
        __m512 v[4];
        for (int i = 0; i < 4; ++i) v[i] = _mm512_loadu_ps(x + 64 * g + 16 * i);
        const float a = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(_mm512_abs_ps(v[0]), _mm512_abs_ps(v[1])), _mm512_max_ps(_mm512_abs_ps(v[2]), _mm512_abs_ps(v[3]))));
        const __m512 inverse = _mm512_set1_ps(a > 0 ? 127.0f / a : 0.0f);
        for (int i = 0; i < 4; ++i) {
            const __m512i q = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v[i], inverse)), low), high);
            _mm_storeu_si128((__m128i*)(p + 64 * g + 16 * i), _mm512_cvtepi32_epi8(q));
        }
        step[g] = a / 127.0f;
        _mm512_storeu_si512(sums + 16 * g, _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, _mm512_loadu_si512(p + 64 * g)));
    }
}

struct Codes {
    const int8_t* p;
    const float* step;
    const int32_t* sums;
};

template <int C, int T>
AVX512 void dot_codes(const uint8_t* u, const float* scale, int groups, const Codes* x, float* y, size_t ldy) {
    constexpr bool Halves = kOffset2[C] % 2;
    const __m512i offset = _mm512_set1_epi32(Halves ? kOffset2[C] : kOffset2[C] / 2);
    __m512 a[T], total[T];
    for (int t = 0; t < T; ++t) a[t] = total[t] = _mm512_setzero_ps();
    for (int g = 0; g < groups; ++g) {
        if (g && g % 32 == 0)
            for (int t = 0; t < T; ++t) total[t] = _mm512_add_ps(total[t], a[t]), a[t] = _mm512_setzero_ps();
        const __m512i w = _mm512_load_si512(u + 64 * g);
#pragma GCC unroll 6
        for (int t = 0; t < T; ++t) {
            // sum of (u - offset) p in 16 parts, doubled if the offset is no integer
            __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, _mm512_loadu_si512(x[t].p + 64 * g));
            if constexpr (Halves) d = _mm512_slli_epi32(d, 1);
            d = _mm512_sub_epi32(d, _mm512_mullo_epi32(offset, _mm512_loadu_si512(x[t].sums + 16 * g)));
            a[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_set1_ps(scale[g] * x[t].step[g]), a[t]);
        }
    }
    for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(total[t], a[t]));
}

// scratch: 2 k bytes
template <int C>
void rows_a8(const uint8_t* W, int n, int k, const Codes* x, int m, float* y, size_t ldy, uint8_t* scratch) {
    float* scale = reinterpret_cast<float*>(scratch + k);
    for (int r = 0; r < n; ++r) {
        decode_row<C, false>(W, size_t(r), k, scratch, scale);
        int t = 0;
        for (; t + 4 <= m; t += 4) dot_codes<C, 4>(scratch, scale, k / 64, x + t, y + t * ldy + r, ldy);
        for (; t + 2 <= m; t += 2) dot_codes<C, 2>(scratch, scale, k / 64, x + t, y + t * ldy + r, ldy);
        if (t < m) dot_codes<C, 1>(scratch, scale, k / 64, x + t, y + t * ldy + r, ldy);
    }
}

// AMX: 64 columns of 16 rows by 16 tokens are one instruction. 32 rows by 32 tokens at a time.
constexpr int kAmxFrom = 5;  // tokens

struct TileConfig {
    uint8_t palette = 1, start_row = 0, reserved[14] = {};
    uint16_t bytes[16] = {64, 64, 64, 64, 64, 64, 64, 64};
    uint8_t rows[16] = {16, 16, 16, 16, 16, 16, 16, 16};
};

AMX inline void add_tile(const int32_t* c, const float* scale, __m512 step, float* sums) {
    for (int r = 0; r < 16; ++r) {
        const __m512 s = _mm512_mul_ps(_mm512_set1_ps(scale[r]), step);
        _mm512_store_ps(sums + 32 * r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(c + 16 * r)), s, _mm512_load_ps(sums + 32 * r)));
    }
}

// 16 tokens' codes for tiles: [k / 64][16][16][4], and steps [k / 64][16]
AVX512 void pack_codes(const Codes* x, int m, int k, int8_t* out, float* step) {
    for (int g = 0; g < k / 64; ++g) {
        int32_t* o = reinterpret_cast<int32_t*>(out + size_t(g) * 1024);
        for (int t = 0; t < 16; ++t) {
            step[16 * g + t] = t < m ? x[t].step[g] : 0;
            alignas(64) int32_t v[16] = {};
            if (t < m) std::memcpy(v, x[t].p + 64 * g, 64);
            for (int i = 0; i < 16; ++i) o[16 * i + t] = v[i];
        }
    }
}

size_t amx_scratch(int k, int m) { return size_t((m + 31) & ~31) * (k + k / 16) + size_t(k) * (32 + 2 + 1) + 32 * kApart + 3 * 4096; }

template <int C>
AMX void tiles_a8(const uint8_t* W, int n, int k, const Codes* x, int m, float* y, size_t ldy, uint8_t* scratch) {
    const int groups = k / 64;
    const size_t half = 16 * size_t(k);  // bytes of the packed codes of 16 tokens
    const size_t line = size_t(k) + kApart;
    int32_t* c = reinterpret_cast<int32_t*>(scratch);
    float *sums = reinterpret_cast<float*>(c + 1024), *total = sums + 1024;
    float* scale = total + 1024;  // [groups][32]
    float* row_scale = scale + 32 * size_t(groups);
    uint8_t* w = reinterpret_cast<uint8_t*>(row_scale + 16 * size_t(groups));
    int8_t* packed = reinterpret_cast<int8_t*>(w + 32 * line);
    float* steps = reinterpret_cast<float*>(packed + size_t((m + 31) & ~31) * k);  // [m / 16][groups][16]
    for (int t = 0; t < m; t += 16) pack_codes(x + t, std::min(16, m - t), k, packed + t * size_t(k), steps + t * size_t(groups));
    const TileConfig config;
    _tile_loadconfig(&config);
    for (int r0 = 0; r0 < n; r0 += 32) {
        const int rows = std::min(32, n - r0);
        for (int r = 0; r < 32; ++r) {
            if (r < rows) decode_row<C, true>(W, size_t(r0) + r, k, w + r * line, row_scale);
            else std::memset(w + r * line, 0, k);
            for (int g = 0; g < groups; ++g) scale[32 * g + r] = r < rows ? row_scale[g] : 0.0f;
        }
        for (int t0 = 0; t0 < m; t0 += 32) {
            const int tokens = std::min(32, m - t0);
            const bool both = tokens > 16;
            const int8_t* codes = packed + t0 * size_t(k);
            const float* step = steps + t0 * size_t(groups);
            std::memset(sums, 0, 4096);
            std::memset(total, 0, 4096);
            for (int g = 0; g < groups; ++g) {
                if (g && g % 32 == 0) {  // a partial sum ends
                    for (int i = 0; i < 1024; i += 16) _mm512_store_ps(total + i, _mm512_add_ps(_mm512_load_ps(total + i), _mm512_load_ps(sums + i)));
                    std::memset(sums, 0, 4096);
                }
                const uint8_t* a = w + 64 * g;
                _tile_loadd(4, a, line);
                _tile_loadd(6, codes + size_t(g) * 1024, 64);
                _tile_zero(0);
                _tile_dpbssd(0, 4, 6);
                if (rows > 16) {
                    _tile_loadd(5, a + 16 * line, line);
                    _tile_zero(1);
                    _tile_dpbssd(1, 5, 6);
                }
                if (both) {
                    _tile_loadd(7, codes + half + size_t(g) * 1024, 64);
                    _tile_zero(2);
                    _tile_dpbssd(2, 4, 7);
                    if (rows > 16) {
                        _tile_zero(3);
                        _tile_dpbssd(3, 5, 7);
                    }
                }
                _tile_stored(0, c, 64);
                add_tile(c, scale + 32 * g, _mm512_loadu_ps(step + 16 * g), sums);
                if (rows > 16) {
                    _tile_stored(1, c + 256, 64);
                    add_tile(c + 256, scale + 32 * g + 16, _mm512_loadu_ps(step + 16 * g), sums + 512);
                }
                if (both) {
                    const __m512 s = _mm512_loadu_ps(step + 16 * size_t(groups) + 16 * g);
                    _tile_stored(2, c + 512, 64);
                    add_tile(c + 512, scale + 32 * g, s, sums + 16);
                    if (rows > 16) {
                        _tile_stored(3, c + 768, 64);
                        add_tile(c + 768, scale + 32 * g + 16, s, sums + 528);
                    }
                }
            }
            for (int t = 0; t < tokens; ++t)
                for (int r = 0; r < rows; ++r) y[(t0 + t) * ldy + r0 + r] = total[32 * r + t] + sums[32 * r + t];
        }
    }
    _tile_release();
}

// ---------------------------------------------------------------------------------------------------------------------------------

// Every 128 floats times the normalised Hadamard matrix, in the order of the specification.
AVX512 void rotate(const float* x, float* y, int k) {
    const __m512i by4 = _mm512_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
    const __m512i by8 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m512 norm = _mm512_set1_ps(0.08838834764831845f);
    for (int b = 0; b < k; b += 128) {
        __m512 z[8];
        for (int i = 0; i < 8; ++i) {
            __m512 v = _mm512_loadu_ps(x + b + 16 * i), p = _mm512_permute_ps(v, 0xB1);
            v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xAAAA, p, v);
            p = _mm512_permute_ps(v, 0x4E);
            v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xCCCC, p, v);
            p = _mm512_permutexvar_ps(by4, v);
            v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xF0F0, p, v);
            p = _mm512_permutexvar_ps(by8, v);
            z[i] = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xFF00, p, v);
        }
        for (int d = 1; d < 8; d *= 2)
            for (int i = 0; i < 8; ++i)
                if (!(i & d)) {
                    const __m512 u = z[i], v = z[i + d];
                    z[i] = _mm512_add_ps(u, v);
                    z[i + d] = _mm512_sub_ps(u, v);
                }
        for (int i = 0; i < 8; ++i) _mm512_storeu_ps(y + b + 16 * i, _mm512_mul_ps(z[i], norm));
    }
}

AVX512_INLINE __m512 exponential(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-104.0f)), _mm512_set1_ps(89.0f));  // zero and infinity beyond
    const __m512 n = _mm512_roundscale_ps(_mm512_fmadd_ps(x, _mm512_set1_ps(1.44269504088896341f), _mm512_set1_ps(0.5f)), 9);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 y = _mm512_set1_ps(1.9875691500E-4f);
    for (float c : {1.3981999507E-3f, 8.3334519073E-3f, 4.1665795894E-2f, 1.6666665459E-1f, 5.0000001201E-1f}) y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(c));
    y = _mm512_add_ps(_mm512_fmadd_ps(y, _mm512_mul_ps(r, r), r), _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(y, n);
}

// a = silu(gate) * up / s
AVX512 void activate(const float* gate, const uint16_t* s, int ffn, float* a) {
    const __m512 one = _mm512_set1_ps(1.0f), sign = _mm512_set1_ps(-0.0f);
    for (int i = 0; i < ffn; i += 16) {
        const __m512 g = _mm512_loadu_ps(gate + i);
        __m512 v = _mm512_mul_ps(_mm512_div_ps(g, _mm512_add_ps(one, exponential(_mm512_xor_ps(g, sign)))), _mm512_loadu_ps(gate + ffn + i));
        if (s) v = _mm512_div_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s + i))));
        _mm512_storeu_ps(a + i, v);
    }
}

AVX512 void add_scaled(float* y, const float* x, float weight, int n) {
    const __m512 w = _mm512_set1_ps(weight);
    for (int i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(w, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
}

// ---------------------------------------------------------------------------------------------------------------------------------

template <template <int> class F, class... A>
void by_code(int code, A... a) {
    switch (code) {
        case 0: F<0>::run(a...); break;
        case 1: F<1>::run(a...); break;
        case 2: F<2>::run(a...); break;
        case 3: F<3>::run(a...); break;
        case 4: F<4>::run(a...); break;
        case 5: F<5>::run(a...); break;
        case 6: F<6>::run(a...); break;
        case 7: F<7>::run(a...); break;
        case 8: F<8>::run(a...); break;
    }
}
template <int C>
struct Few {
    template <class... A>
    static void run(A... a) { few<C>(a...); }
};
template <int C>
struct Many {
    template <class... A>
    static void run(A... a) { many<C>(a...); }
};
template <int C>
struct RowsA8 {
    template <class... A>
    static void run(A... a) { rows_a8<C>(a...); }
};
template <int C>
struct TilesA8 {
    template <class... A>
    static void run(A... a) { tiles_a8<C>(a...); }
};

size_t up64(size_t bytes) { return (bytes + 63) & ~size_t(63); }

struct Memory {  // pieces of the caller's scratch
    char* at;
    template <class T>
    T* take(size_t count) {
        T* p = reinterpret_cast<T*>(at);
        at += up64(count * sizeof(T));
        return p;
    }
};

size_t work_bytes(int k, int m) { return std::max(up64(kRows * (size_t(k) * 4 + kApart) + 3 * size_t(k)), up64(amx_scratch(k, m))); }

// Tokens in any order, as they come: all forms a product may want.
struct Activations {
    int k;
    float *transposed = nullptr, *step = nullptr;
    int8_t* p = nullptr;
    int32_t* sums = nullptr;
    static size_t bytes(int k, int m) { return up64(transposed_size(k) * m * 4) + up64(size_t(k) * m) + up64(size_t(k / 64) * m * 4) + up64(size_t(k) * m); }
    Activations(int k, int m, Memory& mem) : k(k) {
        transposed = mem.take<float>(transposed_size(k) * m);
        p = reinterpret_cast<int8_t*>(transposed);  // one of the two is used
        step = mem.take<float>(size_t(k / 64) * m);
        sums = mem.take<int32_t>(size_t(k / 4) * m);
    }
    void round(int t, const float* x) { round_token(x, k, p + size_t(t) * k, step + size_t(t) * (k / 64), sums + size_t(t) * (k / 4)); }
    void turn(int t, const float* x) { transpose_token(x, k, transposed + t * transposed_size(k)); }
    Codes codes(int t) const { return {p + size_t(t) * k, step + size_t(t) * (k / 64), sums + size_t(t) * (k / 4)}; }
    const float* turned(int t) const { return transposed + t * transposed_size(k); }
};

void product(int code, const uint8_t* W, int n, int k, const Floats* x, int m, float* y, size_t ldy, void* work) {
    if (m < kFew) by_code<Few>(code, W, n, k, x, m, y, ldy, static_cast<uint8_t*>(work));
    else by_code<Many>(code, W, n, k, x, m, y, ldy, static_cast<float*>(work));
}

void product_a8(int code, const uint8_t* W, int n, int k, const Codes* x, int m, float* y, size_t ldy, void* work, bool amx) {
    if (amx && m >= kAmxFrom) by_code<TilesA8>(code, W, n, k, x, m, y, ldy, static_cast<uint8_t*>(work));
    else by_code<RowsA8>(code, W, n, k, x, m, y, ldy, static_cast<uint8_t*>(work));
}

}  // namespace

int block_bytes(int code) { return code >= 0 && code < 9 ? kBytes[code] : 0; }

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("bmi2");
}

bool amx_available() {
#if defined(__linux__)
    unsigned a = 7, b = 0, c = 0, d = 0;
    __asm__("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
    const bool has = (d >> 24 & 1) && (d >> 25 & 1);                // AMX-TILE and AMX-INT8
    return has && syscall(SYS_arch_prctl, 0x1023, 18) == 0;         // ARCH_REQ_XCOMP_PERM for the tiles' data
#else
    return false;
#endif
}

size_t scratch_bytes(int k, int m) { return Activations::bytes(k, m) + work_bytes(k, m) + up64(std::max(sizeof(Codes), sizeof(Floats)) * m); }

void mul(int code, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    Memory mem{static_cast<char*>(scratch)};
    Floats* rows = mem.take<Floats>(m);
    Activations a(k, m, mem);
    for (int t = 0; t < m; ++t) {
        rows[t] = {x + size_t(t) * k, a.turned(t)};
        if (m < kFew) a.turn(t, rows[t].x);
    }
    product(code, W, n, k, rows, m, y, ldy, mem.at);
}

void mul_a8(int code, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    Memory mem{static_cast<char*>(scratch)};
    Codes* rows = mem.take<Codes>(m);
    Activations a(k, m, mem);
    for (int t = 0; t < m; ++t) a.round(t, x + size_t(t) * k), rows[t] = a.codes(t);
    product_a8(code, W, n, k, rows, m, y, ldy, mem.at, amx);
}

size_t experts_scratch_bytes(int m, int n, int k, int h, int ffn) {
    return up64(size_t(m) * h * 4) + Activations::bytes(h, m) + up64((n + 1) * 4) + up64(size_t(m) * k * 4) + up64(size_t(kBatch) * 2 * ffn * 4) +
           2 * up64(size_t(kBatch) * std::max(h, ffn) * 4) + Activations::bytes(ffn, kBatch) + up64(kBatch * sizeof(Codes)) + up64(kBatch * sizeof(Floats)) +
           work_bytes(std::max(h, ffn), kBatch);
}

void experts(const Expert* e, int n, const int32_t* idx, const float* weight, int k, const float* x, int m, int h, int ffn, float* y, void* scratch, bool a8,
             bool amx) {
    Memory mem{static_cast<char*>(scratch)};
    float* rotated = mem.take<float>(size_t(m) * h);
    Activations in(h, m, mem);
    int32_t *start = mem.take<int32_t>(n + 1), *order = mem.take<int32_t>(size_t(m) * k);
    float *gate = mem.take<float>(size_t(kBatch) * 2 * ffn), *hidden = mem.take<float>(size_t(kBatch) * std::max(h, ffn));
    float* out = mem.take<float>(size_t(kBatch) * std::max(h, ffn));
    Activations mid(ffn, kBatch, mem);
    Codes* codes = mem.take<Codes>(kBatch);
    Floats* rows = mem.take<Floats>(kBatch);
    void* work = mem.at;

    for (int t = 0; t < m; ++t) {
        float* r = rotated + size_t(t) * h;
        rotate(x + size_t(t) * h, r, h);
        if (a8) in.round(t, r);
        else in.turn(t, r);
    }
    std::memset(y, 0, size_t(m) * h * 4);
    std::fill(start, start + n + 1, 0);  // sort the places by expert
    for (int i = 0; i < m * k; ++i) ++start[idx[i] + 1];
    for (int i = 0; i < n; ++i) start[i + 1] += start[i];
    for (int i = m * k; i-- > 0;) order[--start[idx[i] + 1]] = i;  // now start[i + 1] is where expert i begins
    for (int i = 0; i < n; ++i) {
        const int end = i + 2 <= n ? start[i + 2] : m * k;
        for (int from = start[i + 1]; from < end; from += kBatch) {
            const int count = std::min(kBatch, end - from);
            const int32_t* place = order + from;
            if (a8) {
                for (int j = 0; j < count; ++j) codes[j] = in.codes(place[j] / k);
                product_a8(e[i].gate_up_code, e[i].gate_up, 2 * ffn, h, codes, count, gate, 2 * ffn, work, amx);
            } else {
                for (int j = 0; j < count; ++j) rows[j] = {rotated + size_t(place[j] / k) * h, in.turned(place[j] / k)};
                product(e[i].gate_up_code, e[i].gate_up, 2 * ffn, h, rows, count, gate, 2 * ffn, work);
            }
            for (int j = 0; j < count; ++j) {
                float* a = hidden + size_t(j) * ffn;
                activate(gate + size_t(j) * 2 * ffn, e[i].s, ffn, a);
                rotate(a, a, ffn);
                rows[j] = {a, mid.turned(j)};
                if (a8) mid.round(j, a), codes[j] = mid.codes(j);
                else if (count < kFew) mid.turn(j, a);
            }
            if (a8) product_a8(e[i].down_code, e[i].down, h, ffn, codes, count, out, h, work, amx);
            else product(e[i].down_code, e[i].down, h, ffn, rows, count, out, h, work);
            for (int j = 0; j < count; ++j) add_scaled(y + size_t(place[j] / k) * h, out + size_t(j) * h, weight[place[j]], h);
        }
    }
}

}  // namespace strata_sk
