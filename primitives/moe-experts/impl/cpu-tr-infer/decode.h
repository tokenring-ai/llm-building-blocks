// Weights of the GGUF formats, bfloat16, NVFP4, FP8 and MXFP4 as float32, straight from the bytes of the file.
//
// The block layouts are ggml's (MIT, see LICENSE).
#pragma once
#include <cstring>
#include <immintrin.h>

#include "moe_tr_infer.h"

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl")))
#define INLINE inline __attribute__((always_inline))
#define INLINE_LAMBDA __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace moe_tr_infer {
namespace {

// 256 columns of a row: weight = scale * code + offset.
struct Super {  // a scale and an offset for each 16 columns, integers times d and e
    __m512i q[4];
    __m256i scale, offset;
    float d, e;
};
struct Eight {  // eight blocks of 32 columns, with a scale and an offset each
    __m512i q[4];
    __m256 scale, offset;
};

// The formats that have an offset. Their codes are unsigned.
template <Type T>
constexpr bool OFFSET = T == Q4_1 || T == Q5_1 || T == Q2_K || T == Q4_K || T == Q5_K;

template <class T>
INLINE T read(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
AVX512 INLINE __m128i load16(const uint8_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
AVX512 INLINE __m256i load32(const uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
AVX512 INLINE float half(const uint8_t* p) { return _cvtsh_ss(read<uint16_t>(p)); }
AVX512 INLINE __m512i two(__m256i low, __m256i high) { return _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1); }

// ---- Superblocks of 256 columns

// The low nibbles of 32 bytes, then the high ones.
AVX512 INLINE __m512i nibbles(const uint8_t* p) {
    const __m256i v = load32(p);
    return _mm512_and_si512(two(v, _mm256_srli_epi16(v, 4)), _mm512_set1_epi8(15));
}
// The 2-bit fields i and i + 1 of 32 bytes.
AVX512 INLINE __m512i pairs(__m256i v, int i) {
    return _mm512_and_si512(two(_mm256_srli_epi16(v, 2 * i), _mm256_srli_epi16(v, 2 * i + 2)), _mm512_set1_epi8(3));
}
// Bits i and i + 1 of 32 bytes.
AVX512 INLINE __mmask64 bits(__m256i v, int i) {
    return _mm512_test_epi8_mask(_mm512_broadcast_i64x4(v), two(_mm256_set1_epi8(char(1 << i)), _mm256_set1_epi8(char(2 << i))));
}
template <Type T>
AVX512 INLINE Super decode(const uint8_t* w) {
    Super s;
    if constexpr (T == Q4_K || T == Q5_K) {
        UNROLL for (int c = 0; c < 4; ++c) {
            s.q[c] = nibbles(w + (T == Q4_K ? 16 : 48) + 32 * c);
            if constexpr (T == Q5_K) {
                s.q[c] = _mm512_mask_add_epi8(s.q[c], bits(load32(w + 16), 2 * c), s.q[c], _mm512_set1_epi8(16));
            }
        }
        const uint32_t a = read<uint32_t>(w + 4), b = read<uint32_t>(w + 8), c = read<uint32_t>(w + 12);
        const uint64_t scale = (a & 0x3f3f3f3f) | uint64_t((c & 0x0f0f0f0f) | (a >> 2 & 0x30303030)) << 32;
        const uint64_t least = (b & 0x3f3f3f3f) | uint64_t((c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030)) << 32;
        const __m128i v = _mm_cvtsi64_si128(int64_t(scale)), o = _mm_cvtsi64_si128(int64_t(least));  // each for 32 columns
        s.scale = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(v, v)), s.offset = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(o, o));
        s.d = half(w), s.e = -half(w + 2);
    } else if constexpr (T == Q6_K) {
        UNROLL for (int c = 0; c < 4; ++c) {
            const __m512i v = _mm512_loadu_si512(w + 64 * (c / 2));
            const __m512i low = _mm512_and_si512(c % 2 ? _mm512_srli_epi16(v, 4) : v, _mm512_set1_epi8(15));
            const __m512i high = _mm512_slli_epi16(pairs(load32(w + 128 + 32 * (c / 2)), c % 2 * 2), 4);
            s.q[c] = _mm512_sub_epi8(_mm512_or_si512(low, high), _mm512_set1_epi8(32));
        }
        s.scale = _mm256_cvtepi8_epi16(load16(w + 192));
        s.d = half(w + 208);
    } else if constexpr (T == Q3_K) {
        UNROLL for (int c = 0; c < 4; ++c) {
            const __m512i low = pairs(load32(w + 32 + 32 * (c / 2)), c % 2 * 2);
            s.q[c] = _mm512_mask_sub_epi8(low, _knot_mask64(bits(load32(w), 2 * c)), low, _mm512_set1_epi8(4));
        }
        const uint64_t lows = read<uint64_t>(w + 96);
        const __m128i tops = _mm_srlv_epi32(_mm_set1_epi32(read<int32_t>(w + 104)), _mm_setr_epi32(0, 2, 4, 6));
        const __m128i low = _mm_and_si128(_mm_set_epi64x(int64_t(lows >> 4), int64_t(lows)), _mm_set1_epi8(15));
        const __m128i v = _mm_or_si128(low, _mm_slli_epi16(_mm_and_si128(tops, _mm_set1_epi8(3)), 4));
        s.scale = _mm256_cvtepi8_epi16(_mm_sub_epi8(v, _mm_set1_epi8(32)));
        s.d = half(w + 108);
    } else {
        static_assert(T == Q2_K);
        UNROLL for (int c = 0; c < 4; ++c) s.q[c] = pairs(load32(w + 16 + 32 * (c / 2)), c % 2 * 2);
        const __m256i both = _mm256_cvtepu8_epi16(load16(w));
        s.scale = _mm256_and_si256(both, _mm256_set1_epi16(15)), s.offset = _mm256_srli_epi16(both, 4);
        s.d = half(w + 80), s.e = -half(w + 82);
    }
    return s;
}

template <Type T>
AVX512 INLINE Eight decode8(const uint8_t* w) {
    constexpr int B = block_bytes(T), CODES = B - 16;
    Eight s;
    UNROLL for (int c = 0; c < 4; ++c) {
        const uint8_t *a = w + 2 * c * B, *b = a + B;
        const __m128i v = load16(a + CODES), u = load16(b + CODES);
        const __m512i both = two(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), _mm256_set_m128i(_mm_srli_epi16(u, 4), u));
        s.q[c] = _mm512_and_si512(both, _mm512_set1_epi8(15));
        if constexpr (T == Q5_0 || T == Q5_1) {  // the fifth bits
            const __mmask64 set = read<uint32_t>(a + CODES - 4) | uint64_t(read<uint32_t>(b + CODES - 4)) << 32;
            s.q[c] = _mm512_mask_add_epi8(s.q[c], set, s.q[c], _mm512_set1_epi8(16));
        }
        if constexpr (T == Q4_0 || T == Q5_0) s.q[c] = _mm512_sub_epi8(s.q[c], _mm512_set1_epi8(T == Q4_0 ? 8 : 16));
    }
    alignas(16) uint16_t d[8], o[8];
    UNROLL for (int i = 0; i < 8; ++i) {
        d[i] = read<uint16_t>(w + i * B);
        if constexpr (OFFSET<T>) o[i] = read<uint16_t>(w + i * B + 2);
    }
    s.scale = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<__m128i*>(d)));
    if constexpr (OFFSET<T>) s.offset = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<__m128i*>(o)));
    return s;
}

template <Type T>
constexpr bool SUPER = block_columns(T) == 256;

AVX512 INLINE __m512 times(__m256i v, float d) {
    return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v)), _mm512_set1_ps(d));
}

// Calls put(column, 16 weights) for 256 columns. Codes, scales and offsets go through memory: from there widening and broadcasting cost a load, from a
// register the shuffle port, which is what limits this loop. The empty assembly keeps the compiler from undoing that.
struct Steps {
    alignas(64) int8_t q[256];
    alignas(64) float scale[16], offset[16];
};
template <Type T, class F>
AVX512 INLINE void weights(const uint8_t* w, F put) {
    Steps m;
    constexpr int EACH = SUPER<T> ? 1 : 2;  // times 16 columns to a scale
    if constexpr (SUPER<T>) {
        const Super s = decode<T>(w);
        UNROLL for (int c = 0; c < 4; ++c) _mm512_store_si512(m.q + 64 * c, s.q[c]);
        _mm512_store_ps(m.scale, times(s.scale, s.d));
        if constexpr (OFFSET<T>) _mm512_store_ps(m.offset, times(s.offset, s.e));
    } else {
        const Eight s = decode8<T>(w);
        UNROLL for (int c = 0; c < 4; ++c) _mm512_store_si512(m.q + 64 * c, s.q[c]);
        _mm256_store_ps(m.scale, s.scale);
        if constexpr (OFFSET<T>) _mm256_store_ps(m.offset, s.offset);
    }
    __asm__ volatile("" : "+m"(m));
    UNROLL for (int i = 0; i < 16; ++i) {
        const __m512 code = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(m.q + 16 * i))));
        const __m512 scale = _mm512_set1_ps(m.scale[i / EACH]);
        put(16 * i, OFFSET<T> ? _mm512_fmadd_ps(code, scale, _mm512_set1_ps(m.offset[i / EACH])) : _mm512_mul_ps(code, scale));
    }
}

// ---- One row

// E4M3 scales as float32. The bytes hold no sign and no NaN.
AVX512 INLINE __m512 e4m3(__m128i bytes) {
    const __m512i b = _mm512_slli_epi32(_mm512_cvtepu8_epi32(bytes), 20);
    const __mmask16 small = _mm512_cmplt_epi32_mask(b, _mm512_set1_epi32(8 << 20));  // subnormal: put on 2^-6, and that taken off
    const __m512i v = _mm512_mask_add_epi32(_mm512_add_epi32(b, _mm512_set1_epi32(120 << 23)), small, b, _mm512_set1_epi32(121 << 23));
    return _mm512_mask_sub_ps(_mm512_castsi512_ps(v), small, _mm512_castsi512_ps(v), _mm512_set1_ps(0.015625f));
}

// The scales of row r, given those of its expert.
template <Type T>
INLINE const uint8_t* scales_of(const uint8_t* expert, int r, int k) {
    return T == NVFP4 ? expert + size_t(r) * (k / 16)
          : T == FP8_ROW ? expert + size_t(r) * 4 : T == FP8_BLOCK ? expert + size_t(r / 128) * ((k + 127) / 128) * 4
         : T == MXFP4 ? expert + size_t(r) * (k / 32) : expert;
}

// Calls put(column - col, 16 weights) for `cols` columns from `col` on, both whole blocks. w and scale are where the row begins.
template <Type T, class F>
AVX512 INLINE void decode_row(const uint8_t* w, const uint8_t* scale, float global, int col, int cols, F put) {
    w += row_bytes(T, col);
    // In all formats four or more calls are written out in a row, so that sums in turn can stay in registers.
    if constexpr (T == BF16) {
        const auto one = [&](int j) AVX512 INLINE_LAMBDA {
            put(j, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(load32(w + 2 * j)), 16)));
        };
        int j = 0;
        for (; j + 64 <= cols; j += 64) UNROLL for (int i = 0; i < 4; ++i) one(j + 16 * i);
        for (; j < cols; j += 16) one(j);
    } else if constexpr (T == NVFP4) {
        const __m512 table = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
        const __m512i shift = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
        const __m512 over = _mm512_set1_ps(1.f / global);
        alignas(64) float s[16];
        const auto one = [&](int j, int b) AVX512 INLINE_LAMBDA {
            // eight codes a word: each lane shifts its own to the bottom, and the permute reads four bits
            const uint8_t* at = w + (j + 16 * b) / 2;
            const __m512i word = _mm512_mask_set1_epi32(_mm512_set1_epi32(read<int>(at)), 0xff00, read<int>(at + 4));
            put(j + 16 * b, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srlv_epi32(word, shift), table), _mm512_set1_ps(s[b])));
        };
        scale += col / 16;
        int j = 0;
        for (; j + 256 <= cols; j += 256) {
            _mm512_store_ps(s, _mm512_mul_ps(e4m3(load16(scale + j / 16)), over));
            __asm__ volatile("" : "+m"(s));
            UNROLL for (int b = 0; b < 16; ++b) one(j, b);
        }
        if (j < cols) {
            const int blocks = (cols - j) / 16;
            _mm512_store_ps(s, _mm512_mul_ps(e4m3(_mm_maskz_loadu_epi8(__mmask16((1u << blocks) - 1), scale + j / 16)), over));
            for (int b = 0; b < blocks; ++b) one(j, b);
        }
    } else if constexpr (T == MXFP4) {
        const __m512 table = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
        const __m512i shift = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
        scale += col / 32;
        const auto one = [&](int j) AVX512 INLINE_LAMBDA {  // 32 columns
            const uint32_t power = scale[j / 32];
            const __m512 s = _mm512_castsi512_ps(_mm512_set1_epi32(power ? int(power << 23) : 0x00400000));  // 2^-127 is subnormal
            UNROLL for (int i = 0; i < 2; ++i) {
                const uint8_t* at = w + j / 2 + 8 * i;
                const __m512i word = _mm512_mask_set1_epi32(_mm512_set1_epi32(read<int>(at)), 0xff00, read<int>(at + 4));
                put(j + 16 * i, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srlv_epi32(word, shift), table), s));
            }
        };
        int j = 0;
        for (; j + 128 <= cols; j += 128) UNROLL for (int i = 0; i < 4; ++i) one(j + 32 * i);
        for (; j < cols; j += 32) one(j);
    } else if constexpr (is_fp8(T)) {
        // E4M3 in the place of a float16's upper bits is 2^-8 of its value, and converted without a detour for subnormals.
        for (int j = 0; j < cols; j += 128) {
            const __m512 s = _mm512_set1_ps(read<float>(scale + (T == FP8_BLOCK ? (col + j) / 128 * 4 : 0)) * 256.f);
            const auto one = [&](int i) AVX512 INLINE_LAMBDA {
                const __m256i code = _mm256_and_si256(_mm256_slli_epi16(_mm256_cvtepi8_epi16(load16(w + j + i)), 7), _mm256_set1_epi16(int16_t(0xbf80)));
                put(j + i, _mm512_mul_ps(_mm512_cvtph_ps(code), s));
            };
            if (cols - j >= 128) UNROLL for (int i = 0; i < 128; i += 16) one(i);
            else for (int i = 0; i < cols - j; i += 16) one(i);
        }
    } else if constexpr (T == Q8_0) {
        alignas(32) float d[8];
        const auto one = [&](int j, int b) AVX512 INLINE_LAMBDA {
            UNROLL for (int i = 0; i < 2; ++i) {
                const __m512i code = _mm512_cvtepi8_epi32(load16(w + j / 32 * 34 + 34 * b + 2 + 16 * i));
                put(j + 32 * b + 16 * i, _mm512_mul_ps(_mm512_cvtepi32_ps(code), _mm512_set1_ps(d[b])));
            }
        };
        for (int j = 0; j < cols; j += 256) {
            const int blocks = cols - j < 256 ? (cols - j) / 32 : 8;
            // the scales of eight blocks, each with the two bytes behind it, which are the block's own
            const __m256i at = _mm256_setr_epi32(0, 34, 68, 102, 136, 170, 204, 238);
            const __m256i two = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), __mmask8((1u << blocks) - 1), at, w + j / 32 * 34, 1);
            _mm256_store_ps(d, _mm256_cvtph_ps(_mm256_cvtepi32_epi16(two)));
            __asm__ volatile("" : "+m"(d));
            if (blocks == 8) UNROLL for (int b = 0; b < 8; ++b) one(j, b);
            else for (int b = 0; b < blocks; ++b) one(j, b);
        }
    } else {
        constexpr int BYTES = block_bytes(T) * (256 / block_columns(T));
        int j = 0;
        for (; j + 256 <= cols; j += 256, w += BYTES) weights<T>(w, [&](int i, __m512 v) AVX512 INLINE_LAMBDA { put(j + i, v); });
        if constexpr (!SUPER<T>) {
            if (j < cols) {
                uint8_t part[BYTES] = {};
                std::memcpy(part, w, row_bytes(T, cols - j));
                weights<T>(part, [&](int i, __m512 v) AVX512 INLINE_LAMBDA {
                    if (j + i < cols) put(j + i, v);
                });
            }
        }
    }
}

}  // namespace
}  // namespace moe_tr_infer
