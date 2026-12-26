// The weights of an expert's row as float32, 16 at a time, straight from the checkpoint's bytes.
// The layouts of the blocks are ggml's (MIT, see LICENSE).
#pragma once
#include <cstring>
#include <immintrin.h>

#include "moe_step.h"

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl")))
#define INLINE inline __attribute__((always_inline))
#define INLINE_LAMBDA __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace moe_step {
namespace {

constexpr size_t row_bytes(Type t, int k) { return t == Q8_0 ? size_t(k) / 32 * 34 : t == Q4_K ? size_t(k) / 256 * 144 : t == Q6_K ? size_t(k) / 256 * 210 : size_t(k) / 2; }

// Where a row begins; NVFP4: `over` is 1 / global.
struct Row {
    const uint8_t* data;
    const uint8_t* scale;
    float over;
};

template <class T>
INLINE T read(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
AVX512 INLINE __m128i load16(const uint8_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
AVX512 INLINE __m256i load32(const uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
AVX512 INLINE float half(const uint8_t* p) { return _cvtsh_ss(read<uint16_t>(p)); }

// Scales go through memory before they are broadcast: from there that costs a load, from a register the shuffle port, which is
// what limits these loops. This keeps the compiler from undoing it.
#define KEEP(v) __asm__ volatile("" : "+m"(v))

// The scales of `count` Q8_0 blocks (at most 8) from `w` on.
AVX512 INLINE void q8_scales(const uint8_t* w, int count, float (&scale)[8]) {
    const __m256i at = _mm256_setr_epi32(0, 34, 68, 102, 136, 170, 204, 238);
    // each with the two bytes behind it, which are the block's own
    const __m256i two = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), __mmask8((1u << count) - 1), at, w, 1);
    _mm256_store_ps(scale, _mm256_cvtph_ps(_mm256_cvtepi32_epi16(two)));
    KEEP(scale);
}
AVX512 INLINE __m512 codes16(const uint8_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load16(p))); }

// d times eight bytes, the first four in `low`.
AVX512 INLINE __m256 bytes8(uint32_t low, uint32_t high, float d) {
    return _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(uint64_t(high) << 32 | low)))));
}

// E4M3 scales as float32. The bytes hold no sign and no NaN.
AVX512 INLINE __m512 e4m3(__m128i bytes) {
    const __m512i b = _mm512_slli_epi32(_mm512_cvtepu8_epi32(bytes), 20);
    const __mmask16 small = _mm512_cmplt_epi32_mask(b, _mm512_set1_epi32(8 << 20));  // subnormal: put on 2^-6, and that taken off
    const __m512i v = _mm512_mask_add_epi32(_mm512_add_epi32(b, _mm512_set1_epi32(120 << 23)), small, b, _mm512_set1_epi32(121 << 23));
    return _mm512_mask_sub_ps(_mm512_castsi512_ps(v), small, _mm512_castsi512_ps(v), _mm512_set1_ps(0.015625f));
}

// Calls put(column - col, 16 weights) for `cols` columns from `col` on, both whole blocks. Four or more calls are written out
// in a row, so that sums in turn can stay in registers.
template <Type T, class F>
AVX512 INLINE void decode(const Row& row, int col, int cols, F put) {
    const uint8_t* w = row.data + row_bytes(T, col);
    if constexpr (T == Q8_0) {
        for (int j = 0; j < cols; j += 256, w += 272) {
            const int blocks = cols - j < 256 ? (cols - j) / 32 : 8;
            alignas(32) float d[8];
            q8_scales(w, blocks, d);
            const auto one = [&](int b) AVX512 INLINE_LAMBDA {
                UNROLL for (int i = 0; i < 2; ++i) put(j + 32 * b + 16 * i, _mm512_mul_ps(codes16(w + 34 * b + 2 + 16 * i), _mm512_set1_ps(d[b])));
            };
            if (blocks == 8) UNROLL for (int b = 0; b < 8; ++b) one(b);
            else for (int b = 0; b < blocks; ++b) one(b);
        }
    } else if constexpr (T == Q4_K) {
        for (int j = 0; j < cols; j += 256, w += 144) {
            const uint32_t a = read<uint32_t>(w + 4), b = read<uint32_t>(w + 8), c = read<uint32_t>(w + 12);
            alignas(32) float scale[8], minus[8];
            _mm256_store_ps(scale, bytes8(a & 0x3f3f3f3f, (c & 0x0f0f0f0f) | (a >> 2 & 0x30303030), half(w)));
            _mm256_store_ps(minus, bytes8(b & 0x3f3f3f3f, (c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030), half(w + 2)));
            KEEP(scale);
            KEEP(minus);
            const __m512 code = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            UNROLL for (int p = 0; p < 4; ++p) {
                // 32 columns have only 16 different weights: they are a register, and the codes look them up
                const __m512 low = _mm512_fmsub_ps(code, _mm512_set1_ps(scale[2 * p]), _mm512_set1_ps(minus[2 * p]));
                const __m512 high = _mm512_fmsub_ps(code, _mm512_set1_ps(scale[2 * p + 1]), _mm512_set1_ps(minus[2 * p + 1]));
                UNROLL for (int h = 0; h < 2; ++h) {
                    const __m512i q = _mm512_cvtepu8_epi32(load16(w + 16 + 32 * p + 16 * h));  // the permute reads the low four bits
                    put(j + 64 * p + 16 * h, _mm512_permutexvar_ps(q, low));
                    put(j + 64 * p + 32 + 16 * h, _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), high));
                }
            }
        }
    } else if constexpr (T == Q6_K) {
        for (int j = 0; j < cols; j += 256, w += 210) {
            alignas(64) int8_t q[256];
            alignas(64) float scale[16];
            UNROLL for (int c = 0; c < 4; ++c) {
                const __m512i v = _mm512_loadu_si512(w + 64 * (c / 2));
                const __m512i low = _mm512_and_si512(c % 2 ? _mm512_srli_epi16(v, 4) : v, _mm512_set1_epi8(15));
                const __m256i two = load32(w + 128 + 32 * (c / 2));  // 2 bits each: fields 2 (c % 2) and the next
                const __m512i high = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_srli_epi16(two, c % 2 * 4)), _mm256_srli_epi16(two, c % 2 * 4 + 2), 1);
                const __m512i code = _mm512_or_si512(low, _mm512_slli_epi16(_mm512_and_si512(high, _mm512_set1_epi8(3)), 4));
                _mm512_store_si512(q + 64 * c, _mm512_sub_epi8(code, _mm512_set1_epi8(32)));
            }
            _mm512_store_ps(scale, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load16(w + 192))), _mm512_set1_ps(half(w + 208))));
            KEEP(q);
            KEEP(scale);
            UNROLL for (int i = 0; i < 16; ++i) put(j + 16 * i, _mm512_mul_ps(codes16(reinterpret_cast<const uint8_t*>(q) + 16 * i), _mm512_set1_ps(scale[i])));
        }
    } else {
        const __m512 table = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
        const __m512i shift = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
        const __m512 over = _mm512_set1_ps(row.over);
        const uint8_t* scale = row.scale + col / 16;
        alignas(64) float s[16];
        const auto one = [&](int j, int b) AVX512 INLINE_LAMBDA {
            // eight codes a word: each lane shifts its own to the bottom, and the permute reads four bits
            const uint8_t* at = w + j / 2 + 8 * b;
            const __m512i word = _mm512_mask_set1_epi32(_mm512_set1_epi32(read<int>(at)), 0xff00, read<int>(at + 4));
            put(j + 16 * b, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srlv_epi32(word, shift), table), _mm512_set1_ps(s[b])));
        };
        int j = 0;
        for (; j + 256 <= cols; j += 256) {
            _mm512_store_ps(s, _mm512_mul_ps(e4m3(load16(scale + j / 16)), over));
            KEEP(s);
            UNROLL for (int b = 0; b < 16; ++b) one(j, b);
        }
        if (j < cols) {  // not in the loop, where a sum chosen at run time would keep all of them out of the registers
            const int blocks = (cols - j) / 16;
            _mm512_store_ps(s, _mm512_mul_ps(e4m3(_mm_maskz_loadu_epi8(__mmask16((1u << blocks) - 1), scale + j / 16)), over));
            for (int b = 0; b < blocks; ++b) one(j, b);
        }
    }
}

}  // namespace
}  // namespace moe_step
