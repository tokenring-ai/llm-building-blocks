// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67: engine/src/kernels/cpu/tq_states.hpp, tq_cpu.cpp, tq_avx2.cpp and
// tq_avx512.cpp, written there by Laurent Zuijdwijk (four weights a state) and Kevin Read (two weights a state). Changed for
// llm-building-blocks: no environment switches and no experimental types; the caller brings the memory; any width and number of tokens;
// the activations are rounded here and lie block by block. New here: `mul` and `decode`, which use the codebook's float16 values as they are.
//
// How a block of 128 weights is read: its 32 or 64 states in scalar code (one 32-bit read, a shift and a mask each), then a table
// that has the four weights of every state, 8 bytes in one load. No hash is computed. A block is decoded once for up to 8 tokens
// (mul_q8) or for all of them (mul).
#include "gyro_matmul.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

#include "gyro_codebook.h"

#define AVX2 __attribute__((target("avx2,fma,f16c")))
#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
#define INLINE inline __attribute__((always_inline))

namespace gyro {
namespace {

constexpr int kStates = 32768, kGroup = 8;  // tokens for which mul_q8 decodes a block once
constexpr int kChunk = 1024, kRows = 4;     // mul: columns and rows decoded at a time

struct Format {
    int bits, steps;
};
constexpr Format format(int type) {
    return type == TQ2_T ? Format{8, 32} : type == TQK6 ? Format{6, 32} : type == TQK7 ? Format{7, 32}
         : type == TQP5 ? Format{5, 64} : type == TQP6 ? Format{6, 64} : type == TQP7 ? Format{7, 64} : Format{0, 0};
}
template <int T> constexpr int kBits = format(T).bits;
template <int T> constexpr int kSteps = format(T).steps;
template <int T> constexpr int kStream = kBits<T> * kSteps<T> / 8;  // bytes

INLINE uint32_t load32(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
INLINE uint16_t load16(const void* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// The windows that run past the end of the stream read this: its last four bytes, then its first four.
template <int T> INLINE uint64_t wrap(const uint8_t* s) { return uint64_t(load32(s)) << 32 | load32(s + kStream<T> - 4); }

// The state of step t, which is a constant once the loops are unrolled.
template <int T> INLINE uint32_t state(const uint8_t* s, uint64_t wrapped, int t) {
    if constexpr (T == TQ2_T) {
        return (uint32_t(s[(t + 31) & 31]) << 8 | s[t]) & 0x7fff;
    } else {
        const int first = (kSteps<T> - 1 - t) * kBits<T>, byte = first >> 3;
        const uint32_t v = byte + 4 <= kStream<T> ? load32(s + byte) >> (first & 7) : uint32_t(wrapped >> (first - 8 * (kStream<T> - 4)));
        return v & 0x7fff;
    }
}

AVX2 float from_half(uint16_t h) { return _cvtsh_ss(h); }

const int16_t* codes16(const void* tables) { return static_cast<const int16_t*>(tables); }
const float* codes32(const void* tables) { return reinterpret_cast<const float*>(static_cast<const int16_t*>(tables) + 4 * kStates); }

// ---- mul_q8: the weights as int16 at 2^13 times their size, the activations as int8 held in int16. Of each 32 columns the sum
// is exact in int32; then four chains of float32, one for each 32 columns of a block, in the same order on every path.
// The activations of a group of m tokens are [block][token][128]: read in order, and never a power of two apart.

// The rows of four states' weights: a load and three broadcast loads blended in, which need no shuffle.
AVX2 INLINE __m256i four(const long long* table, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(table + a)));
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(table[b]), 0x0c);
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(table[c]), 0x30);
    return _mm256_blend_epi32(v, _mm256_set1_epi64x(table[d]), 0xc0);
}
// Weights 16 i .. 16 i + 15 of a block. Of two weights a state, a row of the table has them first.
template <int T> AVX2 INLINE __m256i sixteen(const int16_t* codes, const uint8_t* s, uint64_t w, int i) {
    if constexpr (kSteps<T> == 32) {
        const long long* table = reinterpret_cast<const long long*>(codes);
        return four(table, state<T>(s, w, 4 * i), state<T>(s, w, 4 * i + 1), state<T>(s, w, 4 * i + 2), state<T>(s, w, 4 * i + 3));
    } else {
        const auto pair = [&](int t) { return load32(codes + 4 * state<T>(s, w, 8 * i + t)); };
        return _mm256_setr_epi32(pair(0), pair(1), pair(2), pair(3), pair(4), pair(5), pair(6), pair(7));
    }
}

template <int T>
AVX2 void rows_q8_avx2(const int16_t* codes, const uint8_t* W, int n, int k, const int16_t* q, const float* scale, int m, float* y) {
    const int blocks = k / 128;
    for (int r = 0; r < n; ++r) {
        __m128 sum[kGroup];
        for (int t = 0; t < m; ++t) sum[t] = _mm_setzero_ps();
        for (int b = 0; b < blocks; ++b, W += 2 + kStream<T>) {
            const uint8_t* s = W + 2;
            const uint64_t ring = wrap<T>(s);
            __m256i w[8];
#pragma GCC unroll 8
            for (int i = 0; i < 8; ++i) w[i] = sixteen<T>(codes, s, ring, i);
            const __m128 d = _mm_set1_ps(from_half(load16(W)));
            for (int t = 0; t < m; ++t) {
                const __m256i* a = reinterpret_cast<const __m256i*>(q + 128 * (size_t(b) * m + t));
                __m256i p[4];
#pragma GCC unroll 4
                for (int i = 0; i < 4; ++i)
                    p[i] = _mm256_add_epi32(_mm256_madd_epi16(w[2 * i], _mm256_load_si256(a + 2 * i)),
                                            _mm256_madd_epi16(w[2 * i + 1], _mm256_load_si256(a + 2 * i + 1)));
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
                const __m128i total = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 f = _mm_mul_ps(d, _mm_load_ps(scale + 4 * (size_t(b) * m + t)));
                sum[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(total), f, sum[t]);
            }
        }
        for (int t = 0; t < m; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, sum[t]);
            y[size_t(t) * n + r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192);
        }
    }
}

// Four vectors of partial sums to the four sums.
AVX512 INLINE __m128i reduce(__m512i a, __m512i b, __m512i c, __m512i d) {
    const __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    const __m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    const __m512i all = _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
    const __m256i half = _mm256_add_epi32(_mm512_castsi512_si256(all), _mm512_extracti64x4_epi64(all, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
}

template <int T>
AVX512 void rows_q8_avx512(const int16_t* codes, const uint8_t* W, int n, int k, const int16_t* q, const float* scale, int m, float* y) {
    const int blocks = k / 128;
    for (int r = 0; r < n; ++r) {
        __m128 sum[kGroup];
        for (int t = 0; t < m; ++t) sum[t] = _mm_setzero_ps();
        for (int b = 0; b < blocks; ++b, W += 2 + kStream<T>) {
            const uint8_t* s = W + 2;
            const uint64_t ring = wrap<T>(s);
            __m512i w[4];
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i)
                w[i] = _mm512_inserti64x4(_mm512_castsi256_si512(sixteen<T>(codes, s, ring, 2 * i)), sixteen<T>(codes, s, ring, 2 * i + 1), 1);
            const __m128 d = _mm_set1_ps(from_half(load16(W)));
            for (int t = 0; t < m; ++t) {
                const int16_t* a = q + 128 * (size_t(b) * m + t);
                const __m512i zero = _mm512_setzero_si512();
                const __m128i total = reduce(_mm512_dpwssd_epi32(zero, w[0], _mm512_load_si512(a)), _mm512_dpwssd_epi32(zero, w[1], _mm512_load_si512(a + 32)),
                                             _mm512_dpwssd_epi32(zero, w[2], _mm512_load_si512(a + 64)), _mm512_dpwssd_epi32(zero, w[3], _mm512_load_si512(a + 96)));
                const __m128 f = _mm_mul_ps(d, _mm_load_ps(scale + 4 * (size_t(b) * m + t)));
                sum[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(total), f, sum[t]);
            }
        }
        for (int t = 0; t < m; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, sum[t]);
            y[size_t(t) * n + r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192);
        }
    }
}

// One token to ggml's Q8_0, halves away from zero. Its blocks of 128 are `stride` blocks apart in q and scale.
AVX2 void round_activations(const float* x, int k, int stride, int16_t* q, float* scale) {
    const __m256 sign = _mm256_set1_ps(-0.0f), half = _mm256_set1_ps(0.5f);
    for (int j = 0; j < k; j += 32) {
        const size_t block = size_t(j / 128) * stride;
        int16_t* to = q + 128 * block + j % 128;
        __m256 v[4], top = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(x + j + 8 * i);
            top = _mm256_max_ps(top, _mm256_andnot_ps(sign, v[i]));
        }
        __m128 a = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps(top, 1));
        a = _mm_max_ps(a, _mm_movehl_ps(a, a));
        a = _mm_max_ss(a, _mm_movehdup_ps(a));
        const float d = _mm_cvtss_f32(a) / 127, inverse = d > 0 ? 1.0f / d : 0.0f;
        scale[4 * block + j % 128 / 32] = from_half(_cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        for (int i = 0; i < 4; ++i) {
            const __m256 p = _mm256_mul_ps(v[i], _mm256_set1_ps(inverse));
            const __m256 cut = _mm256_round_ps(p, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __m256 more = _mm256_cmp_ps(_mm256_andnot_ps(sign, _mm256_sub_ps(p, cut)), half, _CMP_GE_OQ);
            const __m256 one = _mm256_or_ps(_mm256_and_ps(p, sign), _mm256_set1_ps(1));
            const __m256i c = _mm256_cvtps_epi32(_mm256_add_ps(cut, _mm256_and_ps(more, one)));
            _mm_store_si128(reinterpret_cast<__m128i*>(to + 8 * i), _mm_packs_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1)));
        }
    }
}

// ---- mul: the weights as float32, which has them exactly.

template <int T> AVX2 void decode_avx2(const float* codes, const uint8_t* W, int k, float* w) {
    for (int b = 0; b < k / 128; ++b, W += 2 + kStream<T>) {
        const uint64_t ring = wrap<T>(W + 2);
        const float d = from_half(load16(W));
#pragma GCC unroll 16
        for (int i = 0; i < 16; ++i) {
            const auto at = [&](int t) { return codes + 4 * state<T>(W + 2, ring, t); };
            __m256 v;
            if constexpr (kSteps<T> == 32) {
                v = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(at(2 * i))), _mm_load_ps(at(2 * i + 1)), 1);
            } else {
                const auto two = [&](int t) { return _mm_loadh_pi(_mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(at(t)))), reinterpret_cast<const __m64*>(at(t + 1))); };
                v = _mm256_insertf128_ps(_mm256_castps128_ps256(two(4 * i)), two(4 * i + 2), 1);
            }
            _mm256_storeu_ps(w + 128 * b + 8 * i, _mm256_mul_ps(_mm256_set1_ps(d), v));
        }
    }
}

AVX2 INLINE float total(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}

// y[t][r] += w[r] . x[t] for R rows and M tokens over some columns, a multiple of 128.
template <int R, int M>
AVX2 void dots_avx2(const float* w, const float* x, size_t k, int columns, float* y, size_t n) {
    constexpr int L = R * M < 4 ? 4 : R * M < 8 ? 2 : 1;  // vectors a sum, so that each core cycle has work
    __m256 sum[R][M][L];
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < M; ++t)
            for (int l = 0; l < L; ++l) sum[r][t][l] = _mm256_setzero_ps();
    for (int j = 0; j < columns; j += 8 * L)
#pragma GCC unroll 4
        for (int l = 0; l < L; ++l)
#pragma GCC unroll 4
            for (int t = 0; t < M; ++t) {
                const __m256 a = _mm256_loadu_ps(x + t * k + j + 8 * l);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) sum[r][t][l] = _mm256_fmadd_ps(a, _mm256_load_ps(w + r * kChunk + j + 8 * l), sum[r][t][l]);
            }
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < M; ++t) {
            for (int l = 1; l < L; ++l) sum[r][t][0] = _mm256_add_ps(sum[r][t][0], sum[r][t][l]);
            y[t * n + r] += total(sum[r][t][0]);
        }
}

template <int R, int M>
AVX512 void dots_avx512(const float* w, const float* x, size_t k, int columns, float* y, size_t n) {
    constexpr int L = R * M < 4 ? 4 : R * M < 8 ? 2 : 1;
    __m512 sum[R][M][L];
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < M; ++t)
            for (int l = 0; l < L; ++l) sum[r][t][l] = _mm512_setzero_ps();
    for (int j = 0; j < columns; j += 16 * L)
#pragma GCC unroll 4
        for (int l = 0; l < L; ++l)
#pragma GCC unroll 4
            for (int t = 0; t < M; ++t) {
                const __m512 a = _mm512_loadu_ps(x + t * k + j + 16 * l);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) sum[r][t][l] = _mm512_fmadd_ps(a, _mm512_load_ps(w + r * kChunk + j + 16 * l), sum[r][t][l]);
            }
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < M; ++t) {
            for (int l = 1; l < L; ++l) sum[r][t][0] = _mm512_add_ps(sum[r][t][0], sum[r][t][l]);
            y[t * n + r] += _mm512_reduce_add_ps(sum[r][t][0]);
        }
}

using Dots = void (*)(const float*, const float*, size_t, int, float*, size_t);
constexpr Dots kDots[2][kRows][4] = {
    {{dots_avx2<1, 1>, dots_avx2<1, 2>, dots_avx2<1, 3>, dots_avx2<1, 4>},
     {dots_avx2<2, 1>, dots_avx2<2, 2>, dots_avx2<2, 3>, dots_avx2<2, 4>},
     {dots_avx2<3, 1>, dots_avx2<3, 2>, dots_avx2<3, 3>, nullptr},
     {dots_avx2<4, 1>, dots_avx2<4, 2>, nullptr, nullptr}},
    {{dots_avx512<1, 1>, dots_avx512<1, 2>, dots_avx512<1, 3>, dots_avx512<1, 4>},
     {dots_avx512<2, 1>, dots_avx512<2, 2>, dots_avx512<2, 3>, dots_avx512<2, 4>},
     {dots_avx512<3, 1>, dots_avx512<3, 2>, dots_avx512<3, 3>, dots_avx512<3, 4>},
     {dots_avx512<4, 1>, dots_avx512<4, 2>, dots_avx512<4, 3>, dots_avx512<4, 4>}},
};

template <class F> void with_type(int type, F&& f) {
    switch (type) {
        case TQ2_T: return f(std::integral_constant<int, TQ2_T>{});
        case TQK6: return f(std::integral_constant<int, TQK6>{});
        case TQK7: return f(std::integral_constant<int, TQK7>{});
        case TQP5: return f(std::integral_constant<int, TQP5>{});
        case TQP6: return f(std::integral_constant<int, TQP6>{});
        case TQP7: return f(std::integral_constant<int, TQP7>{});
    }
}

}  // namespace

Isa best() {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c")) return Isa::none;
    const bool wide = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
                      __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
    return wide ? Isa::avx512 : Isa::avx2;
}

size_t block_bytes(int type) {
    const Format f = format(type);
    return f.bits ? 2 + size_t(f.bits) * f.steps / 8 : 0;
}

size_t scratch_bytes(int k, int m) {
    if (m > kGroup) m = kGroup;
    const size_t rounded = size_t(m) * k * sizeof(int16_t) + size_t(m) * (k / 32) * sizeof(float), weights = kRows * kChunk * sizeof(float);
    return ((rounded > weights ? rounded : weights) + 63) / 64 * 64;
}

void fill_tables(void* tables) {
    int16_t* i = static_cast<int16_t*>(tables);
    float* f = reinterpret_cast<float*>(i + 4 * kStates);
    for (uint32_t s = 0; s < kStates; ++s) {
        const uint32_t x = s * 0x9e3779b1u, points[2] = {x >> 21, x >> 10 & 2047};
        for (int j = 0; j < 4; ++j, ++i, ++f) {
            *f = from_half(gyro_codebook[2 * points[j / 2] + j % 2]);
            const float v = *f * 8192;  // exact
            *i = int16_t(v < 0 ? v - 0.5f : v + 0.5f);
        }
    }
}

void decode(Isa, const void* tables, int type, const uint8_t* W, int n, int k, float* w) {
    with_type(type, [&](auto t) {
        for (int r = 0; r < n; ++r) decode_avx2<t()>(codes32(tables), W + r * (k / 128 * block_bytes(type)), k, w + size_t(r) * k);
    });
}

void mul(Isa isa, const void* tables, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch) {
    float* w = static_cast<float*>(scratch);
    const size_t row = k / 128 * block_bytes(type);
    const bool wide = isa == Isa::avx512;
    for (size_t i = 0; i < size_t(m) * n; ++i) y[i] = 0;
    with_type(type, [&](auto type_c) {
        for (int j = 0; j < k; j += kChunk) {
            const int columns = k - j < kChunk ? k - j : kChunk;
            for (int r = 0; r < n; r += kRows) {
                const int rows = n - r < kRows ? n - r : kRows;
                for (int i = 0; i < rows; ++i) decode_avx2<type_c()>(codes32(tables), W + (r + i) * row + j / 128 * block_bytes(type), columns, w + i * kChunk);
                const int most = wide ? 4 : rows == 4 ? 2 : rows == 3 ? 3 : 4;  // tokens that the registers have room for
                for (int t = 0; t < m; t += most) {
                    const int tokens = m - t < most ? m - t : most;
                    kDots[wide][rows - 1][tokens - 1](w, x + size_t(t) * k + j, k, columns, y + size_t(t) * n + r, n);
                }
            }
        }
    });
}

void mul_q8(Isa isa, const void* tables, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch) {
    int16_t* q = static_cast<int16_t*>(scratch);
    float* scale = reinterpret_cast<float*>(q + size_t(m < kGroup ? m : kGroup) * k);
    with_type(type, [&](auto type_c) {
        auto rows = rows_q8_avx2<type_c()>;
        // Two weights a state: putting a vector together takes most of the time, and the AVX2 kernel was the faster one on AVX-512 too.
        if constexpr (kSteps<type_c()> == 32) {
            if (isa == Isa::avx512) rows = rows_q8_avx512<type_c()>;
        }
        for (int t = 0; t < m; t += kGroup) {
            const int tokens = m - t < kGroup ? m - t : kGroup;
            for (int i = 0; i < tokens; ++i) round_activations(x + size_t(t + i) * k, k, tokens, q + 128 * i, scale + 4 * i);
            rows(codes16(tables), W, n, k, q, scale, tokens, y + size_t(t) * n);
        }
    });
}

}  // namespace gyro
