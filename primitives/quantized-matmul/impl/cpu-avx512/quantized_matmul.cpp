// See quantized_matmul.h. Two ways through the matrix:
//
// - a few tokens: row by row, each block decoded into registers and multiplied with every token;
// - more: panels of 32 rows by 256 columns, decoded once into the scratch memory with the 32 rows
//   side by side, then multiplied with all tokens.
//
// The block layouts, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include "quantized_matmul.h"

#include <cstring>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl")))
#define VNNI __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace quantized_matmul_avx512 {
namespace {

constexpr int ROWS = 32, COLS = 256;    // a panel
constexpr int DOT_TOKENS = 4;           // the most tokens a row is multiplied with at once
constexpr int PANEL_MIN = 8, PANEL_MIN_Q8 = 3;  // tokens from which panels are faster
constexpr int TILE = 14, TILE_Q8 = 12;  // tokens of a panel product, two registers each

struct Scratch {
    float* sums;    // [m][ROWS]
    void* panel;    // the decoded panel
    int8_t* codes;  // mul_q8: the activations' codes [m][k], and by 32 columns:
    float* scale;   // [m][k / 32]
    int32_t* sum;   // of the codes, [m][k / 32]
};
size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

struct Panel {
    alignas(64) float w[COLS][ROWS];
};
struct PanelQ8 {
    alignas(64) uint8_t q[COLS / 4][2][64];  // four columns of 16 rows a register, as vpdpbusd takes them
    float scale[COLS / 32][ROWS], minus[COLS / 32][ROWS];
};

Scratch carve(void* p, int k, int m) {
    char* c = static_cast<char*>(p);
    const auto take = [&](size_t bytes) {
        char* at = c;
        c += aligned(bytes);
        return at;
    };
    Scratch s;
    s.sums = reinterpret_cast<float*>(take(size_t(m) * ROWS * 4));
    s.panel = take(sizeof(Panel) > sizeof(PanelQ8) ? sizeof(Panel) : sizeof(PanelQ8));
    s.codes = reinterpret_cast<int8_t*>(take(size_t(m) * k));
    s.scale = reinterpret_cast<float*>(take(size_t(m) * (k / 32) * 4));
    s.sum = reinterpret_cast<int32_t*>(take(size_t(m) * (k / 32) * 4));
    return s;
}

AVX512 INLINE float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// The eight 6-bit scales and minimums of a Q4_K block, a byte each: twelve bytes in, two times eight out.
INLINE void q4k_scales(const uint8_t* block, uint64_t& scale, uint64_t& minus) {
    uint32_t a, b, c;
    std::memcpy(&a, block + 4, 4);
    std::memcpy(&b, block + 8, 4);
    std::memcpy(&c, block + 12, 4);
    const auto join = [](uint32_t low, uint32_t high) { return uint64_t(high) << 32 | low; };
    scale = join(a & 0x3f3f3f3f, (c & 0x0f0f0f0f) | (a >> 2 & 0x30303030));
    minus = join(b & 0x3f3f3f3f, (c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030));
}

// ---- A few tokens, float32 ----

// y[t] = w . x[t] for T tokens
template <int T>
AVX512 void dot_q8_0(const uint8_t* w, int k, const float* x, float* y, size_t ldy) {
    __m512 s[T][2];
    UNROLL for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = _mm512_setzero_ps();
    for (int j = 0; j < k; j += 32, w += 34) {
        _mm_prefetch(reinterpret_cast<const char*>(w + 1024), _MM_HINT_T0);
        const __m512 d = _mm512_set1_ps(half(w));
        const __m512 a = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w + 2)))));
        const __m512 b = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w + 18)))));
        UNROLL for (int t = 0; t < T; ++t) {
            s[t][0] = _mm512_fmadd_ps(a, _mm512_loadu_ps(x + size_t(t) * k + j), s[t][0]);
            s[t][1] = _mm512_fmadd_ps(b, _mm512_loadu_ps(x + size_t(t) * k + j + 16), s[t][1]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(s[t][0], s[t][1]));
}

// A sub-block has only 16 different weights: they are a register, and its codes look them up.
template <int T>
AVX512 void dot_q4_k(const uint8_t* w, int k, const float* x, float* y, size_t ldy) {
    const __m512 code = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512 s[T][4];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int i = 0; i < 4; ++i) s[t][i] = _mm512_setzero_ps();
    for (int j = 0; j < k; j += 256, w += 144) {
        for (int i = 0; i < 192; i += 64) _mm_prefetch(reinterpret_cast<const char*>(w + 1024 + i), _MM_HINT_T0);
        uint64_t sc, mn;
        q4k_scales(w, sc, mn);
        const __m256 scale = _mm256_mul_ps(_mm256_set1_ps(half(w)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(sc)))));
        const __m256 minus = _mm256_mul_ps(_mm256_set1_ps(half(w + 2)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(mn)))));
        alignas(32) float scales[8], minuses[8];
        _mm256_store_ps(scales, scale);
        _mm256_store_ps(minuses, minus);
        for (int p = 0; p < 4; ++p) {
            const __m512 low = _mm512_fmsub_ps(code, _mm512_set1_ps(scales[2 * p]), _mm512_set1_ps(minuses[2 * p]));
            const __m512 high = _mm512_fmsub_ps(code, _mm512_set1_ps(scales[2 * p + 1]), _mm512_set1_ps(minuses[2 * p + 1]));
            UNROLL for (int h = 0; h < 2; ++h) {
                // permutexvar reads the low four bits of each index
                const __m512i q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(w + 16 + 32 * p + 16 * h)));
                const __m512 a = _mm512_permutexvar_ps(q, low), b = _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), high);
                UNROLL for (int t = 0; t < T; ++t) {
                    const float* xt = x + size_t(t) * k + j + 64 * p + 16 * h;
                    s[t][h] = _mm512_fmadd_ps(a, _mm512_loadu_ps(xt), s[t][h]);
                    s[t][2 + h] = _mm512_fmadd_ps(b, _mm512_loadu_ps(xt + 32), s[t][2 + h]);
                }
            }
        }
    }
    UNROLL for (int t = 0; t < T; ++t)
        y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[t][0], s[t][1]), _mm512_add_ps(s[t][2], s[t][3])));
}

// ---- Panels ----

// 16 bytes at `at` of each of 16 rows -> four registers of four columns: dword r is row r's.
AVX512 INLINE void transpose(const uint8_t* const* rows, size_t at, __m512i* out) {
    __m512i v[4];
    UNROLL for (int i = 0; i < 4; ++i) {
        v[i] = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)(rows[i] + at)));
        v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)(rows[i + 4] + at)), 1);
        v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)(rows[i + 8] + at)), 2);
        v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)(rows[i + 12] + at)), 3);
    }
    const __m512i a = _mm512_unpacklo_epi32(v[0], v[1]), b = _mm512_unpackhi_epi32(v[0], v[1]);
    const __m512i c = _mm512_unpacklo_epi32(v[2], v[3]), d = _mm512_unpackhi_epi32(v[2], v[3]);
    out[0] = _mm512_unpacklo_epi64(a, c);
    out[1] = _mm512_unpackhi_epi64(a, c);
    out[2] = _mm512_unpacklo_epi64(b, d);
    out[3] = _mm512_unpackhi_epi64(b, d);
}

// The low byte (at most 63 here) of 16 quadwords, as dwords.
AVX512 INLINE __m512i low_bytes(__m512i a, __m512i b) {
    const __m512i byte = _mm512_set1_epi64(63);
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(_mm512_and_si512(a, byte))),
                              _mm512_cvtepi64_epi32(_mm512_and_si512(b, byte)), 1);
}

// The scale, and for Q4_K the minimum, of every 32 columns of the panel's rows.
template <Type F>
AVX512 INLINE void panel_scales(const uint8_t* const* rows, int cols, float (*scale)[ROWS], float (*minus)[ROWS]) {
    if (F == Q8_0) {
        for (int g = 0; g < cols / 32; ++g) {
            alignas(64) uint16_t h[ROWS];
            for (int r = 0; r < ROWS; ++r) std::memcpy(&h[r], rows[r] + 34 * g, 2);
            for (int r = 0; r < ROWS; r += 16) _mm512_store_ps(scale[g] + r, _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(h + r))));
        }
        return;
    }
    alignas(64) uint64_t sc[ROWS], mn[ROWS];
    alignas(64) uint32_t h[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        std::memcpy(&h[r], rows[r], 4);
        q4k_scales(rows[r], sc[r], mn[r]);
    }
    for (int r = 0; r < ROWS; r += 16) {
        const __m512i both = _mm512_load_si512(h + r);
        const __m512 d = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(both));
        const __m512 dmin = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(both, 16)));
        __m512i s0 = _mm512_load_si512(sc + r), s1 = _mm512_load_si512(sc + r + 8);
        __m512i m0 = _mm512_load_si512(mn + r), m1 = _mm512_load_si512(mn + r + 8);
        for (int g = 0; g < 8; ++g) {
            _mm512_store_ps(scale[g] + r, _mm512_mul_ps(d, _mm512_cvtepi32_ps(low_bytes(s0, s1))));
            _mm512_store_ps(minus[g] + r, _mm512_mul_ps(dmin, _mm512_cvtepi32_ps(low_bytes(m0, m1))));
            s0 = _mm512_srli_epi64(s0, 8), s1 = _mm512_srli_epi64(s1, 8);
            m0 = _mm512_srli_epi64(m0, 8), m1 = _mm512_srli_epi64(m1, 8);
        }
    }
}

// Byte B of each dword, signed.
template <int B>
AVX512 INLINE __m512 column(__m512i v) {
    return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 24 - 8 * B), 24));
}

// Four columns of 16 rows, w = scale * code - minus.
AVX512 INLINE void store4(float (*w)[ROWS], __m512i v, __m512 scale, __m512 minus) {
    _mm512_store_ps(w[0], _mm512_fmsub_ps(column<0>(v), scale, minus));
    _mm512_store_ps(w[1], _mm512_fmsub_ps(column<1>(v), scale, minus));
    _mm512_store_ps(w[2], _mm512_fmsub_ps(column<2>(v), scale, minus));
    _mm512_store_ps(w[3], _mm512_fmsub_ps(column<3>(v), scale, minus));
}

template <Type F>
INLINE void prefetch(const uint8_t* const* rows) {
    constexpr int bytes = F == Q8_0 ? 272 : 144;
    for (int r = 0; r < ROWS; ++r)
        for (int i = 0; i < bytes; i += 64) _mm_prefetch(reinterpret_cast<const char*>(rows[r] + bytes + i), _MM_HINT_T0);
}

// The panel of 32 rows from rows[r] on, for the float32 and for the 8-bit product.
template <Type F>
AVX512 void decode(const uint8_t* const* rows, int cols, Panel& p) {
    prefetch<F>(rows);
    alignas(64) float scale[COLS / 32][ROWS], minus[COLS / 32][ROWS];
    panel_scales<F>(rows, cols, scale, minus);
    const __m512i low = _mm512_set1_epi8(15);
    __m512i v[4];
    for (int r = 0; r < ROWS; r += 16) {
        const auto w = [&](int col) { return reinterpret_cast<float(*)[ROWS]>(&p.w[col][r]); };
        if (F == Q8_0) {
            for (int j = 0; j < cols; j += 16) {
                transpose(rows + r, j / 32 * 34 + 2 + j % 32, v);
                const __m512 s = _mm512_load_ps(scale[j / 32] + r);
                UNROLL for (int i = 0; i < 4; ++i) store4(w(j + 4 * i), v[i], s, _mm512_setzero_ps());
            }
        } else {
            for (int j = 0; j < COLS; j += j % 32 ? 48 : 16) {  // the first of each 64 columns' two sub-blocks
                transpose(rows + r, 16 + j / 64 * 32 + j % 64, v);
                const int g = j / 32;
                const __m512 s0 = _mm512_load_ps(scale[g] + r), m0 = _mm512_load_ps(minus[g] + r);
                const __m512 s1 = _mm512_load_ps(scale[g + 1] + r), m1 = _mm512_load_ps(minus[g + 1] + r);
                UNROLL for (int i = 0; i < 4; ++i) {
                    store4(w(j + 4 * i), _mm512_and_si512(v[i], low), s0, m0);
                    store4(w(j + 4 * i + 32), _mm512_and_si512(_mm512_srli_epi16(v[i], 4), low), s1, m1);
                }
            }
        }
    }
}

template <Type F>
AVX512 void decode(const uint8_t* const* rows, int cols, PanelQ8& p) {
    prefetch<F>(rows);
    panel_scales<F>(rows, cols, p.scale, p.minus);
    const __m512i low = _mm512_set1_epi8(15), flip = _mm512_set1_epi8(-128);
    __m512i v[4];
    for (int h = 0; h < 2; ++h) {
        if (F == Q8_0) {
            for (int j = 0; j < cols; j += 16) {
                transpose(rows + 16 * h, j / 32 * 34 + 2 + j % 32, v);
                UNROLL for (int i = 0; i < 4; ++i) _mm512_store_si512(p.q[j / 4 + i][h], _mm512_xor_si512(v[i], flip));
            }
        } else {
            for (int j = 0; j < COLS; j += j % 32 ? 48 : 16) {
                transpose(rows + 16 * h, 16 + j / 64 * 32 + j % 64, v);
                UNROLL for (int i = 0; i < 4; ++i) {
                    _mm512_store_si512(p.q[j / 4 + i][h], _mm512_and_si512(v[i], low));
                    _mm512_store_si512(p.q[j / 4 + i + 8][h], _mm512_and_si512(_mm512_srli_epi16(v[i], 4), low));
                }
            }
        }
    }
}

// sums[t] += the panel times x[t], for T tokens. The panel's own sum starts at zero: adding its 256
// products one by one to a total that is already large would round each of them to the total's size.
template <int T>
AVX512 void tile(const Panel& p, int cols, const float* x, size_t ldx, float* sums) {
    __m512 s[T][2];
    UNROLL for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = _mm512_setzero_ps();
    for (int j = 0; j < cols; ++j) {
        const __m512 a = _mm512_load_ps(p.w[j]), b = _mm512_load_ps(p.w[j] + 16);
        UNROLL for (int t = 0; t < T; ++t) {
            const __m512 v = _mm512_set1_ps(x[t * ldx + j]);
            s[t][0] = _mm512_fmadd_ps(a, v, s[t][0]);
            s[t][1] = _mm512_fmadd_ps(b, v, s[t][1]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) {
        _mm512_store_ps(sums + t * ROWS, _mm512_add_ps(s[t][0], _mm512_load_ps(sums + t * ROWS)));
        _mm512_store_ps(sums + t * ROWS + 16, _mm512_add_ps(s[t][1], _mm512_load_ps(sums + t * ROWS + 16)));
    }
}

// The same from the activations' codes, scales and sums of codes. The integer sum of 32 columns is exact, and the panel
// has a sum of its own here too.
template <Type F, int T>
VNNI void tile_q8(const PanelQ8& p, int cols, const int8_t* codes, const float* scale, const int32_t* sum, size_t k, float* sums) {
    alignas(64) float own[T * ROWS] = {};
    for (int g = 0; g < cols / 32; ++g) {
        __m512i s[T][2];
        // Q8_0's codes are stored with 128 added, to be unsigned
        UNROLL for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = F == Q8_0 ? _mm512_set1_epi32(-128 * sum[t * (k / 32) + g]) : _mm512_setzero_si512();
        UNROLL for (int i = 0; i < 8; ++i) {
            const __m512i a = _mm512_load_si512(p.q[8 * g + i][0]), b = _mm512_load_si512(p.q[8 * g + i][1]);
            UNROLL for (int t = 0; t < T; ++t) {
                int32_t four;
                std::memcpy(&four, codes + t * k + 32 * g + 4 * i, 4);
                const __m512i v = _mm512_set1_epi32(four);
                s[t][0] = _mm512_dpbusd_epi32(s[t][0], a, v);
                s[t][1] = _mm512_dpbusd_epi32(s[t][1], b, v);
            }
        }
        UNROLL for (int h = 0; h < 2; ++h) {
            const __m512 w = _mm512_loadu_ps(p.scale[g] + 16 * h);
            UNROLL for (int t = 0; t < T; ++t) {
                const __m512 d = _mm512_set1_ps(scale[t * (k / 32) + g]);
                __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(s[t][h]), w);
                if (F == Q4_K) v = _mm512_fnmadd_ps(_mm512_loadu_ps(p.minus[g] + 16 * h), _mm512_set1_ps(float(sum[t * (k / 32) + g])), v);
                _mm512_store_ps(own + t * ROWS + 16 * h, _mm512_fmadd_ps(v, d, _mm512_load_ps(own + t * ROWS + 16 * h)));
            }
        }
    }
    for (int i = 0; i < T * ROWS; i += 16) _mm512_store_ps(sums + i, _mm512_add_ps(_mm512_load_ps(own + i), _mm512_load_ps(sums + i)));
}

template <int T>
void tiles(const Panel& p, int cols, const float* x, size_t k, int m, float* sums) {
    int t = 0;
    for (; t + T <= m; t += T) tile<T>(p, cols, x + t * k, k, sums + size_t(t) * ROWS);
    if constexpr (T > 1)
        if (t < m) tiles<(T > 8 ? 8 : T / 2)>(p, cols, x + t * k, k, m - t, sums + size_t(t) * ROWS);
}

template <Type F, int T>
void tiles_q8(const PanelQ8& p, int cols, const Scratch& s, int at, size_t k, int t, int m) {
    for (; t + T <= m; t += T)
        tile_q8<F, T>(p, cols, s.codes + t * k + at, s.scale + t * (k / 32) + at / 32, s.sum + t * (k / 32) + at / 32, k,
                      s.sums + size_t(t) * ROWS);
    if constexpr (T > 1)
        if (t < m) tiles_q8<F, (T > 8 ? 8 : T / 2)>(p, cols, s, at, k, t, m);
}

template <Type F, class P>
AVX512 void panels(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, const Scratch& s) {
    P& panel = *static_cast<P*>(s.panel);
    const size_t stride = row_bytes(F, k), step = row_bytes(F, COLS);
    for (int r0 = 0; r0 < n; r0 += ROWS) {
        const int rows = n - r0 < ROWS ? n - r0 : ROWS;
        const uint8_t* at[ROWS];
        for (int r = 0; r < ROWS; ++r) at[r] = W + (r0 + (r < rows ? r : 0)) * stride;  // absent rows repeat one
        std::memset(s.sums, 0, size_t(m) * ROWS * 4);
        for (int j = 0; j < k; j += COLS) {
            const int cols = k - j < COLS ? k - j : COLS;
            decode<F>(at, cols, panel);
            if constexpr (sizeof(P) == sizeof(Panel))
                tiles<TILE>(panel, cols, x + j, k, m, s.sums);
            else
                tiles_q8<F, TILE_Q8>(panel, cols, s, j, k, 0, m);
            for (int r = 0; r < ROWS; ++r) at[r] += step;
        }
        const __mmask16 a = rows >= 16 ? 0xffff : __mmask16((1u << rows) - 1);
        const __mmask16 b = rows == 32 ? 0xffff : rows > 16 ? __mmask16((1u << (rows - 16)) - 1) : __mmask16(0);
        for (int t = 0; t < m; ++t) {
            float* out = y + t * ldy + r0;
            _mm512_mask_storeu_ps(out, a, _mm512_load_ps(s.sums + size_t(t) * ROWS));
            if (b) _mm512_mask_storeu_ps(out + 16, b, _mm512_load_ps(s.sums + size_t(t) * ROWS + 16));
        }
    }
}

template <int T>
void dots(Type type, const uint8_t* w, int k, const float* x, int m, float* y, size_t ldy) {
    int t = 0;
    for (; t + T <= m; t += T) (type == Q8_0 ? dot_q8_0<T> : dot_q4_k<T>)(w, k, x + size_t(t) * k, y + t * ldy, ldy);
    if constexpr (T > 1)
        if (t < m) dots<T - 1>(type, w, k, x + size_t(t) * k, m - t, y + t * ldy, ldy);
}

// ---- 8-bit activations ----

// 32 columns: scale max|x| / 127, halves away from zero; the scale is kept as float16
AVX512 float round_32(const float* x, int8_t* q) {
    const __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
    const float d = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b))) / 127.f;
    const __m512 inverse = _mm512_set1_ps(d != 0.f ? 1.f / d : 0.f), sign = _mm512_set1_ps(-0.f);
    const __m512 v[2] = {_mm512_mul_ps(a, inverse), _mm512_mul_ps(b, inverse)};
    for (int i = 0; i < 2; ++i) {
        const __m512 t = _mm512_roundscale_ps(v[i], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __mmask16 up = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_sub_ps(v[i], t)), _mm512_set1_ps(.5f), _CMP_GE_OQ);
        const __m512 one = _mm512_or_ps(_mm512_and_ps(v[i], sign), _mm512_set1_ps(1.f));
        _mm_storeu_si128((__m128i*)(q + 16 * i), _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(_mm512_mask_add_ps(t, up, t, one))));
    }
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
}

// 256 columns: the first of the largest becomes -127, halves to even
AVX512 float round_256(const float* x, int8_t* q) {
    __m512 most = _mm512_setzero_ps();
    for (int j = 0; j < 256; j += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_loadu_ps(x + j)));
    const float peak = _mm512_reduce_max_ps(most);
    if (peak == 0.f) {
        std::memset(q, 0, 256);
        return 0.f;
    }
    int at = 0;
    for (__mmask16 found = 0; !found; at += 16)
        if ((found = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(x + at)), _mm512_set1_ps(peak), _CMP_EQ_OQ))) {
            at += __builtin_ctz(found);
            break;
        }
    const float inverse = -127.f / x[at];
    for (int j = 0; j < 256; j += 16) {
        const __m512i v = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_set1_ps(inverse), _mm512_loadu_ps(x + j)),
                                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i*)(q + j), _mm512_cvtepi32_epi8(_mm512_min_epi32(v, _mm512_set1_epi32(127))));
    }
    return 1.f / inverse;
}

VNNI void round_activations(Type type, const float* x, int k, int m, const Scratch& s) {
    for (int t = 0; t < m; ++t) {
        int8_t* q = s.codes + size_t(t) * k;
        float* scale = s.scale + size_t(t) * (k / 32);
        int32_t* sum = s.sum + size_t(t) * (k / 32);
        for (int j = 0; j < k; j += 32) {
            if (type == Q8_0)
                scale[j / 32] = round_32(x + size_t(t) * k + j, q + j);
            else
                scale[j / 32] = j % 256 ? scale[j / 32 - 1] : round_256(x + size_t(t) * k + j, q + j);
            sum[j / 32] = _mm512_reduce_add_epi32(_mm512_zextsi256_si512(
                _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(1), _mm256_loadu_si256((const __m256i*)(q + j)))));
        }
    }
}

// One row and T tokens. vpdpbusd wants one side unsigned: |w|, with w's signs moved to the activations.
// (Adding 128 to w and taking it off afterwards would make lanes large that cancel in float32.)
template <int T>
VNNI void dot_ints_q8_0(const uint8_t* w, int k, const int8_t* q, const float* scale, const int32_t*, float* y, size_t ldy) {
    __m256 s[T];
    UNROLL for (int t = 0; t < T; ++t) s[t] = _mm256_setzero_ps();
    for (int g = 0; g < k / 32; ++g, w += 34) {
        _mm_prefetch(reinterpret_cast<const char*>(w + 1024), _MM_HINT_T0);
        const __m256i codes = _mm256_loadu_si256((const __m256i*)(w + 2)), a = _mm256_abs_epi8(codes);
        const __mmask32 negative = _mm256_movepi8_mask(codes);
        const float d = half(w);
        UNROLL for (int t = 0; t < T; ++t) {
            const size_t at = size_t(t) * (k / 32) + g;
            const __m256i b = _mm256_loadu_si256((const __m256i*)(q + size_t(t) * k + 32 * g));
            const __m256i v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), a, _mm256_mask_sub_epi8(b, negative, _mm256_setzero_si256(), b));
            s[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(d * scale[at]), s[t]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(_mm512_zextps256_ps512(s[t]));
}

template <int T>
VNNI void dot_ints_q4_k(const uint8_t* w, int k, const int8_t* q, const float* scale, const int32_t* sum, float* y, size_t ldy) {
    const __m256i low = _mm256_set1_epi8(15);
    __m256 s[T];
    UNROLL for (int t = 0; t < T; ++t) s[t] = _mm256_setzero_ps();
    for (int j = 0; j < k; j += 256, w += 144) {
        for (int i = 0; i < 192; i += 64) _mm_prefetch(reinterpret_cast<const char*>(w + 1024 + i), _MM_HINT_T0);
        uint64_t sc, mn;
        q4k_scales(w, sc, mn);
        alignas(16) uint16_t sub[8];
        _mm_store_si128((__m128i*)sub, _mm_cvtepu8_epi16(_mm_cvtsi64_si128(int64_t(sc))));
        const __m256i minus = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(mn)));
        __m256i v[T];
        UNROLL for (int t = 0; t < T; ++t) v[t] = _mm256_setzero_si256();
        UNROLL for (int p = 0; p < 4; ++p) {
            const __m256i both = _mm256_loadu_si256((const __m256i*)(w + 16 + 32 * p));
            const __m256i a = _mm256_and_si256(both, low), b = _mm256_and_si256(_mm256_srli_epi16(both, 4), low);
            const __m256i sa = _mm256_set1_epi16(int16_t(sub[2 * p])), sb = _mm256_set1_epi16(int16_t(sub[2 * p + 1]));
            UNROLL for (int t = 0; t < T; ++t) {  // pairs of products fit 16 bits: 2 * 15 * 127
                const int8_t* qt = q + size_t(t) * k + j + 64 * p;
                v[t] = _mm256_dpwssd_epi32(v[t], _mm256_maddubs_epi16(a, _mm256_loadu_si256((const __m256i*)qt)), sa);
                v[t] = _mm256_dpwssd_epi32(v[t], _mm256_maddubs_epi16(b, _mm256_loadu_si256((const __m256i*)(qt + 32))), sb);
            }
        }
        const float d = half(w), dmin = half(w + 2);
        UNROLL for (int t = 0; t < T; ++t) {
            const size_t at = size_t(t) * (k / 32) + j / 32;
            const __m256i less = _mm256_mullo_epi32(minus, _mm256_loadu_si256((const __m256i*)(sum + at)));
            s[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v[t]), _mm256_set1_ps(d * scale[at]), s[t]);
            s[t] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(less), _mm256_set1_ps(dmin * scale[at]), s[t]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(_mm512_zextps256_ps512(s[t]));
}

template <int T>
void dots_q8(Type type, const uint8_t* w, int k, const Scratch& s, int t, int m, float* y, size_t ldy) {
    for (; t + T <= m; t += T)
        (type == Q8_0 ? dot_ints_q8_0<T> : dot_ints_q4_k<T>)(w, k, s.codes + size_t(t) * k, s.scale + size_t(t) * (k / 32),
                                                   s.sum + size_t(t) * (k / 32), y + t * ldy, ldy);
    if constexpr (T > 1)
        if (t < m) dots_q8<T - 1>(type, w, k, s, t, m, y, ldy);
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
}
bool available_q8() { return available() && __builtin_cpu_supports("avx512vnni"); }

size_t scratch_bytes(int k, int m) {
    const Scratch s = carve(nullptr, k, m);
    return reinterpret_cast<uintptr_t>(s.sum) + aligned(size_t(m) * (k / 32) * 4);
}

void mul(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    if (m >= PANEL_MIN) {
        (type == Q8_0 ? panels<Q8_0, Panel> : panels<Q4_K, Panel>)(W, n, k, x, m, y, ldy, carve(scratch, k, m));
        return;
    }
    const size_t stride = row_bytes(type, k);
    for (int r = 0; r < n; ++r) dots<DOT_TOKENS>(type, W + r * stride, k, x, m, y + r, ldy);
}

void mul_q8(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    const Scratch s = carve(scratch, k, m);
    round_activations(type, x, k, m, s);
    if (m >= PANEL_MIN_Q8) {
        (type == Q8_0 ? panels<Q8_0, PanelQ8> : panels<Q4_K, PanelQ8>)(W, n, k, x, m, y, ldy, s);
        return;
    }
    const size_t stride = row_bytes(type, k);
    for (int r = 0; r < n; ++r) dots_q8<DOT_TOKENS>(type, W + r * stride, k, s, 0, m, y + r, ldy);
}

}  // namespace quantized_matmul_avx512
