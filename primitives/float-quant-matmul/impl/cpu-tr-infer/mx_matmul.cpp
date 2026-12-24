// See mx_matmul.h and mx_strips.h.
#include "mx_matmul.h"

#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstring>
#include <limits>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl")))
#define AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,amx-tile,amx-int8")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 32")

namespace mx_matmul {
namespace {

constexpr int PANEL = 256;          // columns that share an activation scale, and at most one integer sum
constexpr int PANEL_GROUPS = PANEL / GROUP;
constexpr int FEW = 8;              // tokens up to which `mul` with MXFP4 does not decode panels
constexpr int BIAS = 12;            // added to twice an E2M1 number makes it unsigned
constexpr int MAX_SHIFT = 3;        // 12 << 3 still fits in a signed byte, and 24 << 3 in an unsigned one

constexpr int least(int a, int b) { return a < b ? a : b; }
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

struct Matrix {
    const uint8_t *codes, *scales;
    int n, k, strips, groups;
    size_t strip_bytes;
    Matrix(int n, int k, const uint8_t* packed) : n(n), k(k) {
        const Strips s(n, k);
        codes = packed, scales = packed + s.scales, strips = s.strips, groups = s.groups, strip_bytes = s.strip_bytes;
    }
    const uint8_t* strip(int s) const { return codes + s * strip_bytes; }
    const __m128i* scale(int s, int g) const { return reinterpret_cast<const __m128i*>(scales + (size_t(s) * groups + g) * ROWS); }
};

// 2 * E2M1 for each code, plus `bias`.
AVX512 INLINE __m512i table(int bias) {
    const __m128i t = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    return _mm512_broadcast_i32x4(_mm_add_epi8(t, _mm_set1_epi8(char(bias))));
}

// A step's codes looked up in the table: columns 4 i + 0 .. 3 of 16 rows in q[i].
AVX512 INLINE void look_up(const uint8_t* p, __m512i t, __m512i q[4]) {
    const __m512i low = _mm512_set1_epi8(15), a = _mm512_loadu_si512(p), b = _mm512_loadu_si512(p + 64);
    q[0] = _mm512_shuffle_epi8(t, _mm512_and_si512(a, low));
    q[1] = _mm512_shuffle_epi8(t, _mm512_and_si512(_mm512_srli_epi16(a, 4), low));
    q[2] = _mm512_shuffle_epi8(t, _mm512_and_si512(b, low));
    q[3] = _mm512_shuffle_epi8(t, _mm512_and_si512(_mm512_srli_epi16(b, 4), low));
}

// Half of 16 E8M0 numbers, for the table holds twice the weights. Byte 255 becomes NaN.
AVX512 INLINE __m512 half_e8m0(__m128i bytes) {
    const __m512i e = _mm512_cvtepu8_epi32(bytes);
    __m512i bits = _mm512_slli_epi32(e, 23);
    bits = _mm512_mask_mov_epi32(bits, _mm512_testn_epi32_mask(e, e), _mm512_set1_epi32(0x00400000));  // 2^-127
    bits = _mm512_mask_mov_epi32(bits, _mm512_cmpeq_epi32_mask(e, _mm512_set1_epi32(255)), _mm512_set1_epi32(0x7fc00000));
    return _mm512_mul_ps(_mm512_castsi512_ps(bits), _mm512_set1_ps(0.5f));
}
INLINE float e8m0(uint8_t byte) {  // 255 becomes infinity here
    const uint32_t bits = byte ? uint32_t(byte) << 23 : 0x00400000;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

AVX512 INLINE void prefetch(const uint8_t* p) {
    UNROLL for (int line = 0; line < 256; line += 64) _mm_prefetch(reinterpret_cast<const char*>(p + line), _MM_HINT_T0);
}
AVX512 INLINE __mmask16 first(int rows) { return rows >= ROWS ? 0xffff : __mmask16((1u << rows) - 1); }

// ---- MXFP4 with float32 activations: a strip at a time, M tokens

template <int M>
AVX512 void few_tokens(const Matrix& w, const float* x, float* y, size_t ldy) {
    const __m512i t = table(0);
    for (int s = 0; s < w.strips; ++s) {
        const uint8_t* p = w.strip(s);
        __m512 total[M];
        UNROLL for (int i = 0; i < M; ++i) total[i] = _mm512_setzero_ps();
        for (int g = 0; g < w.groups; ++g, p += 2 * STEP_BYTES) {
            if (g + 2 < w.groups) prefetch(p + 4 * STEP_BYTES);
            __m512 sum[M];
            UNROLL for (int i = 0; i < M; ++i) sum[i] = _mm512_setzero_ps();
            UNROLL for (int e = 0; e < GROUP / STEP; ++e) {
                __m512i q[4];
                look_up(p + e * STEP_BYTES, t, q);
                UNROLL for (int c = 0; c < 4; ++c) {
                    const __m512 v[4] = {_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(q[c], 24), 24)),
                                         _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(q[c], 16), 24)),
                                         _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(q[c], 8), 24)),
                                         _mm512_cvtepi32_ps(_mm512_srai_epi32(q[c], 24))};
                    const float* at = x + size_t(g) * GROUP + e * STEP + 4 * c;
                    UNROLL for (int i = 0; i < M; ++i)
                        UNROLL for (int j = 0; j < 4; ++j) sum[i] = _mm512_fmadd_ps(v[j], _mm512_set1_ps(at[size_t(i) * w.k + j]), sum[i]);
                }
            }
            const __m512 scale = half_e8m0(_mm_loadu_si128(w.scale(s, g)));
            UNROLL for (int i = 0; i < M; ++i) total[i] = _mm512_fmadd_ps(sum[i], scale, total[i]);
        }
        const __mmask16 rows = first(w.n - s * ROWS);
        UNROLL for (int i = 0; i < M; ++i) _mm512_mask_storeu_ps(y + i * ldy + s * ROWS, rows, total[i]);
    }
}

template <int M = 8>
void tokens(const Matrix& w, const float* x, int m, float* y, size_t ldy) {
    int t = 0;
    for (; t + M <= m; t += M) few_tokens<M>(w, x + size_t(t) * w.k, y + t * ldy, ldy);
    if constexpr (M > 1) {
        if (t < m) tokens<M - 1>(w, x + size_t(t) * w.k, m - t, y + t * ldy, ldy);
    }
}

// ---- MXFP4 with float32 activations, many tokens: a panel of 128 columns of a strip decoded once

// The tokens' first `panel` columns one after the other, then their next ones: rows of 4096 columns would share cache sets.
void in_panels(const float* x, int m, int k, int panel, float* out) {
    for (int j = 0; j < k; j += panel) {
        const int cols = least(panel, k - j);
        for (int t = 0; t < m; ++t, out += cols) std::memcpy(out, x + size_t(t) * k + j, size_t(cols) * 4);
    }
}

// M tokens [cols] each, times 16 rows of weights [cols][16], added to `total` [M][16].
template <int M>
AVX512 void strip_product(const float* w, const float* x, int cols, float* total) {
    __m512 sum[M];
    UNROLL for (int t = 0; t < M; ++t) sum[t] = _mm512_setzero_ps();  // long sums would lose digits
    for (int j = 0; j < cols; ++j) {
        const __m512 v = _mm512_load_ps(w + size_t(j) * ROWS);
        UNROLL for (int t = 0; t < M; ++t) sum[t] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[t * cols + j]), sum[t]);
    }
    UNROLL for (int t = 0; t < M; ++t) _mm512_store_ps(total + t * ROWS, _mm512_add_ps(_mm512_load_ps(total + t * ROWS), sum[t]));
}
template <int M = 24>
void strip_tokens(const float* w, const float* x, int cols, int m, float* total) {
    int t = 0;
    for (; t + M <= m; t += M) strip_product<M>(w, x + size_t(t) * cols, cols, total + size_t(t) * ROWS);
    if constexpr (M > 1) {
        if (t < m) strip_tokens<M - 1>(w, x + size_t(t) * cols, cols, m - t, total + size_t(t) * ROWS);
    }
}

AVX512 void decode_strip(const Matrix& w, int s, int column, int cols, float* out) {
    const __m512i t = table(0);
    for (int g = 0; g < cols / GROUP; ++g) {
        const uint8_t* p = w.strip(s) + (column / STEP + 2 * g) * STEP_BYTES;
        prefetch(p + 8 * STEP_BYTES);
        const __m512 scale = half_e8m0(_mm_loadu_si128(w.scale(s, column / GROUP + g)));
        UNROLL for (int e = 0; e < GROUP / STEP; ++e) {
            __m512i q[4];
            look_up(p + e * STEP_BYTES, t, q);
            UNROLL for (int c = 0; c < 4; ++c)
                UNROLL for (int j = 0; j < 4; ++j, out += ROWS)
                    _mm512_store_ps(out, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_sllv_epi32(q[c], _mm512_set1_epi32(24 - 8 * j)), 24)), scale));
        }
    }
}

constexpr int STRIP_PANEL = 128;
constexpr int STRIPS = 8;  // that take their turn with a panel's activations while those are in the cache

AVX512 void many_tokens(const Matrix& w, const float* x, int m, float* y, size_t ldy, float* scratch) {
    float* total = scratch;                               // [STRIPS][m][16]
    float* panels = scratch + size_t(m) * STRIPS * ROWS;  // x
    in_panels(x, m, w.k, STRIP_PANEL, panels);
    for (int s0 = 0; s0 < w.strips; s0 += STRIPS) {
        const int strips = least(STRIPS, w.strips - s0);
        std::memset(total, 0, size_t(m) * strips * ROWS * 4);
        for (int j = 0; j < w.k; j += STRIP_PANEL) {
            const int cols = least(STRIP_PANEL, w.k - j);
            for (int i = 0; i < strips; ++i) {
                alignas(64) float v[STRIP_PANEL * ROWS];
                decode_strip(w, s0 + i, j, cols, v);
                strip_tokens(v, panels + size_t(j) * m, cols, m, total + size_t(i) * m * ROWS);
            }
        }
        for (int t = 0; t < m; ++t)
            for (int i = 0; i < strips; ++i)
                _mm512_mask_storeu_ps(y + t * ldy + (s0 + i) * ROWS, first(w.n - (s0 + i) * ROWS), _mm512_load_ps(total + (size_t(i) * m + t) * ROWS));
    }
}

// ---- MXFP8 with float32 activations, from the checkpoint's rows

// 32 E4M3 numbers. A byte moved into a float16's bits is the number divided by 2^8, subnormal ones included; NaN becomes 480 / 2^8.
AVX512 INLINE void e4m3(__m256i bytes, __m512& a, __m512& b) {
    const __m512i h = _mm512_and_si512(_mm512_slli_epi16(_mm512_cvtepi8_epi16(bytes), 7), _mm512_set1_epi16(int16_t(0xbf80)));
    const __m512 rebase = _mm512_set1_ps(256.f);
    a = _mm512_mul_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(h)), rebase);
    b = _mm512_mul_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(h, 1)), rebase);
}

// One row times one token. A NaN shows in the row's largest byte.
AVX512 float dot_row(const uint8_t* q, const uint8_t* scale, int k, const float* x) {
    __m256i top = _mm256_setzero_si256();
    uint8_t peak = 0;
    __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
    for (int j = 0; j < k; j += GROUP) {
        _mm_prefetch(reinterpret_cast<const char*>(q + j + 1024), _MM_HINT_T0);
        const uint8_t e = scale[j / GROUP];
        peak = e > peak ? e : peak;
        const __m512 s = _mm512_set1_ps(e8m0(e));
        const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + j));
        top = _mm256_max_epu8(top, _mm256_or_si256(bytes, _mm256_set1_epi8(-128)));
        __m512 u, v;
        e4m3(bytes, u, v);
        a = _mm512_fmadd_ps(_mm512_mul_ps(u, s), _mm512_loadu_ps(x + j), a);
        b = _mm512_fmadd_ps(_mm512_mul_ps(v, s), _mm512_loadu_ps(x + j + 16), b);
    }
    if (peak == 255 || _mm256_cmpeq_epi8_mask(top, _mm256_set1_epi8(-1))) return std::numeric_limits<float>::quiet_NaN();
    return _mm512_reduce_add_ps(_mm512_add_ps(a, b));
}

constexpr int TOGETHER = 4;     // rows in a product
constexpr int BLOCK_ROWS = 32;  // rows decoded at once: a multiple of TOGETHER

// `cols` weights of one row as float32 numbers. True if there is a NaN among them.
AVX512 INLINE bool decode_row(const uint8_t* q, const uint8_t* scale, int cols, float* out) {
    __m256i top = _mm256_setzero_si256();
    bool nan = false;
    for (int j = 0; j < cols; j += GROUP) {
        nan |= scale[j / GROUP] == 255;
        const __m512 s = _mm512_set1_ps(e8m0(scale[j / GROUP]));
        const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + j));
        top = _mm256_max_epu8(top, _mm256_or_si256(bytes, _mm256_set1_epi8(-128)));
        __m512 a, b;
        e4m3(bytes, a, b);
        _mm512_store_ps(out + j, _mm512_mul_ps(a, s));
        _mm512_store_ps(out + j + 16, _mm512_mul_ps(b, s));
    }
    return nan || _mm256_cmpeq_epi8_mask(top, _mm256_set1_epi8(-1));
}

// The sums of four registers.
AVX512 INLINE __m128 sums(__m512 a, __m512 b, __m512 c, __m512 d) {
    const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b)), cd = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    const __m512 v = _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee));
    const __m256 w = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    return _mm_add_ps(_mm256_castps256_ps128(w), _mm256_extractf128_ps(w, 1));
}

// Four decoded rows times M tokens [cols], added to `total` [M][BLOCK_ROWS].
template <int M>
AVX512 void panel_product(const float (*w)[PANEL], const float* x, int cols, float* total) {
    __m512 sum[M][TOGETHER];
    UNROLL for (int t = 0; t < M; ++t)
        UNROLL for (int r = 0; r < TOGETHER; ++r) sum[t][r] = _mm512_setzero_ps();
    for (int j = 0; j < cols; j += 16) {
        __m512 v[TOGETHER];
        UNROLL for (int r = 0; r < TOGETHER; ++r) v[r] = _mm512_load_ps(w[r] + j);
        UNROLL for (int t = 0; t < M; ++t) {
            const __m512 a = _mm512_loadu_ps(x + t * cols + j);
            UNROLL for (int r = 0; r < TOGETHER; ++r) sum[t][r] = _mm512_fmadd_ps(v[r], a, sum[t][r]);
        }
    }
    UNROLL for (int t = 0; t < M; ++t) {
        float* to = total + t * BLOCK_ROWS;
        _mm_store_ps(to, _mm_add_ps(_mm_load_ps(to), sums(sum[t][0], sum[t][1], sum[t][2], sum[t][3])));
    }
}
template <int M = 6>
void panel_tokens(const float (*w)[PANEL], const float* x, int cols, int m, float* total) {
    int t = 0;
    for (; t + M <= m; t += M) panel_product<M>(w, x + size_t(t) * cols, cols, total + size_t(t) * BLOCK_ROWS);
    if constexpr (M > 1) {
        if (t < m) panel_tokens<M - 1>(w, x + size_t(t) * cols, cols, m - t, total + size_t(t) * BLOCK_ROWS);
    }
}

// Blocks of 32 rows, decoded by panels of 256 columns.
AVX512 void many_tokens_mxfp8(int n, int k, const uint8_t* W, const uint8_t* scale, const float* x, int m, float* y, size_t ldy, float* scratch) {
    float* total = scratch;                             // [m][BLOCK_ROWS]
    float* panels = scratch + size_t(m) * BLOCK_ROWS;  // x
    in_panels(x, m, k, PANEL, panels);
    static_assert(BLOCK_ROWS <= STRIPS * ROWS, "room in mul_scratch_bytes");
    alignas(64) float w[BLOCK_ROWS][PANEL];
    for (int r0 = 0; r0 < n; r0 += BLOCK_ROWS) {
        const int rows = least(BLOCK_ROWS, n - r0);
        bool nan[BLOCK_ROWS] = {};
        std::memset(total, 0, size_t(m) * BLOCK_ROWS * 4);
        for (int j = 0; j < k; j += PANEL) {
            const int cols = least(PANEL, k - j);
            for (int r = 0; r < rows; ++r) {
                const size_t at = size_t(r0 + r) * k + j;
                nan[r] |= decode_row(W + at, scale + at / GROUP, cols, w[r]);
            }
            for (int r = rows; r % TOGETHER; ++r) std::memset(w[r], 0, sizeof w[r]);
            for (int r = 0; r < rows; r += TOGETHER) panel_tokens(w + r, panels + size_t(j) * m, cols, m, total + r);
        }
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < rows; ++r) y[t * ldy + r0 + r] = nan[r] ? std::numeric_limits<float>::quiet_NaN() : total[size_t(t) * BLOCK_ROWS + r];
    }
}

// ---- MXFP4 with 8-bit activations

// Rounds `count` values to 8 bits relative to the largest, halves to even; `rest` (or null) gets what that leaves. The scale.
AVX512 float round_block(const float* x, int count, int8_t* q, float* rest) {
    __m512 top = _mm512_setzero_ps();
    for (int j = 0; j < count; j += 16) top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(x + j)));
    const float peak = _mm512_reduce_max_ps(top), scale = peak / 127.f;
    const __m512 inverse = _mm512_set1_ps(peak > 0 ? 127.f / peak : 0.f), s = _mm512_set1_ps(scale);
    for (int j = 0; j < count; j += 16) {
        const __m512 v = _mm512_loadu_ps(x + j);
        const __m512i i = _mm512_cvtps_epi32(_mm512_mul_ps(v, inverse));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q + j), _mm512_cvtsepi32_epi8(i));
        if (rest) _mm512_storeu_ps(rest + j, _mm512_fnmadd_ps(_mm512_cvtepi32_ps(i), s, v));
    }
    return scale;
}

struct Digits {
    const int8_t* q;     // [rows][k]
    const float* scale;  // [rows][panels]
    int rows;            // a token's digits are rows next to each other
    int shift;           // 1 for two digits a token, else 0
    int panels;
};

// The scale bytes of 16 rows over a panel's groups, and whether the integer weights can be shifted to share the least of them.
struct Exponents {
    __m128i of[PANEL_GROUPS], least;
    bool shared;
};
AVX512 INLINE Exponents exponents(const Matrix& w, int s, int g0, int groups, __mmask16 rows) {
    Exponents e;
    e.of[0] = _mm_loadu_si128(w.scale(s, g0));
    __m128i low = e.of[0], high = low;
    for (int g = 1; g < groups; ++g) {
        e.of[g] = _mm_loadu_si128(w.scale(s, g0 + g));
        low = _mm_min_epu8(low, e.of[g]), high = _mm_max_epu8(high, e.of[g]);
    }
    e.least = low;
    e.shared = !((_mm_cmpgt_epu8_mask(_mm_sub_epi8(high, low), _mm_set1_epi8(MAX_SHIFT)) | _mm_cmpeq_epi8_mask(high, _mm_set1_epi8(-1))) & rows);
    return e;
}

// A panel's weights as signed bytes for the tiles, 64 columns each: twice the E2M1 number, shifted left by what its scale is above the least.
AVX512 INLINE void unpack(const uint8_t* p, int groups, __mmask16 rows, const Exponents& e, uint8_t* out, const uint8_t* next) {
    const __m512i t = table(BIAS), bias = _mm512_set1_epi8(BIAS);
    for (int g = 0; g < groups; ++g, p += 2 * STEP_BYTES) {
        // all bytes of a row are shifted together, which the bias keeps unsigned
        const __m512i shift = _mm512_maskz_cvtepu8_epi32(rows, _mm_sub_epi8(e.of[g], e.least)), less = _mm512_sllv_epi32(bias, shift);
        if (next) prefetch(next + g * 2 * STEP_BYTES);
        UNROLL for (int i = 0; i < GROUP / STEP; ++i) {
            __m512i q[4];
            look_up(p + i * STEP_BYTES, t, q);
            UNROLL for (int c = 0; c < 4; ++c, out += 64) _mm512_store_si512(out, _mm512_sub_epi8(_mm512_sllv_epi32(q[c], shift), less));
        }
    }
    if (groups % 2) std::memset(out, 0, 512);
}

// The same product with a sum for each group of 32 columns, for scales too far apart, NaN, and CPUs without tiles.
AVX512 void group_sums(const Matrix& w, int s, int column, int groups, const Digits& x, float* total) {
    const __m512i t = table(BIAS), ones = _mm512_set1_epi16(1);
    for (int g = 0; g < groups; ++g) {
        const uint8_t* p = w.strip(s) + (column / STEP + 2 * g) * STEP_BYTES;
        __m512i u[2][4];
        UNROLL for (int i = 0; i < 2; ++i) look_up(p + i * STEP_BYTES, t, u[i]);
        const __m512 scale = half_e8m0(_mm_loadu_si128(w.scale(s, column / GROUP + g)));
        for (int row = 0; row < x.rows; ++row) {
            const int8_t* q = x.q + size_t(row) * w.k + column + g * GROUP;
            __m512i sum = _mm512_setzero_si512();
            UNROLL for (int c = 0; c < 8; ++c) {
                int32_t four;
                std::memcpy(&four, q + 4 * c, 4);
                sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[c / 4][c % 4], _mm512_set1_epi32(four)), ones));
            }
            const __m512i wide = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)));
            const int digits = _mm512_reduce_add_epi32(_mm512_madd_epi16(wide, ones));
            sum = _mm512_sub_epi32(sum, _mm512_set1_epi32(BIAS * digits));
            const __m512 by = _mm512_mul_ps(scale, _mm512_set1_ps(x.scale[size_t(row) * x.panels + column / PANEL]));
            float* to = total + size_t(row >> x.shift) * 2 * ROWS;
            _mm512_storeu_ps(to, _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), by, _mm512_loadu_ps(to)));
        }
    }
}

struct alignas(64) TileConfig {
    uint8_t palette = 1, start = 0, reserved[14] = {};
    uint16_t bytes[16] = {};
    uint8_t rows[16] = {};
    explicit TileConfig(int tokens) {
        for (int i = 0; i < 8; ++i) bytes[i] = 64, rows[i] = uint8_t(i < 6 ? tokens : 16);
    }
};

// Tiles 0 to 3 are sums (2 x 16 rows of digits by 2 strips), 4 and 5 digits, 6 and 7 weights. One integer sum over the whole panel.
// `weights`: of one or two strips. `tile`: rows of digits in a tile, 16 or, if there are fewer, all.
AMX void tile_products(const uint8_t* const* weights, const __m512* scale, int strips, const Digits& x, int k, int column, int cols, int tile,
                       float* total) {
    const int tiles = (cols + 63) / 64;
    const bool two = strips == 2;
    alignas(64) int8_t buffer[2][16][PANEL];
    alignas(64) int32_t sums[2][2][16][ROWS];
    for (int row = 0; row < x.rows; row += 2 * tile) {
        const int8_t* q[2];
        size_t stride[2];
        int count[2];
        UNROLL for (int i = 0; i < 2; ++i) {
            const int from = row + i * tile;
            count[i] = from < x.rows ? least(tile, x.rows - from) : 0;
            q[i] = x.q + size_t(from) * k + column, stride[i] = k;
            if (count[i] == 0 || (count[i] == tile && cols % 64 == 0)) continue;
            // too few rows or columns for whole tiles: a copy filled up with zeros
            std::memset(buffer[i], 0, sizeof buffer[i]);
            for (int r = 0; r < count[i]; ++r) std::memcpy(buffer[i][r], q[i] + size_t(r) * k, cols);
            q[i] = buffer[i][0], stride[i] = PANEL;
        }
        const bool second = count[1] > 0;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (int t = 0; t < tiles; ++t) {
            _tile_loadd(4, q[0] + t * 64, stride[0]);
            _tile_loadd(6, weights[0] + t * 1024, 64);
            _tile_dpbssd(0, 4, 6);
            if (two) {
                _tile_loadd(7, weights[1] + t * 1024, 64);
                _tile_dpbssd(1, 4, 7);
            }
            if (second) {
                _tile_loadd(5, q[1] + t * 64, stride[1]);
                _tile_dpbssd(2, 5, 6);
                if (two) _tile_dpbssd(3, 5, 7);
            }
        }
        _tile_stored(0, sums[0][0], 64);
        if (two) _tile_stored(1, sums[0][1], 64);
        if (second) _tile_stored(2, sums[1][0], 64);
        if (second && two) _tile_stored(3, sums[1][1], 64);
        UNROLL for (int i = 0; i < 2; ++i)
            for (int r = 0; r < count[i]; ++r) {
                const int at = row + i * tile + r;
                const __m512 s = _mm512_set1_ps(x.scale[size_t(at) * x.panels + column / PANEL]);
                float* to = total + size_t(at >> x.shift) * 2 * ROWS;
                for (int j = 0; j < strips; ++j)
                    _mm512_storeu_ps(to + j * ROWS, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(sums[i][j][r])), _mm512_mul_ps(scale[j], s),
                                                                    _mm512_loadu_ps(to + j * ROWS)));
            }
    }
}
AMX void configure(int tile) {
    const TileConfig config(tile);
    _tile_loadconfig(&config);
}
AMX void release() { _tile_release(); }

// Two strips at a time, a panel of 256 columns at a time. total: [tokens][2][16].
AVX512 void q8_product(const Matrix& w, const Digits& x, float* y, size_t ldy, float* total, bool amx) {
    const int m = x.rows >> x.shift, tile = least(16, x.rows);
    if (amx) configure(tile);
    for (int s = 0; s < w.strips; s += 2) {
        const int strips = least(2, w.strips - s);
        std::memset(total, 0, size_t(m) * 2 * ROWS * 4);
        for (int column = 0; column < w.k; column += PANEL) {
            const int cols = least(PANEL, w.k - column), groups = cols / GROUP;
            alignas(64) uint8_t weights[2][4096];
            const uint8_t* ready[2];
            __m512 scale[2];
            int at = 0, count = 0;  // of the strips whose scales are close enough
            for (int i = 0; i < strips; ++i) {
                const __mmask16 rows = first(w.n - (s + i) * ROWS);
                const Exponents e = exponents(w, s + i, column / GROUP, groups, rows);
                if (!amx || !e.shared) {
                    group_sums(w, s + i, column, groups, x, total + i * ROWS);
                    continue;
                }
                const uint8_t* p = w.strip(s + i) + column / STEP * STEP_BYTES;
                const uint8_t* next = column + cols < w.k ? p + cols / STEP * STEP_BYTES : s + 2 + i < w.strips ? w.strip(s + 2 + i) : nullptr;
                unpack(p, groups, rows, e, weights[i], next);
                if (!count) at = i;
                ready[count] = weights[i], scale[count] = half_e8m0(e.least), ++count;
            }
            if (count) tile_products(ready, scale, count, x, w.k, column, cols, tile, total + at * ROWS);
        }
        for (int t = 0; t < m; ++t)
            for (int i = 0; i < strips; ++i)
                _mm512_mask_storeu_ps(y + t * ldy + (s + i) * ROWS, first(w.n - (s + i) * ROWS), _mm512_loadu_ps(total + (size_t(t) * 2 + i) * ROWS));
    }
    if (amx) release();
}

template <int DIGITS>
void mul_q8(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    const int panels = (w.k + PANEL - 1) / PANEL, k = w.k;
    auto* q = static_cast<int8_t*>(scratch);
    auto* scale = reinterpret_cast<float*>(q + aligned(size_t(m) * DIGITS * k));
    auto* total = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scale) + aligned(size_t(m) * DIGITS * panels * 4));
    for (int t = 0; t < m; ++t)
        for (int p = 0; p < panels; ++p) {
            const int cols = least(PANEL, k - p * PANEL);
            const size_t row = size_t(t) * DIGITS;
            int8_t* to = q + row * k + p * PANEL;
            alignas(64) float rest[PANEL];
            scale[row * panels + p] = round_block(x + size_t(t) * k + p * PANEL, cols, to, DIGITS == 2 ? rest : nullptr);
            if (DIGITS == 2) scale[(row + 1) * panels + p] = round_block(rest, cols, to + k, nullptr);
        }
    q8_product(w, {q, scale, m * DIGITS, DIGITS - 1, panels}, y, ldy, total, amx);
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
}

bool amx_available() {
    unsigned a, b, c, d = 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d >> 24 & 1) || !(d >> 25 & 1)) return false;
    constexpr int ARCH_REQ_XCOMP_PERM = 0x1023, XFEATURE_XTILEDATA = 18;
    return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
}

size_t mul_scratch_bytes(int k, int m) { return size_t(m) * (STRIPS * ROWS + k) * 4; }

void mul_mxfp4(int n, int k, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch) {
    const Matrix w(n, k, packed);
    if (m <= FEW) tokens(w, x, m, y, ldy);
    else many_tokens(w, x, m, y, ldy, static_cast<float*>(scratch));
}

void mul_mxfp8(int n, int k, const uint8_t* W, const uint8_t* scale, const float* x, int m, float* y, size_t ldy, void* scratch) {
    if (m > 1) return many_tokens_mxfp8(n, k, W, scale, x, m, y, ldy, static_cast<float*>(scratch));
    for (int r = 0; r < n; ++r) y[r] = dot_row(W + size_t(r) * k, scale + size_t(r) * (k / GROUP), k, x);
}

size_t q8_scratch_bytes(int k, int m) {
    return aligned(size_t(m) * 2 * k) + aligned(size_t(m) * 2 * ((k + PANEL - 1) / PANEL) * 4) + size_t(m) * 2 * ROWS * 4;
}
void mul_q8x1(int n, int k, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    mul_q8<1>(Matrix(n, k, packed), x, m, y, ldy, scratch, amx);
}
void mul_q8x2_own(int n, int k, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    mul_q8<2>(Matrix(n, k, packed), x, m, y, ldy, scratch, amx);
}

}  // namespace mx_matmul
