// See float_quant_matmul.h. Two ways through the matrix:
//
// - a few tokens: row by row, the codes decoded into registers and multiplied with every token;
// - more: panels of 32 rows by 256 columns, decoded once into the scratch memory with the 32 rows
//   side by side, then multiplied with all tokens.
//
// mul_quant rounds the activations first and then is mul: a code times its scale is a float32.
#include "float_quant_matmul.h"

#include <cstring>
#include <immintrin.h>
#include <limits>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace float_quant_matmul_avx512 {
namespace {

constexpr int ROWS = 32, COLS = 256;  // a panel
constexpr int DOT_TOKENS = 4;         // the most tokens a row is multiplied with at once
constexpr int PANEL_MIN = 6;          // tokens from which panels are faster
constexpr int TILE = 14;              // tokens of a panel product, two registers each

struct Panel {
    alignas(64) float w[COLS][ROWS];
};

// Every E4M3 number: as float32, and as the upper half of one (which holds it exactly), by bytes.
struct Tables {
    alignas(64) uint8_t high[128], low[128];
    alignas(64) float value[128];
    constexpr Tables() : high(), low(), value() {
        for (int c = 0; c < 128; ++c) {
            int e = c >> 3, f = c & 7;
            float v = e ? float(8 + f) : float(f);
            for (int i = e ? e : 1; i < 10; ++i) v /= 2;
            for (int i = 10; i < e; ++i) v *= 2;
            value[c] = v;
            if (!e && f)  // a subnormal: shift its first one out
                for (e = 1; !(f & 8); --e) f *= 2;
            const int bits = c ? (e + 120) << 7 | (f & 7) << 4 : 0;
            high[c] = uint8_t(bits >> 8);
            low[c] = uint8_t(bits);
        }
        value[127] = std::numeric_limits<float>::quiet_NaN();
        high[127] = 0x7f, low[127] = 0xc0;
    }
};
constexpr Tables tables;

size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }
int least(int a, int b) { return a < b ? a : b; }

// The values of the 16 E2M1 codes.
AVX512 INLINE __m512 e2m1() {
    return _mm512_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
}

// The scale that all of row r's columns share, or for FP8_BLOCK those of its 128 columns g.
INLINE float fp8_scale(const Matrix& w, int r, int g) {
    if (w.format == FP8_TENSOR) return w.scale[0];
    if (w.format == FP8_ROW) return w.scale[r];
    return w.scale[size_t(r / 128) * ((w.k + 127) / 128) + g];
}

// ---- A few tokens: y[t] = row r . x[t] for T tokens ----

// Each group of 16 columns is one register: its 8 bytes are broadcast, and vpmultishiftqb puts code i
// into the low bits of dword i.
template <int T>
AVX512 void dot_nvfp4(const Matrix& w, int r, const float* x, float* y, size_t ldy) {
    const int k = w.k;
    const uint8_t* q = w.W + size_t(r) * (k / 2);
    const uint8_t* s = w.scale8 + size_t(r) * (k / 16);
    const __m512i nibble = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    const __m512 value = e2m1();
    __m512 sum[T][4];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int i = 0; i < 4; ++i) sum[t][i] = _mm512_setzero_ps();
    const auto step = [&](int j, int i) __attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) {
        int64_t codes;
        std::memcpy(&codes, q + j / 2, 8);
        const __m512i index = _mm512_multishift_epi64_epi8(nibble, _mm512_set1_epi64(codes));
        const __m512 v = _mm512_mul_ps(_mm512_permutexvar_ps(index, value), _mm512_set1_ps(tables.value[s[j / 16] & 127]));
        UNROLL for (int t = 0; t < T; ++t) sum[t][i] = _mm512_fmadd_ps(v, _mm512_loadu_ps(x + size_t(t) * k + j), sum[t][i]);
    };
    int j = 0;
    for (; j + 64 <= k; j += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(q + j / 2 + 1024), _MM_HINT_T0);
        step(j, 0), step(j + 16, 1), step(j + 32, 2), step(j + 48, 3);
    }
    for (; j < k; j += 16) step(j, j / 16 % 4);
    UNROLL for (int t = 0; t < T; ++t)
        y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sum[t][0], sum[t][1]), _mm512_add_ps(sum[t][2], sum[t][3]))) / w.global_scale;
}

// An E4M3 byte moved into a float16's bits is the number divided by 256, subnormals included. NaN
// becomes 480 / 256; the row's largest byte tells whether there was one.
template <int T>
AVX512 void dot_fp8(const Matrix& w, int r, const float* x, float* y, size_t ldy) {
    const int k = w.k;
    const uint8_t* q = w.W + size_t(r) * k;
    const __m512i sign = _mm512_set1_epi8(-128);
    __m512i top = _mm512_setzero_si512();
    __m512 total[T];
    UNROLL for (int t = 0; t < T; ++t) total[t] = _mm512_setzero_ps();
    for (int j0 = 0; j0 < k; j0 += 128) {
        __m512 sum[T][2];
        UNROLL for (int t = 0; t < T; ++t) sum[t][0] = sum[t][1] = _mm512_setzero_ps();
        const int end = least(k, j0 + 128);
        for (int j = j0; j < end; j += 32) {
            const uint32_t all = end - j >= 32 ? ~0u : (1u << (end - j)) - 1;
            _mm_prefetch(reinterpret_cast<const char*>(q + j + 1024), _MM_HINT_T0);
            const __m256i b = _mm256_maskz_loadu_epi8(all, q + j);
            top = _mm512_max_epu8(top, _mm512_or_si512(_mm512_castsi256_si512(b), sign));
            const __m512i h = _mm512_and_si512(_mm512_slli_epi16(_mm512_cvtepi8_epi16(b), 7), _mm512_set1_epi16(int16_t(0xbf80)));
            const __m512 v0 = _mm512_cvtph_ps(_mm512_castsi512_si256(h)), v1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(h, 1));
            UNROLL for (int t = 0; t < T; ++t) {
                const float* at = x + size_t(t) * k + j;
                sum[t][0] = _mm512_fmadd_ps(v0, _mm512_maskz_loadu_ps(__mmask16(all), at), sum[t][0]);
                sum[t][1] = _mm512_fmadd_ps(v1, _mm512_maskz_loadu_ps(__mmask16(all >> 16), at + 16), sum[t][1]);
            }
        }
        const __m512 scale = _mm512_set1_ps(256.f * (w.format == FP8_BLOCK ? fp8_scale(w, r, j0 / 128) : 1.f));
        UNROLL for (int t = 0; t < T; ++t) total[t] = _mm512_fmadd_ps(_mm512_add_ps(sum[t][0], sum[t][1]), scale, total[t]);
    }
    const bool nan = _mm256_cmpeq_epi8_mask(_mm512_castsi512_si256(top), _mm256_set1_epi8(-1));
    const float scale = nan ? std::numeric_limits<float>::quiet_NaN() : w.format == FP8_BLOCK ? 1.f : fp8_scale(w, r, 0);
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(total[t]) * scale;
}

template <int T>
void dots(const Matrix& w, int r, const float* x, int m, float* y, size_t ldy) {
    int t = 0;
    for (; t + T <= m; t += T) (w.format == NVFP4 ? dot_nvfp4<T> : dot_fp8<T>)(w, r, x + size_t(t) * w.k, y + t * ldy, ldy);
    if constexpr (T > 1) {
        if (t < m) dots<T - 1>(w, r, x + size_t(t) * w.k, m - t, y + t * ldy, ldy);
    }
}

// ---- Panels ----

// 16 bytes at `at` of each of 16 rows -> four registers of four bytes a row: dword r is row r's.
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

// The weights of 16 rows and `cols` columns from column j0 on, w[column][row]. `rows` are the rows'
// codes at column j0 rounded down as below; `scales` one of the 16 rows' scales for each 16 columns.
AVX512 void decode_nvfp4(const uint8_t* const* rows, const uint8_t* const* scales, int cols, float global, float (*w)[ROWS]) {
    const __m512 value = e2m1();
    for (int j = 0; j < cols; j += 32) {
        uint8_t last[16][16];
        const uint8_t* at[16];
        for (int r = 0; r < 16; ++r) {
            at[r] = rows[r] + j / 2;
            _mm_prefetch(reinterpret_cast<const char*>(at[r] + 128), _MM_HINT_T0);
            if (cols - j < 32) std::memcpy(last[r], at[r], 8), at[r] = last[r];
        }
        __m512i v[4];
        transpose(at, 0, v);
        for (int h = 0; h < 2 && j + 16 * h < cols; ++h) {
            alignas(64) float s[16];
            for (int r = 0; r < 16; ++r) s[r] = tables.value[scales[r][j / 16 + h] & 127];
            const __m512 scaled = _mm512_div_ps(_mm512_load_ps(s), _mm512_set1_ps(global));
            UNROLL for (int i = 0; i < 2; ++i) {
                __m512i q = v[2 * h + i];
                for (int c = 0; c < 8; ++c, q = _mm512_srli_epi32(q, 4))
                    _mm512_store_ps(w[j + 16 * h + 8 * i + c], _mm512_mul_ps(_mm512_permutexvar_ps(q, value), scaled));
            }
        }
    }
}

AVX512 void decode_fp8(const uint8_t* const* rows, const float (*scale)[ROWS], int cols, float (*w)[ROWS]) {
    const __m512i high0 = _mm512_load_si512(tables.high), high1 = _mm512_load_si512(tables.high + 64);
    const __m512i low0 = _mm512_load_si512(tables.low), low1 = _mm512_load_si512(tables.low + 64);
    const __m512i sign = _mm512_set1_epi8(-128), upper = _mm512_set1_epi32(int32_t(0xff000000));
    for (int j = 0; j < cols; j += 16) {
        uint8_t last[16][16];
        const uint8_t* at[16];
        for (int r = 0; r < 16; ++r) {
            at[r] = rows[r] + j;
            if (j % 64 == 0) _mm_prefetch(reinterpret_cast<const char*>(at[r] + 256), _MM_HINT_T0);
            if (cols - j < 16) std::memset(last[r], 0, 16), std::memcpy(last[r], at[r], cols - j), at[r] = last[r];
        }
        __m512i v[4];
        transpose(at, 0, v);
        const __m512 s = _mm512_load_ps(scale[j / 128]);
        for (int i = 0; i < 16 && j + i < cols; i += 4) {
            // the index's top bit, the sign, is not looked at
            __m512i high = _mm512_permutex2var_epi8(high0, v[i / 4], high1), low = _mm512_permutex2var_epi8(low0, v[i / 4], low1);
            high = _mm512_ternarylogic_epi32(high, v[i / 4], sign, 0xf8);  // high | v & sign
            const auto store = [&](int c, __m512i h, __m512i l) __attribute__((always_inline, target("avx512f"))) {
                // the byte at the top of h, then that of l
                const __m512i bits = _mm512_ternarylogic_epi32(_mm512_srli_epi32(_mm512_and_si512(l, upper), 8), h, upper, 0xf8);
                _mm512_store_ps(w[j + i + c], _mm512_mul_ps(_mm512_castsi512_ps(bits), s));
            };
            store(0, _mm512_slli_epi32(high, 24), _mm512_slli_epi32(low, 24));
            store(1, _mm512_slli_epi32(high, 16), _mm512_slli_epi32(low, 16));
            store(2, _mm512_slli_epi32(high, 8), _mm512_slli_epi32(low, 8));
            store(3, high, low);
        }
    }
}

// Rows r0 .. r0 + 31 (absent ones repeat the first) and `cols` columns from j0 on.
AVX512 void decode(const Matrix& w, int r0, int j0, int cols, Panel& p) {
    const uint8_t *rows[ROWS], *scales[ROWS];
    const int bits = w.format == NVFP4 ? 2 : 1;
    alignas(64) float scale[COLS / 128][ROWS];
    for (int i = 0; i < ROWS; ++i) {
        const int r = r0 + i < w.n ? r0 + i : r0;
        rows[i] = w.W + (size_t(r) * w.k + j0) / bits;
        if (w.format == NVFP4) scales[i] = w.scale8 + (size_t(r) * w.k + j0) / 16;
        else
            for (int g = 0; g * 128 < cols; ++g) scale[g][i] = fp8_scale(w, r, j0 / 128 + g);
    }
    for (int h = 0; h < ROWS; h += 16) {
        const auto at = reinterpret_cast<float(*)[ROWS]>(&p.w[0][h]);
        if (w.format == NVFP4) decode_nvfp4(rows + h, scales + h, cols, w.global_scale, at);
        else decode_fp8(rows + h, reinterpret_cast<const float(*)[ROWS]>(&scale[0][h]), cols, at);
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

template <int T>
void tiles(const Panel& p, int cols, const float* x, size_t k, int m, float* sums) {
    int t = 0;
    for (; t + T <= m; t += T) tile<T>(p, cols, x + t * k, k, sums + size_t(t) * ROWS);
    if constexpr (T > 1) {
        if (t < m) tiles<(T > 8 ? 8 : T / 2)>(p, cols, x + t * k, k, m - t, sums + size_t(t) * ROWS);
    }
}

AVX512 void panels(const Matrix& w, const float* x, int m, float* y, size_t ldy, Panel& panel, float* sums) {
    for (int r0 = 0; r0 < w.n; r0 += ROWS) {
        const int rows = least(ROWS, w.n - r0);
        std::memset(sums, 0, size_t(m) * ROWS * 4);
        for (int j = 0; j < w.k; j += COLS) {
            const int cols = least(COLS, w.k - j);
            decode(w, r0, j, cols, panel);
            tiles<TILE>(panel, cols, x + j, w.k, m, sums);
        }
        const __mmask16 a = rows >= 16 ? 0xffff : __mmask16((1u << rows) - 1);
        const __mmask16 b = rows == 32 ? 0xffff : rows > 16 ? __mmask16((1u << (rows - 16)) - 1) : __mmask16(0);
        for (int t = 0; t < m; ++t) {
            float* out = y + t * ldy + r0;
            _mm512_mask_storeu_ps(out, a, _mm512_load_ps(sums + size_t(t) * ROWS));
            if (b) _mm512_mask_storeu_ps(out + 16, b, _mm512_load_ps(sums + size_t(t) * ROWS + 16));
        }
    }
}

// ---- Rounding the activations ----

// v at the nearest number with MANTISSA bits and the smallest normal exponent LOWEST, halves to even:
// adding 2^(exponent + 23 - MANTISSA) leaves no room for the others.
template <int MANTISSA, int LOWEST>
AVX512 INLINE __m512 nearest(__m512 v) {
    const __m512 a = _mm512_abs_ps(v);
    const __m512i exponent = _mm512_max_epi32(_mm512_and_si512(_mm512_castps_si512(a), _mm512_set1_epi32(0x7f800000)), _mm512_set1_epi32((127 + LOWEST) << 23));
    const __m512 big = _mm512_castsi512_ps(_mm512_add_epi32(exponent, _mm512_set1_epi32((23 - MANTISSA) << 23)));
    return _mm512_or_ps(_mm512_sub_ps(_mm512_add_ps(a, big), big), _mm512_and_ps(v, _mm512_set1_ps(-0.f)));
}

AVX512 INLINE __m512 clip(__m512 v, float most) {
    return _mm512_max_ps(_mm512_min_ps(v, _mm512_set1_ps(most)), _mm512_set1_ps(-most));
}

AVX512 void round_nvfp4(const float* x, int k, float global, float* out) {
    for (int j = 0; j < k; j += 16) {
        const __m512 v = _mm512_loadu_ps(x + j);
        const __m512 wanted = clip(_mm512_set1_ps(_mm512_reduce_max_ps(_mm512_abs_ps(v)) / 6.f * global), 448.f);
        const __m512 s = _mm512_div_ps(nearest<3, -6>(wanted), _mm512_set1_ps(global));
        const __mmask16 some = _mm512_cmp_ps_mask(s, _mm512_setzero_ps(), _CMP_GT_OQ);
        const __m512 q = nearest<1, 0>(clip(_mm512_maskz_div_ps(some, v, s), 6.f));
        _mm512_storeu_ps(out + j, _mm512_mul_ps(q, s));
    }
}

// `scale` 0: the largest of the `count` values becomes 448.
AVX512 void round_fp8(const float* x, int count, float scale, float* out) {
    const auto mask = [&](int j) { return count - j >= 16 ? __mmask16(0xffff) : __mmask16((1u << (count - j)) - 1); };
    if (scale == 0.f) {
        __m512 most = _mm512_setzero_ps();
        for (int j = 0; j < count; j += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_maskz_loadu_ps(mask(j), x + j)));
        scale = _mm512_reduce_max_ps(most) / 448.f;
    }
    const __m512 s = _mm512_set1_ps(scale);
    const __mmask16 some = scale > 0.f ? 0xffff : 0;
    for (int j = 0; j < count; j += 16) {
        const __m512 q = nearest<3, -6>(clip(_mm512_maskz_div_ps(some, _mm512_maskz_loadu_ps(mask(j), x + j), s), 448.f));
        _mm512_mask_storeu_ps(out + j, mask(j), _mm512_mul_ps(q, s));
    }
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vbmi");
}

size_t scratch_bytes(int k, int m) { return sizeof(Panel) + aligned(size_t(m) * ROWS * 4) + aligned(size_t(m) * k * 4); }

void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) {
    if (m >= PANEL_MIN) {
        char* s = static_cast<char*>(scratch);
        panels(w, x, m, y, ldy, *reinterpret_cast<Panel*>(s), reinterpret_cast<float*>(s + sizeof(Panel)));
        return;
    }
    for (int r = 0; r < w.n; ++r) dots<DOT_TOKENS>(w, r, x, m, y + r, ldy);
}

void mul_quant(const Matrix& w, float x_scale, const float* x, int m, float* y, size_t ldy, void* scratch) {
    float* q = reinterpret_cast<float*>(static_cast<char*>(scratch) + sizeof(Panel) + aligned(size_t(m) * ROWS * 4));
    for (int t = 0; t < m; ++t) {
        const float* from = x + size_t(t) * w.k;
        float* to = q + size_t(t) * w.k;
        if (w.format == NVFP4) round_nvfp4(from, w.k, x_scale, to);
        else if (w.format == FP8_BLOCK)
            for (int j = 0; j < w.k; j += 128) round_fp8(from + j, least(128, w.k - j), 0.f, to + j);
        else round_fp8(from, w.k, w.format == FP8_TENSOR ? x_scale : 0.f, to);
    }
    mul(w, q, m, y, ldy, scratch);
}

}  // namespace float_quant_matmul_avx512
