// See float_quant_matmul_amx.h.
//
// Tokens go by blocks of 256 and columns by blocks of 1024, or 2048 for mul_quant, so that the block's
// activations, as tiles of 16 tokens by 32 columns, stay in the second-level cache of 2 MiB. For each 32 rows the weights of the block are
// decoded once into tiles of 16 rows by 32 columns, then multiplied with two tiles of tokens at a time.
#include "float_quant_matmul_amx.h"

#include <cpuid.h>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <sys/syscall.h>
#include <unistd.h>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512bf16,amx-tile,amx-bf16")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace float_quant_matmul_amx {
namespace {

constexpr int TOKENS = 256, MUL_COLS = 1024, QUANT_COLS = 2048;  // a block
constexpr int ROWS = 32, CHUNK = 32;     // of W: two tiles of rows; the columns of a tile
constexpr int SEG = 128;                 // columns that share a scale in FP8_BLOCK

struct Scratch {
    alignas(64) uint16_t x[TOKENS / 16][3 * MUL_COLS / CHUNK][16][CHUNK];  // [columns and part]: each activation is three or one
    alignas(64) uint16_t w[QUANT_COLS / CHUNK][2][CHUNK / 2][16][2];        // pairs of columns, as tdpbf16ps takes them
    alignas(64) float sum[2][2][16][16];                             // [tokens][rows], of a segment
    alignas(64) float total[32][2][16];                              // of the block's columns
    float x_scale[TOKENS][QUANT_COLS / SEG], peak[TOKENS];
};

// Every E4M3 number: as float32, and as bfloat16 (which holds it exactly), by bytes.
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

// ---- Weights ----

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

// The weights of 16 rows and 32 columns without their float32 scales, to[pair of columns][row]. `at`: the rows' codes.
AVX512 INLINE void decode_nvfp4(const uint8_t* const* at, const float (*scale)[16], uint16_t (*to)[16][2]) {
    const __m512 value = e2m1();
    __m512i v[4];
    transpose(at, 0, v);
    UNROLL for (int i = 0; i < 4; ++i) {
        const __m512 s = _mm512_load_ps(scale[i / 2]);
        UNROLL for (int b = 0; b < 4; ++b) {  // a byte is a pair; vpermps reads the low four bits
            const __m512i q = _mm512_srli_epi32(v[i], 8 * b);
            const __m512i first = _mm512_castps_si512(_mm512_mul_ps(_mm512_permutexvar_ps(q, value), s));
            const __m512i second = _mm512_castps_si512(_mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), value), s));
            _mm512_store_si512(to[4 * i + b], _mm512_mask_blend_epi16(0xaaaaaaaa, _mm512_srli_epi32(first, 16), second));
        }
    }
}
AVX512 INLINE void decode_fp8(const uint8_t* const* at, uint16_t (*to)[16][2]) {
    const __m512i high0 = _mm512_load_si512(tables.high), high1 = _mm512_load_si512(tables.high + 64);
    const __m512i low0 = _mm512_load_si512(tables.low), low1 = _mm512_load_si512(tables.low + 64);
    const __m512i sign = _mm512_set1_epi8(-128);
    const __m512i pair0 = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13, -1));
    const __m512i pair1 = _mm512_broadcast_i32x4(_mm_setr_epi8(2, -1, 3, -1, 6, -1, 7, -1, 10, -1, 11, -1, 14, -1, 15, -1));
    UNROLL for (int half = 0; half < 2; ++half) {
        __m512i v[4];
        transpose(at, 16 * half, v);
        UNROLL for (int i = 0; i < 4; ++i) {
            // the index's top bit, the sign, is not looked at
            __m512i high = _mm512_permutex2var_epi8(high0, v[i], high1);
            const __m512i low = _mm512_permutex2var_epi8(low0, v[i], low1);
            high = _mm512_ternarylogic_epi32(high, v[i], sign, 0xf8);  // high | v & sign
            const auto store = [&](int p, __m512i pair) __attribute__((always_inline, target("avx512f,avx512bw"))) {
                const __m512i h = _mm512_slli_epi16(_mm512_shuffle_epi8(high, pair), 8);
                _mm512_store_si512(to[8 * half + 2 * i + p], _mm512_or_si512(h, _mm512_shuffle_epi8(low, pair)));
            };
            store(0, pair0), store(1, pair1);
        }
    }
}

// Rows r0 .. r0 + 31 (absent ones repeat the first) and `cols` columns from j0 on.
AVX512 void decode(const Matrix& w, int r0, int j0, int cols, Scratch& s) {
    const int in = w.format == NVFP4 ? 2 : 1, bytes = CHUNK / in;
    for (int h = 0; h < 2; ++h) {
        const uint8_t *rows[16], *scales[16];
        for (int i = 0; i < 16; ++i) {
            const int r = r0 + 16 * h + i < w.n ? r0 + 16 * h + i : r0;
            rows[i] = w.W + (size_t(r) * w.k + j0) / in;
            if (w.format == NVFP4) scales[i] = w.scale8 + (size_t(r) * w.k + j0) / 16;
        }
        for (int c = 0; c * CHUNK < cols; ++c) {
            const int left = cols - c * CHUNK;
            uint8_t last[16][32];
            const uint8_t* at[16];
            for (int i = 0; i < 16; ++i) {
                at[i] = rows[i] + c * bytes;
                if (c * bytes % 64 == 0) _mm_prefetch(reinterpret_cast<const char*>(at[i] + 256), _MM_HINT_T0);
                if (left < CHUNK) std::memset(last[i], 0, 32), std::memcpy(last[i], at[i], left / in), at[i] = last[i];
            }
            if (w.format == NVFP4) {
                alignas(64) float scale[2][16];
                for (int i = 0; i < 16; ++i) {
                    scale[0][i] = tables.value[scales[i][2 * c] & 127];
                    scale[1][i] = left > 16 ? tables.value[scales[i][2 * c + 1] & 127] : 0.f;
                }
                decode_nvfp4(at, scale, s.w[c][h]);
            } else {
                decode_fp8(at, s.w[c][h]);
            }
        }
    }
}

// ---- Activations ----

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

AVX512 INLINE __m512 widen(__m512i v, int half) {  // 16 bfloat16
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half ? _mm512_extracti64x4_epi64(v, 1) : _mm512_castsi512_si256(v)), 16));
}
AVX512 INLINE __m512i narrow(__m512 a, __m512 b) { return (__m512i)_mm512_cvtne2ps_pbh(b, a); }

AVX512 float largest(const float* x, int count) {
    __m512 most = _mm512_setzero_ps();
    for (int j = 0; j < count; j += 16) {
        const __mmask16 some = count - j >= 16 ? __mmask16(0xffff) : __mmask16((1u << (count - j)) - 1);
        most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_maskz_loadu_ps(some, x + j)));
    }
    return _mm512_reduce_max_ps(most);
}

// 16 activations rounded, without their float32 scale: codes, for NVFP4 times the FP8 scale of the 16.
// `scale`: x_scale for NVFP4, else that of the activations.
template <bool FP4>
AVX512 INLINE __m512 rounded(__m512 v, float scale) {
    if (!FP4) return nearest<3, -6>(clip(_mm512_maskz_div_ps(scale > 0.f ? 0xffff : 0, v, _mm512_set1_ps(scale)), 448.f));
    const __m512 s8 = nearest<3, -6>(clip(_mm512_set1_ps(_mm512_reduce_max_ps(_mm512_abs_ps(v)) / 6.f * scale), 448.f));
    const __m512 s = _mm512_div_ps(s8, _mm512_set1_ps(scale));
    return _mm512_mul_ps(nearest<1, 0>(clip(_mm512_maskz_div_ps(_mm512_cmp_ps_mask(s, _mm512_setzero_ps(), _CMP_GT_OQ), v, s), 6.f)), s8);
}

// `cols` columns of token t of the block. x: the token's at the block's first column.
template <bool QUANT>
AVX512 void prepare(Format format, float x_scale, const float* x, int cols, int t, Scratch& s) {
    float by = x_scale;
    for (int c = 0; c * CHUNK < cols; ++c) {
        const int j = c * CHUNK, left = cols - j;
        if (QUANT && j % SEG == 0) {
            if (format == FP8_ROW) by = s.peak[t] / 448.f;
            if (format == FP8_BLOCK) by = largest(x + j, least(SEG, left)) / 448.f;
            s.x_scale[t][j / SEG] = format == NVFP4 ? 1.f / x_scale : by;
        }
        const uint32_t some = left >= 32 ? ~0u : (1u << left) - 1;
        __m512 a = _mm512_maskz_loadu_ps(__mmask16(some), x + j), b = _mm512_maskz_loadu_ps(__mmask16(some >> 16), x + j + 16);
        const auto to = [&](int part) { return s.x[t / 16][QUANT ? c : 3 * c + part][t % 16]; };
        if (QUANT) {
            a = format == NVFP4 ? rounded<true>(a, by) : rounded<false>(a, by);
            b = format == NVFP4 ? rounded<true>(b, by) : rounded<false>(b, by);
            _mm512_store_si512(to(0), narrow(a, b));
            continue;
        }
        UNROLL for (int part = 0; part < 3; ++part) {  // 8 bits each, and what is left is exact
            const __m512i v = narrow(a, b);
            _mm512_store_si512(to(part), v);
            a = _mm512_sub_ps(a, widen(v, 0)), b = _mm512_sub_ps(b, widen(v, 1));
        }
    }
}

// ---- Tiles ----

struct alignas(64) Config {
    uint8_t palette = 1, start = 0, none[14] = {};
    uint16_t width[16] = {};
    uint8_t height[16] = {};
    // 0 to 3: sums [tokens][rows of W]; 4, 5: activations; 6, 7: weights
    Config(int tokens0, int tokens1) {
        const int h[8] = {tokens0, tokens0, tokens1, tokens1, tokens0, tokens1, 16, 16};
        for (int i = 0; i < 8; ++i) width[i] = h[i] ? 64 : 0, height[i] = uint8_t(h[i]);
    }
};

// s.sum = 16 G tokens from group g on times 32 rows, over the 32-column chunks c .. end - 1.
template <int PARTS, int G>
AVX512 INLINE void product(int g, int c, int end, Scratch& s) {
    _tile_zero(0);
    _tile_zero(1);
    if (G == 2) {
        _tile_zero(2);
        _tile_zero(3);
    }
    for (; c < end; ++c) {
        _tile_loadd(6, s.w[c][0], 64);
        _tile_loadd(7, s.w[c][1], 64);
        UNROLL for (int p = 0; p < PARTS; ++p) {
            _tile_loadd(4, s.x[g][c * PARTS + p], 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            if (G == 2) {
                _tile_loadd(5, s.x[g + 1][c * PARTS + p], 64);
                _tile_dpbf16ps(2, 5, 6);
                _tile_dpbf16ps(3, 5, 7);
            }
        }
    }
    _tile_stored(0, s.sum[0][0], 64);
    _tile_stored(1, s.sum[0][1], 64);
    if (G == 2) {
        _tile_stored(2, s.sum[1][0], 64);
        _tile_stored(3, s.sum[1][1], 64);
    }
}

template <bool QUANT>
AVX512 void block(const Matrix& w, float x_scale, const float* x, int m, float* y, size_t ldy, Scratch& s) {
    constexpr int PARTS = QUANT ? 1 : 3, COLS = QUANT ? QUANT_COLS : MUL_COLS;
    const Config full(16, 16), last(least(16, m % 32), m % 32 > 16 ? m % 32 - 16 : 0);
    if (QUANT && w.format == FP8_ROW)
        for (int t = 0; t < m; ++t) s.peak[t] = largest(x + size_t(t) * w.k, w.k);
    for (int j0 = 0; j0 < w.k; j0 += COLS) {
        const int cols = least(COLS, w.k - j0), step = w.format == FP8_BLOCK ? SEG : COLS;
        for (int t = 0; t < m; ++t) prepare<QUANT>(w.format, x_scale, x + size_t(t) * w.k + j0, cols, t, s);
        for (int r0 = 0; r0 < w.n; r0 += ROWS) {
            decode(w, r0, j0, cols, s);
            const int rows = least(ROWS, w.n - r0);
            const uint32_t some = rows == 32 ? ~0u : (1u << rows) - 1;
            __m512 scale[2];  // FP8_BLOCK's is applied by segments
            if (w.format == FP8_ROW) {
                scale[0] = _mm512_maskz_loadu_ps(__mmask16(some), w.scale + r0);
                scale[1] = _mm512_maskz_loadu_ps(__mmask16(some >> 16), w.scale + r0 + 16);
            } else {
                scale[0] = scale[1] = _mm512_set1_ps(w.format == NVFP4 ? 1.f / w.global_scale : w.format == FP8_TENSOR ? w.scale[0] : 1.f);
            }
            for (int t0 = 0; t0 < m; t0 += 32) {
                if (t0 == 0 || t0 + 32 > m) _tile_loadconfig(t0 + 32 <= m ? &full : &last);
                // the outputs of the next tokens, a line in every page: nothing else would fetch them
                for (int t = t0 + 32; t < least(m, t0 + 64); ++t)
                    for (int h = 0; h < 2; ++h) _mm_prefetch(reinterpret_cast<const char*>(y + size_t(t) * ldy + r0 + 16 * h), _MM_HINT_T0);
                const int tokens = least(32, m - t0);
                for (int j = 0; j < cols; j += step) {
                    const int c = j / CHUNK, end = (least(cols, j + step) + CHUNK - 1) / CHUNK;
                    if (tokens > 16) product<PARTS, 2>(t0 / 16, c, end, s);
                    else product<PARTS, 1>(t0 / 16, c, end, s);
                    const float block = w.format == FP8_BLOCK ? fp8_scale(w, r0, (j0 + j) / SEG) : 1.f;
                    for (int t = 0; t < tokens; ++t) {
                        const __m512 by = _mm512_set1_ps(QUANT ? block * s.x_scale[t0 + t][j / SEG] : block);
                        UNROLL for (int h = 0; h < 2; ++h) {
                            const __m512 v = _mm512_load_ps(s.sum[t / 16][h][t % 16]);
                            _mm512_store_ps(s.total[t][h], j ? _mm512_fmadd_ps(v, by, _mm512_load_ps(s.total[t][h])) : _mm512_mul_ps(v, by));
                        }
                    }
                }
                for (int t = 0; t < tokens; ++t)
                    UNROLL for (int h = 0; h < 2; ++h) {
                        const __mmask16 in = __mmask16(some >> (16 * h));
                        float* out = y + size_t(t0 + t) * ldy + r0 + 16 * h;
                        const __m512 v = _mm512_load_ps(s.total[t][h]);
                        _mm512_mask_storeu_ps(out, in, j0 ? _mm512_fmadd_ps(v, scale[h], _mm512_maskz_loadu_ps(in, out)) : _mm512_mul_ps(v, scale[h]));
                    }
            }
        }
    }
    _tile_release();
}

}  // namespace

bool available() {
    unsigned a, b, c, d;
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512vbmi") || !__builtin_cpu_supports("avx512bf16"))
        return false;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d >> 22 & 1) || !(d >> 24 & 1)) return false;  // AMX-BF16, AMX-TILE
    return syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
}

size_t scratch_bytes() { return sizeof(Scratch); }

void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) {
    for (int t = 0; t < m; t += TOKENS)
        block<false>(w, 0.f, x + size_t(t) * w.k, least(TOKENS, m - t), y + size_t(t) * ldy, ldy, *static_cast<Scratch*>(scratch));
}
void mul_quant(const Matrix& w, float x_scale, const float* x, int m, float* y, size_t ldy, void* scratch) {
    for (int t = 0; t < m; t += TOKENS)
        block<true>(w, x_scale, x + size_t(t) * w.k, least(TOKENS, m - t), y + size_t(t) * ldy, ldy, *static_cast<Scratch*>(scratch));
}

}  // namespace float_quant_matmul_amx
