// See attention_input.h. Tokens go through the whole step in blocks of up to 256:
//
//   1  the sum of the squares of x, and from it the factor of the norm
//   2  the products with the three matrices, one of two ways
//        a few tokens: x is normed, then row by row, the weights decoded into registers and multiplied with every token in float32
//        more, on AMX: the activations of 1024 columns or more are normed and made tiles once for all three matrices, each activation as three
//        bfloat16 that together hold the float32 exactly. For each 32 rows the weights are decoded once into tiles of 16 rows by 32
//        columns, and multiplied with two tiles of tokens at a time
//   3  bias, norm of the heads, rotation
//
// The tiles hold weights as bfloat16 without rounding. NVFP4 and bfloat16 weights are such numbers themselves (but for NVFP4's one factor);
// of Q8_0 and Q4_K the codes are, and the scale and minimum that 32 columns share are applied to the sums of these 32.
#include "attention_input.h"

#include <cpuid.h>
#include <cstring>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512bf16")))
#define AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512bf16,amx-tile,amx-bf16")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace attention_input_amx {
namespace {

bool have_amx = false;

constexpr int TOKENS = 256, ACTIVATIONS = TOKENS * 1024;  // of a block: as tiles they stay in the second-level cache of 2 MiB
constexpr int COLS = 4096;                // the most columns of a block: of few tokens many, so that the weights are read in long pieces
constexpr int ROWS = 32, CHUNK = 32;      // of a matrix: two tiles of rows; the columns of a tile
constexpr int PARTS = 3;                  // bfloat16 of an activation

// From this many tokens on tiles are faster than rows.
int tiles_from(Type t) { return t == BF16 ? 8 : t == NVFP4 ? 4 : 5; }

// Of a block of m tokens.
int columns(int m) { return m <= 64 ? 4096 : m <= 128 ? 2048 : 1024; }

struct Tiles {
    alignas(64) uint16_t x[ACTIVATIONS / 16 / CHUNK][PARTS][16][CHUNK];  // [tokens / 16 * across + columns / 32]
    int across;
    alignas(64) uint16_t w[COLS / CHUNK][2][CHUNK / 2][16][2];  // pairs of columns, as tdpbf16ps takes them
    alignas(64) float scale[COLS / CHUNK][2][16], minus[COLS / CHUNK][2][16];  // Q8_0 and Q4_K
    alignas(64) float sum[2][2][16][16];                        // [tokens][rows], of a chunk or of all
    alignas(64) float total[32][2][16];
    alignas(64) float x_sum[COLS / CHUNK][TOKENS];  // Q4_K: of a chunk's activations
};

int least(int a, int b) { return a < b ? a : b; }
size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }
AVX512 INLINE __mmask16 first(int n) { return n >= 16 ? 0xffff : n <= 0 ? 0 : __mmask16((1u << n) - 1); }

size_t row_bytes(Type t, int h) { return t == Q8_0 ? size_t(h) / 32 * 34 : t == Q4_K ? size_t(h) / 256 * 144 : t == BF16 ? size_t(h) * 2 : size_t(h) / 2; }

// ---- Reading weights ----

// The E4M3 numbers that are not negative.
struct Tables {
    alignas(64) float e4m3[128];
    constexpr Tables() : e4m3() {
        for (int c = 0; c < 128; ++c) {
            const int e = c >> 3, f = c & 7;
            float v = e ? float(8 + f) : float(f);
            for (int i = e ? e : 1; i < 10; ++i) v /= 2;
            for (int i = 10; i < e; ++i) v *= 2;
            e4m3[c] = v;
        }
        e4m3[127] = __builtin_nanf("");
    }
};
constexpr Tables tables;

AVX512 INLINE __m512 e2m1() {
    return _mm512_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
}
AVX512 INLINE __m512 counting() { return _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

AVX512 INLINE float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// The eight scales and minimums of a Q4_K block: 6-bit integers times a float16.
AVX512 INLINE void q4k_scales(const uint8_t* block, float* scale, float* minus) {
    uint32_t a, b, c;
    std::memcpy(&a, block + 4, 4);
    std::memcpy(&b, block + 8, 4);
    std::memcpy(&c, block + 12, 4);
    const auto put = [](uint32_t low, uint32_t high, float by, float* to) __attribute__((always_inline, target("avx512f,avx512vl"))) {
        const __m128i bytes = _mm_cvtsi64_si128(int64_t(uint64_t(high) << 32 | low));
        _mm256_storeu_ps(to, _mm256_mul_ps(_mm256_set1_ps(by), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes))));
    };
    put(a & 0x3f3f3f3f, (c & 0x0f0f0f0f) | (a >> 2 & 0x30303030), half(block), scale);
    put(b & 0x3f3f3f3f, (c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030), half(block + 2), minus);
}

// ---- A few tokens ----

// Row r of a matrix times T tokens of u [][h]: y[t * ldy].
template <int T>
AVX512 void row_q8_0(const Matrix& w, int r, int h, const float* u, float* y, size_t ldy) {
    const uint8_t* p = static_cast<const uint8_t*>(w.W) + r * row_bytes(Q8_0, h);
    __m512 s[T][2];
    UNROLL for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = _mm512_setzero_ps();
    for (int j = 0; j < h; j += 32, p += 34) {
        _mm_prefetch(reinterpret_cast<const char*>(p + 1024), _MM_HINT_T0);
        const __m512 d = _mm512_set1_ps(half(p));
        const __m512 a = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(p + 2)))));
        const __m512 b = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(p + 18)))));
        UNROLL for (int t = 0; t < T; ++t) {
            s[t][0] = _mm512_fmadd_ps(a, _mm512_loadu_ps(u + size_t(t) * h + j), s[t][0]);
            s[t][1] = _mm512_fmadd_ps(b, _mm512_loadu_ps(u + size_t(t) * h + j + 16), s[t][1]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(s[t][0], s[t][1]));
}

// A sub-block has only 16 different weights: they are a register, and its codes look them up.
template <int T>
AVX512 void row_q4_k(const Matrix& w, int r, int h, const float* u, float* y, size_t ldy) {
    const uint8_t* p = static_cast<const uint8_t*>(w.W) + r * row_bytes(Q4_K, h);
    const __m512 code = counting();
    __m512 s[T][4];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int i = 0; i < 4; ++i) s[t][i] = _mm512_setzero_ps();
    for (int j = 0; j < h; j += 256, p += 144) {
        for (int i = 0; i < 192; i += 64) _mm_prefetch(reinterpret_cast<const char*>(p + 1024 + i), _MM_HINT_T0);
        float scale[8], minus[8];
        q4k_scales(p, scale, minus);
        for (int b = 0; b < 4; ++b) {
            const __m512 low = _mm512_fmsub_ps(code, _mm512_set1_ps(scale[2 * b]), _mm512_set1_ps(minus[2 * b]));
            const __m512 high = _mm512_fmsub_ps(code, _mm512_set1_ps(scale[2 * b + 1]), _mm512_set1_ps(minus[2 * b + 1]));
            UNROLL for (int i = 0; i < 2; ++i) {
                // permutexvar reads the low four bits of each index
                const __m512i q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(p + 16 + 32 * b + 16 * i)));
                const __m512 a = _mm512_permutexvar_ps(q, low), c = _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), high);
                UNROLL for (int t = 0; t < T; ++t) {
                    const float* ut = u + size_t(t) * h + j + 64 * b + 16 * i;
                    s[t][i] = _mm512_fmadd_ps(a, _mm512_loadu_ps(ut), s[t][i]);
                    s[t][2 + i] = _mm512_fmadd_ps(c, _mm512_loadu_ps(ut + 32), s[t][2 + i]);
                }
            }
        }
    }
    UNROLL for (int t = 0; t < T; ++t)
        y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[t][0], s[t][1]), _mm512_add_ps(s[t][2], s[t][3])));
}

// Each group of 16 columns is one register: its 8 bytes are broadcast, and vpmultishiftqb puts code i into the low bits of dword i.
template <int T>
AVX512 void row_nvfp4(const Matrix& w, int r, int h, const float* u, float* y, size_t ldy) {
    const uint8_t* q = static_cast<const uint8_t*>(w.W) + size_t(r) * (h / 2);
    const uint8_t* scale = w.scale + size_t(r) * (h / 16);
    const __m512i nibble = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    const __m512 value = e2m1();
    __m512 s[T][4];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int i = 0; i < 4; ++i) s[t][i] = _mm512_setzero_ps();
    const auto step = [&](int j, int i) __attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) {
        int64_t codes;
        std::memcpy(&codes, q + j / 2, 8);
        const __m512i index = _mm512_multishift_epi64_epi8(nibble, _mm512_set1_epi64(codes));
        const __m512 v = _mm512_mul_ps(_mm512_permutexvar_ps(index, value), _mm512_set1_ps(tables.e4m3[scale[j / 16] & 127]));
        UNROLL for (int t = 0; t < T; ++t) s[t][i] = _mm512_fmadd_ps(v, _mm512_loadu_ps(u + size_t(t) * h + j), s[t][i]);
    };
    int j = 0;
    for (; j + 64 <= h; j += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(q + j / 2 + 1024), _MM_HINT_T0);
        step(j, 0), step(j + 16, 1), step(j + 32, 2), step(j + 48, 3);
    }
    for (; j < h; j += 16) step(j, j / 16 % 4);
    UNROLL for (int t = 0; t < T; ++t)
        y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[t][0], s[t][1]), _mm512_add_ps(s[t][2], s[t][3]))) / w.global;
}

// N rows of bfloat16 from w on.
template <int N, int T>
AVX512 void rows_bf16(const uint16_t* w, int h, const float* u, float* y, size_t ldy) {
    __m512 s[T][N];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int r = 0; r < N; ++r) s[t][r] = _mm512_setzero_ps();
    const auto step = [&](int j, __mmask16 mask) __attribute__((always_inline, target("avx512f,avx512bw,avx512vl"))) {
        __m512 a[N];
        UNROLL for (int r = 0; r < N; ++r) _mm_prefetch(reinterpret_cast<const char*>(w + size_t(r) * h + j + 256), _MM_HINT_T0);
        UNROLL for (int r = 0; r < N; ++r)
            a[r] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, w + size_t(r) * h + j)), 16));
        UNROLL for (int t = 0; t < T; ++t) {
            const __m512 b = _mm512_maskz_loadu_ps(mask, u + size_t(t) * h + j);
            UNROLL for (int r = 0; r < N; ++r) s[t][r] = _mm512_fmadd_ps(b, a[r], s[t][r]);
        }
    };
    int j = 0;
    for (; j + 16 <= h; j += 16) step(j, 0xffff);
    if (j < h) step(j, first(h - j));
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int r = 0; r < N; ++r) y[t * ldy + r] = _mm512_reduce_add_ps(s[t][r]);
}

// f<T>(t) for tokens t .. t + T - 1, until m.
template <int T, class F>
INLINE void by_tokens(int t, int m, const F& f) {
    for (; t + T <= m; t += T) f.template operator()<T>(t);
    if constexpr (T > 1)
        if (t < m) by_tokens<T - 1>(t, m, f);
}
struct RowBf16 {
    const uint16_t* w;
    int n, h;
    const float* u;
    float* y;
    template <int T>
    void operator()(int t) const { (n == 8 ? rows_bf16<8, 1> : n == 4 ? rows_bf16<4, T> : rows_bf16<1, T>)(w, h, u + size_t(t) * h, y + size_t(t) * ldy, ldy); }
    size_t ldy;
};
struct RowBlocks {
    Type type;
    const Matrix& w;
    int r, h;
    const float* u;
    float* y;
    size_t ldy;
    template <int T>
    void operator()(int t) const {
        (type == Q8_0 ? row_q8_0<T> : type == Q4_K ? row_q4_k<T> : row_nvfp4<T>)(w, r, h, u + size_t(t) * h, y + size_t(t) * ldy, ldy);
    }
};

void by_rows(Type type, const Matrix& w, int n, int h, const float* u, int m, float* y) {
    for (int r = 0; r < n;) {
        if (type == BF16) {
            const int now = m == 1 && n - r >= 8 ? 8 : n - r >= 4 ? 4 : 1;
            by_tokens<6>(0, m, RowBf16{static_cast<const uint16_t*>(w.W) + size_t(r) * h, now, h, u, y + r, size_t(n)});
            r += now;
        } else {
            by_tokens<4>(0, m, RowBlocks{type, w, r, h, u, y + r, size_t(n)});
            ++r;
        }
    }
}

// ---- Tiles of weights ----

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

// Two columns of 16 rows, numbers that are bfloat16 kept as float32, side by side.
AVX512 INLINE __m512i pair(__m512 a, __m512 b) {
    return _mm512_mask_blend_epi16(0xaaaaaaaa, _mm512_srli_epi32(_mm512_castps_si512(a), 16), _mm512_castps_si512(b));
}

using Tile = uint16_t (*)[16][2];  // [pairs of columns][rows]

// 32 columns of 16 rows; `at` are the rows' bytes there.
AVX512 INLINE void tile_bf16(const uint8_t* const* at, Tile to) {
    UNROLL for (int half = 0; half < 2; ++half)
        UNROLL for (int q = 0; q < 2; ++q) {
            __m512i v[4];
            transpose(at, 32 * half + 16 * q, v);
            UNROLL for (int i = 0; i < 4; ++i) _mm512_store_si512(to[8 * half + 4 * q + i], v[i]);
        }
}
AVX512 INLINE void tile_nvfp4(const uint8_t* const* at, const float (*scale)[16], Tile to) {
    const __m512 value = e2m1();
    __m512i v[4];
    transpose(at, 0, v);
    UNROLL for (int i = 0; i < 4; ++i) {
        const __m512 s = _mm512_load_ps(scale[i / 2]);
        UNROLL for (int b = 0; b < 4; ++b) {  // a byte is a pair; vpermps reads the low four bits
            const __m512i q = _mm512_srli_epi32(v[i], 8 * b);
            _mm512_store_si512(to[4 * i + b], pair(_mm512_mul_ps(_mm512_permutexvar_ps(q, value), s),
                                                   _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), value), s)));
        }
    }
}
template <int B>
AVX512 INLINE __m512 signed_byte(__m512i v) {
    return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 24 - 8 * B), 24));
}
AVX512 INLINE void tile_q8_0(const uint8_t* const* at, Tile to) {
    UNROLL for (int half = 0; half < 2; ++half) {
        __m512i v[4];
        transpose(at, 2 + 16 * half, v);
        UNROLL for (int i = 0; i < 4; ++i) {
            _mm512_store_si512(to[8 * half + 2 * i], pair(signed_byte<0>(v[i]), signed_byte<1>(v[i])));
            _mm512_store_si512(to[8 * half + 2 * i + 1], pair(signed_byte<2>(v[i]), signed_byte<3>(v[i])));
        }
    }
}
// 64 columns, two tiles: their codes are the lower and the upper halves of the same bytes.
AVX512 INLINE void tiles_q4_k(const uint8_t* const* at, Tile low, Tile high) {
    const __m512 value = counting();
    UNROLL for (int half = 0; half < 2; ++half) {
        __m512i v[4];
        transpose(at, 16 * half, v);
        UNROLL for (int i = 0; i < 4; ++i)
            UNROLL for (int b = 0; b < 2; ++b) {
                const __m512i one = _mm512_srli_epi32(v[i], 16 * b), two = _mm512_srli_epi32(v[i], 16 * b + 8);
                const int to = 8 * half + 2 * i + b;
                _mm512_store_si512(low[to], pair(_mm512_permutexvar_ps(one, value), _mm512_permutexvar_ps(two, value)));
                _mm512_store_si512(high[to], pair(_mm512_permutexvar_ps(_mm512_srli_epi32(one, 4), value),
                                                  _mm512_permutexvar_ps(_mm512_srli_epi32(two, 4), value)));
            }
    }
}

// Rows r0 .. r0 + 31 (absent ones repeat the first) and `cols` columns from j0 on.
AVX512 void decode(Type type, const Matrix& w, int n, int h, int r0, int j0, int cols, Tiles& s) {
    const size_t stride = row_bytes(type, h), start = type == BF16 ? size_t(j0) * 2 : row_bytes(type, j0);
    for (int half = 0; half < 2; ++half) {
        const uint8_t *rows[16], *scales[16] = {};
        for (int i = 0; i < 16; ++i) {
            const int r = r0 + 16 * half + i < n ? r0 + 16 * half + i : r0;
            rows[i] = static_cast<const uint8_t*>(w.W) + r * stride + start;
            if (type == NVFP4) scales[i] = w.scale + (size_t(r) * h + j0) / 16;
        }
        if (type == Q4_K) {
            for (int c = 0; c * CHUNK < cols; c += 8) {
                for (int i = 0; i < 16; ++i) {
                    float scale[8], minus[8];
                    const uint8_t* block = rows[i] + c / 8 * 144;
                    for (int b = 0; b < 192; b += 64) _mm_prefetch(reinterpret_cast<const char*>(block + 288 + b), _MM_HINT_T0);
                    q4k_scales(block, scale, minus);
                    for (int g = 0; g < 8; ++g) s.scale[c + g][half][i] = scale[g], s.minus[c + g][half][i] = minus[g];
                }
                for (int g = 0; g < 8; g += 2) {
                    const uint8_t* at[16];
                    for (int i = 0; i < 16; ++i) at[i] = rows[i] + c / 8 * 144 + 16 + g * 16;
                    tiles_q4_k(at, s.w[c + g][half], s.w[c + g + 1][half]);
                }
            }
            continue;
        }
        const int bytes = type == Q8_0 ? 34 : type == BF16 ? 64 : 16;
        for (int c = 0; c * CHUNK < cols; ++c) {
            const int left = cols - c * CHUNK;
            uint8_t last[16][64];
            const uint8_t* at[16];
            for (int i = 0; i < 16; ++i) {
                at[i] = rows[i] + c * bytes;
                if (type != NVFP4 || c % 4 == 0) _mm_prefetch(reinterpret_cast<const char*>(at[i] + 256), _MM_HINT_T0);
                if (left < CHUNK) std::memset(last[i], 0, 64), std::memcpy(last[i], at[i], type == BF16 ? left * 2 : left / 2), at[i] = last[i];
            }
            if (type == BF16) {
                tile_bf16(at, s.w[c][half]);
            } else if (type == Q8_0) {
                alignas(32) uint16_t d[16];
                for (int i = 0; i < 16; ++i) std::memcpy(&d[i], at[i], 2);
                _mm512_store_ps(s.scale[c][half], _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)d)));
                tile_q8_0(at, s.w[c][half]);
            } else {
                alignas(64) float scale[2][16];
                for (int i = 0; i < 16; ++i) {
                    scale[0][i] = tables.e4m3[scales[i][2 * c] & 127];
                    scale[1][i] = left > 16 ? tables.e4m3[scales[i][2 * c + 1] & 127] : 0.f;
                }
                tile_nvfp4(at, scale, s.w[c][half]);
            }
        }
    }
}

// ---- Tiles of activations ----

AVX512 INLINE __m512 widen(__m256i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)); }

// `cols` columns of token t: x * norm * factor in three parts, each what the earlier ones leave, rounded; the last one is exact.
AVX512 void split(const float* x, const float* norm, float factor, int cols, int t, bool sums, Tiles& s) {
    const __m512 f = _mm512_set1_ps(factor);
    for (int c = 0; c * CHUNK < cols; ++c) {
        const int j = c * CHUNK;
        const __mmask16 low = first(cols - j), high = first(cols - j - 16);
        // in the order of `by_rows`: x times the factor first
        __m512 a = _mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(low, x + j), f), _mm512_maskz_loadu_ps(low, norm + j));
        __m512 b = _mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(high, x + j + 16), f), _mm512_maskz_loadu_ps(high, norm + j + 16));
        if (sums) s.x_sum[c][t] = _mm512_reduce_add_ps(_mm512_add_ps(a, b));
        UNROLL for (int p = 0; p < PARTS; ++p) {
            const __m512i v = (__m512i)_mm512_cvtne2ps_pbh(b, a);
            _mm512_store_si512(s.x[t / 16 * s.across + c][p][t % 16], v);
            a = _mm512_sub_ps(a, widen(_mm512_castsi512_si256(v))), b = _mm512_sub_ps(b, widen(_mm512_extracti64x4_epi64(v, 1)));
        }
    }
}

// ---- Products ----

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

// s.sum = 16 G tokens from group g on times 32 rows, over the chunks c .. end - 1.
template <int G>
AMX INLINE void product(int g, int c, int end, Tiles& s) {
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
            _tile_loadd(4, s.x[g * s.across + c][p], 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            if (G == 2) {
                _tile_loadd(5, s.x[(g + 1) * s.across + c][p], 64);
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

// s.total = up to 32 tokens from t0 on times 32 rows, over `cols` columns.
template <Type T, int G>
AMX void block(int t0, int tokens, int cols, Tiles& s) {
    const int chunks = (cols + CHUNK - 1) / CHUNK;
    if (T == BF16) {
        product<G>(t0 / 16, 0, chunks, s);
        for (int t = 0; t < tokens; ++t)
            UNROLL for (int h = 0; h < 2; ++h) _mm512_store_ps(s.total[t][h], _mm512_load_ps(s.sum[t / 16][h][t % 16]));
        return;
    }
    std::memset(s.total, 0, sizeof(s.total[0]) * tokens);
    for (int c = 0; c < chunks; ++c) {  // times the rows' scales, minus their minimums times the sum of the activations
        product<G>(t0 / 16, c, c + 1, s);
        const __m512 scale[2] = {_mm512_load_ps(s.scale[c][0]), _mm512_load_ps(s.scale[c][1])};
        const __m512 minus[2] = {_mm512_load_ps(s.minus[c][0]), _mm512_load_ps(s.minus[c][1])};
        for (int t = 0; t < tokens; ++t)
            UNROLL for (int h = 0; h < 2; ++h) {
                __m512 v = _mm512_load_ps(s.total[t][h]);
                if (T == Q4_K) v = _mm512_fnmadd_ps(_mm512_set1_ps(s.x_sum[c][t0 + t]), minus[h], v);
                _mm512_store_ps(s.total[t][h], _mm512_fmadd_ps(_mm512_load_ps(s.sum[t / 16][h][t % 16]), scale[h], v));
            }
    }
}

// `cols` columns from j0 on of all rows of a matrix, times the m tokens in s.x; added to y, or put there if j0 is 0.
AMX void by_tiles(Type type, const Matrix& w, int n, int h, int j0, int cols, int m, float* y, Tiles& s) {
    const Config full(16, 16), last(least(16, m % 32), m % 32 > 16 ? m % 32 - 16 : 0);
    const __m512 by = _mm512_set1_ps(type == NVFP4 ? 1.f / w.global : 1.f);
    const size_t ldy = n;
    for (int r0 = 0; r0 < n; r0 += ROWS) {
        decode(type, w, n, h, r0, j0, cols, s);
        const __mmask16 in[2] = {first(n - r0), first(n - r0 - 16)};
        for (int t0 = 0; t0 < m; t0 += 32) {
            const int tokens = least(32, m - t0);
            if (t0 == 0 || tokens < 32) _tile_loadconfig(tokens == 32 ? &full : &last);
            // the outputs of the next tokens, a line in every page: nothing else would fetch them
            for (int t = t0 + 32; t < least(m, t0 + 64); ++t)
                for (int i = 0; i < 2; ++i) _mm_prefetch(reinterpret_cast<const char*>(y + size_t(t) * ldy + r0 + 16 * i), _MM_HINT_T0);
            const auto go = [&](auto* two, auto* one) { (tokens > 16 ? two : one)(t0, tokens, cols, s); };
            if (type == Q8_0) go(block<Q8_0, 2>, block<Q8_0, 1>);
            else if (type == Q4_K) go(block<Q4_K, 2>, block<Q4_K, 1>);
            else go(block<BF16, 2>, block<BF16, 1>);  // and NVFP4, whose scales are in the tiles
            for (int t = 0; t < tokens; ++t)
                UNROLL for (int i = 0; i < 2; ++i) {
                    float* out = y + size_t(t0 + t) * ldy + r0 + 16 * i;
                    const __m512 v = _mm512_load_ps(s.total[t][i]);
                    _mm512_mask_storeu_ps(out, in[i], j0 ? _mm512_fmadd_ps(v, by, _mm512_maskz_loadu_ps(in[i], out)) : _mm512_mul_ps(v, by));
                }
        }
    }
}

// ---- Norms and rotation ----

AVX512 float squares(const float* x, int n) {
    __m512 s[4];
    UNROLL for (int i = 0; i < 4; ++i) s[i] = _mm512_setzero_ps();
    int j = 0;
    for (; j + 64 <= n; j += 64)
        UNROLL for (int i = 0; i < 4; ++i) {
            const __m512 v = _mm512_loadu_ps(x + j + 16 * i);
            s[i] = _mm512_fmadd_ps(v, v, s[i]);
        }
    for (; j < n; j += 16) {
        const __m512 v = _mm512_maskz_loadu_ps(first(n - j), x + j);
        s[0] = _mm512_fmadd_ps(v, v, s[0]);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}
AVX512 float inverse_root(float sum, int n, float eps) { return 1.f / _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(sum / float(n) + eps))); }

AVX512 void scale(const float* x, const float* norm, float factor, int n, float* to) {
    const __m512 f = _mm512_set1_ps(factor);
    for (int j = 0; j < n; j += 16) {
        const __mmask16 in = first(n - j);
        _mm512_mask_storeu_ps(to + j, in, _mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(in, x + j), f), _mm512_maskz_loadu_ps(in, norm + j)));
    }
}

// The first `rot` channels of a head, by `turn` [rot / 2][2]: channels (2 i, 2 i + 1) are a pair ...
AVX512 void turn_neighbours(float* v, int rot, const float* turn) {
    for (int j = 0; j < rot; j += 16) {
        const __mmask16 in = first(rot - j);
        const __m512 a = _mm512_maskz_loadu_ps(in, v + j), t = _mm512_maskz_loadu_ps(in, turn + j);
        const __m512 swapped = _mm512_permute_ps(a, 0xb1);
        _mm512_mask_storeu_ps(v + j, in, _mm512_fmaddsub_ps(a, _mm512_moveldup_ps(t), _mm512_mul_ps(swapped, _mm512_movehdup_ps(t))));
    }
}
// ... or (i, i + rot / 2).
AVX512 void turn_halves(float* v, int rot, const float* turn) {
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
    const int half = rot / 2;
    for (int j = 0; j < half; j += 16) {
        const __mmask16 in = first(half - j);
        const __m512 t0 = _mm512_maskz_loadu_ps(first(rot - 2 * j), turn + 2 * j), t1 = _mm512_maskz_loadu_ps(first(rot - 2 * j - 16), turn + 2 * j + 16);
        const __m512 c = _mm512_permutex2var_ps(t0, even, t1), s = _mm512_permutex2var_ps(t0, odd, t1);
        const __m512 a = _mm512_maskz_loadu_ps(in, v + j), b = _mm512_maskz_loadu_ps(in, v + half + j);
        _mm512_mask_storeu_ps(v + j, in, _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s)));
        _mm512_mask_storeu_ps(v + half + j, in, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
    }
}

AVX512 void add(const float* bias, int n, float* y) {
    for (int j = 0; j < n; j += 16) {
        const __mmask16 in = first(n - j);
        _mm512_mask_storeu_ps(y + j, in, _mm512_add_ps(_mm512_maskz_loadu_ps(in, y + j), _mm512_maskz_loadu_ps(in, bias + j)));
    }
}

bool on_tiles(const Layer& l, int m) { return have_amx && m >= tiles_from(l.type); }

}  // namespace

bool available() {
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512vbmi") || !__builtin_cpu_supports("avx512bf16"))
        return false;
    unsigned a, b, c, d;
    have_amx = __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d >> 22 & 1) && (d >> 24 & 1)  // AMX-BF16, AMX-TILE
               && syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
    return true;
}

size_t scratch_bytes(const Layer& l, int m) {
    // the last block may be a small one
    const size_t rows = aligned(size_t(least(m, TOKENS)) * l.h * sizeof(float)), tiles = sizeof(Tiles) + TOKENS * sizeof(float);
    return rows > tiles ? rows : tiles;
}

AMX void run(const Layer& l, const float* x, int m, const int32_t* pos, const float* rope, float* q, float* k, float* v, void* scratch) {
    const Matrix* w[3] = {&l.q, &l.k, &l.v};
    float* out[3] = {q, k, v};
    const int heads[3] = {l.heads, l.kv_heads, l.kv_heads};
    const float* head_norm[3] = {l.q_norm, l.k_norm, nullptr};
    for (int done = 0; done < m; done += TOKENS) {
        const int now = least(TOKENS, m - done);
        const float* from = x + size_t(done) * l.h;
        const auto to = [&](int i) { return out[i] + size_t(done) * heads[i] * l.dim; };
        if (on_tiles(l, now)) {
            Tiles& s = *static_cast<Tiles*>(scratch);
            float* factor = reinterpret_cast<float*>(&s + 1);
            for (int t = 0; t < now; ++t) factor[t] = inverse_root(squares(from + size_t(t) * l.h, l.h), l.h, l.eps);
            const int most = columns(now);
            s.across = most / CHUNK;
            for (int j0 = 0; j0 < l.h; j0 += most) {
                const int cols = least(most, l.h - j0);
                for (int t = 0; t < now; ++t) split(from + size_t(t) * l.h + j0, l.norm + j0, factor[t], cols, t, l.type == Q4_K, s);
                for (int i = 0; i < 3; ++i) by_tiles(l.type, *w[i], heads[i] * l.dim, l.h, j0, cols, now, to(i), s);
            }
            _tile_release();
        } else {
            float* u = static_cast<float*>(scratch);
            for (int t = 0; t < now; ++t) {
                const float* row = from + size_t(t) * l.h;
                scale(row, l.norm, inverse_root(squares(row, l.h), l.h, l.eps), l.h, u + size_t(t) * l.h);
            }
            for (int i = 0; i < 3; ++i) by_rows(l.type, *w[i], heads[i] * l.dim, l.h, u, now, to(i));
        }
        for (int t = 0; t < now; ++t) {
            const float* turn = l.rot ? rope + size_t(pos[done + t]) * l.rot : nullptr;
            for (int i = 0; i < 3; ++i) {
                float* y = to(i) + size_t(t) * heads[i] * l.dim;
                if (w[i]->bias) add(w[i]->bias, heads[i] * l.dim, y);
                if (i == 2) break;
                for (int head = 0; head < heads[i]; ++head, y += l.dim) {
                    if (head_norm[i]) scale(y, head_norm[i], inverse_root(squares(y, l.dim), l.dim, l.head_eps), l.dim, y);
                    if (l.rot) (l.adjacent ? turn_neighbours : turn_halves)(y, l.rot, turn);
                }
            }
        }
    }
}

}  // namespace attention_input_amx
