// See q8_0_matmul.h. For each block of 32 columns every path computes
//
//     sum = the integer sum of w[j] * p[j]             exact
//     y  += (d_w * d_x) * float(sum)                   three roundings: no fused multiply-add
//
// and takes a row's blocks in order. That is all it needs for equal bits.
//
// The block layout and the rounding of activations are ggml's (MIT, see LICENSE).
#include "q8_0_matmul.h"

#include <cpuid.h>
#include <cstring>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

// Compilers may fuse the product and the sum of two intrinsics into one rounding, some functions and not others.
#ifdef __clang__
#pragma clang fp contract(off)
#else
#pragma GCC optimize("fp-contract=off")
#endif

#define AVX512 __attribute__((target("avx2,f16c,avx512f,avx512bw,avx512dq,avx512vl")))
#define WITH_VNNI __attribute__((target("avx2,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
#define WITH_AMX __attribute__((target("avx2,f16c,avx512f,avx512bw,avx512dq,avx512vl,amx-tile,amx-int8")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace q8_0_matmul_amx {
namespace {

constexpr int BLOCK = 34;      // bytes: a float16 and 32 codes
constexpr int TILE = 16;       // rows of W, or tokens, of a tile
constexpr int ROWS = 2 * TILE; // of W at a time
constexpr int TOKENS = 256;    // at a time: their codes stay in the second-level cache, their sums in the first
constexpr int AMX_MIN = 2;     // tokens from which tiles are faster

int least(int a, int b) { return a < b ? a : b; }
size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// The activations of up to TOKENS tokens, block by block.
struct Scratch {
    int8_t* codes;  // [k / 32][M][32], M the tokens rounded up to whole tiles
    float* scale;   // [k / 32][M]
    float* sums;    // [M][ROWS]
    int M;
};

Scratch carve(void* p, int k, int m) {
    const int M = (least(m, TOKENS) + TILE - 1) / TILE * TILE;
    char* c = static_cast<char*>(p);
    const size_t codes = size_t(k) * M, scale = aligned(size_t(k / 32) * M * 4);
    return {reinterpret_cast<int8_t*>(c), reinterpret_cast<float*>(c + codes), reinterpret_cast<float*>(c + codes + scale), M};
}

AVX512 INLINE float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// 32 columns: scale max|x| / 127, halves away from zero; the scale is kept as float16
AVX512 INLINE float round_32(const float* x, int8_t* q) {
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

AVX512 void round_activations(const float* x, int k, int m, const Scratch& s) {
    for (int t = 0; t < m; ++t)
        for (int g = 0; g < k / 32; ++g) {
            const size_t at = size_t(g) * s.M + t;
            s.scale[at] = round_32(x + size_t(t) * k + 32 * g, s.codes + 32 * at);
        }
}

// ---- A few tokens ----

// Four sums in each 128 bits of v[0..3] -> four sums, those of v[i] in lane i.
AVX512 INLINE __m128i across(const __m256i* v) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    return _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
}

// Four products of a row and a token: R rows and T tokens, 4 x 1 or 1 x 4. vpdpbusd and vpmaddubsw want one side unsigned:
// |w|, at most 128, with w's signs moved to the token's codes, which are never -128. Pairs of products
// fit 16 bits: 2 * 128 * 127.
#define DOTS(NAME, TARGET, ADD)                                                                                         \
    template <int R, int T>                                                                                             \
    TARGET void NAME(const uint8_t* w, size_t stride, int blocks, const int8_t* codes, const float* scale, int M, float* y, size_t ldy) { \
        static_assert(R * T == 4 && (R == 1 || T == 1), "");                                                            \
        __m128 sum = _mm_setzero_ps();                                                                                  \
        for (int g = 0; g < blocks; ++g, w += BLOCK, codes += size_t(M) * 32, scale += M) {                             \
            __m256i v[4];                                                                                               \
            __m128 d;                                                                                                   \
            if (T == 4) {                                                                                               \
                _mm_prefetch(reinterpret_cast<const char*>(w + 1024), _MM_HINT_T0);                                     \
                const __m256i q = _mm256_loadu_si256((const __m256i*)(w + 2)), a = _mm256_abs_epi8(q);                  \
                UNROLL for (int t = 0; t < 4; ++t) {                                                                    \
                    const __m256i b = _mm256_sign_epi8(_mm256_load_si256((const __m256i*)(codes + 32 * t)), q);         \
                    v[t] = ADD(a, b);                                                                                   \
                }                                                                                                       \
                d = _mm_mul_ps(_mm_set1_ps(half(w)), _mm_loadu_ps(scale));                                              \
            } else {                                                                                                    \
                const __m256i p = _mm256_load_si256((const __m256i*)codes);                                             \
                UNROLL for (int r = 0; r < 4; ++r) {                                                                    \
                    _mm_prefetch(reinterpret_cast<const char*>(w + r * stride + 1024), _MM_HINT_T0);                    \
                    const __m256i q = _mm256_loadu_si256((const __m256i*)(w + r * stride + 2));                         \
                    v[r] = ADD(_mm256_abs_epi8(q), _mm256_sign_epi8(p, q));                                             \
                }                                                                                                       \
                const __m128 dw = _mm_setr_ps(half(w), half(w + stride), half(w + 2 * stride), half(w + 3 * stride));   \
                d = _mm_mul_ps(dw, _mm_set1_ps(*scale));                                                                \
            }                                                                                                           \
            const __m128 product = _mm_mul_ps(d, _mm_cvtepi32_ps(across(v)));                                           \
            sum = _mm_add_ps(sum, product);                                                                             \
        }                                                                                                               \
        alignas(16) float out[4];                                                                                       \
        _mm_store_ps(out, sum);                                                                                         \
        for (int i = 0; i < 4; ++i) y[T == 4 ? i * ldy : i] = out[i];                                                   \
    }

#define ADD_VNNI(a, b) _mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b)
#define ADD_BW(a, b) _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1))
DOTS(dots_vnni, WITH_VNNI, ADD_VNNI)
DOTS(dots_bw, AVX512, ADD_BW)

void rows(Path path, const uint8_t* W, int n, int k, int m, float* y, size_t ldy, const Scratch& s) {
    const auto four_tokens = path == BW ? dots_bw<1, 4> : dots_vnni<1, 4>;
    const auto four_rows = path == BW ? dots_bw<4, 1> : dots_vnni<4, 1>;
    const size_t stride = row_bytes(k);
    int t = 0;
    for (int r = 0; r < n; ++r)
        for (t = 0; t + 4 <= m; t += 4)
            four_tokens(W + r * stride, 0, k / 32, s.codes + 32 * t, s.scale + t, s.M, y + t * ldy + r, ldy);
    for (t = m / 4 * 4; t < m; ++t)
        for (int r = 0; r < n; r += 4) {
            const uint8_t* w = W + r * stride;
            if (n - r >= 4) {
                four_rows(w, stride, k / 32, s.codes + 32 * t, s.scale + t, s.M, y + t * ldy + r, 0);
                continue;
            }
            for (int i = r; i < n; ++i) {  // the same row four times
                float same[4];
                four_rows(W + i * stride, 0, k / 32, s.codes + 32 * t, s.scale + t, s.M, same, 0);
                y[t * ldy + i] = same[0];
            }
        }
}

// ---- Tiles ----

struct Config {
    uint8_t palette = 1, start = 0, none[14] = {};
    uint16_t bytes[16] = {};
    uint8_t height[16] = {};
};

// The codes of a block of 16 rows, four columns of all rows after each other, as tdpbssd takes them; and the scales.
AVX512 INLINE void pack(const uint8_t* const* rows, size_t at, int8_t (*to)[64], float* scale) {
    __m512i v[8];
    alignas(32) uint16_t d[16];
    for (int r = 0; r < 16; ++r) std::memcpy(&d[r], rows[r] + at, 2);
    _mm512_store_ps(scale, _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)d)));
    UNROLL for (int h = 0; h < 2; ++h) {
        UNROLL for (int i = 0; i < 4; ++i) {
            const size_t c = at + 2 + 16 * h;
            __m512i a = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)(rows[i] + c)));
            a = _mm512_inserti32x4(a, _mm_loadu_si128((const __m128i*)(rows[i + 4] + c)), 1);
            a = _mm512_inserti32x4(a, _mm_loadu_si128((const __m128i*)(rows[i + 8] + c)), 2);
            v[i] = _mm512_inserti32x4(a, _mm_loadu_si128((const __m128i*)(rows[i + 12] + c)), 3);
        }
        const __m512i a = _mm512_unpacklo_epi32(v[0], v[1]), b = _mm512_unpackhi_epi32(v[0], v[1]);
        const __m512i c = _mm512_unpacklo_epi32(v[2], v[3]), e = _mm512_unpackhi_epi32(v[2], v[3]);
        _mm512_store_si512(to[4 * h], _mm512_unpacklo_epi64(a, c));
        _mm512_store_si512(to[4 * h + 1], _mm512_unpackhi_epi64(a, c));
        _mm512_store_si512(to[4 * h + 2], _mm512_unpacklo_epi64(b, e));
        _mm512_store_si512(to[4 * h + 3], _mm512_unpackhi_epi64(b, e));
    }
}

// sums[t][h] += the products of one block, for the tokens of one tile and 16 rows
AVX512 INLINE void add(const int32_t (*v)[16], const float* dw, const float* dx, int tokens, float (*sums)[ROWS], int h) {
    const __m512 d = _mm512_load_ps(dw);
    for (int t = 0; t < tokens; ++t) {
        const __m512 product = _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(dx[t])), _mm512_cvtepi32_ps(_mm512_load_si512(v[t])));
        _mm512_store_ps(sums[t] + 16 * h, _mm512_add_ps(_mm512_load_ps(sums[t] + 16 * h), product));
    }
}

// Tokens t0 to t1. All of their tiles are full, or there are at most two: so one configuration does.
WITH_AMX void tiles(const uint8_t* W, int n, int k, int t0, int t1, float* y, size_t ldy, const Scratch& s) {
    const int blocks = k / 32, first = least(t1 - t0, TILE), second = t1 - t0 > ROWS ? TILE : t1 - t0 - first;
    Config config;
    for (int i = 0; i < 8; ++i) config.bytes[i] = 64, config.height[i] = 8;  // 6 and 7: weights
    config.height[0] = config.height[1] = config.height[4] = uint8_t(first);
    config.height[2] = config.height[3] = config.height[5] = uint8_t(second);
    config.bytes[4] = config.bytes[5] = 32;
    if (!second) config.bytes[2] = config.bytes[3] = config.bytes[5] = 0;
    _tile_loadconfig(&config);

    alignas(64) int8_t w[2][8][64];
    alignas(64) int32_t v[4][TILE][16];
    alignas(64) float dw[2][16];
    const auto sums = reinterpret_cast<float(*)[ROWS]>(s.sums);
    const size_t stride = row_bytes(k);
    for (int r0 = 0; r0 < n; r0 += ROWS) {
        const int count = least(ROWS, n - r0);
        const bool two = count > TILE;
        const uint8_t* rows[ROWS];  // absent ones repeat the first
        for (int i = 0; i < ROWS; ++i) rows[i] = W + (r0 + (i < count ? i : 0)) * stride;
        std::memset(sums, 0, size_t(t1 - t0) * sizeof *sums);
        for (int g = 0; g < blocks; ++g) {
            const size_t at = size_t(g) * BLOCK;
            for (int i = 0; i < count; ++i) _mm_prefetch(reinterpret_cast<const char*>(rows[i] + at + 256), _MM_HINT_T0);
            pack(rows, at, w[0], dw[0]);
            _tile_loadd(6, w[0], 64);
            if (two) {
                pack(rows + TILE, at, w[1], dw[1]);
                _tile_loadd(7, w[1], 64);
            }
            for (int t = t0; t < t1; t += ROWS) {
                const bool pair = t + TILE < t1;
                const size_t from = size_t(g) * s.M + t;
                _tile_loadd(4, s.codes + 32 * from, 32);
                _tile_zero(0);
                _tile_dpbssd(0, 4, 6);
                if (two) {
                    _tile_zero(1);
                    _tile_dpbssd(1, 4, 7);
                }
                if (pair) {
                    _tile_loadd(5, s.codes + 32 * (from + TILE), 32);
                    _tile_zero(2);
                    _tile_dpbssd(2, 5, 6);
                    if (two) {
                        _tile_zero(3);
                        _tile_dpbssd(3, 5, 7);
                    }
                }
                _tile_stored(0, v[0], 64);
                if (two) _tile_stored(1, v[1], 64);
                if (pair) {
                    _tile_stored(2, v[2], 64);
                    if (two) _tile_stored(3, v[3], 64);
                }
                for (int i = 0; i <= int(pair); ++i)
                    for (int h = 0; h <= int(two); ++h)
                        add(v[2 * i + h], dw[h], s.scale + from + TILE * i, i ? second : first, sums + (t - t0) + TILE * i, h);
            }
        }
        const uint32_t some = count == ROWS ? ~0u : (1u << count) - 1;
        for (int t = t0; t < t1; ++t) {
            float* out = y + t * ldy + r0;
            _mm512_mask_storeu_ps(out, __mmask16(some), _mm512_load_ps(sums[t - t0]));
            if (two) _mm512_mask_storeu_ps(out + 16, __mmask16(some >> 16), _mm512_load_ps(sums[t - t0] + 16));
        }
    }
    _tile_release();
}

}  // namespace

bool available(Path path) {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("f16c") || !__builtin_cpu_supports("avx512f") ||
        !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512dq") || !__builtin_cpu_supports("avx512vl"))
        return false;
    if (path == BW) return true;
    if (!__builtin_cpu_supports("avx512vnni")) return false;
    if (path == VNNI) return true;
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d >> 24 & 1) || !(d >> 25 & 1)) return false;  // AMX-TILE, AMX-INT8
    return syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
}

Path choose(Path most, int m) { return most == AMX && m < AMX_MIN ? VNNI : most; }

size_t scratch_bytes(int k, int m) {
    const Scratch s = carve(nullptr, k, m);
    return reinterpret_cast<uintptr_t>(s.sums) + size_t(s.M) * ROWS * 4;
}

void mul_q8(Path path, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    const Scratch s = carve(scratch, k, m);
    for (int t = 0; t < m; t += TOKENS) {
        const int tokens = least(TOKENS, m - t), whole = tokens / ROWS * ROWS;
        float* out = y + t * ldy;
        round_activations(x + size_t(t) * k, k, tokens, s);
        if (path != AMX) {
            rows(path, W, n, k, tokens, out, ldy, s);
            continue;
        }
        if (whole) tiles(W, n, k, 0, whole, out, ldy, s);
        if (whole < tokens) tiles(W, n, k, whole, tokens, out, ldy, s);
    }
}

}  // namespace q8_0_matmul_amx
