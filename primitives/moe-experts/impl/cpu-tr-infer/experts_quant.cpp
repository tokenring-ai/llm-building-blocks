// `experts_quant`: codes as whole numbers, 2 v for a value v, which an 8-bit product sums exactly over a block of 16
// columns; the sum times the two scales is added in float32. A few tokens go row by row with VNNI, more through AMX
// tiles: 16 rows by 16 tokens by one block.
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "picks.h"

#define VNNI __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512vbmi")))
#define AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512vbmi,amx-tile,amx-int8")))

namespace moe_tr_infer {
namespace {

constexpr int AT_ONCE = 48;       // picks of one expert
constexpr int VNNI_UP_TO = 4;     // tokens for which VNNI is the faster
constexpr int VNNI_AT_ONCE = 12;  // tokens it takes at a time, where there is no AMX

// Tokens rounded to NVFP4: codes [m][k], and the scale of each 16 columns [m][k / 16], over four, as a product of two
// codes is four times that of their values.
struct Tokens {
    int8_t* q;
    float* s;
};

// ---- Rounding

VNNI INLINE __m512 bfloat16(__m512 v) {  // the nearest, halves to even, subnormal numbers as well
    const __m512i i = _mm512_castps_si512(v), odd = _mm512_and_si512(_mm512_srli_epi32(i, 16), _mm512_set1_epi32(1));
    const __m512i up = _mm512_add_epi32(_mm512_add_epi32(i, _mm512_set1_epi32(0x7fff)), odd);
    return _mm512_castsi512_ps(_mm512_and_si512(up, _mm512_set1_epi32(int(0xffff0000))));
}
// 0 <= v <= 448 to the nearest E4M3, halves to even: added to a number whose last place is E4M3's there, and taken off.
inline float nearest_e4m3(float v) {
    uint32_t i;
    std::memcpy(&i, &v, 4);
    i = (i < (121u << 23) ? 121u << 23 : i & 0x7f800000u) + (20u << 23);  // 2^(e + 20), at least 2^(-6 + 20)
    float big;
    std::memcpy(&big, &i, 4);
    big *= 1.5f;
    volatile float sum = v + big;
    return sum - big;
}

VNNI void quantize(const float* x, int k, float c, int8_t* q, float* scale) {
    const __m512 limit[7] = {_mm512_set1_ps(0.25f), _mm512_set1_ps(0.75f), _mm512_set1_ps(1.25f), _mm512_set1_ps(1.75f),
                             _mm512_set1_ps(2.5f), _mm512_set1_ps(3.5f), _mm512_set1_ps(5.f)};
    for (int j = 0; j < k; j += 16) {
        const __m512 v = _mm512_loadu_ps(x + j);
        const float a = _mm512_reduce_max_ps(_mm512_abs_ps(v)) / 6.f * c;
        const float s = nearest_e4m3(a < 448.f ? a : 448.f) / c;
        scale[j / 16] = s * 0.25f;
        const __m512 r = _mm512_div_ps(_mm512_abs_ps(v), _mm512_set1_ps(s));
        __m512i n = _mm512_setzero_si512();  // 0 1 2 3 4 6 8 12: a step at each limit, which is itself the even code's
        UNROLL for (int i = 0; i < 7; ++i) {
            const __mmask16 over = i % 2 ? _mm512_cmp_ps_mask(r, limit[i], _CMP_GE_OQ) : _mm512_cmp_ps_mask(r, limit[i], _CMP_GT_OQ);
            n = _mm512_mask_add_epi32(n, over, n, _mm512_set1_epi32(i < 4 ? 1 : i < 6 ? 2 : 4));
        }
        n = _mm512_mask_sub_epi32(n, _mm512_movepi32_mask(_mm512_castps_si512(v)), _mm512_setzero_si512(), n);
        if (s == 0) n = _mm512_setzero_si512();
        _mm_store_si128(reinterpret_cast<__m128i*>(q + j), _mm512_cvtepi32_epi8(n));
    }
}

// ---- The products

// 64 codes from 32 bytes, looked up in `table`.
VNNI INLINE __m512i codes(const uint8_t* w, __m512i table) {
    const __m512i at = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x1C1814100C080400), _mm512_cvtepu32_epi64(load32(w)));
    return _mm512_shuffle_epi8(table, _mm512_and_si512(at, _mm512_set1_epi8(15)));
}
VNNI INLINE __m512i table_plus(int plus) {
    const __m128i v = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    return _mm512_broadcast_i32x4(_mm_add_epi8(v, _mm_set1_epi8(char(plus))));
}
constexpr int PLUS = 12;  // vpdpbusd takes one unsigned factor: the weights' codes plus this

// The four sums of each lane of d0 to d3: in lane L, sum(d0.L), sum(d1.L), sum(d2.L), sum(d3.L).
VNNI INLINE __m512i lanes(__m512i d0, __m512i d1, __m512i d2, __m512i d3) {
    const __m512i a = _mm512_add_epi32(_mm512_unpacklo_epi32(d0, d1), _mm512_unpackhi_epi32(d0, d1));
    const __m512i b = _mm512_add_epi32(_mm512_unpacklo_epi32(d2, d3), _mm512_unpackhi_epi32(d2, d3));
    return _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
}
VNNI INLINE __m128 across(__m512 v) {
    const __m256 two = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    return _mm_add_ps(_mm256_castps256_ps128(two), _mm256_extractf128_ps(two, 1));
}

// One matrix of an expert: n rows of k codes.
struct Matrix {
    const uint8_t *w, *scale;
    int n, k;
};

// 64 columns of a token: minus PLUS times the sum of each block's codes, a block to a lane. To start its sums from.
VNNI INLINE __m512i start(const int8_t* q) {
    const __m512i sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(PLUS), _mm512_loadu_si512(q));
    return _mm512_sub_epi32(_mm512_setzero_si512(), sum);
}

// The last k % 64 columns of a row and a token.
VNNI float rest(const Matrix& a, int r, const Tokens& x, int t) {
    static const int8_t value[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    float sum = 0;
    for (int b = a.k / 64 * 4; b < a.k / 16; ++b) {
        const uint8_t* w = a.w + size_t(r) * (a.k / 2) + 8 * b;
        const int8_t* q = x.q + size_t(t) * a.k + 16 * b;
        int dot = 0;
        for (int i = 0; i < 8; ++i) dot += value[w[i] & 15] * q[2 * i] + value[w[i] >> 4] * q[2 * i + 1];
        const float s = _mm512_cvtss_f32(e4m3(_mm_cvtsi32_si128(a.scale[size_t(r) * (a.k / 16) + b])));
        sum = __builtin_fmaf(float(dot), s * x.s[size_t(t) * (a.k / 16) + b], sum);
    }
    return sum;
}

// y [1][n]: four rows at a time.
VNNI void one_token(const Matrix& a, const Tokens& x, float* y) {
    const __m512i table = table_plus(PLUS);
    const size_t bytes = size_t(a.k) / 2, scales = size_t(a.k) / 16;
    const __m128i turn = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i spread = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    for (int r = 0; r < a.n; r += 4) {
        const uint8_t *w = a.w + r * bytes, *s = a.scale + r * scales;
        __m512 sum = _mm512_setzero_ps();
        for (int g = 0; g < a.k / 64; ++g) {
            const __m512i q = _mm512_loadu_si512(x.q + 64 * g), from = start(x.q + 64 * g);
            __m512i d[4];
            UNROLL for (int i = 0; i < 4; ++i) {
                _mm_prefetch(reinterpret_cast<const char*>(w + (i + 4) * bytes + 32 * g), _MM_HINT_T0);
                d[i] = _mm512_dpbusd_epi32(from, codes(w + i * bytes + 32 * g, table), q);
            }
            __m128i b = _mm_cvtsi32_si128(read<int>(s + 4 * g));
            b = _mm_insert_epi32(b, read<int>(s + scales + 4 * g), 1);
            b = _mm_insert_epi32(b, read<int>(s + 2 * scales + 4 * g), 2);
            b = _mm_insert_epi32(b, read<int>(s + 3 * scales + 4 * g), 3);
            const __m512 sx = _mm512_permutexvar_ps(spread, _mm512_castps128_ps512(_mm_loadu_ps(x.s + 4 * g)));
            const __m512 scale = _mm512_mul_ps(e4m3(_mm_shuffle_epi8(b, turn)), sx);
            sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lanes(d[0], d[1], d[2], d[3])), scale, sum);
        }
        _mm_storeu_ps(y + r, across(sum));
        if (a.k % 64)
            for (int i = 0; i < 4; ++i) y[r + i] += rest(a, r + i, x, 0);
    }
}

// y [M][n] for M <= VNNI_AT_ONCE tokens: a row is unpacked once for all of them. `more` has a line for the start and the
// scales of 64 columns of each token.
template <int M>
VNNI void few_tokens(const Matrix& a, const Tokens& x, float* y, float* more) {
    constexpr int FOURS = (M + 3) / 4;
    const __m512i table = table_plus(PLUS);
    const size_t bytes = size_t(a.k) / 2, scales = size_t(a.k) / 16;
    const int steps = a.k / 64;
    float* const sx = more + size_t(steps) * M * 16;
    for (int g = 0; g < steps; ++g) {
        for (int t = 0; t < M; ++t) _mm512_store_si512(more + (size_t(g) * M + t) * 16, start(x.q + size_t(t) * a.k + 64 * g));
        for (int f = 0; f < FOURS; ++f)
            for (int i = 0; i < 16; ++i)
                sx[(size_t(g) * FOURS + f) * 16 + i] = 4 * f + i % 4 < M ? x.s[(4 * f + i % 4) * scales + 4 * g + i / 4] : 0.f;
    }
    const __m512i spread = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    for (int r = 0; r < a.n; ++r) {
        const uint8_t *w = a.w + r * bytes, *s = a.scale + r * scales;
        __m512 sum[FOURS];
        UNROLL for (int f = 0; f < FOURS; ++f) sum[f] = _mm512_setzero_ps();
        for (int g = 0; g < steps; ++g) {
            const __m512i c = codes(w + 32 * g, table);
            const __m512 sw = _mm512_permutexvar_ps(spread, e4m3(_mm_cvtsi32_si128(read<int>(s + 4 * g))));
            UNROLL for (int f = 0; f < FOURS; ++f) {
                __m512i d[4];
                UNROLL for (int i = 0; i < 4; ++i) {
                    const int t = 4 * f + i;
                    d[i] = t < M ? _mm512_dpbusd_epi32(_mm512_load_si512(more + (size_t(g) * M + t) * 16), c, _mm512_loadu_si512(x.q + size_t(t) * a.k + 64 * g))
                                 : _mm512_setzero_si512();
                }
                const __m512 scale = _mm512_mul_ps(sw, _mm512_load_ps(sx + (size_t(g) * FOURS + f) * 16));
                sum[f] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lanes(d[0], d[1], d[2], d[3])), scale, sum[f]);
            }
        }
        for (int f = 0; f < FOURS; ++f) {
            alignas(16) float v[4];
            _mm_store_ps(v, across(sum[f]));
            for (int i = 0; i < 4 && 4 * f + i < M; ++i) y[size_t(4 * f + i) * a.n + r] = v[i];
        }
        if (a.k % 64)
            for (int t = 0; t < M; ++t) y[size_t(t) * a.n + r] += rest(a, r, x, t);
    }
}
template <int M>
void few(int m, const Matrix& a, const Tokens& x, float* y, float* more) {
    if constexpr (M > 2) {
        if (m < M) return few<M - 1>(m, a, x, y, more);
    }
    few_tokens<M>(a, x, y, more);
}

struct alignas(64) Config {
    uint8_t palette = 1, start = 0, none[14] = {};
    uint16_t width[16] = {};
    uint8_t height[16] = {};
};
// Tiles 0 to 3 are sums, 4 and 5 tokens, 6 and 7 weights.
Config shapes(int tokens) {
    Config c;
    for (int i = 0; i < 4; ++i) c.width[i] = 64, c.height[i] = uint8_t(tokens);
    for (int i = 4; i < 6; ++i) c.width[i] = 16, c.height[i] = uint8_t(tokens), c.width[i + 2] = 64, c.height[i + 2] = 4;
    return c;
}

// The transpose of 16 by 16 words.
VNNI INLINE void turn16(__m512i (&r)[16], __m512i* to) {
    __m512i a[16], b[16];
    UNROLL for (int p = 0; p < 8; ++p) a[2 * p] = _mm512_unpacklo_epi32(r[2 * p], r[2 * p + 1]), a[2 * p + 1] = _mm512_unpackhi_epi32(r[2 * p], r[2 * p + 1]);
    UNROLL for (int g = 0; g < 16; g += 4) {
        b[g] = _mm512_unpacklo_epi64(a[g], a[g + 2]), b[g + 1] = _mm512_unpackhi_epi64(a[g], a[g + 2]);
        b[g + 2] = _mm512_unpacklo_epi64(a[g + 1], a[g + 3]), b[g + 3] = _mm512_unpackhi_epi64(a[g + 1], a[g + 3]);
    }
    UNROLL for (int q = 0; q < 4; ++q) {
        const __m512i u0 = _mm512_shuffle_i32x4(b[q], b[4 + q], 0x44), u1 = _mm512_shuffle_i32x4(b[q], b[4 + q], 0xee);
        const __m512i u2 = _mm512_shuffle_i32x4(b[8 + q], b[12 + q], 0x44), u3 = _mm512_shuffle_i32x4(b[8 + q], b[12 + q], 0xee);
        to[q] = _mm512_shuffle_i32x4(u0, u2, 0x88), to[4 + q] = _mm512_shuffle_i32x4(u0, u2, 0xdd);
        to[8 + q] = _mm512_shuffle_i32x4(u1, u3, 0x88), to[12 + q] = _mm512_shuffle_i32x4(u1, u3, 0xdd);
    }
}

// Up to four blocks of 16 tokens by 16 rows. The intrinsics want the tiles' numbers as they are.
AMX INLINE void tiles(int blocks, const int8_t* q, size_t k, const __m512i* w, __m512i* sum) {
    _tile_zero(0);
    _tile_loadd(4, q, k);
    _tile_loadd(6, w, 64);
    _tile_dpbssd(0, 4, 6);
    if (blocks > 1) {
        _tile_zero(1);
        _tile_loadd(5, q + 16, k);
        _tile_loadd(7, w + 4, 64);
        _tile_dpbssd(1, 5, 7);
    }
    if (blocks > 2) {
        _tile_zero(2);
        _tile_loadd(4, q + 32, k);
        _tile_loadd(6, w + 8, 64);
        _tile_dpbssd(2, 4, 6);
    }
    if (blocks > 3) {
        _tile_zero(3);
        _tile_loadd(5, q + 48, k);
        _tile_loadd(7, w + 12, 64);
        _tile_dpbssd(3, 5, 7);
    }
    _tile_stored(0, sum, 64);
    if (blocks > 1) {
        _tile_stored(1, sum + 16, 64);
    }
    if (blocks > 2) {
        _tile_stored(2, sum + 32, 64);
    }
    if (blocks > 3) {
        _tile_stored(3, sum + 48, 64);
    }
}

// y [m][n] for m <= AT_ONCE tokens. The codes of tokens behind the last, up to a multiple of 16, are there and count for nothing.
AMX void many_tokens(const Matrix& a, const Tokens& x, int m, float* y) {
    const __m512i table = table_plus(0);
    const size_t bytes = size_t(a.k) / 2, scales = size_t(a.k) / 16;
    const Config shape = shapes(least(m, 16));
    _tile_loadconfig(&shape);
    for (int r = 0; r < a.n; r += 16) {
        const uint8_t *w = a.w + r * bytes, *s = a.scale + r * scales;
        __m512 sum[AT_ONCE];
        for (int t = 0; t < m; ++t) sum[t] = _mm512_setzero_ps();
        for (int b = 0; b < a.k / 16; b += 4) {
            const int blocks = least(4, a.k / 16 - b);
            __m512i row[16], codes16[16], dot[64];
            alignas(64) uint32_t four[16];
            UNROLL for (int i = 0; i < 16; ++i) {
                const uint8_t* p = w + i * bytes + 8 * b;
                _mm_prefetch(reinterpret_cast<const char*>(p + 16 * bytes), _MM_HINT_T0);
                if (blocks == 4) {
                    row[i] = codes(p, table);
                    four[i] = read<uint32_t>(s + i * scales + b);
                } else {
                    uint8_t part[32] = {};
                    std::memcpy(part, p, size_t(blocks) * 8);
                    row[i] = codes(part, table);
                    four[i] = 0;
                    std::memcpy(&four[i], s + i * scales + b, size_t(blocks));
                }
            }
            turn16(row, codes16);
            const __m512i v = _mm512_load_si512(four);
            __m512 sw[4];
            UNROLL for (int i = 0; i < 4; ++i) sw[i] = e4m3(_mm512_cvtepi32_epi8(_mm512_srli_epi32(v, 8 * i)));
            for (int t0 = 0; t0 < m; t0 += 16) {
                tiles(blocks, x.q + size_t(t0) * a.k + 16 * b, size_t(a.k), codes16, dot);
                const int count = least(16, m - t0);
                for (int i = 0; i < blocks; ++i)
                    for (int t = 0; t < count; ++t) {
                        const __m512 scale = _mm512_mul_ps(sw[i], _mm512_set1_ps(x.s[(t0 + t) * scales + b + i]));
                        sum[t0 + t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot[16 * i + t]), scale, sum[t0 + t]);
                    }
            }
        }
        for (int t = 0; t < m; ++t) _mm512_store_ps(y + size_t(t) * a.n + r, sum[t]);
    }
    _tile_release();
}

bool amx() {
    static const bool there = [] {
        unsigned a, b, c, d;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d >> 24 & 1) || !(d >> 25 & 1)) return false;  // AMX-TILE, AMX-INT8
        return syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
    }();
    return there;
}

// y [m][n] = the tokens times expert e's matrix, divided by its global scale and rounded to bfloat16.
VNNI void mul(Stack s, int e, int n, int k, const Tokens& x, int m, float* y, float* more) {
    const Matrix a{s.data + size_t(e) * n * (k / 2), s.scale + size_t(e) * n * (k / 16), n, k};
    if (m == 1) one_token(a, x, y);
    else if (m > VNNI_UP_TO && amx()) many_tokens(a, x, m, y);
    else
        for (int t = 0; t < m;) {
            const int c = least(VNNI_AT_ONCE, m - t);
            const Tokens part{x.q + size_t(t) * k, x.s + size_t(t) * (k / 16)};
            if (c == 1) one_token(a, part, y + size_t(t) * n);
            else few<VNNI_AT_ONCE>(c, a, part, y + size_t(t) * n, more);
            t += c;
        }
    const __m512 over = _mm512_set1_ps(1.f / s.global[e]);
    for (size_t i = 0; i < size_t(m) * n; i += 16) _mm512_store_ps(y + i, bfloat16(_mm512_mul_ps(_mm512_load_ps(y + i), over)));
}

}  // namespace

bool quant_available() {
    return available() && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi");
}

VNNI void experts_quant(Stack gate, Stack up, Stack down, const float* x_scale, const float* f_scale, int n, int h, int ffn,
                        const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch) {
    const Scratch s = carve(scratch, m, n, k, h, ffn);
    std::memset(y, 0, size_t(m) * h * 4);
    const Tokens in{reinterpret_cast<int8_t*>(s.x), s.xs}, mid{reinterpret_cast<int8_t*>(s.u), s.xs};
    by_expert<AT_ONCE>(s, idx, m, n, k, [&](int e, const int32_t* pick, int c) VNNI {
        for (int i = 0; i < c; ++i) quantize(x + size_t(pick[i] / k) * h, h, x_scale[e], in.q + size_t(i) * h, in.s + size_t(i) * (h / 16));
        mul(gate, e, ffn, h, in, c, s.g, s.panel);
        mul(up, e, ffn, h, in, c, s.u, s.panel);
        for (size_t i = 0; i < size_t(c) * ffn; i += 16) _mm512_store_ps(s.g + i, bfloat16(gated(_mm512_load_ps(s.g + i), _mm512_load_ps(s.u + i))));
        for (int i = 0; i < c; ++i) quantize(s.g + size_t(i) * ffn, ffn, f_scale[e], mid.q + size_t(i) * ffn, mid.s + size_t(i) * (ffn / 16));
        mul(down, e, h, ffn, mid, c, s.d, s.panel);
        for (int i = 0; i < c; ++i) add(y + size_t(pick[i] / k) * h, weight[pick[i]], s.d + size_t(i) * h, h);
    });
}

}  // namespace moe_tr_infer
