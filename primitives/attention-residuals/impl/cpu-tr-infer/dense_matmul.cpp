// See dense_matmul.h.
//
// Few tokens, and float32 and float16 weights always: dot products of several rows and several tokens at a time, in
// float32 or with AVX-512 BF16's sums of pairs, so that a weight is loaded once for all of them. More tokens and
// bfloat16 weights go to AMX: 64 rows at a time are transposed into tiles of 16 rows by 32 columns and multiplied with
// 32 tokens a step. The activations are one, two or three bfloat16 each; three hold a float32 exactly.
#include "dense_matmul.h"

#include <cpuid.h>
#include <cstring>
#include <immintrin.h>
#include <sys/syscall.h>
#include <type_traits>
#include <unistd.h>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16")))
#define AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16,amx-tile,amx-bf16")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace dense_matmul {
namespace {

bool have_amx = false;

// Of a batch, so that what is used again and again stays in the L2 cache of 2 MiB:
constexpr int TOKENS = 256;              // at a time
constexpr int COLUMNS = 1024;            // at a time in float32: of a few rows and tokens, what the L1 cache holds
constexpr size_t AMX_BYTES = 1280 << 10; // activations and weights as tiles; sets the columns at a time
constexpr int STRIPS = 4;                // of 16 rows, made tiles at a time

constexpr int AMX_TOKENS[4] = {0, 5, 3, 7};  // from here on tiles, for one, two and three bfloat16 an activation

size_t least(size_t a, size_t b) { return a < b ? a : b; }
size_t whole(size_t k) { return (k + 31) / 32 * 32; }

// ---- float32 ----

template <Type T> struct Element { using type = uint16_t; };
template <> struct Element<F32> { using type = float; };

// 16 weights as float32; `mask` for the last ones.
template <Type T>
AVX512 INLINE __m512 load(const typename Element<T>::type* p, __mmask16 mask) {
    if constexpr (T == F32) return _mm512_maskz_loadu_ps(mask, p);
    else {
        const __m256i v = _mm256_maskz_loadu_epi16(mask, p);
        if constexpr (T == F16) return _mm512_cvtph_ps(v);
        else return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
    }
}

// The sum of each of four registers.
AVX512 INLINE __m128 sums(const __m512* s) {
    __m128 q[4];
    UNROLL for (int i = 0; i < 4; ++i) {
        const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(s[i]), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s[i]), 1)));
        q[i] = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    }
    const __m128 a = _mm_add_ps(_mm_unpacklo_ps(q[0], q[1]), _mm_unpackhi_ps(q[0], q[1]));
    const __m128 b = _mm_add_ps(_mm_unpacklo_ps(q[2], q[3]), _mm_unpackhi_ps(q[2], q[3]));
    return _mm_add_ps(_mm_movelh_ps(a, b), _mm_movehl_ps(b, a));
}

// k columns of N rows times M tokens: one register of sums for each pair. Added to y or put there. `stride`: columns of W.
template <Type T, int N, int M>
AVX512 INLINE void dots(const typename Element<T>::type* w, size_t stride, int k, const float* x, float* y, size_t ldy, bool add) {
    __m512 sum[M][N];
    UNROLL for (int t = 0; t < M; ++t)
        UNROLL for (int r = 0; r < N; ++r) sum[t][r] = _mm512_setzero_ps();
    const auto step = [&](int j, __mmask16 mask) __attribute__((always_inline, target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16"))) {
        __m512 a[N];
        UNROLL for (int r = 0; r < N; ++r) a[r] = load<T>(w + r * stride + j, mask);
        UNROLL for (int t = 0; t < M; ++t) {
            const __m512 b = _mm512_maskz_loadu_ps(mask, x + t * stride + j);
            UNROLL for (int r = 0; r < N; ++r) sum[t][r] = _mm512_fmadd_ps(b, a[r], sum[t][r]);
        }
    };
    int j = 0;
    for (; j + 16 <= k; j += 16) step(j, 0xffff);
    if (j < k) step(j, __mmask16((1u << (k - j)) - 1));
    UNROLL for (int t = 0; t < M; ++t) {
        float* to = y + t * ldy;
        if constexpr (N == 4) {
            const __m128 s = sums(sum[t]);
            _mm_storeu_ps(to, add ? _mm_add_ps(s, _mm_loadu_ps(to)) : s);
        } else {
            UNROLL for (int r = 0; r < N; ++r) to[r] = _mm512_reduce_add_ps(sum[t][r]) + (add ? to[r] : 0.f);
        }
    }
}

template <Type T, int M>
AVX512 void rows(const typename Element<T>::type* w, int n, size_t stride, int k, const float* x, float* y, size_t ldy, bool add) {
    int r = 0;
    for (; r + 4 <= n; r += 4) dots<T, 4, M>(w + r * stride, stride, k, x, y + r, ldy, add);
    for (; r < n; ++r) dots<T, 1, M>(w + r * stride, stride, k, x, y + r, ldy, add);
}

template <Type T>
AVX512 void mul_f32(const Matrix& w, const float* x, int m, float* y, size_t ldy) {
    constexpr int M = 6;
    const size_t k = w.k;
    // of a few tokens whole rows, which the hardware then fetches ahead; of more as much as the L1 cache holds
    const int block = m > 2 * M ? COLUMNS : w.k, panel = m >= 128 ? 64 : 32;
    for (int r = 0; r < w.n; r += panel) {
        const int n = int(least(panel, w.n - r));
        for (int c = 0; c < w.k; c += block) {
            const int now = int(least(block, w.k - c));
            const auto* a = static_cast<const typename Element<T>::type*>(w.W) + r * k + c;
            const auto go = [&](auto tokens, int t) {
                rows<T, decltype(tokens)::value>(a, n, k, now, x + t * k + c, y + t * ldy + r, ldy, c > 0);
            };
            int t = 0;
            for (; t + M <= m; t += M) go(std::integral_constant<int, M>(), t);
            switch (m - t) {
                case 5: go(std::integral_constant<int, 5>(), t); break;
                case 4: go(std::integral_constant<int, 4>(), t); break;
                case 3: go(std::integral_constant<int, 3>(), t); break;
                case 2: go(std::integral_constant<int, 2>(), t); break;
                case 1: go(std::integral_constant<int, 1>(), t);
            }
        }
    }
}

// ---- bfloat16 ----

AVX512 INLINE __m512 widen(__m256i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)); }

// m tokens of k activations, `stride` apart, as PARTS bfloat16, each what the earlier ones leave, rounded to nearest,
// halves to even. Parts are `part` apart; in each [m][whole(k)], or as TILES [m / 16][k / 32][16][32].
template <int PARTS, bool TILES>
AVX512 void split(const float* x, size_t stride, int m, int k, uint16_t* out, size_t part) {
    const size_t wide = whole(k);
    for (int t = 0; t < m; ++t) {
        const float* v = x + t * stride;
        uint16_t* to = TILES ? out + t / 16 * 16 * wide + t % 16 * 32 : out + t * wide;
        for (int j = 0; j < k; j += 32) {
            const int left = k - j;
            const __mmask16 low = left >= 16 ? 0xffff : __mmask16((1u << left) - 1);
            const __mmask16 high = left >= 32 ? 0xffff : left > 16 ? __mmask16((1u << (left - 16)) - 1) : 0;
            __m512 a = _mm512_maskz_loadu_ps(low, v + j), b = _mm512_maskz_loadu_ps(high, v + j + 16);
            for (int p = 0; p < PARTS; ++p) {
                const __m512i h = (__m512i)_mm512_cvtne2ps_pbh(b, a);
                _mm512_storeu_si512(to + p * part + (TILES ? 16 * j : j), h);
                if (p + 1 < PARTS) {
                    a = _mm512_sub_ps(a, widen(_mm512_castsi512_si256(h)));
                    b = _mm512_sub_ps(b, widen(_mm512_extracti64x4_epi64(h, 1)));
                }
            }
        }
    }
}

// N rows times M tokens of PARTS bfloat16 each. AHEAD: weights to fetch ahead in each row.
template <int N, int M, int PARTS, int AHEAD>
AVX512 INLINE void dots_bf16(const uint16_t* w, int k, const uint16_t* x, size_t part, float* y, size_t ldy) {
    const size_t stride = whole(k);
    __m512 sum[N][M];
    UNROLL for (int r = 0; r < N; ++r)
        UNROLL for (int t = 0; t < M; ++t) sum[r][t] = _mm512_setzero_ps();
    const auto step = [&](int j, __mmask32 mask) __attribute__((always_inline, target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16"))) {
        __m512bh a[N];
        UNROLL for (int r = 0; r < N; ++r) {
            const uint16_t* from = w + size_t(r) * k + j;
            if (AHEAD) _mm_prefetch((const char*)(from + AHEAD), _MM_HINT_T0);
            a[r] = (__m512bh)_mm512_maskz_loadu_epi16(mask, from);
        }
        UNROLL for (int t = 0; t < M; ++t)
            UNROLL for (int p = 0; p < PARTS; ++p) {
                const __m512bh b = (__m512bh)_mm512_loadu_si512(x + p * part + t * stride + j);
                UNROLL for (int r = 0; r < N; ++r) sum[r][t] = _mm512_dpbf16_ps(sum[r][t], a[r], b);
            }
    };
    int j = 0;
    for (; j + 32 <= k; j += 32) step(j, 0xffffffff);
    if (j < k) step(j, (1u << (k - j)) - 1);
    UNROLL for (int r = 0; r < N; ++r)
        UNROLL for (int t = 0; t < M; ++t) y[t * ldy + r] = _mm512_reduce_add_ps(sum[r][t]);
}

template <int N, int M, int PARTS, int AHEAD>
AVX512 void rows_bf16(const uint16_t* w, int n, int k, const uint16_t* x, size_t part, float* y, size_t ldy) {
    int r = 0;
    for (; r + N <= n; r += N) dots_bf16<N, M, PARTS, AHEAD>(w + size_t(r) * k, k, x, part, y + r, ldy);
    if constexpr (N == 8)
        for (; r + 4 <= n; r += 4) dots_bf16<4, M, PARTS, AHEAD>(w + size_t(r) * k, k, x, part, y + r, ldy);
    for (; r < n; ++r) dots_bf16<1, M, PARTS, 0>(w + size_t(r) * k, k, x, part, y + r, ldy);
}

template <int PARTS>
void few(const Matrix& w, const float* x, int m, float* y, size_t ldy, uint16_t* s) {
    const auto* W = static_cast<const uint16_t*>(w.W);
    for (int t = 0; t < m; t += 8) {
        const int now = int(least(8, m - t));
        const size_t part = now * whole(w.k);
        split<PARTS, false>(x + size_t(t) * w.k, w.k, now, w.k, s, part);
        float* to = y + t * ldy;
        switch (now) {
            case 1: rows_bf16<8, 1, PARTS, 128>(W, w.n, w.k, s, part, to, ldy); break;
            case 2: rows_bf16<4, 2, PARTS, 0>(W, w.n, w.k, s, part, to, ldy); break;
            case 3: rows_bf16<4, 3, PARTS, 0>(W, w.n, w.k, s, part, to, ldy); break;
            case 4: rows_bf16<4, 4, PARTS, 0>(W, w.n, w.k, s, part, to, ldy); break;
            case 5: rows_bf16<2, 5, PARTS, 0>(W, w.n, w.k, s, part, to, ldy); break;
            case 6: rows_bf16<2, 6, PARTS, 0>(W, w.n, w.k, s, part, to, ldy); break;
            case 7: rows_bf16<2, 7, PARTS, 0>(W, w.n, w.k, s, part, to, ldy); break;
            case 8: rows_bf16<2, 8, PARTS, 0>(W, w.n, w.k, s, part, to, ldy);
        }
    }
}

// ---- AMX ----

// 16 x 16 dwords: r[j] becomes dword j of the 16.
AVX512 INLINE void transpose(__m512i* r) {
    __m512i t[16];
    UNROLL for (int i = 0; i < 8; ++i) {
        t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    UNROLL for (int i = 0; i < 4; ++i) {
        r[4 * i] = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    UNROLL for (int h = 0; h < 2; ++h)
        UNROLL for (int i = 0; i < 4; ++i) {
            t[8 * h + i] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0x88);
            t[8 * h + i + 4] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0xdd);
        }
    UNROLL for (int i = 0; i < 8; ++i) {
        r[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
    }
}

// k columns of n <= 16 rows of W, `stride` apart -> tiles [whole(k) / 32][16 pairs of columns][16 rows][2], the rest of the rows zero.
// `more` rows follow and are fetched meanwhile: 16 short rows are more than the hardware follows.
AVX512 void pack(const uint16_t* w, size_t stride, int n, int more, int k, uint16_t* out) {
    for (int j = 0; j < k; j += 32, out += 512) {
        const __mmask32 mask = k - j >= 32 ? 0xffffffff : (1u << (k - j)) - 1;
        __m512i r[16];
        for (int i = 0; i < more; ++i) _mm_prefetch((const char*)(w + (16 + i) * stride + j), _MM_HINT_T0);
        for (int i = 0; i < 16; ++i) r[i] = i < n ? _mm512_maskz_loadu_epi16(mask, w + i * stride + j) : _mm512_setzero_si512();
        transpose(r);
        UNROLL for (int i = 0; i < 16; ++i) _mm512_store_si512(out + 32 * i, r[i]);
    }
}

struct alignas(64) TileConfig {
    uint8_t palette = 1, start_row = 0, zero[14] = {};
    uint16_t bytes[16] = {64, 64, 64, 64, 64, 64, 64, 64};
    uint8_t rows[16] = {};
};

// Tiles 0 to 3: sums of 2 x 16 tokens by 2 x 16 rows; 4, 5: tokens; 6, 7: weights.
AMX void configure(int tokens0, int tokens1) {
    TileConfig c;
    const uint8_t a = uint8_t(tokens0), b = uint8_t(tokens1 ? tokens1 : 1);
    const uint8_t r[8] = {a, a, b, b, a, b, 16, 16};
    std::memcpy(c.rows, r, 8);
    _tile_loadconfig(&c);
}

// `strips` strips of 16 rows, [strip][steps][512], times m tokens [m / 16][steps][512]; added to y or put there.
AMX void tiles(const uint16_t* w, int strips, int steps, const uint16_t* x, int m, float* y, size_t ldy, bool add, int (&config)[2]) {
    const size_t sy = ldy * 4, tile = size_t(steps) * 512;
    for (int s = 0; s < strips; s += 2) {
        const bool two = s + 1 < strips;
        const uint16_t *b0 = w + s * tile, *b1 = b0 + tile;
        for (int t = 0; t < m; t += 32) {
            const int n0 = int(least(16, m - t)), n1 = m - t > 16 ? int(least(16, m - t - 16)) : 0;
            if (config[0] != n0 || config[1] != n1) configure(config[0] = n0, config[1] = n1);
            const uint16_t *a0 = x + t / 16 * tile, *a1 = a0 + tile;
            float *y0 = y + t * ldy + s * 16, *y1 = y0 + 16 * ldy;
            if (add) {
                _tile_loadd(0, y0, sy);
                if (two) _tile_loadd(1, y0 + 16, sy);
                if (n1) _tile_loadd(2, y1, sy);
                if (n1 && two) _tile_loadd(3, y1 + 16, sy);
            } else {
                _tile_zero(0);
                _tile_zero(1);
                _tile_zero(2);
                _tile_zero(3);
            }
            if (n1 && two)
                for (int j = 0; j < steps; ++j) {
                    _tile_loadd(4, a0 + 512 * j, 64);
                    _tile_loadd(6, b0 + 512 * j, 64);
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_loadd(7, b1 + 512 * j, 64);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_loadd(5, a1 + 512 * j, 64);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
            else
                for (int j = 0; j < steps; ++j) {
                    _tile_loadd(4, a0 + 512 * j, 64);
                    _tile_loadd(6, b0 + 512 * j, 64);
                    _tile_dpbf16ps(0, 4, 6);
                    if (two) {
                        _tile_loadd(7, b1 + 512 * j, 64);
                        _tile_dpbf16ps(1, 4, 7);
                    }
                    if (n1) {
                        _tile_loadd(5, a1 + 512 * j, 64);
                        _tile_dpbf16ps(2, 5, 6);
                    }
                }
            _tile_stored(0, y0, sy);
            if (two) _tile_stored(1, y0 + 16, sy);
            if (n1) _tile_stored(2, y1, sy);
            if (n1 && two) _tile_stored(3, y1 + 16, sy);
        }
    }
}

// Columns at a time so that the activations of m tokens and the tiles of W stay in the L2 cache.
int columns(int parts, int m) {
    const size_t a_column = parts * (m + 15) / 16 * 16 * 2 + STRIPS * 16 * 2;
    return int(AMX_BYTES / a_column / 32 * 32);
}

template <int PARTS>
AMX void many(const Matrix& w, const float* x, int m, float* y, size_t ldy, uint16_t* s) {
    const auto* W = static_cast<const uint16_t*>(w.W);
    const size_t k = w.k;
    float* edge = reinterpret_cast<float*>(s);  // [m][STRIPS * 16], sums of the last rows if they do not fill their strips
    s += TOKENS * STRIPS * 16 * 2;
    int config[2] = {0, 0};
    const int block = columns(PARTS, m);
    for (int c = 0; c < w.k; c += block) {
        const int now = int(least(block, w.k - c)), steps = (now + 31) / 32;
        const size_t part = size_t(m + 15) / 16 * steps * 512;
        split<PARTS, true>(x + c, k, m, now, s, part);
        uint16_t* packed = s + PARTS * part;
        for (int r = 0; r < w.n; r += STRIPS * 16) {
            const int n = int(least(STRIPS * 16, w.n - r)), strips = (n + 15) / 16;
            for (int i = 0; i < strips; ++i) {
                const int left = w.n - r - 16 * i;
                pack(W + (r + 16 * i) * k + c, k, int(least(16, left)), left > 16 ? int(least(16, left - 16)) : 0, now, packed + size_t(i) * steps * 512);
            }
            const bool direct = n == strips * 16;
            for (int p = 0; p < PARTS; ++p)
                tiles(packed, strips, steps, s + p * part, m, direct ? y + r : edge, direct ? ldy : STRIPS * 16, c || p, config);
            if (!direct && c + now == w.k)
                for (int t = 0; t < m; ++t) std::memcpy(y + t * ldy + r, edge + t * STRIPS * 16, n * sizeof(float));
        }
    }
    _tile_release();
}

template <int PARTS>
void mul_tiles(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) {
    for (int t = 0; t < m; t += TOKENS)
        many<PARTS>(w, x + size_t(t) * w.k, int(least(TOKENS, m - t)), y + t * ldy, ldy, static_cast<uint16_t*>(scratch));
}

template <int PARTS>
void mul_parts(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) {
    if (have_amx && m >= AMX_TOKENS[PARTS]) mul_tiles<PARTS>(w, x, m, y, ldy, scratch);
    else few<PARTS>(w, x, m, y, ldy, static_cast<uint16_t*>(scratch));
}

}  // namespace

bool available() {
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl") ||
        !__builtin_cpu_supports("avx512bf16"))
        return false;
    unsigned a, b, c, d;
    have_amx = __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d >> 22 & 1) && (d >> 24 & 1)  // AMX-BF16, AMX-TILE
               && syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
    return true;
}

size_t scratch_bytes(const Matrix& w, int m) {
    if (w.type != BF16) return 64;
    const size_t rows = 2 * least(m, 8) * whole(w.k) * sizeof(uint16_t);
    const size_t tiles = TOKENS * STRIPS * 16 * sizeof(float) + AMX_BYTES;
    return rows > tiles ? rows : tiles;
}

void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) {
    if (w.type == BF16 && have_amx && m >= AMX_TOKENS[3]) return mul_tiles<3>(w, x, m, y, ldy, scratch);
    const auto run = w.type == F32 ? mul_f32<F32> : w.type == F16 ? mul_f32<F16> : mul_f32<BF16>;
    for (int t = 0; t < m; t += TOKENS) run(w, x + size_t(t) * w.k, int(least(TOKENS, m - t)), y + t * ldy, ldy);
}
void mul_bf16(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) { mul_parts<1>(w, x, m, y, ldy, scratch); }
void mul_bf16x2(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) { mul_parts<2>(w, x, m, y, ldy, scratch); }

}  // namespace dense_matmul
