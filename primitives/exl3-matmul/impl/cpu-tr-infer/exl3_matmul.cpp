// See exl3_matmul.h.
//
// A tile's 256 states are looked up 16 at a time: two word permutations and a funnel shift, with the indices and shift
// counts in a table for each rate. The codebook is arithmetic. The weights are never stored: one tile is decoded into
// registers and multiplied at once, or for more than two tokens 16 tiles into 16 KB on the stack. The stored order of a tile puts the
// 32 weights of two output columns into two registers, so the activations are permuted and not the weights.
//
// The codebook, the reading of the states and the order in a tile are ExLlamaV3's (MIT, see LICENSE).
#include "exl3_matmul.h"

#include <cstring>
#include <immintrin.h>

namespace exl3_avx512 {
namespace {

#define TARGET __attribute__((target("avx512f,avx512bw,fma,f16c")))
#define INLINE TARGET __attribute__((always_inline)) inline

constexpr int BLOCK = 128;                     // of the Hadamard transform
constexpr float HADAMARD_SCALE = 0.088388346f;  // 1 / sqrt(128)

// Where the 256 states of a tile are: state t is the low 16 bits of (word[hi], word[lo]) >> right.
struct alignas(64) Slots {
    uint32_t hi[256], lo[256], right[256], left[256];
    uint16_t upper_hi[16], upper_lo[16];  // of 16 states, which are in words 32 to 63
};

constexpr Slots make_slots(int rate2) {
    Slots s{};
    const int words = 4 * rate2, ring = 32 * words;
    for (int t = 0; t < 256; ++t) {
        const int end = (t + 1) * rate2 / 2 + ring, begin = end - 16;
        const int hi = begin / 32 % words, lo = (end - 1) / 32 % words, right = ((end - 1) / 32 + 1) * 32 - end;
        s.hi[t] = uint32_t(hi), s.lo[t] = uint32_t(lo);
        s.right[t] = uint32_t(right), s.left[t] = uint32_t(32 - right);
        if (hi >= 32) s.upper_hi[t / 16] = uint16_t(s.upper_hi[t / 16] | 1 << t % 16);
        if (lo >= 32) s.upper_lo[t / 16] = uint16_t(s.upper_lo[t / 16] | 1 << t % 16);
    }
    return s;
}

template <int RATE2>
constexpr Slots SLOTS = make_slots(RATE2);

template <int RATE2>
constexpr int REGISTERS = RATE2 <= 4 ? 1 : RATE2 <= 8 ? 2 : 4;  // that a tile's words fill

struct Tile {
    __m512i w[4];
};

template <int RATE2>
INLINE Tile load_tile(const uint16_t* p) {
    Tile t;
    for (int i = 0; i < REGISTERS<RATE2>; ++i) {
        const int words = 4 * RATE2 - 16 * i;
        t.w[i] = words >= 16  ? _mm512_loadu_si512(p + 32 * i)
                 : words <= 0 ? _mm512_setzero_si512()
                              : _mm512_maskz_loadu_epi32(__mmask16((1u << (words & 15)) - 1), p + 32 * i);
    }
    return t;
}

template <int RATE2>
INLINE __m512i pick(const Tile& t, __m512i index, uint16_t upper) {
    if constexpr (REGISTERS<RATE2> == 1) {
        return _mm512_permutexvar_epi32(index, t.w[0]);
    } else if constexpr (REGISTERS<RATE2> == 2) {
        return _mm512_permutex2var_epi32(t.w[0], index, t.w[1]);
    } else {
        if (upper == 0xffff) return _mm512_permutex2var_epi32(t.w[2], index, t.w[3]);
        const __m512i low = _mm512_permutex2var_epi32(t.w[0], index, t.w[1]);
        if (upper == 0) return low;
        return _mm512_mask_blend_epi32(upper, low, _mm512_permutex2var_epi32(t.w[2], index, t.w[3]));
    }
}

// The weights of states 16 i to 16 i + 15, as float16.
template <int RATE2>
INLINE __m256i weights_f16(const Tile& t, int i) {
    constexpr const Slots& s = SLOTS<RATE2>;
    const __m512i hi = pick<RATE2>(t, _mm512_load_si512(s.hi + 16 * i), s.upper_hi[i]);
    const __m512i lo = pick<RATE2>(t, _mm512_load_si512(s.lo + 16 * i), s.upper_lo[i]);
    const __m512i state = _mm512_and_si512(_mm512_or_si512(_mm512_srlv_epi32(lo, _mm512_load_si512(s.right + 16 * i)),
                                                           _mm512_sllv_epi32(hi, _mm512_load_si512(s.left + 16 * i))),
                                           _mm512_set1_epi32(0xffff));
    const __m512i product = _mm512_mullo_epi32(state, _mm512_set1_epi32(int(0x83DCD12Du)));
    const __m512i sum = _mm512_madd_epi16(_mm512_maddubs_epi16(product, _mm512_set1_epi8(1)), _mm512_set1_epi16(1));
    const __m512 v = _mm512_cvtepi32_ps(_mm512_add_epi32(sum, _mm512_set1_epi32(1024)));
    // the constants are float16 0x1EEE and 0xC931; nothing is lost in float32 before the rounding to float16
    return _mm512_cvtps_ph(_mm512_fmadd_ps(v, _mm512_set1_ps(0.00676727294921875f), _mm512_set1_ps(-10.3828125f)),
                           _MM_FROUND_TO_NEAREST_INT);
}

template <int RATE2>
INLINE __m512 weights(const Tile& t, int i) {
    return _mm512_cvtph_ps(weights_f16<RATE2>(t, i));
}

// The 16 activations of a tile, in the order in which states 32 c to 32 c + 15 (even) and 32 c + 16 to 32 c + 31 (odd)
// want them. Lanes 0-3 and 8-11 of the sums belong to output column c, the others to c + 8.
INLINE __m512 even(__m512 x) {
    return _mm512_permutexvar_ps(_mm512_setr_epi32(0, 1, 8, 9, 0, 1, 8, 9, 2, 3, 10, 11, 2, 3, 10, 11), x);
}
INLINE __m512 odd(__m512 x) {
    return _mm512_permutexvar_ps(_mm512_setr_epi32(4, 5, 12, 13, 4, 5, 12, 13, 6, 7, 14, 15, 6, 7, 14, 15), x);
}

INLINE float sum4(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55)));
}

INLINE void store_sums(const __m512* acc, float* v) {
    for (int c = 0; c < 8; ++c) {
        v[c] = sum4(_mm_add_ps(_mm512_castps512_ps128(acc[c]), _mm512_extractf32x4_ps(acc[c], 2)));
        v[c + 8] = sum4(_mm_add_ps(_mm512_extractf32x4_ps(acc[c], 1), _mm512_extractf32x4_ps(acc[c], 3)));
    }
}

// v [n] = z [k] times the rotated weights, for M = 1 or 2 tokens.
template <int RATE2, int M>
TARGET void product(const uint16_t* tiles, int n, int k, const float* z, float* v) {
    for (int row = 0; row < n; row += 16) {
        __m512 acc[M][8];
        for (int j = 0; j < M; ++j)
            for (int c = 0; c < 8; ++c) acc[j][c] = _mm512_setzero_ps();
        for (int col = 0; col < k; col += 16, tiles += 8 * RATE2) {
            const Tile t = load_tile<RATE2>(tiles);
            __m512 xe[M], xo[M];
            for (int j = 0; j < M; ++j) {
                const __m512 x = _mm512_loadu_ps(z + size_t(j) * k + col);
                xe[j] = even(x), xo[j] = odd(x);
            }
            for (int c = 0; c < 8; ++c) {
                const __m512 a = weights<RATE2>(t, 2 * c), b = weights<RATE2>(t, 2 * c + 1);
                for (int j = 0; j < M; ++j)
                    acc[j][c] = _mm512_fmadd_ps(b, xo[j], _mm512_fmadd_ps(a, xe[j], acc[j][c]));
            }
        }
        for (int j = 0; j < M; ++j) store_sums(acc[j], v + size_t(j) * n + row);
    }
}

// Adds M tokens' products with a strip of `tiles` decoded tiles, w [tiles][16][16], to their sums [M][8][16].
template <int M>
INLINE void multiply_strip(const float* w, int tiles, const float* z, size_t stride, float* sums) {
    __m512 acc[M][8];
    for (int j = 0; j < M; ++j)
        for (int c = 0; c < 8; ++c) acc[j][c] = _mm512_load_ps(sums + 128 * j + 16 * c);
    for (int i = 0; i < tiles; ++i, w += 256) {
        __m512 xe[M], xo[M];
        for (int j = 0; j < M; ++j) {
            const __m512 x = _mm512_loadu_ps(z + j * stride + 16 * i);
            xe[j] = even(x), xo[j] = odd(x);
        }
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c)
#pragma GCC unroll 3
            for (int j = 0; j < M; ++j)
                acc[j][c] = _mm512_fmadd_ps(xo[j], _mm512_load_ps(w + 32 * c + 16),
                                            _mm512_fmadd_ps(xe[j], _mm512_load_ps(w + 32 * c), acc[j][c]));
    }
    for (int j = 0; j < M; ++j)
        for (int c = 0; c < 8; ++c) _mm512_store_ps(sums + 128 * j + 16 * c, acc[j][c]);
}

// The same for up to TOKENS tokens: STRIP tiles are decoded into the L1 cache, once for all of them. The sums of three
// tokens fill 24 registers.
constexpr int STRIP = 16, TOKENS = 128;

template <int RATE2>
TARGET void product_batch(const uint16_t* tiles, int n, int k, const float* z, int m, float* v) {
    alignas(64) float w[STRIP * 256], sums[TOKENS * 128];
    for (int row = 0; row < n; row += 16) {
        std::memset(sums, 0, size_t(m) * 128 * sizeof(float));
        for (int col = 0; col < k; col += 16 * STRIP) {
            const int now = k - col < 16 * STRIP ? (k - col) / 16 : STRIP;
            for (int i = 0; i < now; ++i, tiles += 8 * RATE2) {
                const Tile t = load_tile<RATE2>(tiles);
                for (int g = 0; g < 16; ++g) _mm512_store_ps(w + 256 * i + 16 * g, weights<RATE2>(t, g));
            }
            int j = 0;
            for (; j + 3 <= m; j += 3) multiply_strip<3>(w, now, z + size_t(j) * k + col, k, sums + 128 * j);
            if (m - j == 2) multiply_strip<2>(w, now, z + size_t(j) * k + col, k, sums + 128 * j);
            if (m - j == 1) multiply_strip<1>(w, now, z + size_t(j) * k + col, k, sums + 128 * j);
        }
        for (int j = 0; j < m; ++j) {
            __m512 acc[8];
            for (int c = 0; c < 8; ++c) acc[c] = _mm512_load_ps(sums + 128 * j + 16 * c);
            store_sums(acc, v + size_t(j) * n + row);
        }
    }
}

// x + y and x - y of the lanes that one permutation exchanges: `sign` has the minus where the second of a pair is.
INLINE __m512 butterfly(__m512 x, __m512 swapped, __m512i sign) {
    return _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(x), sign)), swapped);
}

// v [128] times the Hadamard matrix, in place.
INLINE void hadamard(__m512 (&r)[8]) {
    const int M = int(0x80000000u);
    const __m512i s1 = _mm512_setr_epi32(0, M, 0, M, 0, M, 0, M, 0, M, 0, M, 0, M, 0, M);
    const __m512i s2 = _mm512_setr_epi32(0, 0, M, M, 0, 0, M, M, 0, 0, M, M, 0, 0, M, M);
    const __m512i s4 = _mm512_setr_epi32(0, 0, 0, 0, M, M, M, M, 0, 0, 0, 0, M, M, M, M);
    const __m512i s8 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, M, M, M, M, M, M, M, M);
    for (__m512& x : r) {
        x = butterfly(x, _mm512_permute_ps(x, 0xB1), s1);
        x = butterfly(x, _mm512_permute_ps(x, 0x4E), s2);
        x = butterfly(x, _mm512_shuffle_f32x4(x, x, 0xB1), s4);
        x = butterfly(x, _mm512_shuffle_f32x4(x, x, 0x4E), s8);
    }
    for (int h = 1; h < 8; h *= 2)
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) {
                const __m512 a = r[i], b = r[i + h];
                r[i] = _mm512_add_ps(a, b), r[i + h] = _mm512_sub_ps(a, b);
            }
}

INLINE __m512 load_f16(const uint16_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p)); }

TARGET void rotate_input(const float* x, const uint16_t* suh, int k, float* z) {
    const __m512 scale = _mm512_set1_ps(HADAMARD_SCALE);
    for (int at = 0; at < k; at += BLOCK) {
        __m512 r[8];
        for (int i = 0; i < 8; ++i) r[i] = _mm512_mul_ps(load_f16(suh + at + 16 * i), _mm512_loadu_ps(x + at + 16 * i));
        hadamard(r);
        for (int i = 0; i < 8; ++i) _mm512_storeu_ps(z + at + 16 * i, _mm512_mul_ps(r[i], scale));
    }
}

TARGET void rotate_output(const float* v, const uint16_t* svh, int n, float* y) {
    const __m512 scale = _mm512_set1_ps(HADAMARD_SCALE);
    for (int at = 0; at < n; at += BLOCK) {
        __m512 r[8];
        for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(v + at + 16 * i);
        hadamard(r);
        for (int i = 0; i < 8; ++i)
            _mm512_storeu_ps(y + at + 16 * i, _mm512_mul_ps(_mm512_mul_ps(r[i], scale), load_f16(svh + at + 16 * i)));
    }
}

template <int RATE2>
TARGET void decode_all(const uint16_t* trellis, int n, int k, uint16_t* r) {
    for (int row = 0; row < k; row += 16)
        for (int col = 0; col < n; col += 16, trellis += 8 * RATE2) {
            const Tile t = load_tile<RATE2>(trellis);
            __m512i a[8], b[8];
            for (int c = 0; c < 8; ++c)
                a[c] = _mm512_inserti64x4(_mm512_castsi256_si512(weights_f16<RATE2>(t, 2 * c)), weights_f16<RATE2>(t, 2 * c + 1), 1);
            // Register c has columns c and c + 8, and in its four 128-bit lanes g the rows 2 g, 2 g + 1, 2 g + 8,
            // 2 g + 9 of the first and then of the second. An 8 x 8 transposition in every lane gives half rows.
            for (int c = 0; c < 4; ++c) {
                b[2 * c] = _mm512_unpacklo_epi16(a[c], a[c + 4]);
                b[2 * c + 1] = _mm512_unpackhi_epi16(a[c], a[c + 4]);
            }
            for (int c = 0; c < 4; ++c) {
                a[2 * c] = _mm512_unpacklo_epi16(b[c], b[c + 4]);
                a[2 * c + 1] = _mm512_unpackhi_epi16(b[c], b[c + 4]);
            }
            for (int c = 0; c < 4; ++c) {
                b[2 * c] = _mm512_unpacklo_epi16(a[c], a[c + 4]);
                b[2 * c + 1] = _mm512_unpackhi_epi16(a[c], a[c + 4]);
            }
            for (int i = 0; i < 8; ++i) {
                uint16_t* out = r + size_t(row + (i & 1) + 4 * (i & 2)) * n + col + 2 * (i & 4);
                _mm_storeu_si128((__m128i*)out, _mm512_castsi512_si128(b[i]));
                _mm_storeu_si128((__m128i*)(out + 2 * size_t(n)), _mm512_extracti32x4_epi32(b[i], 1));
                _mm_storeu_si128((__m128i*)(out + 4 * size_t(n)), _mm512_extracti32x4_epi32(b[i], 2));
                _mm_storeu_si128((__m128i*)(out + 6 * size_t(n)), _mm512_extracti32x4_epi32(b[i], 3));
            }
        }
}

template <class F>
bool with_rate(int rate2, F&& f) {
#define RATE(R) \
    case R: f.template operator()<R>(); return true;
    switch (rate2) { RATE(2) RATE(3) RATE(4) RATE(5) RATE(6) RATE(7) RATE(8) RATE(10) RATE(12) RATE(14) RATE(16) }
#undef RATE
    return false;
}

struct Decode {
    const uint16_t* trellis;
    int n, k;
    uint16_t* r;
    template <int R> void operator()() const { decode_all<R>(trellis, n, k, r); }
};

struct Product {
    const uint16_t* tiles;
    int n, k;
    const float* z;
    int m;
    float* v;
    template <int R> void operator()() const {
        if (m == 1) product<R, 1>(tiles, n, k, z, v);
        else if (m == 2) product<R, 2>(tiles, n, k, z, v);
        else product_batch<R>(tiles, n, k, z, m, v);
    }
};

struct Nothing {
    template <int R> void operator()() const {}
};

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"); }

bool supported(int n, int k, int rate2) {
    return n > 0 && k > 0 && n % BLOCK == 0 && k % BLOCK == 0 && with_rate(rate2, Nothing{});
}

void rows_first(const uint16_t* trellis, int n, int k, int rate2, uint16_t* tiles) {
    const size_t size = size_t(8) * rate2, across = size_t(n) / 16, down = size_t(k) / 16;
    for (size_t row = 0; row < across; ++row)
        for (size_t col = 0; col < down; ++col)
            std::memcpy(tiles + (row * down + col) * size, trellis + (col * across + row) * size, size * sizeof(uint16_t));
}

void decode(const uint16_t* trellis, int n, int k, int rate2, uint16_t* r) { with_rate(rate2, Decode{trellis, n, k, r}); }

size_t scratch_floats(int n, int k, int m) { return size_t(m < TOKENS ? m : TOKENS) * (size_t(n) + k); }

void mul(const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2, const float* x, int m,
         float* y, float* scratch) {
    for (; m > 0; m -= TOKENS, x += size_t(TOKENS) * k, y += size_t(TOKENS) * n) {
        const int now = m < TOKENS ? m : TOKENS;
        float *z = scratch, *v = z + size_t(now) * k;
        for (int j = 0; j < now; ++j) rotate_input(x + size_t(j) * k, suh, k, z + size_t(j) * k);
        with_rate(rate2, Product{tiles, n, k, z, now, v});
        for (int j = 0; j < now; ++j) rotate_output(v + size_t(j) * n, svh, n, y + size_t(j) * n);
    }
}

}  // namespace exl3_avx512
