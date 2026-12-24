// See integer_matmul.h and strips.h.
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstring>

#include "integer_matmul.h"

#define VNNI __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
#define AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,amx-tile,amx-int8")))
#define INLINE inline __attribute__((always_inline))
#define INLINED __attribute__((always_inline, target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))  // of a lambda
#define UNROLL _Pragma("GCC unroll 32")

namespace integer_matmul {
namespace {

constexpr int BLOCK = 32;        // columns that share an activation scale in mul_q8x1 and mul_q8x2_own
constexpr int VNNI_TOKENS = 8;   // at once; rows of digits, so half as many tokens with two digits
constexpr int TILE_TOKENS = 64;
constexpr int TILES_FROM = 16;   // tokens
constexpr int FLOAT_TOKENS = 24;
constexpr int PANEL = 128;       // columns of float32 weights at once

constexpr int least(int a, int b) { return a < b ? a : b; }

// Where the strips of one matrix lie.
struct Matrix {
    const uint8_t *scales, *offsets, *codes;
    const int32_t* sums;
    size_t scale_bytes, offset_bytes, step_bytes;
    int n, k, group, groups, strips, zero_bits, add;
    Matrix(const Layout& l, const Strips& s, const uint8_t* packed)
        : scales(packed + s.scales), offsets(packed + s.offsets), codes(packed + s.codes),
          sums(reinterpret_cast<const int32_t*>(packed + s.sums)), scale_bytes(s.scale_bytes), offset_bytes(s.offset_bytes),
          step_bytes(s.step_bytes), n(l.n), k(l.k), group(l.group), groups(s.groups), strips(s.strips), zero_bits(s.zero_bits), add(s.add) {}
    const uint8_t* scale(int strip, int g) const { return scales + (size_t(strip) * groups + g) * scale_bytes; }
    const uint8_t* offset(int strip, int g) const { return offsets + (size_t(strip) * groups + g) * offset_bytes; }
    const uint8_t* step(int strip, int column) const { return codes + (size_t(strip) * (k / STEP) + column / STEP) * step_bytes; }
};

// ---- Scales, offsets and codes of 16 rows

VNNI INLINE __m512 numbers(Number type, const uint8_t* p) {
    if (type == F32) return _mm512_loadu_ps(p);
    const __m256i half = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return type == F16 ? _mm512_cvtph_ps(half) : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16));
}

// 16 zero points of `bits` bits, lowest first.
VNNI INLINE __m512 zero_points(const uint8_t* p, int bits) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    if (bits == 8) return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(raw));
    if (bits == 4) {
        const __m128i low = _mm_set1_epi8(15);
        return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(raw, low), _mm_and_si128(_mm_srli_epi16(raw, 4), low))));
    }
    const __m512i bit = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(bits));
    const __m512i word = _mm512_permutexvar_epi32(_mm512_srli_epi32(bit, 5), _mm512_castsi128_si512(raw));
    const __m512i next = _mm512_permutexvar_epi32(_mm512_add_epi32(_mm512_srli_epi32(bit, 5), _mm512_set1_epi32(1)), _mm512_castsi128_si512(raw));
    const __m512i shift = _mm512_and_si512(bit, _mm512_set1_epi32(31));
    const __m512i v = _mm512_or_si512(_mm512_srlv_epi32(word, shift), _mm512_sllv_epi32(next, _mm512_sub_epi32(_mm512_set1_epi32(32), shift)));
    return _mm512_cvtepi32_ps(_mm512_and_si512(v, _mm512_set1_epi32((1 << bits) - 1)));
}

// A weight is scale * (code - zero) + bias. With biases, `zero` is the middle of the codes, which keeps both terms small.
struct ScaleOffset {
    __m512 scale, zero, bias;
};
VNNI INLINE ScaleOffset scale_offset(const Matrix& w, Number type, Offset kind, int strip, int g) {
    const __m512 s = numbers(type, w.scale(strip, g)), none = _mm512_setzero_ps();
    if (kind == NONE) return {s, none, none};
    const __m512 z = _mm512_set1_ps(float(w.add));
    if (kind == BIASES) return {s, z, _mm512_fmadd_ps(s, z, numbers(type, w.offset(strip, g)))};
    return {s, kind == ZEROS ? _mm512_add_ps(z, zero_points(w.offset(strip, g), w.zero_bits)) : z, none};
}

// The sum of (code - zero) * digit over a block, exact: both terms are integers below 2^21.
VNNI INLINE __m512 less_zero(__m512i dot, __m512 zero, float digits) {
    return _mm512_fnmadd_ps(zero, _mm512_set1_ps(digits), _mm512_cvtepi32_ps(dot));
}

// The codes of 16 columns, a register for each four: row r, columns 0 .. 3 in bytes 4 r + 0 .. 3.
struct Codes {
    __m512i q[4];
};
template <int BITS>
VNNI INLINE Codes unpack(const uint8_t* p) {
    const __m512i a = _mm512_loadu_si512(p);
    if constexpr (BITS == 8) {
        return {{a, _mm512_loadu_si512(p + 64), _mm512_loadu_si512(p + 128), _mm512_loadu_si512(p + 192)}};
    } else if constexpr (BITS >= 4) {
        const __m512i low = _mm512_set1_epi8(15), b = _mm512_loadu_si512(p + 64);
        Codes c{{_mm512_and_si512(a, low), _mm512_and_si512(_mm512_srli_epi16(a, 4), low), _mm512_and_si512(b, low),
                 _mm512_and_si512(_mm512_srli_epi16(b, 4), low)}};
        if constexpr (BITS == 5) {
            const __m512i high = _mm512_set1_epi8(16);
            const auto* mask = reinterpret_cast<const __mmask64*>(p + 128);
            UNROLL for (int i = 0; i < 4; ++i) c.q[i] = _mm512_mask_add_epi8(c.q[i], mask[i], c.q[i], high);
        }
        if constexpr (BITS == 6) {
            const __m512i high = _mm512_set1_epi8(48), h = _mm512_loadu_si512(p + 128);
            c.q[0] = _mm512_or_si512(c.q[0], _mm512_and_si512(_mm512_slli_epi16(h, 4), high));
            c.q[1] = _mm512_or_si512(c.q[1], _mm512_and_si512(_mm512_slli_epi16(h, 2), high));
            c.q[2] = _mm512_or_si512(c.q[2], _mm512_and_si512(h, high));
            c.q[3] = _mm512_or_si512(c.q[3], _mm512_and_si512(_mm512_srli_epi16(h, 2), high));
        }
        return c;
    } else {
        const __m512i low = _mm512_set1_epi8(3);
        Codes c{{_mm512_and_si512(a, low), _mm512_and_si512(_mm512_srli_epi16(a, 2), low), _mm512_and_si512(_mm512_srli_epi16(a, 4), low),
                 _mm512_and_si512(_mm512_srli_epi16(a, 6), low)}};
        if constexpr (BITS == 3) {
            const __m512i high = _mm512_set1_epi8(4);
            const auto* mask = reinterpret_cast<const __mmask64*>(p + 64);
            UNROLL for (int i = 0; i < 4; ++i) c.q[i] = _mm512_mask_add_epi8(c.q[i], mask[i], c.q[i], high);
        }
        return c;
    }
}

// The same as unsigned bytes, for vpdpbusd: signed codes are moved up by 128.
template <int BITS, bool SIGNED>
VNNI INLINE Codes unpack_unsigned(const uint8_t* p) {
    Codes c = unpack<BITS>(p);
    if constexpr (SIGNED) {
        UNROLL for (int i = 0; i < 4; ++i) c.q[i] = _mm512_xor_si512(c.q[i], _mm512_set1_epi8(-128));
    }
    return c;
}

VNNI INLINE void put(float* y, int rows, __m512 v) {
    if (rows >= ROWS) _mm512_storeu_ps(y, v);
    else _mm512_mask_storeu_ps(y, __mmask16((1u << rows) - 1), v);
}
VNNI INLINE __m512i four(const int8_t* q) {
    int32_t v;
    std::memcpy(&v, q, 4);
    return _mm512_set1_epi32(v);
}

// ---- Activations as 8-bit digits by 32 columns

struct Digits {
    const int8_t* q;     // [rows][k]
    const float* scale;  // [rows][k / 32]
    const float* sum;    // [rows][k / 32], of the digits
    const float* group;  // [rows][groups], of scale * sum; for BIASES only
};

// Rounds 32 values to 8 bits relative to the largest, halves to even; `rest` gets what that leaves.
template <bool REST>
VNNI INLINE void round_block(const float* x, int8_t* q, float* scale, float* sum, float* rest) {
    const __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
    const float peak = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
    const __m512 inverse = _mm512_set1_ps(peak > 0 ? 127.f / peak : 0.f), s = _mm512_set1_ps(peak / 127.f);
    const __m512i c = _mm512_cvtps_epi32(_mm512_mul_ps(a, inverse)), d = _mm512_cvtps_epi32(_mm512_mul_ps(b, inverse));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q), _mm512_cvtsepi32_epi8(c));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q + 16), _mm512_cvtsepi32_epi8(d));
    if constexpr (REST) {
        _mm512_storeu_ps(rest, _mm512_fnmadd_ps(_mm512_cvtepi32_ps(c), s, a));
        _mm512_storeu_ps(rest + 16, _mm512_fnmadd_ps(_mm512_cvtepi32_ps(d), s, b));
    }
    *scale = peak / 127.f;
    *sum = float(_mm512_reduce_add_epi32(_mm512_add_epi32(c, d)));
}

// ---- One token: two strips at a time

template <int BITS, bool SIGNED, Number TYPE, Offset KIND, int N>
VNNI INLINE void one_token_strips(const Matrix& w, int strip, const Digits& x, float* y) {
    const uint8_t* p[N];
    __m512 total[N];
    UNROLL for (int s = 0; s < N; ++s) p[s] = w.step(strip + s, 0), total[s] = _mm512_setzero_ps();
    const int8_t* q = x.q;
    int block = 0;
    for (int g = 0; g < w.groups; ++g) {
        UNROLL for (int s = 0; s < N; ++s) {
            _mm_prefetch(w.scale(strip + s, g + 2), _MM_HINT_T0);
            if (KIND >= ZEROS) _mm_prefetch(w.offset(strip + s, g + 2), _MM_HINT_T0);
        }
        ScaleOffset so[N];
        __m512 dot[N];
        UNROLL for (int s = 0; s < N; ++s) so[s] = scale_offset(w, TYPE, KIND, strip + s, g), dot[s] = _mm512_setzero_ps();
        for (int c = 0; c < w.group; c += BLOCK, ++block) {
            __m512i part[N][2];
            constexpr int BYTES = 32 * BITS;  // of a step
            UNROLL for (int s = 0; s < N; ++s) {
                part[s][0] = part[s][1] = _mm512_setzero_si512();
                UNROLL for (int line = 0; line < 2 * BYTES; line += 64) _mm_prefetch(p[s] + 6 * BYTES + line, _MM_HINT_T0);
            }
            UNROLL for (int e = 0; e < BLOCK / STEP; ++e, q += STEP) {
                const __m512i a[4] = {four(q), four(q + 4), four(q + 8), four(q + 12)};
                UNROLL for (int s = 0; s < N; ++s) {
                    const Codes u = unpack_unsigned<BITS, SIGNED>(p[s]);
                    p[s] += BYTES;
                    UNROLL for (int i = 0; i < 4; ++i) part[s][i & 1] = _mm512_dpbusd_epi32(part[s][i & 1], u.q[i], a[i]);
                }
            }
            const __m512 scale = _mm512_set1_ps(x.scale[block]);
            UNROLL for (int s = 0; s < N; ++s) {
                const __m512i v = _mm512_add_epi32(part[s][0], part[s][1]);
                dot[s] = _mm512_fmadd_ps(less_zero(v, SIGNED ? _mm512_set1_ps(128) : so[s].zero, x.sum[block]), scale, dot[s]);
            }
        }
        UNROLL for (int s = 0; s < N; ++s) {
            total[s] = _mm512_fmadd_ps(so[s].scale, dot[s], total[s]);
            if (KIND == BIASES) total[s] = _mm512_fmadd_ps(so[s].bias, _mm512_set1_ps(x.group[g]), total[s]);
        }
    }
    UNROLL for (int s = 0; s < N; ++s) put(y + s * ROWS, w.n - (strip + s) * ROWS, total[s]);
}

struct OneToken {
    template <int BITS, bool SIGNED, Number TYPE, Offset KIND>
    VNNI static void run(const Matrix& w, const Digits& x, float* y) {
        int s = 0;
        for (; s + 2 <= w.strips; s += 2) one_token_strips<BITS, SIGNED, TYPE, KIND, 2>(w, s, x, y + s * ROWS);
        if (s < w.strips) one_token_strips<BITS, SIGNED, TYPE, KIND, 1>(w, s, x, y + s * ROWS);
    }
};

// ---- A few tokens: M rows of digits at once; with PAIR two rows are one token

template <int BITS, bool SIGNED, int M, bool PAIR>
VNNI void few_tokens(const Matrix& w, Number type, Offset kind, const Digits& x, float* y, size_t ldy) {
    const int blocks = w.k / BLOCK;
    for (int strip = 0; strip < w.strips; ++strip) {
        const uint8_t* p = w.step(strip, 0);
        __m512 total[M];
        UNROLL for (int t = 0; t < M; ++t) total[t] = _mm512_setzero_ps();
        int block = 0;
        for (int g = 0; g < w.groups; ++g) {
            const ScaleOffset so = scale_offset(w, type, kind, strip, g);
            __m512 dot[M];
            UNROLL for (int t = 0; t < M; ++t) dot[t] = _mm512_setzero_ps();
            for (int c = 0; c < w.group; c += BLOCK, ++block) {
                __m512i part[M];
                UNROLL for (int t = 0; t < M; ++t) part[t] = _mm512_setzero_si512();
                UNROLL for (int e = 0; e < BLOCK / STEP; ++e, p += 32 * BITS) {
                    const Codes u = unpack_unsigned<BITS, SIGNED>(p);
                    const int8_t* q = x.q + size_t(block) * BLOCK + e * STEP;
                    UNROLL for (int t = 0; t < M; ++t, q += w.k)
                        UNROLL for (int i = 0; i < 4; ++i) part[t] = _mm512_dpbusd_epi32(part[t], u.q[i], four(q + 4 * i));
                }
                UNROLL for (int t = 0; t < M; ++t) {
                    const float scale = x.scale[size_t(t) * blocks + block], digits = x.sum[size_t(t) * blocks + block];
                    dot[t] = _mm512_fmadd_ps(less_zero(part[t], SIGNED ? _mm512_set1_ps(128) : so.zero, digits), _mm512_set1_ps(scale), dot[t]);
                }
            }
            UNROLL for (int t = 0; t < M; ++t) {
                total[t] = _mm512_fmadd_ps(so.scale, dot[t], total[t]);
                if (kind == BIASES) total[t] = _mm512_fmadd_ps(so.bias, _mm512_set1_ps(x.group[size_t(t) * w.groups + g]), total[t]);
            }
        }
        const int rows = w.n - strip * ROWS;
        if constexpr (PAIR) {
            UNROLL for (int t = 0; t < M / 2; ++t) put(y + t * ldy + strip * ROWS, rows, _mm512_add_ps(total[2 * t], total[2 * t + 1]));
        } else {
            UNROLL for (int t = 0; t < M; ++t) put(y + t * ldy + strip * ROWS, rows, total[t]);
        }
    }
}

struct FewTokens {
    template <int BITS, bool SIGNED, int M = VNNI_TOKENS>
    VNNI static void run(const Matrix& w, Number type, Offset kind, const Digits& x, int m, bool pair, float* y, size_t ldy) {
        if (m == M) {
            if constexpr (M % 2 == 0) {
                if (pair) return few_tokens<BITS, SIGNED, M, true>(w, type, kind, x, y, ldy);
            }
            return few_tokens<BITS, SIGNED, M, false>(w, type, kind, x, y, ldy);
        }
        if constexpr (M > 1) run<BITS, SIGNED, M - 1>(w, type, kind, x, m, pair, y, ldy);
    }
};

// ---- Many tokens on AMX tiles: 0 to 3 are sums (2 x 16 tokens by 2 strips), 4 and 5 activations, 6 and 7 codes

struct alignas(64) TileConfig {
    uint8_t palette = 1, start = 0, reserved[14] = {};
    uint16_t bytes[16] = {};
    uint8_t rows[16] = {};
    TileConfig(int first, int second, int columns) {  // tokens; second may be 0: such tiles are left out
        const int tokens[2] = {first, second};
        for (int i = 0; i < 2; ++i) {
            if (!tokens[i]) continue;
            bytes[2 * i] = bytes[2 * i + 1] = 64, bytes[4 + i] = uint16_t(columns);
            rows[2 * i] = rows[2 * i + 1] = rows[4 + i] = uint8_t(tokens[i]);
        }
        for (int i = 6; i < 8; ++i) bytes[i] = 64, rows[i] = uint8_t(columns / 4);
    }
};

// SUM += X W, both signed or W unsigned. (A macro, for the instructions take the tiles' numbers as text.)
#define TILE_PRODUCT(SUM, X, W)              \
    do {                                     \
        if (SIGNED) _tile_dpbssd(SUM, X, W); \
        else _tile_dpbsud(SUM, X, W);        \
    } while (0)

// The codes of COLUMNS columns, four columns a line, as a tile wants them; of 8 bits, that is how they lie in the strip.
template <int BITS, int COLUMNS>
AMX INLINE const uint8_t* tile_codes(const uint8_t* p, uint8_t* buffer) {
    if constexpr (BITS == 8) {
        return p;
    } else {
        UNROLL for (int e = 0; e < COLUMNS / STEP; ++e) {
            const Codes c = unpack<BITS>(p + e * 32 * BITS);
            UNROLL for (int i = 0; i < 4; ++i) _mm512_store_si512(buffer + 256 * e + 64 * i, c.q[i]);
        }
        return buffer;
    }
}

template <bool SIGNED>
AMX INLINE void tile_products(const int8_t* q, size_t k, bool second, bool two) {
    _tile_loadd(4, q, k);
    TILE_PRODUCT(0, 4, 6);
    if (two) TILE_PRODUCT(1, 4, 7);
    if (second) {
        _tile_loadd(5, q + 16 * k, k);
        TILE_PRODUCT(2, 5, 6);
        if (two) TILE_PRODUCT(3, 5, 7);
    }
}
AMX INLINE void tile_zeros(bool second) {
    _tile_zero(0);
    _tile_zero(1);
    if (!second) return;  // tiles 2 and 3 may not be configured
    _tile_zero(2);
    _tile_zero(3);
}
AMX INLINE void tile_sums(int32_t (*v)[2][16][ROWS], bool second, bool two) {
    _tile_stored(0, v[0][0], 64);
    if (two) _tile_stored(1, v[0][1], 64);
    if (second) _tile_stored(2, v[1][0], 64);
    if (second && two) _tile_stored(3, v[1][1], 64);
}

// m <= TILE_TOKENS tokens; the tiles are configured for its last 32 or fewer when m < 32, else for 32.
template <int BITS, bool SIGNED>
AMX void tiles(const Matrix& w, Number type, Offset kind, const Digits& x, int m, float* y, size_t ldy) {
    const int blocks = w.k / BLOCK;
    for (int strip = 0; strip < w.strips; strip += 2) {
        const bool two = strip + 1 < w.strips;
        alignas(64) float total[2][TILE_TOKENS][ROWS];
        std::memset(total[0], 0, m * sizeof total[0][0]);
        std::memset(total[1], 0, m * sizeof total[0][0]);
        for (int block = 0; block < blocks; ++block) {
            const int column = block * BLOCK, g = column / w.group;
            const bool biases = kind == BIASES && (column + BLOCK) % w.group == 0;  // once a group
            alignas(64) uint8_t buffer[2][BLOCK / STEP * 256];
            ScaleOffset so[2] = {};
            UNROLL for (int s = 0; s < 1 + two; ++s) so[s] = scale_offset(w, type, kind, strip + s, g);
            _tile_loadd(6, (tile_codes<BITS, BLOCK>(w.step(strip, column), buffer[0])), 64);
            if (two) _tile_loadd(7, (tile_codes<BITS, BLOCK>(w.step(strip + 1, column), buffer[1])), 64);
            for (int t = 0; t < m; t += 32) {
                alignas(64) int32_t v[2][2][16][ROWS];
                const bool second = m - t > 16;
                tile_zeros(second);
                tile_products<SIGNED>(x.q + size_t(t) * w.k + column, w.k, second, two);
                tile_sums(v, second, two);
                for (int u = 0; u < least(32, m - t); ++u) {
                    const size_t at = size_t(t + u) * blocks + block;
                    const __m512 scale = _mm512_set1_ps(x.scale[at]);
                    UNROLL for (int s = 0; s < 1 + two; ++s) {
                        float* to = total[s][t + u];
                        const __m512i dot = _mm512_load_si512(v[u / 16][s][u % 16]);
                        const __m512 part = kind == NONE ? _mm512_cvtepi32_ps(dot) : less_zero(dot, so[s].zero, x.sum[at]);
                        __m512 a = _mm512_fmadd_ps(_mm512_mul_ps(so[s].scale, scale), part, _mm512_load_ps(to));
                        if (biases) a = _mm512_fmadd_ps(so[s].bias, _mm512_set1_ps(x.group[size_t(t + u) * w.groups + g]), a);
                        _mm512_store_ps(to, a);
                    }
                }
            }
        }
        for (int s = 0; s < 1 + two; ++s)
            for (int t = 0; t < m; ++t)
                put(y + t * ldy + (strip + s) * ROWS, w.n - (strip + s) * ROWS, _mm512_load_ps(total[s][t]));
    }
}

struct ManyTokens {
    template <int BITS, bool SIGNED>
    AMX static void run(const Matrix& w, Number type, Offset kind, const Digits& x, int m, float* y, size_t ldy) {
        const int whole = m / 32 * 32, rest = m - whole;
        const auto from = [&](int t) {
            const size_t b = size_t(t) * (w.k / BLOCK);
            return Digits{x.q + size_t(t) * w.k, x.scale + b, x.sum + b, x.group + size_t(t) * w.groups};
        };
        if (whole) {
            const TileConfig config(16, 16, BLOCK);
            _tile_loadconfig(&config);
            for (int t = 0; t < whole; t += TILE_TOKENS)
                tiles<BITS, SIGNED>(w, type, kind, from(t), least(TILE_TOKENS, whole - t), y + t * ldy, ldy);
        }
        if (rest) {
            const TileConfig config(least(16, rest), rest > 16 ? rest - 16 : 0, BLOCK);
            _tile_loadconfig(&config);
            tiles<BITS, SIGNED>(w, type, kind, from(whole), rest, y + whole * ldy, ldy);
        }
        _tile_release();
    }
};

// ---- mul_a8: one activation scale a token, so whole rows are summed as integers

// Rounds k values as compressed-tensors does. Gives the scale; `zero` is taken or found.
VNNI float round_row(Rounding act, const float* x, int k, float scale, int* zero, int8_t* q) {
    const __m512 low8 = _mm512_set1_ps(-128), high8 = _mm512_set1_ps(127);
    if (act == DYNAMIC || act == DYNAMIC_ASYMMETRIC) {
        __m512 low = _mm512_setzero_ps(), high = _mm512_setzero_ps();
        for (int j = 0; j < k; j += 16) low = _mm512_min_ps(low, _mm512_loadu_ps(x + j)), high = _mm512_max_ps(high, _mm512_loadu_ps(x + j));
        const float a = _mm512_reduce_min_ps(low), b = _mm512_reduce_max_ps(high);
        scale = act == DYNAMIC ? (-a > b ? -a : b) / 127.5f : (b - a) / 255.f;
        *zero = 0;
        if (scale == 0) {
            std::memset(q, 0, k);
            return 0;
        }
        if (act == DYNAMIC_ASYMMETRIC) {
            const float z = -128.f - a / scale;
            *zero = _mm_cvtss_si32(_mm_set_ss(z < -128.f ? -128.f : z > 127.f ? 127.f : z));  // halves to even
        }
    }
    const __m512 s = _mm512_set1_ps(scale), z = _mm512_set1_ps(float(*zero));
    for (int j = 0; j < k; j += 16) {
        const __m512 v = _mm512_add_ps(_mm512_div_ps(_mm512_loadu_ps(x + j), s), z);
        const __m512i i = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(v, low8), high8));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q + j), _mm512_cvtepi32_epi8(i));
    }
    return scale;
}

VNNI int32_t byte_sum(const int8_t* q, int k) {
    __m512i sum = _mm512_setzero_si512();
    for (int j = 0; j < k; j += 32)
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + j))), _mm512_set1_epi16(1)));
    return _mm512_reduce_add_epi32(sum);
}

struct Bytes {
    const int8_t* q;      // [m][k]
    const float* scale;   // [m]
    const int32_t *zero, *sum;  // [m]; the sum of q
};

template <Number TYPE>
VNNI INLINE void put_bytes(const Matrix& w, int strip, __m512i v, float scale, int zero, float* y) {
    v = _mm512_sub_epi32(v, _mm512_mullo_epi32(_mm512_set1_epi32(zero), _mm512_loadu_si512(w.sums + strip * ROWS)));
    put(y + strip * ROWS, w.n - strip * ROWS, _mm512_mul_ps(_mm512_cvtepi32_ps(v), _mm512_mul_ps(numbers(TYPE, w.scale(strip, 0)), _mm512_set1_ps(scale))));
}

// M tokens and N strips at once, each with A sums, so that enough products are in flight.
template <Number TYPE, int M, int N, int A>
VNNI void few_bytes(const Matrix& w, int first, const Bytes& x, float* y, size_t ldy) {
    __m512i v[M][N][A];
    UNROLL for (int t = 0; t < M; ++t)
        UNROLL for (int s = 0; s < N; ++s)
            UNROLL for (int a = 0; a < A; ++a) v[t][s][a] = _mm512_setzero_si512();
    const __m512i flip = _mm512_set1_epi8(-128);
    const uint8_t* p[N];
    UNROLL for (int s = 0; s < N; ++s) p[s] = w.step(first + s, 0);
    for (int j = 0; j < w.k; j += STEP) {
        UNROLL for (int s = 0; s < N; ++s) {
            UNROLL for (int i = 0; i < 4; ++i, p[s] += 64) {
                _mm_prefetch(p[s] + 1536, _MM_HINT_T0);
                const __m512i u = _mm512_xor_si512(_mm512_loadu_si512(p[s]), flip);
                UNROLL for (int t = 0; t < M; ++t) v[t][s][i % A] = _mm512_dpbusd_epi32(v[t][s][i % A], u, four(x.q + size_t(t) * w.k + j + 4 * i));
            }
        }
    }
    UNROLL for (int t = 0; t < M; ++t) {
        UNROLL for (int s = 0; s < N; ++s) {
            __m512i sum = v[t][s][0];
            UNROLL for (int a = 1; a < A; ++a) sum = _mm512_add_epi32(sum, v[t][s][a]);
            sum = _mm512_sub_epi32(sum, _mm512_set1_epi32(128 * x.sum[t]));
            put_bytes<TYPE>(w, first + s, sum, x.scale[t], x.zero[t], y + t * ldy);
        }
    }
}

template <Number TYPE, int M, int A>
VNNI INLINE void few_bytes_all(const Matrix& w, const Bytes& x, float* y, size_t ldy) {
    constexpr int N = M == 1 ? 2 : 1;
    int s = 0;
    for (; s + N <= w.strips; s += N) few_bytes<TYPE, M, N, A>(w, s, x, y, ldy);
    if (s < w.strips) few_bytes<TYPE, M, 1, A>(w, s, x, y, ldy);
}

// m <= TILE_TOKENS tokens, as in tiles(); 64 columns a tile, the last one 32 if k is no multiple of 64.
template <Number TYPE>
AMX void byte_tiles(const Matrix& w, int columns, const Bytes& x, int m, float* y, size_t ldy) {
    for (int strip = 0; strip < w.strips; strip += 2) {
        const bool two = strip + 1 < w.strips;
        for (int t = 0; t < m; t += 32) {
            alignas(64) int32_t v[2][2][16][ROWS];
            const bool second = m - t > 16;
            tile_zeros(second);
            for (int j = 0; j < w.k; j += columns) {
                _tile_loadd(6, w.step(strip, j), 64);
                if (two) _tile_loadd(7, w.step(strip + 1, j), 64);
                tile_products<true>(x.q + size_t(t) * w.k + j, w.k, second, two);
            }
            tile_sums(v, second, two);
            for (int u = 0; u < least(32, m - t); ++u)
                UNROLL for (int s = 0; s < 1 + two; ++s)
                    put_bytes<TYPE>(w, strip + s, _mm512_load_si512(v[u / 16][s][u % 16]), x.scale[t + u], x.zero[t + u], y + (t + u) * ldy);
        }
    }
}

template <Number TYPE>
AMX void bytes_many(const Matrix& w, const Bytes& x, int m, float* y, size_t ldy) {
    const int columns = w.k % 64 ? 32 : 64, whole = m / 32 * 32, rest = m - whole;
    const auto from = [&](int t) { return Bytes{x.q + size_t(t) * w.k, x.scale + t, x.zero + t, x.sum + t}; };
    if (whole) {
        const TileConfig config(16, 16, columns);
        _tile_loadconfig(&config);
        byte_tiles<TYPE>(w, columns, x, whole, y, ldy);
    }
    if (rest) {
        const TileConfig config(least(16, rest), rest > 16 ? rest - 16 : 0, columns);
        _tile_loadconfig(&config);
        byte_tiles<TYPE>(w, columns, from(whole), rest, y + whole * ldy, ldy);
    }
    _tile_release();
}

template <Number TYPE>
VNNI void bytes_product(const Matrix& w, const Bytes& x, int m, float* y, size_t ldy, bool amx) {
    if (amx && m >= TILES_FROM) return bytes_many<TYPE>(w, x, m, y, ldy);
    for (int t = 0; t < m;) {
        const Bytes from{x.q + size_t(t) * w.k, x.scale + t, x.zero + t, x.sum + t};
        float* to = y + t * ldy;
        if (m - t >= 8) few_bytes_all<TYPE, 8, 1>(w, from, to, ldy), t += 8;
        else if (m - t >= 4) few_bytes_all<TYPE, 4, 2>(w, from, to, ldy), t += 4;
        else if (m - t >= 2) few_bytes_all<TYPE, 2, 4>(w, from, to, ldy), t += 2;
        else few_bytes_all<TYPE, 1, 4>(w, from, to, ldy), t += 1;
    }
}

// ---- mul: float32 activations

// Column i of the four in a register of codes, as float32.
template <int BITS, bool SIGNED>
VNNI INLINE __m512 column(__m512i q, int i) {
    if constexpr (SIGNED) return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(q, 24 - 8 * i), 24));
    else return _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(q, 8 * i), _mm512_set1_epi32(255)));
}

// Calls f(column of the step, codes less the zero point as float32) for 16 columns.
template <int BITS, bool SIGNED, Offset KIND, class F>
VNNI INLINE void each_column(const uint8_t* p, __m512 zero, __m512 table, F f) {
    if constexpr (BITS == 4) {  // vpermps looks at the lowest four bits only; the table holds a constant zero point
        UNROLL for (int h = 0; h < 2; ++h) {
            const __m512i a = _mm512_loadu_si512(p + 64 * h);
            UNROLL for (int i = 0; i < 8; ++i) {
                __m512 v = _mm512_permutexvar_ps(_mm512_srli_epi32(a, 4 * i), table);
                if constexpr (KIND == ZEROS) v = _mm512_sub_ps(v, zero);
                f(8 * h + 4 * (i & 1) + i / 2, v);
            }
        }
    } else {
        const Codes c = unpack<BITS>(p);
        UNROLL for (int q = 0; q < 4; ++q) {
            UNROLL for (int i = 0; i < 4; ++i) {
                __m512 v = column<BITS, SIGNED>(c.q[q], i);
                if constexpr (KIND == ZEROS || KIND == CONSTANT) v = _mm512_sub_ps(v, zero);
                f(4 * q + i, v);
            }
        }
    }
}

VNNI INLINE __m512 code_table(Offset kind, int add) {
    const __m512i i = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    return _mm512_cvtepi32_ps(_mm512_sub_epi32(i, _mm512_set1_epi32(kind == CONSTANT ? add : 0)));
}
VNNI INLINE __m512 group_zero(const Matrix& w, Offset kind, int strip, int g) {
    const __m512 add = _mm512_set1_ps(float(w.add));
    return kind == ZEROS ? _mm512_add_ps(zero_points(w.offset(strip, g), w.zero_bits), add) : add;
}

template <int BITS, bool SIGNED, Number TYPE, Offset KIND, int N>
VNNI INLINE void float_token_strips(const Matrix& w, int strip, __m512 table, const float* x, float* y) {
    const uint8_t* p[N];
    __m512 total[N];
    UNROLL for (int s = 0; s < N; ++s) p[s] = w.step(strip + s, 0), total[s] = _mm512_setzero_ps();
    for (int g = 0; g < w.groups; ++g) {
        __m512 scale[N], offset[N], group[N];
        UNROLL for (int s = 0; s < N; ++s) {
            scale[s] = numbers(TYPE, w.scale(strip + s, g));
            offset[s] = KIND == BIASES ? numbers(TYPE, w.offset(strip + s, g)) : group_zero(w, KIND, strip + s, g);
            group[s] = _mm512_setzero_ps();
        }
        for (int c = 0; c < w.group; c += PANEL) {  // one long float32 sum would lose digits
            __m512 part[N][4];
            UNROLL for (int s = 0; s < N; ++s)
                UNROLL for (int i = 0; i < 4; ++i) part[s][i] = _mm512_setzero_ps();
            for (const float* end = x + least(PANEL, w.group - c); x < end; x += STEP) {
                UNROLL for (int s = 0; s < N; ++s) {
                    UNROLL for (int line = 0; line < 32 * BITS; line += 64) _mm_prefetch(p[s] + 768 + line, _MM_HINT_T0);
                    each_column<BITS, SIGNED, KIND>(p[s], offset[s], table, [&](int j, __m512 v) INLINED {
                        if constexpr (KIND == BIASES) v = _mm512_fmadd_ps(v, scale[s], offset[s]);
                        part[s][j % 4] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[j]), part[s][j % 4]);
                    });
                    p[s] += 32 * BITS;
                }
            }
            UNROLL for (int s = 0; s < N; ++s)
                group[s] = _mm512_add_ps(group[s], _mm512_add_ps(_mm512_add_ps(part[s][0], part[s][1]), _mm512_add_ps(part[s][2], part[s][3])));
        }
        UNROLL for (int s = 0; s < N; ++s) total[s] = KIND == BIASES ? _mm512_add_ps(total[s], group[s]) : _mm512_fmadd_ps(scale[s], group[s], total[s]);
    }
    UNROLL for (int s = 0; s < N; ++s) put(y + s * ROWS, w.n - (strip + s) * ROWS, total[s]);
}

// y += columns of weights [columns][16] times T tokens.
template <int T>
VNNI void panel_product(const float* w, int columns, const float* x, size_t k, __m512* total) {
    constexpr int A = T <= 2 ? 4 : T <= 4 ? 2 : 1;  // sums a token, so that enough products are in flight
    __m512 v[T][A];
    UNROLL for (int t = 0; t < T; ++t)
        UNROLL for (int a = 0; a < A; ++a) v[t][a] = _mm512_setzero_ps();
    for (int j = 0; j < columns; j += A)
        UNROLL for (int a = 0; a < A; ++a) {
            const __m512 c = _mm512_load_ps(w + ROWS * (j + a));
            UNROLL for (int t = 0; t < T; ++t) v[t][a] = _mm512_fmadd_ps(c, _mm512_set1_ps(x[t * k + j + a]), v[t][a]);
        }
    UNROLL for (int t = 0; t < T; ++t) {
        UNROLL for (int a = A / 2; a; a /= 2)
            UNROLL for (int i = 0; i < a; ++i) v[t][i] = _mm512_add_ps(v[t][i], v[t][i + a]);
        total[t] = _mm512_add_ps(total[t], v[t][0]);
    }
}
using PanelProduct = void (*)(const float*, int, const float*, size_t, __m512*);
constexpr PanelProduct PANEL_PRODUCT[FLOAT_TOKENS + 1] = {
    nullptr, panel_product<1>, panel_product<2>, panel_product<3>, panel_product<4>, panel_product<5>, panel_product<6>, panel_product<7>, panel_product<8>,
    panel_product<9>, panel_product<10>, panel_product<11>, panel_product<12>, panel_product<13>, panel_product<14>, panel_product<15>, panel_product<16>,
    panel_product<17>, panel_product<18>, panel_product<19>, panel_product<20>, panel_product<21>, panel_product<22>, panel_product<23>, panel_product<24>};

// With several tokens, x lies as `in_panels` leaves it.
struct Floats {
    template <int BITS, bool SIGNED, Number TYPE, Offset KIND>
    VNNI static void run(const Matrix& w, const float* x, int m, float* y, size_t ldy, __m512* total) {
        const __m512 table = code_table(KIND, w.add);
        int strip = 0;
        if (m == 1) {
            for (; strip + 2 <= w.strips; strip += 2) float_token_strips<BITS, SIGNED, TYPE, KIND, 2>(w, strip, table, x, y + strip * ROWS);
            if (strip < w.strips) float_token_strips<BITS, SIGNED, TYPE, KIND, 1>(w, strip, table, x, y + strip * ROWS);
            return;
        }
        for (; strip < w.strips; ++strip) {
            for (int t = 0; t < m; ++t) total[t] = _mm512_setzero_ps();
            for (int first = 0; first < w.k; first += PANEL) {
                const int columns = least(PANEL, w.k - first);
                alignas(64) float panel[PANEL][ROWS];
                for (int c = 0; c < columns; c += BLOCK) {
                    const int g = (first + c) / w.group;
                    const __m512 scale = numbers(TYPE, w.scale(strip, g));
                    const __m512 offset = KIND == BIASES ? numbers(TYPE, w.offset(strip, g)) : group_zero(w, KIND, strip, g);
                    UNROLL for (int e = 0; e < BLOCK; e += STEP)
                        each_column<BITS, SIGNED, KIND>(w.step(strip, first + c + e), offset, table, [&](int j, __m512 v) INLINED {
                            _mm512_store_ps(panel[c + e + j], KIND == BIASES ? _mm512_fmadd_ps(v, scale, offset) : _mm512_mul_ps(v, scale));
                        });
                }
                for (int t = 0; t < m; t += FLOAT_TOKENS)
                    PANEL_PRODUCT[least(FLOAT_TOKENS, m - t)](panel[0], columns, x + size_t(first) * m + size_t(t) * columns, columns, total + t);
            }
            for (int t = 0; t < m; ++t) put(y + t * ldy + strip * ROWS, w.n - strip * ROWS, total[t]);
        }
    }
};

// ---- Which kernel

template <class F, int BITS, bool SIGNED, Number TYPE, class... Args>
void with_offset(Offset kind, const Args&... args) {
    if constexpr (SIGNED) return F::template run<BITS, SIGNED, TYPE, NONE>(args...);
    else if (kind == CONSTANT) F::template run<BITS, SIGNED, TYPE, CONSTANT>(args...);
    else if (kind == ZEROS) F::template run<BITS, SIGNED, TYPE, ZEROS>(args...);
    else F::template run<BITS, SIGNED, TYPE, BIASES>(args...);
}
template <class F>
struct ByNumbers {
    template <int BITS, bool SIGNED, class... Args>
    static void run(Number type, Offset kind, const Args&... args) {
        if (type == F16) with_offset<F, BITS, SIGNED, F16>(kind, args...);
        else if (type == BF16) with_offset<F, BITS, SIGNED, BF16>(kind, args...);
        else with_offset<F, BITS, SIGNED, F32>(kind, args...);
    }
};
template <class F, class... Args>
void with_bits(const Layout& l, const Strips& s, const Args&... args) {
    if (s.is_signed) return F::template run<8, true>(args...);
    switch (l.bits) {
        case 2: return F::template run<2, false>(args...);
        case 3: return F::template run<3, false>(args...);
        case 4: return F::template run<4, false>(args...);
        case 5: return F::template run<5, false>(args...);
        case 6: return F::template run<6, false>(args...);
        default: return F::template run<8, false>(args...);
    }
}

// The activations in the order of the strips' columns: x itself, or a copy.
VNNI const float* in_order(const Layout& l, const uint8_t* packed, const float* x, int m, uint8_t*& scratch) {
    if (!l.order) return x;
    auto* out = reinterpret_cast<float*>(scratch);
    scratch += aligned(size_t(m) * l.k * 4);
    for (int t = 0; t < m; ++t)
        for (int j = 0; j < l.k; j += 16)
            _mm512_storeu_ps(out + size_t(t) * l.k + j, _mm512_i32gather_ps(_mm512_load_si512(packed + size_t(j) * 4), x + size_t(t) * l.k, 4));
    return out;
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
}

bool amx_available() {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d >> 24 & 1) || !(d >> 25 & 1)) return false;  // AMX-TILE, AMX-INT8
    return syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
}

// The tokens' first PANEL columns one after the other, then their next ones: rows of 4096 columns would share cache sets.
static void in_panels(const float* x, int m, int k, float* out) {
    for (int first = 0; first < k; first += PANEL) {
        const int columns = least(PANEL, k - first);
        for (int t = 0; t < m; ++t, out += columns) std::memcpy(out, x + size_t(t) * k + first, size_t(columns) * 4);
    }
}

size_t scratch_bytes(const Layout& l, int m) {
    const size_t rows = 2 * size_t(m), blocks = rows * (l.k / BLOCK);
    const size_t digits = aligned(rows * l.k) + 3 * aligned(blocks * 4), floats = size_t(m) * 64 + size_t(m) * l.k * 4;
    return (l.order ? aligned(size_t(m) * l.k * 4) : 0) + (digits > floats ? digits : floats);
}

void mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch) {
    const Strips s(l);
    auto* free = static_cast<uint8_t*>(scratch);
    x = in_order(l, packed, x, m, free);
    auto* total = reinterpret_cast<__m512*>(free);
    if (m > 1) {
        auto* panels = reinterpret_cast<float*>(free + size_t(m) * 64);
        in_panels(x, m, l.k, panels);
        x = panels;
    }
    with_bits<ByNumbers<Floats>>(l, s, l.scale_type, s.offset, Matrix(l, s, packed), x, m, y, ldy, total);
}

VNNI static void mul_q8(const Layout& l, const uint8_t* packed, const float* x, int m, bool pair, float* y, size_t ldy, void* scratch, bool amx) {
    const Strips s(l);
    const Matrix w(l, s, packed);
    auto* free = static_cast<uint8_t*>(scratch);
    x = in_order(l, packed, x, m, free);
    const int digits = pair ? 2 : 1, blocks = l.k / BLOCK, rows = m * digits;
    auto* q = reinterpret_cast<int8_t*>(free);
    auto* scale = reinterpret_cast<float*>(free + aligned(size_t(rows) * l.k));
    auto* sum = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scale) + aligned(size_t(rows) * blocks * 4));
    for (int t = 0; t < m; ++t)
        for (int b = 0; b < blocks; ++b) {
            const float* v = x + size_t(t) * l.k + b * BLOCK;
            const size_t row = size_t(t) * digits, at = row * blocks + b;
            int8_t* to = q + row * l.k + b * BLOCK;
            alignas(64) float rest[BLOCK];
            if (pair) {
                round_block<true>(v, to, scale + at, sum + at, rest);
                round_block<false>(rest, to + l.k, scale + at + blocks, sum + at + blocks, nullptr);
            } else {
                round_block<false>(v, to, scale + at, sum + at, nullptr);
            }
        }
    auto* group = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sum) + aligned(size_t(rows) * blocks * 4));
    if (s.offset == BIASES)
        for (int t = 0; t < rows; ++t)
            for (int g = 0, b = 0; g < w.groups; ++g) {
                float v = 0;
                for (; b < (g + 1) * (w.group / BLOCK); ++b) v += scale[size_t(t) * blocks + b] * sum[size_t(t) * blocks + b];
                group[size_t(t) * w.groups + g] = v;
            }
    const Digits all{q, scale, sum, group};
    if (amx && !pair && m >= TILES_FROM) return with_bits<ManyTokens>(l, s, w, l.scale_type, s.offset, all, m, y, ldy);
    if (m == 1 && !pair) return with_bits<ByNumbers<OneToken>>(l, s, l.scale_type, s.offset, w, all, y);
    for (int t = 0; t < rows; t += VNNI_TOKENS) {
        const size_t b = size_t(t) * blocks;
        with_bits<FewTokens>(l, s, w, l.scale_type, s.offset, Digits{q + size_t(t) * l.k, scale + b, sum + b, group + size_t(t) * w.groups},
                             least(VNNI_TOKENS, rows - t), pair, y + t / digits * ldy, ldy);
    }
}

void mul_q8x1(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    mul_q8(l, packed, x, m, false, y, ldy, scratch, amx);
}
void mul_q8x2_own(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch) {
    mul_q8(l, packed, x, m, true, y, ldy, scratch, false);
}

void mul_a8(const Layout& l, const uint8_t* packed, Rounding act, const float* x, int m, float x_scale, int x_zero, float* y,
            size_t ldy, void* scratch, bool amx) {
    const Strips s(l);
    const Matrix w(l, s, packed);
    auto* q = static_cast<int8_t*>(scratch);
    auto* scale = reinterpret_cast<float*>(q + aligned(size_t(m) * l.k));
    auto *zero = reinterpret_cast<int32_t*>(scale + m), *sum = zero + m;
    for (int t = 0; t < m; ++t) {
        zero[t] = act == STATIC_ASYMMETRIC ? x_zero : 0;
        scale[t] = round_row(act, x + size_t(t) * l.k, l.k, x_scale, zero + t, q + size_t(t) * l.k);
        sum[t] = byte_sum(q + size_t(t) * l.k, l.k);
    }
    const Bytes all{q, scale, zero, sum};
    if (l.scale_type == F16) bytes_product<F16>(w, all, m, y, ldy, amx);
    else if (l.scale_type == BF16) bytes_product<BF16>(w, all, m, y, ldy, amx);
    else bytes_product<F32>(w, all, m, y, ldy, amx);
}

}  // namespace integer_matmul
