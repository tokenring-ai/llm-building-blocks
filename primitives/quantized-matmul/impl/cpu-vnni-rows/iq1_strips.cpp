// See rows_matmul.h. mul_q8x1 for IQ1_S and IQ1_M: 16 rows at a time, from strips in which the bytes of 16 rows lie
// side by side. Products with AVX-512 VNNI for a few tokens, on AMX tiles for more.
//
// The block layouts are ggml's (MIT, see LICENSE).
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstring>

#include "iq1_table.h"
#include "rows_matmul.h"

#define VNNI __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
#define AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,amx-tile,amx-int8")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace gguf_rows {
namespace {

constexpr Iq1Table<8> UNSIGNED;  // 8 * code + 8, for vpdpbusd: the column's sign adds 2 or 0, so all is 9 too large
constexpr Iq1Table<0> SIGNED;    // 8 * code, for the tiles: the sign adds 1 or -1

constexpr int ROWS = 16;        // of a strip
constexpr int VNNI_TOKENS = 8;  // at once
constexpr int TILE_TOKENS = 64;
constexpr int TILES_FROM = VNNI_TOKENS + 1;

constexpr int least(int a, int b) { return a < b ? a : b; }
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// 256 columns of 16 rows, the rows side by side.
struct StripS {
    uint16_t d[ROWS];         // float16
    uint8_t index[32][ROWS];  // low bits, for 8 columns each
    uint16_t high[8][ROWS];   // for 32 columns: four times three high bits, a 3-bit scale, a sign
};
struct StripM {
    uint16_t d[ROWS];
    uint8_t scale[8][12];     // for 32 columns: 6 bits a row, two scales of 16 columns
    uint8_t index[32][ROWS];
    uint8_t high[16][ROWS];   // for 16 columns: twice three high bits and a sign
};
static_assert(sizeof(StripS) == 16 * block_bytes(IQ1_S) && sizeof(StripM) == 16 * block_bytes(IQ1_M));

struct Activations {
    const int8_t* q;      // [m][k]
    const float* scale;   // [m][k / 32]
    const int32_t* sum9;  // nine times the sum of the codes of 16 columns, [m][k / 16]; not for the tiles
};

void pack_block(const uint8_t* w, int r, StripS& s) {
    std::memcpy(&s.d[r], w, 2);
    for (int i = 0; i < 32; ++i) s.index[i][r] = w[2 + i];
    for (int i = 0; i < 8; ++i) std::memcpy(&s.high[i][r], w + 34 + 2 * i, 2);
}
void pack_block(const uint8_t* w, int r, StripM& s) {
    uint16_t v[4];
    std::memcpy(v, w + 48, 8);
    s.d[r] = uint16_t(v[0] >> 12 | (v[1] >> 12) << 4 | (v[2] >> 12) << 8 | (v[3] >> 12) << 12);
    for (int i = 0; i < 8; ++i) {
        const int bits = (v[i / 2] >> 6 * (i % 2) & 63) << 6 * r % 8;
        s.scale[i][6 * r / 8] |= uint8_t(bits);
        if (bits >> 8) s.scale[i][6 * r / 8 + 1] |= uint8_t(bits >> 8);
    }
    for (int i = 0; i < 32; ++i) s.index[i][r] = w[i];
    for (int i = 0; i < 16; ++i) s.high[i][r] = w[32 + i];
}

template <class Strip, int BYTES>
void pack_all(const uint8_t* W, int n, int k, Strip* out) {
    const int parts = k / 256;
    std::memset(static_cast<void*>(out), 0, size_t(n + ROWS - 1) / ROWS * parts * sizeof(Strip));  // rows that fill the last strip: 0
    for (int r = 0; r < n; ++r)
        for (int p = 0; p < parts; ++p) pack_block(W + (size_t(r) * parts + p) * BYTES, r % ROWS, out[size_t(r / ROWS) * parts + p]);
}

// ---- Decoding: 8 columns of 16 rows, four columns of a row in each 32 bits

VNNI INLINE __m512i wide(const uint8_t* p) { return _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }

// `high`: the three high bits of the 16 indices; `minus`: the rows whose sign is set.
template <bool SIGN>
VNNI INLINE void eight_columns(const uint8_t* index, __m512i high, __mmask16 minus, __m512i& a, __m512i& b) {
    // Gathers are slow on Intel's cores before Sapphire Rapids, whose microcode guards them against a leak (GDS).
    const __m512i i = _mm512_or_si512(wide(index), _mm512_slli_epi32(high, 8));
    const uint64_t* table = SIGN ? SIGNED.at : UNSIGNED.at;
    const __m512i u = _mm512_i32gather_epi64(_mm512_castsi512_si256(i), table, 8);
    const __m512i v = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(i, 1), table, 8);
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i sign = SIGN ? _mm512_mask_set1_epi32(_mm512_set1_epi8(1), minus, -1)
                              : _mm512_maskz_set1_epi32(__mmask16(~minus), 0x02020202);
    a = _mm512_add_epi8(_mm512_permutex2var_epi32(u, even, v), sign);
    b = _mm512_add_epi8(_mm512_permutex2var_epi32(u, _mm512_add_epi32(even, _mm512_set1_epi32(1)), v), sign);
}

// A group is the columns that share a scale, 32 of IQ1_S and 16 of IQ1_M.
template <class Strip>
constexpr int GROUP = sizeof(Strip) == sizeof(StripS) ? 32 : 16;

struct Head {
    __m512i high, scale;  // the scale's integer, 2 c + 1
};
VNNI INLINE Head head(const StripS& s, int g) {
    const __m512i h = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s.high[g])));
    return {h, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(h, 11), _mm512_set1_epi32(14)), _mm512_set1_epi32(1))};
}
VNNI INLINE Head head(const StripM& s, int g) {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.scale[g / 2]));  // 12 of the 16 are its own
    alignas(64) static constexpr uint8_t AT[16] = {0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11};
    const __m512i first = wide(AT);
    const __m512i pair = _mm512_or_si512(_mm512_or_si512(first, _mm512_slli_epi32(_mm512_add_epi32(first, _mm512_set1_epi32(1)), 8)),
                                         _mm512_set1_epi32(int(0x80800000)));
    const __m512i shift = _mm512_add_epi32(_mm512_broadcast_i32x4(_mm_setr_epi32(0, 6, 4, 2)), _mm512_set1_epi32(3 * (g % 2)));
    const __m512i both = _mm512_srlv_epi32(_mm512_shuffle_epi8(_mm512_broadcast_i32x4(bytes), pair), shift);
    const __m512i c = _mm512_and_si512(both, _mm512_set1_epi32(7));
    return {wide(s.high[g]), _mm512_or_si512(_mm512_slli_epi32(c, 1), _mm512_set1_epi32(1))};
}

// Columns 8 e .. 8 e + 7 of group g.
template <bool SIGN>
VNNI INLINE void unpack(const StripS& s, int g, int e, __m512i h, __m512i& a, __m512i& b) {
    eight_columns<SIGN>(s.index[4 * g + e], _mm512_and_si512(_mm512_srli_epi32(h, 3 * e), _mm512_set1_epi32(7)),
                        _mm512_test_epi32_mask(h, _mm512_set1_epi32(0x8000)), a, b);
}
template <bool SIGN>
VNNI INLINE void unpack(const StripM& s, int g, int e, __m512i h, __m512i& a, __m512i& b) {
    eight_columns<SIGN>(s.index[2 * g + e], _mm512_and_si512(_mm512_srli_epi32(h, 4 * e), _mm512_set1_epi32(7)),
                        _mm512_test_epi32_mask(h, _mm512_set1_epi32(8 << 4 * e)), a, b);
}

template <class Strip>
VNNI INLINE __m512 eighth(const Strip& s) {
    return _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s.d))), _mm512_set1_ps(0.125f));
}

VNNI INLINE void put(float* y, int rows, __m512 v) { _mm512_mask_storeu_ps(y, __mmask16((1u << least(rows, ROWS)) - 1), v); }

// ---- A few tokens: S strips times M tokens

template <class Strip, int S, int M>
VNNI void few(const Strip* w, int rows, int k, const Activations& x, float* y, size_t ldy) {
    constexpr int G = GROUP<Strip>, PER32 = 32 / G;
    const int parts = k / 256;
    __m512 sum[S][M];
    UNROLL for (int s = 0; s < S; ++s) UNROLL for (int t = 0; t < M; ++t) sum[s][t] = _mm512_setzero_ps();
    for (int p = 0; p < parts; ++p) {
        __m512 part[S][M];
        UNROLL for (int s = 0; s < S; ++s) {
            _mm_prefetch(reinterpret_cast<const char*>(&w[s * parts + p + 1]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w[s * parts + p + 1]) + 64, _MM_HINT_T0);
            UNROLL for (int t = 0; t < M; ++t) part[s][t] = _mm512_setzero_ps();
        }
        for (int c = 0; c < 8; ++c) {  // 32 columns, which share a scale of the activations
            __m512i whole[S][M];
            UNROLL for (int s = 0; s < S; ++s) UNROLL for (int t = 0; t < M; ++t) whole[s][t] = _mm512_setzero_si512();
            UNROLL for (int h = 0; h < PER32; ++h) {
                const int g = c * PER32 + h, column = 256 * p + G * g;
                UNROLL for (int s = 0; s < S; ++s) {
                    const Strip& strip = w[s * parts + p];
                    const Head top = head(strip, g);
                    __m512i v[M];
                    UNROLL for (int t = 0; t < M; ++t) {
                        const int32_t* nine = x.sum9 + size_t(t) * (k / 16) + column / 16;
                        v[t] = _mm512_set1_epi32(-(G == 32 ? nine[0] + nine[1] : nine[0]));
                    }
                    UNROLL for (int e = 0; e < G / 8; ++e) {
                        __m512i a, b;
                        unpack<false>(strip, g, e, top.high, a, b);
                        UNROLL for (int t = 0; t < M; ++t) {
                            const int8_t* q = x.q + size_t(t) * k + column + 8 * e;
                            v[t] = _mm512_dpbusd_epi32(v[t], a, _mm512_broadcastd_epi32(_mm_loadu_si32(q)));
                            v[t] = _mm512_dpbusd_epi32(v[t], b, _mm512_broadcastd_epi32(_mm_loadu_si32(q + 4)));
                        }
                    }
                    UNROLL for (int t = 0; t < M; ++t) whole[s][t] = _mm512_add_epi32(whole[s][t], _mm512_mullo_epi32(top.scale, v[t]));
                }
            }
            UNROLL for (int s = 0; s < S; ++s)
                UNROLL for (int t = 0; t < M; ++t) {
                    const __m512 scale = _mm512_set1_ps(x.scale[size_t(t) * (k / 32) + 8 * p + c]);
                    part[s][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(whole[s][t]), scale, part[s][t]);
                }
        }
        UNROLL for (int s = 0; s < S; ++s) {
            const __m512 d = eighth(w[s * parts + p]);
            UNROLL for (int t = 0; t < M; ++t) sum[s][t] = _mm512_fmadd_ps(d, part[s][t], sum[s][t]);
        }
    }
    UNROLL for (int s = 0; s < S; ++s) UNROLL for (int t = 0; t < M; ++t) put(y + t * ldy + s * ROWS, rows - s * ROWS, sum[s][t]);
}

template <class Strip>
VNNI void all_few(const Strip* w, int n, int k, const Activations& x, int m, float* y, size_t ldy) {
    const int parts = k / 256;
    int r = 0;
    if (m == 1)
        for (; r + ROWS < n; r += 2 * ROWS, w += 2 * parts) few<Strip, 2, 1>(w, n - r, k, x, y + r, ldy);
    constexpr decltype(&few<Strip, 1, 1>) KERNEL[] = {few<Strip, 1, 1>, few<Strip, 1, 2>, few<Strip, 1, 3>, few<Strip, 1, 4>,
                                                     few<Strip, 1, 5>, few<Strip, 1, 6>, few<Strip, 1, 7>, few<Strip, 1, 8>};
    for (; r < n; r += ROWS, w += parts) KERNEL[m - 1](w, n - r, k, x, y + r, ldy);
}

// ---- More tokens: two strips times 32 tokens at a time on AMX tiles
//
// Tiles 0 to 3: products, tokens by rows, [token half][strip]. 4 and 5: tokens by the columns of a group. 6 and 7: the
// weights of the two strips, four columns by 16 rows.

struct alignas(64) TileConfig {
    uint8_t palette = 1, start = 0, unused[14] = {};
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

// m <= TILE_TOKENS tokens; the tiles are configured for its last 32 or fewer when m < 32, else for 32.
template <class Strip>
AMX void tiles(const Strip* w, int n, int k, const Activations& x, int m, float* y, size_t ldy) {
    constexpr int G = GROUP<Strip>;
    const int parts = k / 256;
    for (int r = 0; r < n; r += 2 * ROWS, w += 2 * parts) {
        const int strips = n - r > ROWS ? 2 : 1;
        // One float32 sum of all products would lose accuracy with many columns: a partial sum every 1024.
        alignas(64) float sum[2][TILE_TOKENS][ROWS], total[2][TILE_TOKENS][ROWS];
        for (int s = 0; s < 2; ++s) std::memset(sum[s], 0, m * sizeof sum[0][0]), std::memset(total[s], 0, m * sizeof sum[0][0]);
        for (int p = 0; p < parts; ++p) {
            __m512 d[2] = {eighth(w[p]), strips == 2 ? eighth(w[parts + p]) : _mm512_setzero_ps()};
            for (int g = 0; g < 256 / G; ++g) {
                alignas(64) int8_t code[2][G / 4][64];
                __m512 scale[2];
                for (int s = 0; s < strips; ++s) {
                    const Strip& strip = w[s * parts + p];
                    const Head top = head(strip, g);
                    UNROLL for (int e = 0; e < G / 8; ++e) {
                        __m512i a, b;
                        unpack<true>(strip, g, e, top.high, a, b);
                        _mm512_store_si512(code[s][2 * e], a), _mm512_store_si512(code[s][2 * e + 1], b);
                    }
                    scale[s] = _mm512_mul_ps(d[s], _mm512_cvtepi32_ps(top.scale));
                }
                _tile_loadd(6, code[0], 64);
                if (strips == 2) _tile_loadd(7, code[1], 64);
                const int column = 256 * p + G * g;
                for (int t = 0; t < m; t += 32) {
                    alignas(64) int32_t v[2][2][16][ROWS];
                    const int8_t* q = x.q + size_t(t) * k + column;
                    _tile_zero(0);
                    _tile_loadd(4, q, k);
                    _tile_dpbssd(0, 4, 6);
                    _tile_stored(0, v[0][0], 64);
                    if (strips == 2) {
                        _tile_zero(1);
                        _tile_dpbssd(1, 4, 7);
                        _tile_stored(1, v[0][1], 64);
                    }
                    if (m - t > 16) {
                        _tile_zero(2);
                        _tile_loadd(5, q + 16 * size_t(k), k);
                        _tile_dpbssd(2, 5, 6);
                        _tile_stored(2, v[1][0], 64);
                        if (strips == 2) {
                            _tile_zero(3);
                            _tile_dpbssd(3, 5, 7);
                            _tile_stored(3, v[1][1], 64);
                        }
                    }
                    for (int u = 0; u < least(32, m - t); ++u) {
                        const __m512 xs = _mm512_set1_ps(x.scale[size_t(t + u) * (k / 32) + column / 32]);
                        for (int s = 0; s < strips; ++s) {
                            float* to = sum[s][t + u];
                            const __m512 part = _mm512_cvtepi32_ps(_mm512_load_si512(v[u / 16][s][u % 16]));
                            _mm512_store_ps(to, _mm512_fmadd_ps(_mm512_mul_ps(scale[s], xs), part, _mm512_load_ps(to)));
                        }
                    }
                }
            }
            if (p % 4 == 3 || p == parts - 1)
                for (int s = 0; s < strips; ++s)
                    for (int t = 0; t < m; ++t) {
                        _mm512_store_ps(total[s][t], _mm512_add_ps(_mm512_load_ps(total[s][t]), _mm512_load_ps(sum[s][t])));
                        _mm512_store_ps(sum[s][t], _mm512_setzero_ps());
                    }
        }
        for (int s = 0; s < strips; ++s)
            for (int t = 0; t < m; ++t) put(y + t * ldy + r + s * ROWS, n - r - s * ROWS, _mm512_load_ps(total[s][t]));
    }
}

// ---- The rounding of mul_q8x1: 32 columns relative to the largest, halves to even

template <bool SUMS>
VNNI void round(const float* x, size_t count, int8_t* q, float* scale, int32_t* sum9) {
    for (size_t b = 0; b < count; ++b, x += 32, q += 32) {
        const __m512 v = _mm512_loadu_ps(x), u = _mm512_loadu_ps(x + 16);
        const float peak = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v), _mm512_abs_ps(u)));
        const __m512 inverse = _mm512_set1_ps(peak > 0 ? 127.f / peak : 0.f);
        const __m512i c = _mm512_cvtps_epi32(_mm512_mul_ps(v, inverse)), e = _mm512_cvtps_epi32(_mm512_mul_ps(u, inverse));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q), _mm512_cvtsepi32_epi8(c));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q + 16), _mm512_cvtsepi32_epi8(e));
        scale[b] = peak / 127.f;
        if (SUMS) sum9[2 * b] = 9 * _mm512_reduce_add_epi32(c), sum9[2 * b + 1] = 9 * _mm512_reduce_add_epi32(e);
    }
}

template <class Strip>
AMX void product(const Strip* w, int n, int k, const Activations& all, int m, float* y, size_t ldy, bool amx) {
    const auto from = [&](int t) {
        return Activations{all.q + size_t(t) * k, all.scale + size_t(t) * (k / 32), all.sum9 + size_t(t) * (k / 16)};
    };
    if (!amx) {
        for (int t = 0; t < m; t += VNNI_TOKENS) all_few(w, n, k, from(t), least(VNNI_TOKENS, m - t), y + t * ldy, ldy);
        return;
    }
    const int whole = m / 32 * 32, rest = m - whole;
    if (whole) {
        const TileConfig config(16, 16, GROUP<Strip>);
        _tile_loadconfig(&config);
        for (int t = 0; t < whole; t += TILE_TOKENS) tiles(w, n, k, from(t), least(TILE_TOKENS, whole - t), y + t * ldy, ldy);
    }
    if (rest) {
        const TileConfig config(least(16, rest), rest > 16 ? rest - 16 : 0, GROUP<Strip>);
        _tile_loadconfig(&config);
        tiles(w, n, k, from(whole), rest, y + whole * ldy, ldy);
    }
    _tile_release();
}

}  // namespace

size_t packed_bytes(Type type, int n, int k) { return size_t(n + ROWS - 1) / ROWS * ROWS * row_bytes(type, k); }

void pack(Type type, const uint8_t* W, int n, int k, uint8_t* packed) {
    if (type == IQ1_S) pack_all<StripS, block_bytes(IQ1_S)>(W, n, k, reinterpret_cast<StripS*>(packed));
    else pack_all<StripM, block_bytes(IQ1_M)>(W, n, k, reinterpret_cast<StripM*>(packed));
}

bool amx_available() {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d >> 24 & 1) || !(d >> 25 & 1)) return false;  // AMX-TILE, AMX-INT8
    return syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
}

size_t scratch_bytes(int k, int m) {
    const size_t q8x1 = aligned(size_t(m) * k) + aligned(size_t(m) * (k / 32) * 4) + aligned(size_t(m) * (k / 16) * 4);
    const size_t parts = size_t(k + 255) / 256, q8 = parts * least(m, 64) * 320, copy = parts * least(m, 32) * 1024;
    const size_t most = q8 > copy ? q8 : copy;
    return q8x1 > most ? q8x1 : most;
}

void mul_q8x1(Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx) {
    auto* q = static_cast<int8_t*>(scratch);
    auto* scale = reinterpret_cast<float*>(q + aligned(size_t(m) * k));
    auto* sum9 = reinterpret_cast<int32_t*>(scale + aligned(size_t(m) * (k / 32) * 4) / 4);
    amx = amx && m >= TILES_FROM;
    (amx ? round<false> : round<true>)(x, size_t(m) * (k / 32), q, scale, sum9);
    const Activations a{q, scale, sum9};
    if (type == IQ1_S) product(reinterpret_cast<const StripS*>(packed), n, k, a, m, y, ldy, amx);
    else product(reinterpret_cast<const StripM*>(packed), n, k, a, m, y, ldy, amx);
}

}  // namespace gguf_rows
