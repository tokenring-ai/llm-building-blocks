// See draft_head.h.
//
// A step of the Markov head is one pass over W2: 64 rows at a time are multiplied with the W1 rows of all sequences, the logits are
// added, and the largest of the 64 is looked for while they are still in the L1 cache. No logits are written back.
// Of several sequences AMX makes the products, both sides bfloat16: 16 rows of W2 are a tile as they lie in memory. A code of Q8_0,
// 8 bits, is a bfloat16 exactly; a tile's sums over a block of 32 columns are then multiplied by the rows' scales.
#include "draft_head.h"

#include <cmath>
#include <cpuid.h>
#include <cstring>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16")))
#define AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16,amx-tile,amx-bf16")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace draft_head {
namespace {

bool have_amx = false;

constexpr int ROWS = 64;        // at a time
constexpr int SEQUENCES = 16;   // that share a pass
constexpr int RANK = 1024;
constexpr int AMX_SEQUENCES = 5;  // from here on tiles

int least(int a, int b) { return a < b ? a : b; }
AVX512 INLINE __m512 widen(__m256i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)); }
AVX512 INLINE __mmask16 first_of(int n) { return n >= 16 ? __mmask16(0xffff) : __mmask16((1u << n) - 1); }

struct Best {
    float value = -INFINITY;
    int index = 0;
};
// The n numbers from l on, l[0] number `at`. Only a larger one replaces what there is, so the first of equal ones stays.
AVX512 INLINE void look(const float* l, int n, int at, Best& best) {
    const __m512 none = _mm512_set1_ps(-INFINITY);
    __m512 most[4] = {none, none, none, none};
    int j = 0;
    for (; j + 64 <= n; j += 64) UNROLL for (int i = 0; i < 4; ++i) most[i] = _mm512_max_ps(most[i], _mm512_loadu_ps(l + j + 16 * i));
    for (; j < n; j += 16) most[0] = _mm512_max_ps(most[0], _mm512_mask_loadu_ps(none, first_of(n - j), l + j));
    const float value = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(most[0], most[1]), _mm512_max_ps(most[2], most[3])));
    if (!(value > best.value)) return;
    best.value = value;
    for (j = 0;; j += 16) {
        const __mmask16 found = _mm512_mask_cmp_ps_mask(first_of(n - j), _mm512_maskz_loadu_ps(first_of(n - j), l + j), _mm512_set1_ps(value), _CMP_EQ_OQ);
        if (found) {
            best.index = at + j + __builtin_ctz(found);
            return;
        }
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

// `rows` rows from w on times M rows of W1 -> y[M][ROWS]. Both sides are bfloat16, whose products AVX-512 BF16 adds in pairs.
// Four rows at a time, the last ones may be the same row again.
template <int M>
AVX512 void product(const uint16_t* w, int rows, int r, const uint16_t* const* x, const float (*)[RANK], float (*y)[ROWS]) {
    for (int row = 0; row < rows; row += 4) {
        const uint16_t* q[4];
        UNROLL for (int i = 0; i < 4; ++i) q[i] = w + size_t(least(row + i, rows - 1)) * r;
        __m512 sum[M][4];
        UNROLL for (int s = 0; s < M; ++s)
            UNROLL for (int i = 0; i < 4; ++i) sum[s][i] = _mm512_setzero_ps();
        for (int j = 0; j < r; j += 32) {
            __m512bh a[4];
            UNROLL for (int i = 0; i < 4; ++i) {
                _mm_prefetch((const char*)(q[i] + j + 8 * size_t(r)), _MM_HINT_T0);
                a[i] = (__m512bh)_mm512_loadu_si512(q[i] + j);
            }
            UNROLL for (int s = 0; s < M; ++s) {
                const __m512bh b = (__m512bh)_mm512_loadu_si512(x[s] + j);
                UNROLL for (int i = 0; i < 4; ++i) sum[s][i] = _mm512_dpbf16_ps(sum[s][i], a[i], b);
            }
        }
        UNROLL for (int s = 0; s < M; ++s) _mm_storeu_ps(y[s] + row, sums(sum[s]));
    }
}
AVX512 INLINE float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
// Q8_0: blocks of a float16 scale and 32 signed bytes.
template <int M>
AVX512 void product(const uint8_t* w, int rows, int r, const uint16_t* const*, const float (*x)[RANK], float (*y)[ROWS]) {
    const size_t bytes = size_t(r) / 32 * 34;
    for (int row = 0; row < rows; ++row) {
        const uint8_t* q = w + row * bytes;
        __m512 sum[M][2];
        UNROLL for (int s = 0; s < M; ++s) sum[s][0] = sum[s][1] = _mm512_setzero_ps();
        for (int j = 0; j < r; j += 32, q += 34) {
            _mm_prefetch((const char*)(q + 1024), _MM_HINT_T0);
            const __m512 d = _mm512_set1_ps(half(q));
            UNROLL for (int i = 0; i < 2; ++i) {
                const __m512 a = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(q + 2 + 16 * i)))));
                UNROLL for (int s = 0; s < M; ++s) sum[s][i] = _mm512_fmadd_ps(a, _mm512_loadu_ps(x[s] + j + 16 * i), sum[s][i]);
            }
        }
        UNROLL for (int s = 0; s < M; ++s) y[s][row] = _mm512_reduce_add_ps(_mm512_add_ps(sum[s][0], sum[s][1]));
    }
}

// ---- AMX ----

struct alignas(64) TileConfig {
    uint8_t palette = 1, start_row = 0, zero[14] = {};
    uint16_t bytes[16] = {};
    uint8_t rows[16] = {};
};
// Tiles 0 to 3: sums of 16 rows by `now` sequences; 4, 5: weights; 6: the rows of W1.
AMX void configure(int now) {
    TileConfig c;
    for (int i = 0; i < 7; ++i) c.rows[i] = 16, c.bytes[i] = i == 4 || i == 5 ? 64 : now * 4;
    _tile_loadconfig(&c);
}

AMX void release() { _tile_release(); }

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

// Sums of 16 rows from `row` on, [16][16] by row and sequence, to y.
AVX512 INLINE void put(const float* sum, int now, int row, float (*y)[ROWS]) {
    __m512i v[16];
    UNROLL for (int i = 0; i < 16; ++i) v[i] = _mm512_load_si512(sum + 16 * i);
    transpose(v);
    for (int s = 0; s < now; ++s) _mm512_store_si512(y[s] + row, v[s]);
}

// `rows` rows from w on times `now` rows of W1, which are in x as [r / 32][16 pairs][16 sequences][2].
AMX void tiles(const uint16_t* w, int rows, int r, const uint16_t* x, int now, float (*y)[ROWS]) {
    alignas(64) uint16_t end[2 * 16 * RANK];
    alignas(64) float sum[2][256];
    for (int row = 0; row < rows; row += 32) {
        const uint16_t* q = w + size_t(row) * r;
        if (rows - row < 32) {  // the last rows, and the last one again
            for (int i = 0; i < 32; ++i) std::memcpy(end + i * r, q + size_t(least(i, rows - row - 1)) * r, size_t(r) * 2);
            q = end;
        } else {
            for (int i = 0; i < 32 * r; i += 32) _mm_prefetch((const char*)(q + 32 * r + i), _MM_HINT_T0);
        }
        _tile_zero(0);
        _tile_zero(1);
        for (int j = 0; j < r; j += 32) {
            _tile_loadd(6, x + 16 * j, 64);
            _tile_loadd(4, q + j, size_t(r) * 2);
            _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(5, q + 16 * size_t(r) + j, size_t(r) * 2);
            _tile_dpbf16ps(1, 5, 6);
        }
        _tile_stored(0, sum[0], 64);
        _tile_stored(1, sum[1], 64);
        put(sum[0], now, row, y);
        put(sum[1], now, row + 16, y);
    }
}
AMX void tiles(const uint8_t* w, int rows, int r, const uint16_t* x, int now, float (*y)[ROWS]) {
    const size_t bytes = size_t(r) / 32 * 34;
    alignas(64) uint16_t code[4][16][32];
    alignas(64) float block[4][256], sum[256];
    for (int row = 0; row < rows; row += 16) {
        std::memset(sum, 0, sizeof(sum));
        for (int j = 0; j < r / 32; j += 4) {
            const int some = least(4, r / 32 - j);
            for (int i = 0; i < 16; ++i) {
                const uint8_t* q = w + size_t(least(row + i, rows - 1)) * bytes + j * 34;
                _mm_prefetch((const char*)(q + 16 * bytes), _MM_HINT_T0);
                _mm_prefetch((const char*)(q + 16 * bytes + 64), _MM_HINT_T0);
                _mm_prefetch((const char*)(q + 16 * bytes + 128), _MM_HINT_T0);
                for (int b = 0; b < some; ++b) {
                    const __m512 low = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(q + 34 * b + 2))));
                    const __m512 high = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(q + 34 * b + 18))));
                    _mm512_store_si512(code[b][i], (__m512i)_mm512_cvtne2ps_pbh(high, low));
                }
            }
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
#define BLOCK(b)                                    \
    if (b < some) {                                 \
        _tile_loadd(4, code[b], 64);                \
        _tile_loadd(6, x + size_t(j + b) * 512, 64); \
        _tile_dpbf16ps(b, 4, 6);                    \
    }
            BLOCK(0)
            BLOCK(1)
            BLOCK(2)
            BLOCK(3)
#undef BLOCK
            _tile_stored(0, block[0], 64);
            _tile_stored(1, block[1], 64);
            _tile_stored(2, block[2], 64);
            _tile_stored(3, block[3], 64);
            for (int i = 0; i < 16; ++i) {
                const uint8_t* q = w + size_t(least(row + i, rows - 1)) * bytes + j * 34;
                __m512 s = _mm512_load_ps(sum + 16 * i);
                for (int b = 0; b < some; ++b) s = _mm512_fmadd_ps(_mm512_set1_ps(half(q + 34 * b)), _mm512_load_ps(block[b] + 16 * i), s);
                _mm512_store_ps(sum + 16 * i, s);
            }
        }
        put(sum, now, row, y);
    }
}

// Step i of `now` <= SEQUENCES sequences from s0 on.
template <class T>
AVX512 void step(const Head& h, const float* logits, int s0, int now, int steps, int i, const uint16_t* const* x, const float (*wide)[RANK], Best* best) {
    constexpr int M = sizeof(T) == 2 ? 5 : 4;
    const size_t bytes = sizeof(T) == 2 ? size_t(h.r) * 2 : size_t(h.r) / 32 * 34;
    const bool amx = have_amx && now >= AMX_SEQUENCES;
    alignas(64) uint16_t pairs[16 * RANK];
    if (amx) {
        configure(now);
        for (int j = 0; j < h.r; ++j)
            for (int s = 0; s < 16; ++s) pairs[j / 2 * 32 + 2 * s + j % 2] = s < now ? x[s][j] : 0;
    }
    for (int row = 0; row < h.v; row += ROWS) {
        const T* w = reinterpret_cast<const T*>(static_cast<const uint8_t*>(h.W2) + row * bytes);
        const int rows = least(ROWS, h.v - row);
        alignas(64) float y[SEQUENCES + 4][ROWS];
        if (amx) tiles(w, rows, h.r, pairs, now, y);
        for (int s = 0; s < now && !amx; s += M) {
            const int m = least(M, now - s);
            if (m == 5) product<5>(w, rows, h.r, x + s, wide + s, y + s);
            if (m == 4) product<4>(w, rows, h.r, x + s, wide + s, y + s);
            if (m == 3) product<3>(w, rows, h.r, x + s, wide + s, y + s);
            if (m == 2) product<2>(w, rows, h.r, x + s, wide + s, y + s);
            if (m == 1) product<1>(w, rows, h.r, x + s, wide + s, y + s);
        }
        for (int s = 0; s < now; ++s) {
            const float* l = logits + (size_t(s0 + s) * steps + i) * h.v + row;
            for (int j = 0; j < rows; j += 16) {
                const __m512 sum = _mm512_add_ps(_mm512_load_ps(y[s] + j), _mm512_maskz_loadu_ps(first_of(rows - j), l + j));
                _mm512_store_ps(y[s] + j, sum);
            }
            look(y[s], rows, row, best[s]);
        }
    }
    if (amx) release();
}

AVX512 float confidence_of(const Head& h, const float* hidden, const float* x) {
    __m512 sum[4];
    UNROLL for (int i = 0; i < 4; ++i) sum[i] = _mm512_setzero_ps();
    for (int j = 0; j < h.k; j += 16) {
        const __mmask16 some = first_of(h.k - j);
        sum[j / 16 % 4] = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(some, hidden + j), _mm512_maskz_loadu_ps(some, h.conf + j), sum[j / 16 % 4]);
    }
    for (int j = 0; j < h.r; j += 16) sum[j / 16 % 4] = _mm512_fmadd_ps(_mm512_loadu_ps(x + j), _mm512_loadu_ps(h.conf + h.k + j), sum[j / 16 % 4]);
    const float all = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sum[0], sum[1]), _mm512_add_ps(sum[2], sum[3])));
    return 1.f / (1.f + std::exp(-(all + h.conf_bias)));
}

}  // namespace

bool available() {
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512bf16"))
        return false;
    unsigned a, b, c, d;
    have_amx = __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d >> 22 & 1) && (d >> 24 & 1)  // AMX-BF16, AMX-TILE
               && syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
    return true;
}

AVX512 void markov(const Head& h, const float* logits, const float* hidden, const int* first, int b, int steps, int* token, float* logit, float* confidence) {
    for (int s0 = 0; s0 < b; s0 += SEQUENCES) {
        const int now = least(SEQUENCES, b - s0);
        for (int i = 0; i < steps; ++i) {
            const uint16_t* x[SEQUENCES];
            alignas(64) float wide[SEQUENCES][RANK];
            Best best[SEQUENCES];
            for (int s = 0; s < now; ++s) {
                const size_t at = size_t(s0 + s) * steps + i;
                x[s] = h.W1 + size_t(i ? token[at - 1] : first[s0 + s]) * h.r;
                for (int j = 0; j < h.r; j += 16) _mm512_store_ps(wide[s] + j, widen(_mm256_loadu_si256((const __m256i*)(x[s] + j))));
                if (h.conf) confidence[at] = confidence_of(h, hidden + at * h.k, wide[s]);
            }
            (h.format == BF16 ? step<uint16_t> : step<uint8_t>)(h, logits, s0, now, steps, i, x, wide, best);
            for (int s = 0; s < now; ++s) {
                const size_t at = size_t(s0 + s) * steps + i;
                token[at] = h.ids ? h.ids[best[s].index] : best[s].index;
                logit[at] = best[s].value;
            }
        }
    }
}

AVX512 void argmax(const float* logits, size_t ldl, int m, int v, const int* ids, int* token) {
    constexpr int AT_ONCE = 1024;  // numbers, still in the L1 cache when one of them is a new maximum
    for (int t = 0; t < m; ++t) {
        Best best;
        for (int j = 0; j < v; j += AT_ONCE) look(logits + t * ldl + j, least(AT_ONCE, v - j), j, best);
        token[t] = ids ? ids[best.index] : best.index;
    }
}

}  // namespace draft_head
