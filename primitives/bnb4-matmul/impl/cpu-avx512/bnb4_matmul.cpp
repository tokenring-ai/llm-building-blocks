// See bnb4_matmul.h. Two ways through the matrix:
//
// - a few tokens: row by row, the codes decoded into registers and multiplied with every token. A block's
//   products are summed first and then multiplied by its scale;
// - more: panels of 32 rows by 256 columns, decoded once into the scratch memory with the 32 rows
//   side by side, then multiplied with all tokens.
//
// The table has 16 entries: it is one register, and vpermps looks up 16 codes at once. It reads only the lowest four
// bits of each index, so nothing has to be masked.
#include "bnb4_matmul.h"

#include <cstring>
#include <immintrin.h>

// Compilers may fuse the product and the sum of two intrinsics into one rounding; `scales` has two.
#ifdef __clang__
#pragma clang fp contract(off)
#else
#pragma GCC optimize("fp-contract=off")
#endif

#define AVX512 __attribute__((target("avx512f")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace bnb4_matmul_avx512 {
namespace {

constexpr int ROWS = 32, COLS = 256;  // a panel
constexpr int DOT_TOKENS = 4;         // the most tokens a row is multiplied with at once
constexpr int PANEL_MIN = 5;          // tokens from which panels are faster
constexpr int TILE = 14;              // tokens of a panel product, two registers each

struct Panel {
    alignas(64) float w[COLS][ROWS];
};

int least(int a, int b) { return a < b ? a : b; }

// The code of column j in the lowest bits of lane j, from 8 bytes. The even column is a byte's high half.
AVX512 INLINE __m512i indices(const uint8_t* p) {
    int32_t a, b;
    std::memcpy(&a, p, 4);
    std::memcpy(&b, p + 4, 4);
    const __m512i both = _mm512_mask_set1_epi32(_mm512_set1_epi32(a), 0xff00, b);
    return _mm512_srlv_epi32(both, _mm512_setr_epi32(4, 0, 12, 8, 20, 16, 28, 24, 4, 0, 12, 8, 20, 16, 28, 24));
}

// ---- A few tokens: y[t] = row r . x[t] for T tokens ----

template <int T>
AVX512 void dot(const Matrix& w, int r, const float* x, float* y, size_t ldy) {
    const int k = w.k;
    const uint8_t* q = w.W + size_t(r) * (k / 2);
    const float* scale = w.absmax + size_t(r) * (k / w.block);
    const __m512 value = _mm512_loadu_ps(w.code);
    __m512 total[T];
    UNROLL for (int t = 0; t < T; ++t) total[t] = _mm512_setzero_ps();
    for (int j0 = 0; j0 < k; j0 += w.block) {
        __m512 sum[T][2];
        UNROLL for (int t = 0; t < T; ++t) sum[t][0] = sum[t][1] = _mm512_setzero_ps();
        for (int j = j0; j < j0 + w.block; j += 32) {
            _mm_prefetch(reinterpret_cast<const char*>(q + j / 2 + 1024), _MM_HINT_T0);
            UNROLL for (int h = 0; h < 2; ++h) {
                const __m512 v = _mm512_permutexvar_ps(indices(q + j / 2 + 8 * h), value);
                UNROLL for (int t = 0; t < T; ++t) sum[t][h] = _mm512_fmadd_ps(v, _mm512_loadu_ps(x + size_t(t) * k + j + 16 * h), sum[t][h]);
            }
        }
        const __m512 s = _mm512_set1_ps(scale[j0 / w.block]);
        UNROLL for (int t = 0; t < T; ++t) total[t] = _mm512_fmadd_ps(_mm512_add_ps(sum[t][0], sum[t][1]), s, total[t]);
    }
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(total[t]);
}

template <int T>
void dots(const Matrix& w, int r, const float* x, int m, float* y, size_t ldy) {
    int t = 0;
    for (; t + T <= m; t += T) dot<T>(w, r, x + size_t(t) * w.k, y + t * ldy, ldy);
    if constexpr (T > 1) {
        if (t < m) dots<T - 1>(w, r, x + size_t(t) * w.k, m - t, y + t * ldy, ldy);
    }
}

// ---- Panels ----

// 16 bytes of each of 16 rows -> four registers of four bytes a row: dword r is row r's.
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

// Rows r0 .. r0 + 31 (absent ones repeat the first) and `cols` columns from j0 on, a multiple of 32.
AVX512 void fill(const Matrix& w, int r0, int j0, int cols, Panel& p) {
    const __m512 value = _mm512_loadu_ps(w.code);
    for (int h = 0; h < ROWS; h += 16) {
        const uint8_t* rows[16];
        const float* scales[16];
        for (int i = 0; i < 16; ++i) {
            const size_t r = r0 + h + i < w.n ? r0 + h + i : r0;
            rows[i] = w.W + r * (w.k / 2) + j0 / 2;
            scales[i] = w.absmax + r * (w.k / w.block);
        }
        alignas(64) float s[16];
        for (int j = 0; j < cols; j += 32) {
            if (!j || (j0 + j) % w.block == 0)
                for (int i = 0; i < 16; ++i) s[i] = scales[i][(j0 + j) / w.block];
            for (int i = 0; i < 16; ++i) _mm_prefetch(reinterpret_cast<const char*>(rows[i] + j / 2 + 128), _MM_HINT_T0);
            const __m512 scale = _mm512_load_ps(s);
            __m512i v[4];
            transpose(rows, j / 2, v);
            UNROLL for (int i = 0; i < 4; ++i) {
                const auto store = [&](int c, __m512i q) __attribute__((always_inline, target("avx512f"))) {
                    _mm512_store_ps(p.w[j + 8 * i + c] + h, _mm512_mul_ps(_mm512_permutexvar_ps(q, value), scale));
                };
                store(0, _mm512_srli_epi32(v[i], 4)), store(1, v[i]);
                store(2, _mm512_srli_epi32(v[i], 12)), store(3, _mm512_srli_epi32(v[i], 8));
                store(4, _mm512_srli_epi32(v[i], 20)), store(5, _mm512_srli_epi32(v[i], 16));
                store(6, _mm512_srli_epi32(v[i], 28)), store(7, _mm512_srli_epi32(v[i], 24));
            }
        }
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
            fill(w, r0, j, cols, panel);
            tiles<TILE>(panel, cols, x + j, w.k, m, sums);
        }
        const uint32_t some = rows == ROWS ? ~0u : (1u << rows) - 1;
        for (int t = 0; t < m; ++t) {
            float* out = y + t * ldy + r0;
            _mm512_mask_storeu_ps(out, __mmask16(some), _mm512_load_ps(sums + size_t(t) * ROWS));
            if (some >> 16) _mm512_mask_storeu_ps(out + 16, __mmask16(some >> 16), _mm512_load_ps(sums + size_t(t) * ROWS + 16));
        }
    }
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

size_t scratch_bytes(int m) { return sizeof(Panel) + (m < PANEL_MIN ? 0 : size_t(m) * ROWS * 4); }

void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) {
    if (m >= PANEL_MIN) {
        panels(w, x, m, y, ldy, *static_cast<Panel*>(scratch), reinterpret_cast<float*>(static_cast<char*>(scratch) + sizeof(Panel)));
        return;
    }
    for (int r = 0; r < w.n; ++r) dots<DOT_TOKENS>(w, r, x, m, y + r, ldy);
}

AVX512 void decode(const Matrix& w, float* to) {
    const __m512 value = _mm512_loadu_ps(w.code);
    const uint8_t* q = w.W;
    const float* scale = w.absmax;
    for (size_t left = size_t(w.n) * (w.k / w.block); left; --left) {
        const __m512 s = _mm512_set1_ps(*scale++);
        for (int j = 0; j < w.block; j += 16, q += 8, to += 16) _mm512_storeu_ps(to, _mm512_mul_ps(_mm512_permutexvar_ps(indices(q), value), s));
    }
}

AVX512 void scales(const uint8_t* codes, const float* code2, const float* absmax2, float offset, int64_t first, int64_t count, int block2, float* absmax) {
    const __m512 add = _mm512_set1_ps(offset);
    for (int64_t i = 0; i < count;) {
        // up to the end of the second-level block
        const int64_t group = (first + i) / block2, left = (group + 1) * block2 - first, end = left < count ? left : count;
        const __m512 s = _mm512_set1_ps(absmax2[group]);
        for (; i < end; i += 16) {
            const __mmask16 some = end - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (end - i)) - 1);
            alignas(16) uint8_t last[16] = {};
            const uint8_t* at = codes + i;
            if (end - i < 16) std::memcpy(last, at, size_t(end - i)), at = last;
            const __m512 v = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)at)), code2, 4);
            _mm512_mask_storeu_ps(absmax + i, some, _mm512_add_ps(_mm512_mul_ps(v, s), add));
        }
        i = end;
    }
}

}  // namespace bnb4_matmul_avx512
