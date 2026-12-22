// See moe_experts.h. `experts` sorts the picks by expert and takes one expert at a time: its tokens
// are gathered, and go through the three matrices as a batch:
//
// - one token: row by row, straight from the blocks;
// - more: four rows by up to 1024 columns at a time are decoded to float32 and multiplied with six
//   tokens at a time.
//
// The block layouts are ggml's (MIT, see LICENSE).
#include "moe_experts.h"

#include <cstring>
#include <immintrin.h>
#include <limits>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace moe_experts_avx512 {
namespace {

constexpr int ROWS = 4, TOKENS = 6;  // a tile: 24 sums, a register each
constexpr int COLS = 1024;           // columns decoded at a time
constexpr int GROUP = 8 * TOKENS;    // tokens of one expert taken at a time
constexpr int AHEAD = 8192;          // bytes prefetched ahead of a single token's product

struct Scratch {
    int32_t* start;       // [n + 1]: where each expert's picks begin in `pick`
    int32_t* pick;        // [m k]: t k + j, sorted by expert
    float *x, *g, *u;     // a group's hidden states [GROUP][h]; gate x, then f, and up x [GROUP][ffn]
    float* d;             // down f [GROUP][h]
    float* rows;          // decoded weights [ROWS][COLS]
    size_t bytes;
};
Scratch carve(void* p, int m, int n, int k, int h, int ffn) {
    char *base = static_cast<char*>(p), *at = base;
    const auto take = [&](size_t bytes) {
        char* was = at;
        at += (bytes + 63) & ~size_t(63);
        return was;
    };
    const size_t group = size_t(m) * k < GROUP ? size_t(m) * k : GROUP;
    const auto floats = [&](size_t each) { return reinterpret_cast<float*>(take(group * each * 4)); };
    Scratch s;
    s.start = reinterpret_cast<int32_t*>(take((size_t(n) + 1) * 4));
    s.pick = reinterpret_cast<int32_t*>(take(size_t(m) * k * 4));
    s.x = floats(h), s.g = floats(ffn), s.u = floats(ffn), s.d = floats(h);
    s.rows = reinterpret_cast<float*>(take(ROWS * COLS * 4));
    s.bytes = size_t(at - base);
    return s;
}

// exp(v) to about one unit in the last place; 0 below -104, infinity above 89.
AVX512 INLINE __m512 exp16(__m512 v) {
    v = _mm512_max_ps(_mm512_min_ps(v, _mm512_set1_ps(128.f)), _mm512_set1_ps(-128.f));
    const __m512 e = _mm512_roundscale_ps(_mm512_mul_ps(v, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(e, _mm512_set1_ps(0.693145752f), v);  // ln 2 in two parts
    r = _mm512_fnmadd_ps(e, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.f / 5040);  // Taylor: |r| < 0.35
    const float c[] = {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f};
    UNROLL for (int i = 0; i < 7; ++i) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c[i]));
    return _mm512_scalef_ps(p, e);
}
AVX512 INLINE __m512 sigmoid(__m512 v) {
    const __m512 one = _mm512_set1_ps(1.f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), v))));
}

AVX512 INLINE float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// The eight 6-bit scales and minimums of a Q4_K block, a byte each: twelve bytes in, two times eight out.
INLINE void q4k_scales(const uint8_t* block, uint64_t& scale, uint64_t& minus) {
    uint32_t a, b, c;
    std::memcpy(&a, block + 4, 4);
    std::memcpy(&b, block + 8, 4);
    std::memcpy(&c, block + 12, 4);
    const auto join = [](uint32_t low, uint32_t high) { return uint64_t(high) << 32 | low; };
    scale = join(a & 0x3f3f3f3f, (c & 0x0f0f0f0f) | (a >> 2 & 0x30303030));
    minus = join(b & 0x3f3f3f3f, (c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030));
}

// ---- One token ----

// The scales of `count` Q8_0 blocks (at most 8) from `w` on, as float32.
AVX512 INLINE void q8_scales(const uint8_t* w, int count, float (&scale)[8]) {
    const __m256i at = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(34));
    // each with the two bytes behind it, which are the block's own
    const __m256i h = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), __mmask8((1u << count) - 1), at, w, 1);
    _mm256_store_ps(scale, _mm256_cvtph_ps(_mm256_cvtepi32_epi16(h)));
}
AVX512 INLINE __m512 codes16(const uint8_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)p))); }

// The scales and minimums of a Q4_K block's sub-blocks, for `table`.
struct SubBlocks {
    alignas(32) float scale[8], minus[8];
};
AVX512 INLINE void q4k_floats(const uint8_t* w, SubBlocks& s) {
    uint64_t sc, mn;
    q4k_scales(w, sc, mn);
    _mm256_store_ps(s.scale, _mm256_mul_ps(_mm256_set1_ps(half(w)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(sc))))));
    _mm256_store_ps(s.minus, _mm256_mul_ps(_mm256_set1_ps(half(w + 2)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(mn))))));
    // Keep them in memory: a broadcast from there costs a load, one from a register the shuffle port,
    // which is what limits these loops.
    __asm__ volatile("" : "+m"(s));
}
// A sub-block has only 16 different weights: they are a register, and its codes look them up.
AVX512 INLINE __m512 table(const SubBlocks& s, int i) {
    const __m512 code = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    return _mm512_fmsub_ps(code, _mm512_set1_ps(s.scale[i]), _mm512_set1_ps(s.minus[i]));
}
AVX512 INLINE __m512i nibbles(const uint8_t* p) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)); }

template <Type F>
INLINE void prefetch(const uint8_t* w) {
    for (int i = 0; i < (F == Q8_0 ? 272 : 144); i += 64) _mm_prefetch(reinterpret_cast<const char*>(w + i), _MM_HINT_T0);
}

// One row of weights times one token.
template <Type F>
AVX512 float dot(const uint8_t* w, int k, const float* x) {
    __m512 s[4];
    UNROLL for (int i = 0; i < 4; ++i) s[i] = _mm512_setzero_ps();
    if (F == Q8_0) {
        for (int j = 0; j < k; j += 256) {
            prefetch<F>(w + AHEAD);
            const int blocks = k - j < 256 ? (k - j) / 32 : 8;
            alignas(32) float d[8];
            q8_scales(w, blocks, d);
            for (int b = 0; b < blocks; ++b, w += 34, x += 32) {
                __m512 v = _mm512_mul_ps(codes16(w + 2), _mm512_loadu_ps(x));
                v = _mm512_fmadd_ps(codes16(w + 18), _mm512_loadu_ps(x + 16), v);
                s[b & 3] = _mm512_fmadd_ps(v, _mm512_set1_ps(d[b]), s[b & 3]);
            }
        }
    } else {
        for (int j = 0; j < k; j += 256, w += 144, x += 256) {
            prefetch<F>(w + AHEAD);
            SubBlocks sub;
            q4k_floats(w, sub);
            UNROLL for (int p = 0; p < 4; ++p) {
                const __m512 low = table(sub, 2 * p), high = table(sub, 2 * p + 1);
                UNROLL for (int h = 0; h < 2; ++h) {
                    const __m512i q = nibbles(w + 16 + 32 * p + 16 * h);  // permutexvar reads the low four bits
                    s[h] = _mm512_fmadd_ps(_mm512_permutexvar_ps(q, low), _mm512_loadu_ps(x + 64 * p + 16 * h), s[h]);
                    s[2 + h] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), high), _mm512_loadu_ps(x + 64 * p + 16 * h + 32), s[2 + h]);
                }
            }
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}

// ---- More tokens ----

// `cols` weights of one row from the block at `w` on, as float32.
template <Type F>
AVX512 INLINE void decode(const uint8_t* w, int cols, float* to) {
    if (F == Q8_0) {
        for (int j = 0; j < cols; j += 256) {
            const int blocks = cols - j < 256 ? (cols - j) / 32 : 8;
            alignas(32) float d[8];
            q8_scales(w, blocks, d);
            for (int b = 0; b < blocks; ++b, w += 34, to += 32) {
                const __m512 scale = _mm512_set1_ps(d[b]);
                _mm512_store_ps(to, _mm512_mul_ps(codes16(w + 2), scale));
                _mm512_store_ps(to + 16, _mm512_mul_ps(codes16(w + 18), scale));
            }
        }
    } else {
        for (int j = 0; j < cols; j += 256, w += 144, to += 256) {
            SubBlocks sub;
            q4k_floats(w, sub);
            UNROLL for (int p = 0; p < 4; ++p) {
                const __m512 low = table(sub, 2 * p), high = table(sub, 2 * p + 1);
                UNROLL for (int h = 0; h < 2; ++h) {
                    const __m512i q = nibbles(w + 16 + 32 * p + 16 * h);
                    _mm512_store_ps(to + 64 * p + 16 * h, _mm512_permutexvar_ps(q, low));
                    _mm512_store_ps(to + 64 * p + 16 * h + 32, _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), high));
                }
            }
        }
    }
}

// The sums of four registers.
AVX512 INLINE __m128 sums(__m512 a, __m512 b, __m512 c, __m512 d) {
    const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    const __m512 cd = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    const __m512 all = _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee));
    const __m256 two = _mm256_add_ps(_mm512_castps512_ps256(all), _mm512_extractf32x8_ps(all, 1));
    return _mm_add_ps(_mm256_castps256_ps128(two), _mm256_extractf128_ps(two, 1));
}

// y[t][0..3] += four decoded rows times x[t], for T tokens.
template <int T>
AVX512 void tile(const float* w, int cols, const float* x, size_t ldx, float* y, size_t ldy) {
    __m512 s[T][ROWS];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int r = 0; r < ROWS; ++r) s[t][r] = _mm512_setzero_ps();
    for (int j = 0; j < cols; j += 16) {
        __m512 a[ROWS];
        UNROLL for (int r = 0; r < ROWS; ++r) a[r] = _mm512_load_ps(w + r * COLS + j);
        UNROLL for (int t = 0; t < T; ++t) {
            const __m512 v = _mm512_loadu_ps(x + t * ldx + j);
            UNROLL for (int r = 0; r < ROWS; ++r) s[t][r] = _mm512_fmadd_ps(a[r], v, s[t][r]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t)
        _mm_storeu_ps(y + t * ldy, _mm_add_ps(_mm_loadu_ps(y + t * ldy), sums(s[t][0], s[t][1], s[t][2], s[t][3])));
}
template <int T = TOKENS>
void tiles(const float* w, int cols, const float* x, size_t ldx, int m, float* y, size_t ldy) {
    for (; m >= T; m -= T, x += T * ldx, y += T * ldy) tile<T>(w, cols, x, ldx, y, ldy);
    if constexpr (T > 1) {
        if (m) tiles<T - 1>(w, cols, x, ldx, m, y, ldy);
    }
}

// y [m][n] = x [m][k] times one matrix. n is a multiple of ROWS, as h and ffn are. The tokens (at most
// GROUP) stay in the second-level cache, the decoded weights and the tokens of a tile in the first.
template <Type F>
AVX512 void mul(const uint8_t* W, int n, int k, const float* x, int m, float* y, float* rows) {
    const size_t stride = row_bytes(F, k);
    if (m == 1) {
        for (int r = 0; r < n; ++r) y[r] = dot<F>(W + r * stride, k, x);
        return;
    }
    std::memset(y, 0, size_t(m) * n * 4);
    for (int r = 0; r < n; r += ROWS)
        for (int j = 0; j < k; j += COLS) {
            const int cols = k - j < COLS ? k - j : COLS;
            const uint8_t* w = W + r * stride + row_bytes(F, j);
            for (int i = 0; i < ROWS; ++i) {
                for (size_t b = 0; b < row_bytes(F, cols); b += 64) _mm_prefetch(reinterpret_cast<const char*>(w + (ROWS + i) * stride + b), _MM_HINT_T0);
                decode<F>(w + i * stride, cols, rows + i * COLS);
            }
            tiles(rows, cols, x + j, k, m, y + r, n);
        }
}

// g = silu(g) * u
AVX512 void gated(float* g, const float* u, size_t count) {
    for (size_t i = 0; i < count; i += 16) {  // both are padded to whole registers
        const __m512 v = _mm512_load_ps(g + i);
        _mm512_store_ps(g + i, _mm512_mul_ps(_mm512_mul_ps(v, sigmoid(v)), _mm512_load_ps(u + i)));
    }
}

// y += w * d
AVX512 void add(float* y, float w, const float* d, int h) {
    const __m512 a = _mm512_set1_ps(w);
    for (int i = 0; i < h; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(a, _mm512_loadu_ps(d + i), _mm512_loadu_ps(y + i)));
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
}

AVX512 void route(const float* logits, const float* bias, int m, int n, int k, Score score, bool norm, float eps, float scale,
                  int32_t* idx, float* weight, float* scratch) {
    const float none = -std::numeric_limits<float>::infinity();
    const int whole = (n + 15) & ~15;
    float *s = scratch, *choice = scratch + whole;  // scores, and scores with the bias
    const auto part = [n](int i) { return n - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (n - i)) - 1); };
    const __m512 lowest = _mm512_set1_ps(none);
    for (int t = 0; t < m; ++t, logits += n, idx += k, weight += k) {
        __m512 most = lowest;
        if (score == SOFTMAX)
            for (int i = 0; i < n; i += 16) most = _mm512_max_ps(most, _mm512_mask_loadu_ps(lowest, part(i), logits + i));
        most = _mm512_set1_ps(_mm512_reduce_max_ps(most));
        __m512 sum = _mm512_setzero_ps();
        for (int i = 0; i < n; i += 16) {
            const __m512 v = _mm512_mask_loadu_ps(lowest, part(i), logits + i);
            const __m512 e = score == SOFTMAX ? exp16(_mm512_sub_ps(v, most)) : sigmoid(v);
            sum = _mm512_mask_add_ps(sum, part(i), sum, e);
            _mm512_store_ps(s + i, e);
        }
        const __m512 over = _mm512_set1_ps(score == SOFTMAX ? 1.f / _mm512_reduce_add_ps(sum) : 1.f);
        for (int i = 0; i < n; i += 16) {
            const __m512 v = _mm512_mask_loadu_ps(lowest, part(i), logits + i), e = _mm512_mul_ps(_mm512_load_ps(s + i), over);
            _mm512_store_ps(s + i, e);
            const __m512 with = bias ? _mm512_add_ps(e, _mm512_maskz_loadu_ps(part(i), bias + i)) : e;
            _mm512_store_ps(choice + i, _mm512_mask_mov_ps(with, _mm512_cmp_ps_mask(v, lowest, _CMP_EQ_OQ), lowest));
        }
        double total = 0;
        for (int j = 0; j < k; ++j) {
            // the first of the largest: each lane keeps its first, then the lowest index of the lanes that tie
            __m512 best = _mm512_load_ps(choice);
            __m512i at = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), here = at;
            for (int i = 16; i < n; i += 16) {
                here = _mm512_add_epi32(here, _mm512_set1_epi32(16));
                const __m512 v = _mm512_load_ps(choice + i);
                const __mmask16 more = _mm512_cmp_ps_mask(v, best, _CMP_GT_OQ);
                best = _mm512_mask_mov_ps(best, more, v);
                at = _mm512_mask_mov_epi32(at, more, here);
            }
            const __mmask16 top = _mm512_cmp_ps_mask(best, _mm512_set1_ps(_mm512_reduce_max_ps(best)), _CMP_EQ_OQ);
            idx[j] = _mm512_mask_reduce_min_epi32(top, at);
            weight[j] = s[idx[j]];
            choice[idx[j]] = none;
            total += weight[j];
        }
        const float sum_k = float(total + eps);
        for (int j = 0; j < k; ++j) weight[j] = (norm ? weight[j] / sum_k : weight[j]) * scale;
    }
}

size_t scratch_bytes(int m, int n, int k, int h, int ffn) { return carve(nullptr, m, n, k, h, ffn).bytes; }

void experts(Type type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
             const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch) {
    const Scratch s = carve(scratch, m, n, k, h, ffn);
    const size_t in = size_t(ffn) * row_bytes(type, h), out = size_t(h) * row_bytes(type, ffn);
    const auto product = type == Q8_0 ? mul<Q8_0> : mul<Q4_K>;
    std::memset(y, 0, size_t(m) * h * 4);

    // Sort the picks by expert, keeping their order.
    const size_t picks = size_t(m) * k;
    std::memset(s.start, 0, (size_t(n) + 1) * 4);
    for (size_t p = 0; p < picks; ++p)
        if (idx[p] >= 0 && idx[p] < n) ++s.start[idx[p] + 1];
    for (int e = 0; e < n; ++e) s.start[e + 1] += s.start[e];
    for (size_t p = 0; p < picks; ++p)
        if (idx[p] >= 0 && idx[p] < n) s.pick[s.start[idx[p]]++] = int32_t(p);
    // start[e] is now where expert e ends

    for (int e = 0, at = 0; e < n; ++e)
        while (at < s.start[e]) {
            const int left = s.start[e] - at, c = left < GROUP ? left : GROUP;
            const int32_t* pick = s.pick + at;
            for (int i = 0; i < c; ++i) std::memcpy(s.x + size_t(i) * h, x + size_t(pick[i] / k) * h, size_t(h) * 4);
            product(gate + e * in, ffn, h, s.x, c, s.g, s.rows);
            product(up + e * in, ffn, h, s.x, c, s.u, s.rows);
            gated(s.g, s.u, size_t(c) * ffn);
            product(down + e * out, h, ffn, s.g, c, s.d, s.rows);
            for (int i = 0; i < c; ++i) add(y + size_t(pick[i] / k) * h, weight[pick[i]], s.d + size_t(i) * h, h);
            at += c;
        }
}

}  // namespace moe_experts_avx512
