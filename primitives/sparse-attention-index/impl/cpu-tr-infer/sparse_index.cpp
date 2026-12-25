#include "sparse_index.h"

#include <algorithm>
#include <functional>
#include <immintrin.h>
#include <limits>

#define AVX512 __attribute__((target("avx512f,bmi2")))

namespace sparse_index_heads {
namespace {

constexpr int GROUP = 8;    // tokens scored together
constexpr int CHUNK = 480;  // keys they are scored against at a time: a multiple of KEYS that fits the L2 cache
constexpr int KEYS = 6, HEADS = 4;  // of a tile: 24 sums, and each key vector is loaded once for its four heads
constexpr int AHEAD = 12;  // keys between a load and its prefetch
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

inline int padded(int heads) { return (heads + HEADS - 1) / HEADS * HEADS; }
inline int stride(int dim) { return (dim + 15) / 16 * 16; }
inline size_t token_floats(int heads, int dim) { return (size_t(padded(heads)) * (stride(dim) + 1) + 15) / 16 * 16; }
inline float* aligned(float* p) { return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(p) + 63) & ~uintptr_t(63)); }

// One token's queries, each filled up to whole vectors and the heads to whole tiles with zeros. Then the weights, times the scale.
void lay_out(const float* q, const float* w, int heads, int dim, float scale, float* out) {
    const int all = padded(heads), step = stride(dim);
    for (int h = 0; h < all; ++h, out += step) {
        const int have = h < heads ? dim : 0;
        std::copy_n(q + (have ? size_t(h) * dim : 0), have, out);
        std::fill(out + have, out + step, 0.f);
    }
    for (int h = 0; h < all; ++h) out[h] = h < heads ? w[h] * scale : 0.f;
}

// The sums of the elements of four vectors.
AVX512 inline __m128 sums(__m512 a, __m512 b, __m512 c, __m512 d) {
    const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    const __m512 cd = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    const __m512 all = _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee));
    const __m512 half = _mm512_add_ps(all, _mm512_shuffle_f32x4(all, all, 0x4e));
    return _mm_add_ps(_mm512_castps512_ps128(half), _mm512_extractf32x4_ps(half, 1));
}

// R keys against four heads, one dot product each: out[r] += sum over the heads of w relu(q . key r).
template <int R>
AVX512 inline void tile(const float* q, const float* w, const float* keys, int dim, float* out) {
    const int step = stride(dim);
    __m512 acc[R][HEADS];  // every loop over it is unrolled: else GCC writes it to memory at each step
#pragma GCC unroll 8
    for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = _mm512_setzero_ps();
    for (int d = 0; d < dim; d += 16) {
        const __mmask16 in = dim - d >= 16 ? __mmask16(0xffff) : __mmask16((1u << (dim - d)) - 1);
        const __m512 q0 = _mm512_load_ps(q + d), q1 = _mm512_load_ps(q + step + d);
        const __m512 q2 = _mm512_load_ps(q + 2 * step + d), q3 = _mm512_load_ps(q + 3 * step + d);
#pragma GCC unroll 8
        for (int r = 0; r < R; ++r) {
            const float* at = keys + size_t(r) * dim + d;
            if (AHEAD) _mm_prefetch(reinterpret_cast<const char*>(at + size_t(AHEAD) * dim), _MM_HINT_T0);
            const __m512 key = _mm512_maskz_loadu_ps(in, at);
            acc[r][0] = _mm512_fmadd_ps(key, q0, acc[r][0]);
            acc[r][1] = _mm512_fmadd_ps(key, q1, acc[r][1]);
            acc[r][2] = _mm512_fmadd_ps(key, q2, acc[r][2]);
            acc[r][3] = _mm512_fmadd_ps(key, q3, acc[r][3]);
        }
    }
    const __m128 weights = _mm_loadu_ps(w);
#pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
        __m128 s = _mm_mul_ps(_mm_max_ps(sums(acc[r][0], acc[r][1], acc[r][2], acc[r][3]), _mm_setzero_ps()), weights);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        out[r] += _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
    }
}

// One token against n keys.
void score_keys(const float* token, const float* keys, int n, int heads, int dim, float* out) {
    const int all = padded(heads);
    const float* w = token + size_t(all) * stride(dim);
    std::fill(out, out + n, 0.f);
    int j = 0;
    for (; j + KEYS <= n; j += KEYS)
        for (int h = 0; h < all; h += HEADS) tile<KEYS>(token + size_t(h) * stride(dim), w + h, keys + size_t(j) * dim, dim, out + j);
    for (; j < n; ++j)
        for (int h = 0; h < all; h += HEADS) tile<1>(token + size_t(h) * stride(dim), w + h, keys + size_t(j) * dim, dim, out + j);
}

// Up to GROUP tokens. Those with at most `skip` positions are left out.
void score_group(const float* q, const float* w, const float* keys, const int32_t* visible, int m, int n, int heads,
                 int dim, float scale, int skip, float* scores, float* scratch) {
    float* laid = aligned(scratch);
    const size_t each = token_floats(heads, dim);
    int most = 0;
    for (int t = 0; t < m; ++t) {
        if (visible[t] <= skip) continue;
        most = std::max(most, visible[t]);
        lay_out(q + size_t(t) * heads * dim, w + size_t(t) * heads, heads, dim, scale, laid + t * each);
    }
    for (int j = 0; j < most; j += CHUNK)
        for (int t = 0; t < m; ++t)
            if (visible[t] > skip && visible[t] > j)
                score_keys(laid + t * each, keys + size_t(j) * dim, std::min(CHUNK, visible[t] - j), heads, dim,
                           scores + size_t(t) * n + j);
}

// The values of src that `cmp` keeps against the pivot, closed up at dst, which may be src. Returns how many.
template <int CMP>
AVX512 int keep(const float* src, int n, float pivot, float* dst) {
    const __m512 p = _mm512_set1_ps(pivot);
    int count = 0;
    for (int i = 0; i < n; i += 16) {
        const __mmask16 in = n - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (n - i)) - 1);
        const __m512 v = _mm512_maskz_loadu_ps(in, src + i);
        const __mmask16 k = _mm512_mask_cmp_ps_mask(in, v, p, CMP);
        // compressing to a register: to memory it is very slow on some CPUs
        _mm512_storeu_ps(dst + count, _mm512_maskz_compress_ps(k, v));
        count += __builtin_popcount(k);
    }
    return count;
}

// A value of a[0, n) that is near its `want`-th largest.
float guess(const float* a, int n, int want) {
    constexpr int S = 31;
    if (n <= S) {
        float s[S];
        std::copy(a, a + n, s);
        std::nth_element(s, s + want - 1, s + n, std::greater<float>());
        return s[want - 1];
    }
    float s[S];
    for (int i = 0; i < S; ++i) s[i] = a[size_t(i) * (n - 1) / (S - 1)];
    const int r = int(int64_t(want) * S / (n + 1));
    std::nth_element(s, s + r, s + S, std::greater<float>());
    return s[r];
}

// One token. a and b: n + 16 floats each.
AVX512 void select_one(const float* scores, int n, int k, int32_t* idx, float* a, float* b) {
    // Everything above `least` is chosen, and the first `equal` positions that have it.
    float least = NEG_INF;
    int equal = 0;
    int len = keep<_CMP_GT_OQ>(scores, n, NEG_INF, a);  // neither -infinity nor NaN
    if (len > k) {
        // Quickselect. The k-th best is the `want`-th largest of a[0, len).
        int want = k;
        for (int round = 0;; ++round) {
            if (round == 40) {  // an input made to defeat the guesses
                std::nth_element(a, a + want - 1, a + len, std::greater<float>());
                least = a[want - 1];
                equal = want - int(std::count_if(a, a + len, [&](float v) { return v > least; }));
                break;
            }
            const float pivot = guess(a, len, want);
            const int below = keep<_CMP_LT_OQ>(a, len, pivot, b);
            const int above = keep<_CMP_GT_OQ>(a, len, pivot, a);
            const int same = len - below - above;
            if (want <= above) {
                len = above;
            } else if (want <= above + same) {
                least = pivot;
                equal = want - above;
                break;
            } else {
                want -= above + same;
                len = below;
                std::swap(a, b);
            }
        }
    }
    const __m512 bound = _mm512_set1_ps(least);
    const __m512i step = _mm512_set1_epi32(16);
    __m512i at = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int count = 0;
    for (int i = 0; i < n; i += 16, at = _mm512_add_epi32(at, step)) {
        const __mmask16 in = n - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (n - i)) - 1);
        const __m512 v = _mm512_maskz_loadu_ps(in, scores + i);
        unsigned take = _mm512_mask_cmp_ps_mask(in, v, bound, _CMP_GT_OQ);
        if (equal) {
            // the lowest `equal` set bits
            const unsigned same = _pdep_u32((1u << std::min(equal, 16)) - 1, _mm512_mask_cmp_ps_mask(in, v, bound, _CMP_EQ_OQ));
            equal -= __builtin_popcount(same);
            take |= same;
        }
        const int c = __builtin_popcount(take);
        _mm512_mask_storeu_epi32(idx + count, __mmask16((1u << c) - 1), _mm512_maskz_compress_epi32(__mmask16(take), at));
        count += c;
    }
    std::fill(idx + count, idx + k, -1);
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("bmi2"); }

size_t score_scratch(int heads, int dim) { return GROUP * token_floats(heads, dim) + 16; }

void score(const float* q, const float* w, const float* keys, const int32_t* visible, int m, int n, int heads, int dim,
           float scale, float* scores, float* scratch) {
    for (int t = 0; t < m; t += GROUP)
        score_group(q + size_t(t) * heads * dim, w + size_t(t) * heads, keys, visible + t, std::min(GROUP, m - t), n, heads,
                    dim, scale, 0, scores + size_t(t) * n, scratch);
    for (int t = 0; t < m; ++t) std::fill(scores + size_t(t) * n + visible[t], scores + size_t(t + 1) * n, NEG_INF);
}

size_t select_scratch(int n) { return 2 * (size_t(n) + 16); }

void select(const float* scores, const int32_t* visible, int m, int n, int k, int32_t* idx, float* scratch) {
    for (int t = 0; t < m; ++t)
        select_one(scores + size_t(t) * n, visible[t], k, idx + size_t(t) * k, scratch, scratch + n + 16);
}

size_t index_scratch(int n, int heads, int dim) {
    return size_t(GROUP) * n + select_scratch(n) + score_scratch(heads, dim);
}

void index(const float* q, const float* w, const float* keys, const int32_t* visible, int m, int n, int heads, int dim,
           int k, float scale, int32_t* idx, float* scratch) {
    float* scores = scratch;
    float* pick = scores + size_t(GROUP) * n;
    float* laid = pick + select_scratch(n);
    for (int g = 0; g < m; g += GROUP) {
        const int c = std::min(GROUP, m - g);
        score_group(q + size_t(g) * heads * dim, w + size_t(g) * heads, keys, visible + g, c, n, heads, dim, scale, k,
                    scores, laid);
        for (int t = 0; t < c; ++t) {
            int32_t* out = idx + size_t(g + t) * k;
            if (visible[g + t] > k)
                select_one(scores + size_t(t) * n, visible[g + t], k, out, pick, pick + n + 16);
            else  // everything it sees
                for (int j = 0; j < k; ++j) out[j] = j < visible[g + t] ? j : -1;
        }
    }
}

}  // namespace sparse_index_heads
