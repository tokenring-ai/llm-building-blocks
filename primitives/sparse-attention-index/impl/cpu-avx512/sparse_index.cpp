#include "sparse_index.h"

#include <algorithm>
#include <functional>
#include <immintrin.h>
#include <limits>

#define AVX512 __attribute__((target("avx512f,bmi2")))

namespace sparse_index_avx512 {
namespace {

constexpr int GROUP = 8;    // tokens scored together
constexpr int CHUNK = 480;  // keys they are scored against at a time: a multiple of every R below
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

inline int padded(int heads) { return (heads + 15) / 16 * 16; }
inline size_t token_floats(int heads, int dim) { return size_t(padded(heads)) * (dim + 1); }
inline float* aligned(float* p) { return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(p) + 63) & ~uintptr_t(63)); }

// One token's queries, turned so that a key value meets all heads at once: blocks of up to 64 heads,
// each [dim][heads of the block], heads filled up to 16 with zeros. Then the weights, times the scale.
void turn(const float* q, const float* w, int heads, int dim, float scale, float* out) {
    const int all = padded(heads);
    for (int h0 = 0; h0 < all; h0 += 64) {
        const int width = std::min(64, all - h0);
        for (int d = 0; d < dim; ++d)
            for (int h = h0; h < h0 + width; ++h) *out++ = h < heads ? q[size_t(h) * dim + d] : 0.f;
    }
    for (int h = 0; h < all; ++h) out[h] = h < heads ? w[h] * scale : 0.f;
}

// R keys against 16 Z heads: out[r] += sum over heads of w relu(q . key r).
template <int Z, int R>
AVX512 inline void tile(const float* q, const float* w, const float* keys, int dim, float* out) {
    __m512 acc[R][Z];
    for (int r = 0; r < R; ++r)
        for (int z = 0; z < Z; ++z) acc[r][z] = _mm512_setzero_ps();
    for (int d = 0; d < dim; ++d) {
        __m512 row[Z];
        for (int z = 0; z < Z; ++z) row[z] = _mm512_load_ps(q + size_t(d) * 16 * Z + 16 * z);
#pragma GCC unroll 16
        for (int r = 0; r < R; ++r) {
            const __m512 key = _mm512_set1_ps(keys[size_t(r) * dim + d]);
#pragma GCC unroll 4
            for (int z = 0; z < Z; ++z) acc[r][z] = _mm512_fmadd_ps(row[z], key, acc[r][z]);
        }
    }
    const __m512 zero = _mm512_setzero_ps();
    for (int r = 0; r < R; ++r) {
        __m512 sum = zero;
        for (int z = 0; z < Z; ++z)
            sum = _mm512_fmadd_ps(_mm512_max_ps(acc[r][z], zero), _mm512_load_ps(w + 16 * z), sum);
        out[r] += _mm512_reduce_add_ps(sum);
    }
}

template <int Z, int R>
AVX512 void tiles(const float* q, const float* w, const float* keys, int n, int dim, float* out) {
    int j = 0;
    for (; j + R <= n; j += R) tile<Z, R>(q, w, keys + size_t(j) * dim, dim, out + j);
    for (; j < n; ++j) tile<Z, 1>(q, w, keys + size_t(j) * dim, dim, out + j);
}

// One turned token against n keys.
void score_keys(const float* turned, const float* keys, int n, int heads, int dim, float* out) {
    const int all = padded(heads);
    const float* w = turned + size_t(all) * dim;
    std::fill(out, out + n, 0.f);
    for (int h0 = 0; h0 < all; h0 += 64) {
        const float* q = turned + size_t(h0) * dim;
        switch (std::min(64, all - h0) / 16) {  // R fills the 32 registers
            case 1: tiles<1, 16>(q, w + h0, keys, n, dim, out); break;
            case 2: tiles<2, 12>(q, w + h0, keys, n, dim, out); break;
            case 3: tiles<3, 8>(q, w + h0, keys, n, dim, out); break;
            default: tiles<4, 6>(q, w + h0, keys, n, dim, out);
        }
    }
}

// Up to GROUP tokens. Those with at most `skip` positions are left out.
void score_group(const float* q, const float* w, const float* keys, const int32_t* visible, int m, int n, int heads,
                 int dim, float scale, int skip, float* scores, float* scratch) {
    float* turned = aligned(scratch);
    const size_t each = token_floats(heads, dim);
    int most = 0;
    for (int t = 0; t < m; ++t) {
        if (visible[t] <= skip) continue;
        most = std::max(most, visible[t]);
        turn(q + size_t(t) * heads * dim, w + size_t(t) * heads, heads, dim, scale, turned + t * each);
    }
    for (int j = 0; j < most; j += CHUNK)
        for (int t = 0; t < m; ++t)
            if (visible[t] > skip && visible[t] > j)
                score_keys(turned + t * each, keys + size_t(j) * dim, std::min(CHUNK, visible[t] - j), heads, dim,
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
    float* turned = pick + select_scratch(n);
    for (int g = 0; g < m; g += GROUP) {
        const int c = std::min(GROUP, m - g);
        score_group(q + size_t(g) * heads * dim, w + size_t(g) * heads, keys, visible + g, c, n, heads, dim, scale, k,
                    scores, turned);
        for (int t = 0; t < c; ++t) {
            int32_t* out = idx + size_t(g + t) * k;
            if (visible[g + t] > k)
                select_one(scores + size_t(t) * n, visible[g + t], k, out, pick, pick + n + 16);
            else  // everything it sees
                for (int j = 0; j < k; ++j) out[j] = j < visible[g + t] ? j : -1;
        }
    }
}

}  // namespace sparse_index_avx512
