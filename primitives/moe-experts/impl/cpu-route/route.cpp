// See route.h.
//
// `route` finds its picks without a branch on a score, which nobody can predict, and without a chain from pick to pick:
//
// - The experts are dealt to 32 lanes, and each lane's largest score + bias is kept while the scores are computed. The k-th of
//   these is no more than the k-th of all.
// - The experts that reach it are few, mostly less than 2 k; they are moved together.
// - Each of them has as its place the number of those that come before it.
//
// For more than 32 picks, or if more than 64 experts reach the bound (many equal ones), the picks come one after another.
// The softmax is ranked by its logits, and the sum over all experts left out, where neither a bias nor the weights need it.
#include "route.h"

#include <immintrin.h>
#include <limits>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE inline __attribute__((always_inline))

namespace moe_route_avx512 {

constexpr int LANES = 32, FEW = 64;

size_t scratch_floats(int n) { return 3 * ((size_t(n) + 15) / 16 * 16 + FEW); }

namespace {

AVX512 INLINE __m512 all(float v) { return _mm512_set1_ps(v); }

// Good to about one unit in the last place; 0 from -128 on.
AVX512 INLINE __m512 exp16(__m512 v) {
    v = _mm512_max_ps(_mm512_min_ps(v, all(128.f)), all(-128.f));
    const __m512 e = _mm512_roundscale_ps(_mm512_mul_ps(v, all(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(e, all(0.693145752f), v);  // ln 2 in two parts
    r = _mm512_fnmadd_ps(e, all(1.42860677e-6f), r);
    __m512 p = all(1.f / 5040);  // Taylor: |r| < 0.35
    p = _mm512_fmadd_ps(p, r, all(1.f / 720));
    p = _mm512_fmadd_ps(p, r, all(1.f / 120));
    p = _mm512_fmadd_ps(p, r, all(1.f / 24));
    p = _mm512_fmadd_ps(p, r, all(1.f / 6));
    p = _mm512_fmadd_ps(p, r, all(0.5f));
    p = _mm512_fmadd_ps(p, r, all(1.f));
    p = _mm512_fmadd_ps(p, r, all(1.f));
    return _mm512_scalef_ps(p, e);
}
AVX512 INLINE __m512 sigmoid(__m512 v) {
    return _mm512_div_ps(all(1.f), _mm512_add_ps(all(1.f), exp16(_mm512_sub_ps(_mm512_setzero_ps(), v))));
}
// sqrt(ln(1 + exp(v))). With h = exp(-|v| / 2) and t = h * h it is sqrt(v + ln(1 + t)) above 0 and h * sqrt(ln(1 + t) / t) below,
// where neither 1 + exp(v) can lose exp(v) nor exp(v) vanish before the score does.
// ln(1 + t) = 2 atanh(z), z = t / (2 + t) <= 1 / 3; atanh(z) / z is a polynomial in z^2 here, good to 6e-9.
AVX512 INLINE __m512 sqrt_softplus(__m512 v) {
    const __m512 h = exp16(_mm512_mul_ps(_mm512_abs_ps(v), all(-0.5f))), t = _mm512_mul_ps(h, h);
    const __m512 d = _mm512_div_ps(all(1.f), _mm512_add_ps(all(2.f), t)), z = _mm512_mul_ps(t, d), w = _mm512_mul_ps(z, z);
    __m512 p = _mm512_fmadd_ps(all(0.14005996f), w, all(0.14000902f));
    p = _mm512_fmadd_ps(p, w, all(0.20010763f));
    p = _mm512_fmadd_ps(p, w, all(0.3333321f));
    const __m512 ratio = _mm512_mul_ps(_mm512_add_ps(d, d), _mm512_fmadd_ps(p, w, all(1.f)));  // ln(1 + t) / t
    const __mmask16 above = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GT_OQ);
    const __m512 root = _mm512_sqrt_ps(_mm512_mask_fmadd_ps(ratio, above, t, v));  // above 0: ratio * t + v
    return _mm512_mask_mul_ps(root, _knot_mask16(above), root, h);
}

struct Softmax {  // of one token: its largest logit, and the sum of all exp(logit - most)
    float most = 0.f, sum = 1.f;
};
template <Score S>
AVX512 INLINE __m512 score16(__m512 v, const Softmax& of) {
    if (S == SOFTMAX) return _mm512_div_ps(exp16(_mm512_sub_ps(v, all(of.most))), all(of.sum));
    return S == SQRT_SOFTPLUS ? sqrt_softplus(v) : sigmoid(v);
}

AVX512 INLINE __m512d add16(__m512d sum, __m512 v) {
    sum = _mm512_add_pd(sum, _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
    return _mm512_add_pd(sum, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_shuffle_f32x4(v, v, 0xee))));
}

INLINE __mmask16 part(int left) { return left >= 16 ? __mmask16(0xffff) : __mmask16((1u << left) - 1); }

// order[place] = i for each of the first `count` (at most 64) of v: the largest first, of equal ones the first. All 64 are read.
AVX512 INLINE void sort_few(const float* v, int count, int32_t* order) {
    const uint64_t in = count == 64 ? ~uint64_t(0) : (uint64_t(1) << count) - 1;
    const __m512 a = _mm512_loadu_ps(v), b = _mm512_loadu_ps(v + 16), c = _mm512_loadu_ps(v + 32), d = _mm512_loadu_ps(v + 48);
    for (int i = 0; i < count; ++i) {
        const __m512 x = all(v[i]);
        uint64_t above = _cvtmask16_u32(_mm512_cmp_ps_mask(a, x, _CMP_GT_OQ)) | _cvtmask16_u32(_mm512_cmp_ps_mask(b, x, _CMP_GT_OQ)) << 16;
        uint64_t equal = _cvtmask16_u32(_mm512_cmp_ps_mask(a, x, _CMP_EQ_OQ)) | _cvtmask16_u32(_mm512_cmp_ps_mask(b, x, _CMP_EQ_OQ)) << 16;
        if (count > 32) {
            above |= uint64_t(_cvtmask16_u32(_mm512_cmp_ps_mask(c, x, _CMP_GT_OQ))) << 32 | uint64_t(_cvtmask16_u32(_mm512_cmp_ps_mask(d, x, _CMP_GT_OQ))) << 48;
            equal |= uint64_t(_cvtmask16_u32(_mm512_cmp_ps_mask(c, x, _CMP_EQ_OQ))) << 32 | uint64_t(_cvtmask16_u32(_mm512_cmp_ps_mask(d, x, _CMP_EQ_OQ))) << 48;
        }
        order[__builtin_popcountll((above & in) | (equal & ((uint64_t(1) << i) - 1)))] = i;
    }
}

// The k largest of choice [n], one after another; destroys them.
AVX512 void picks_in_turn(float* choice, int n, int k, int32_t* idx) {
    const __m512 lowest = all(-std::numeric_limits<float>::infinity());
    for (int j = 0; j < k; ++j) {
        __m512 top = lowest;
        for (int i = 0; i < n; i += 16) top = _mm512_max_ps(top, _mm512_loadu_ps(choice + i));
        top = all(_mm512_reduce_max_ps(top));
        for (int i = 0; i < n; i += 16) {
            const unsigned it = _cvtmask16_u32(_mm512_cmp_ps_mask(_mm512_loadu_ps(choice + i), top, _CMP_EQ_OQ));
            if (!it) continue;
            idx[j] = i + __builtin_ctz(it);
            choice[idx[j]] = -std::numeric_limits<float>::infinity();
            break;
        }
    }
}

// weight = the scores of the k logits in it, over their sum
template <Score S>
AVX512 INLINE void weigh(float* weight, const Softmax& of, int k, bool norm, float eps, float scale) {
    __m512d total = _mm512_setzero_pd();
    for (int j = 0; j < k; j += 16) {
        const __mmask16 in = part(k - j);
        const __m512 s = _mm512_maskz_mov_ps(in, score16<S>(_mm512_maskz_loadu_ps(in, weight + j), of));
        _mm512_mask_storeu_ps(weight + j, in, s);
        total = add16(total, s);
    }
    const __m512 over = all(norm ? float(_mm512_reduce_add_pd(total) + eps) : 1.f);
    for (int j = 0; j < k; j += 16) {
        const __mmask16 in = part(k - j);
        _mm512_mask_storeu_ps(weight + j, in, _mm512_mul_ps(_mm512_div_ps(_mm512_maskz_loadu_ps(in, weight + j), over), all(scale)));
    }
}

template <Score S>
AVX512 void route_rows(const float* logits, const float* bias, int m, int n, int k, bool norm, float eps, float scale, int32_t* idx,
                       float* weight, float* scratch) {
    const __m512 lowest = all(-std::numeric_limits<float>::infinity());
    const bool all_scores = S == SOFTMAX && (bias || !norm || !(eps * float(n) < 1e-9f));
    const bool by_logit = S == SIGMOID_LOGIT_BIAS || (S == SOFTMAX && !all_scores);
    const size_t room = scratch_floats(n) / 3;
    float *choice = scratch, *few = scratch + room;  // of every expert; of those that reach the bound, and which they are
    int32_t* which = reinterpret_cast<int32_t*>(scratch + 2 * room);
    Softmax of;
    for (int t = 0; t < m; ++t, logits += n, idx += k, weight += k) {
        if (all_scores) {
            __m512 most = lowest;
            __m512d sum = _mm512_setzero_pd();
            for (int i = 0; i < n; i += 16) most = _mm512_max_ps(most, _mm512_mask_loadu_ps(lowest, part(n - i), logits + i));
            of.most = _mm512_reduce_max_ps(most);
            for (int i = 0; i < n; i += 16)
                sum = add16(sum, exp16(_mm512_sub_ps(_mm512_mask_loadu_ps(lowest, part(n - i), logits + i), all(of.most))));
            of.sum = float(_mm512_reduce_add_pd(sum));
        }
        __m512 most[2] = {lowest, lowest};
        for (int i = 0; i < n; i += 16) {
            const __mmask16 in = part(n - i);
            const __m512 v = _mm512_mask_loadu_ps(lowest, in, logits + i);
            __m512 c = by_logit ? v : score16<S>(v, of);
            if (bias) c = _mm512_add_ps(c, _mm512_maskz_loadu_ps(in, bias + i));
            c = _mm512_mask_mov_ps(lowest, _mm512_cmp_ps_mask(v, lowest, _CMP_GT_OQ), c);  // the others are ruled out, not there, or no numbers
            _mm512_storeu_ps(choice + i, c);
            most[i / 16 % 2] = _mm512_max_ps(most[i / 16 % 2], c);
        }
        int count = FEW + 1;
        if (k <= LANES) {
            alignas(64) float lane[FEW];
            int32_t order[FEW];
            _mm512_store_ps(lane, most[0]), _mm512_store_ps(lane + 16, most[1]);
            _mm512_store_ps(lane + 32, lowest), _mm512_store_ps(lane + 48, lowest);
            sort_few(lane, LANES, order);
            const __m512 bound = all(lane[order[k - 1]]);
            __m512i e = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            count = 0;
            for (int i = 0; i < n; i += 16, e = _mm512_add_epi32(e, _mm512_set1_epi32(16))) {
                const __m512 c = _mm512_loadu_ps(choice + i);
                const __mmask16 in = _mm512_mask_cmp_ps_mask(_mm512_cmp_ps_mask(c, lowest, _CMP_GT_OQ), c, bound, _CMP_GE_OQ);
                _mm512_storeu_ps(few + count, _mm512_maskz_compress_ps(in, c));
                _mm512_storeu_si512(which + count, _mm512_maskz_compress_epi32(in, e));
                count += __builtin_popcount(_cvtmask16_u32(in));
            }
            if (count < k) count = FEW + 1;  // not even k that can be chosen: no use, but no reason to read past an end
            if (count <= FEW) {
                sort_few(few, count, order);
                for (int j = 0; j < k; ++j) idx[j] = which[order[j]];
            }
        }
        if (count > FEW) picks_in_turn(choice, n, k, idx);
        for (int j = 0; j < k; ++j) weight[j] = logits[idx[j]];
        if (S == SOFTMAX && !all_scores) of.most = weight[0];
        weigh<S>(weight, of, k, norm, eps, scale);
    }
}

template <Score S>
AVX512 int table_rows(const float* logits, const int32_t* table, int rows, const int32_t* tokens, int m, int n, int k, bool norm, float eps,
                      float scale, int32_t* idx, float* weight) {
    int refused = 0;
    for (int t = 0; t < m; ++t, logits += n, idx += k, weight += k) {
        if (tokens[t] < 0 || tokens[t] >= rows) {
            for (int j = 0; j < k; ++j) idx[j] = -1, weight[j] = 0.f;
            ++refused;
            continue;
        }
        const int32_t* row = table + size_t(tokens[t]) * k;
        for (int j = 0; j < k; ++j) idx[j] = row[j], weight[j] = logits[row[j]];
        weigh<S>(weight, Softmax(), k, norm, eps, scale);
    }
    return refused;
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void route(const float* logits, const float* bias, int m, int n, int k, Score score, bool norm, float eps, float scale, int32_t* idx,
           float* weight, float* scratch) {
    const auto run = score == SOFTMAX         ? route_rows<SOFTMAX>
                     : score == SIGMOID       ? route_rows<SIGMOID>
                     : score == SQRT_SOFTPLUS ? route_rows<SQRT_SOFTPLUS>
                                              : route_rows<SIGMOID_LOGIT_BIAS>;
    run(logits, bias, m, n, k, norm, eps, scale, idx, weight, scratch);
}

int route_table(const float* logits, const int32_t* table, int rows, const int32_t* tokens, int m, int n, int k, Score score, bool norm,
                float eps, float scale, int32_t* idx, float* weight) {
    const auto run = score == SIGMOID ? table_rows<SIGMOID> : table_rows<SQRT_SOFTPLUS>;
    return run(logits, table, rows, tokens, m, n, k, norm, eps, scale, idx, weight);
}

}  // namespace moe_route_avx512
