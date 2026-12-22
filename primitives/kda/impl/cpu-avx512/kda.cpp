// The state (64 KB for 128 x 128) is larger than an L1 cache, so the point is to walk it as few
// times as possible. The recurrence as written walks it twice a token, storing it both times. Here
// up to four tokens share one reading walk and one writing walk.
//
// Unrolled over tokens 0..B-1 of a block that starts from the state S, with D(a, b) the product of
// the decays of tokens a..b:
//
//   S^T k as token j sees it = S^T (D(0, j) k_j) + sum over l < j of delta_l (k_l . D(l+1, j) k_j)
//   y_j                      = S^T (D(0, j) q_j) + sum over l <= j of delta_l (k_l . D(l+1, j) q_j)
//   the state after them     = D(0, B-1) S       + sum over l of (D(l+1, B-1) k_l) delta_l^T
//
// Only products of decays appear, never quotients, so nothing can overflow.
#include "kda.h"

#include <cmath>
#include <immintrin.h>
#include <initializer_list>

#define AVX512 __attribute__((target("avx512f")))

namespace kda_avx512 {
namespace {

AVX512 inline __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : __mmask16((1u << n) - 1); }

// e^x to about one unit in the last place: x = n ln 2 + r, and the series of e^r to r^7 / 7!.
AVX512 inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(128.f)), _mm512_set1_ps(-128.f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x);  // ln 2 in two parts, the first with few bits
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f), r);
    __m512 p = _mm512_set1_ps(1.f / 5040.f);
    for (float c : {1.f / 720.f, 1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}

AVX512 inline float dot(const float* a, const float* b, int n) {  // n a multiple of 16
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) s = _mm512_fmadd_ps(_mm512_load_ps(a + i), _mm512_load_ps(b + i), s);
    return _mm512_reduce_add_ps(s);
}

// x / sqrt(sum of squares + eps) * scale, padded with zeros
AVX512 inline void normalise(const float* x, int n, float eps, float scale, float* out) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        const __m512 v = _mm512_maskz_loadu_ps(first(n - i), x + i);
        _mm512_store_ps(out + i, v);
        s = _mm512_fmadd_ps(v, v, s);
    }
    const __m512 f = _mm512_set1_ps(scale / std::sqrt(_mm512_reduce_add_ps(s) + eps));
    for (int i = 0; i < n; i += 16) _mm512_store_ps(out + i, _mm512_mul_ps(_mm512_load_ps(out + i), f));
}

// What a block of B tokens needs from its keys, queries and decays.
template <int B>
struct Block {
    alignas(64) float key[B][MAX_DK];    // D(0, j) k_j
    alignas(64) float query[B][MAX_DK];  // D(0, j) q_j
    alignas(64) float write[B][MAX_DK];  // D(l+1, B-1) k_l
    alignas(64) float decay[MAX_DK];     // D(0, B-1)
    float kk[B][B], kq[B][B];            // k_l . D(l+1, j) k_j and k_l . D(l+1, j) q_j, as [l][j]
};

template <int B>
AVX512 void prepare(Block<B>& b, const float* q, const float* k, const float* g, int dk, size_t ldk, float eps) {
    const int n = (dk + 15) & ~15;
    const float scale = 1.f / std::sqrt(float(dk));
    alignas(64) float kn[MAX_DK], qn[MAX_DK];
    for (int i = 0; i < n; i += 16) _mm512_store_ps(b.decay + i, _mm512_set1_ps(1.f));
    for (int j = 0; j < B; ++j) {
        normalise(k + j * ldk, dk, eps, 1.f, kn);
        normalise(q + j * ldk, dk, eps, scale, qn);
        for (int i = 0; i < n; i += 16) {
            const __m512 d = exp512(_mm512_maskz_loadu_ps(first(dk - i), g + j * ldk + i));
            const __m512 all = _mm512_mul_ps(_mm512_load_ps(b.decay + i), d);
            _mm512_store_ps(b.decay + i, all);
            _mm512_store_ps(b.key[j] + i, _mm512_mul_ps(all, _mm512_load_ps(kn + i)));
            _mm512_store_ps(b.query[j] + i, _mm512_mul_ps(all, _mm512_load_ps(qn + i)));
            for (int l = 0; l < j; ++l) _mm512_store_ps(b.write[l] + i, _mm512_mul_ps(_mm512_load_ps(b.write[l] + i), d));
            _mm512_store_ps(b.write[j] + i, _mm512_load_ps(kn + i));
        }
        for (int l = 0; l <= j; ++l) {
            b.kk[l][j] = dot(b.write[l], kn, n);
            b.kq[l][j] = dot(b.write[l], qn, n);
        }
    }
}

// Columns of 16 * V value channels, the last vector under `mask`. All sums stay in registers.
template <int B, int V>
AVX512 inline void columns(const Block<B>& b, float* state, const float* v, const float* beta, float* y, int dk, int dv,
                           size_t ldv, size_t ldb, __mmask16 mask) {
    const auto mask_of = [&](int c) { return c == V - 1 ? mask : __mmask16(0xffff); };
    __m512 key[B][V], query[B][V], delta[B][V];
    for (int j = 0; j < B; ++j)
        for (int c = 0; c < V; ++c) key[j][c] = query[j][c] = _mm512_setzero_ps();
    for (int i = 0; i < dk; ++i) {
        const float* row = state + size_t(i) * dv;
        __m512 s[V];
#pragma GCC unroll 8
        for (int c = 0; c < V; ++c) s[c] = _mm512_maskz_loadu_ps(mask_of(c), row + 16 * c);
#pragma GCC unroll 4
        for (int j = 0; j < B; ++j) {
            const __m512 kj = _mm512_set1_ps(b.key[j][i]), qj = _mm512_set1_ps(b.query[j][i]);
#pragma GCC unroll 8
            for (int c = 0; c < V; ++c) {
                key[j][c] = _mm512_fmadd_ps(s[c], kj, key[j][c]);
                query[j][c] = _mm512_fmadd_ps(s[c], qj, query[j][c]);
            }
        }
    }
    for (int j = 0; j < B; ++j)
        for (int c = 0; c < V; ++c) {
            __m512 seen = key[j][c], out = query[j][c];
            for (int l = 0; l < j; ++l) {
                seen = _mm512_fmadd_ps(delta[l][c], _mm512_set1_ps(b.kk[l][j]), seen);
                out = _mm512_fmadd_ps(delta[l][c], _mm512_set1_ps(b.kq[l][j]), out);
            }
            const __m512 value = _mm512_maskz_loadu_ps(mask_of(c), v + j * ldv + 16 * c);
            delta[j][c] = _mm512_mul_ps(_mm512_sub_ps(value, seen), _mm512_set1_ps(beta[j * ldb]));
            out = _mm512_fmadd_ps(delta[j][c], _mm512_set1_ps(b.kq[j][j]), out);
            _mm512_mask_storeu_ps(y + j * ldv + 16 * c, mask_of(c), out);
        }
    for (int i = 0; i < dk; ++i) {
        float* row = state + size_t(i) * dv;
        const __m512 d = _mm512_set1_ps(b.decay[i]);
        __m512 s[V];
#pragma GCC unroll 8
        for (int c = 0; c < V; ++c) s[c] = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask_of(c), row + 16 * c), d);
#pragma GCC unroll 4
        for (int l = 0; l < B; ++l) {
            const __m512 w = _mm512_set1_ps(b.write[l][i]);
#pragma GCC unroll 8
            for (int c = 0; c < V; ++c) s[c] = _mm512_fmadd_ps(delta[l][c], w, s[c]);
        }
#pragma GCC unroll 8
        for (int c = 0; c < V; ++c) _mm512_mask_storeu_ps(row + 16 * c, mask_of(c), s[c]);
    }
}

template <int B>
AVX512 __attribute__((noinline)) void block(float* state, const float* q, const float* k, const float* v, const float* g,
                                            const float* beta, float* y, int dk, int dv, size_t ldk, size_t ldv,
                                            size_t ldb, float eps) {
    Block<B> b;
    prepare(b, q, k, g, dk, ldk, eps);
    constexpr int V = 8 / B;  // 2 B V sums: 16 of the 32 registers
    int c = 0;
    for (; c + 16 * V <= dv; c += 16 * V) columns<B, V>(b, state + c, v + c, beta, y + c, dk, dv, ldv, ldb, 0xffff);
    for (; c < dv; c += 16) columns<B, 1>(b, state + c, v + c, beta, y + c, dk, dv, ldv, ldb, first(dv - c));
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void scan(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta, float* y,
          int m, int dk, int dv, size_t ldk, size_t ldv, size_t ldb, float qk_eps) {
    // A channel that decays fast and is not written falls into the subnormals, which are very slow.
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);  // flush to zero, denormals are zero
    int t = 0;
    const auto run = [&](auto* f, int n) {
        f(state, q + t * ldk, k + t * ldk, v + t * ldv, g + t * ldk, beta + t * ldb, y + t * ldv, dk, dv, ldk, ldv, ldb, qk_eps);
        t += n;
    };
    while (m - t >= 4) run(block<4>, 4);
    if (m - t >= 2) run(block<2>, 2);
    if (m - t >= 1) run(block<1>, 1);
    _mm_setcsr(csr);
}

}  // namespace kda_avx512
