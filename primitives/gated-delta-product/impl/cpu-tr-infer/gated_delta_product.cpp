// The Gated Delta Product recurrence with AVX-512F, token by token as the formulas are written.
// Formulas and shapes: ../../SPEC.md; interface: gated_delta_product.h.
#include "gated_delta_product.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"  // GCC 12 and 13, inside its own intrinsics
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
#include <immintrin.h>

#include <cmath>

#define AVX512 __attribute__((target("avx512f")))

namespace gated_delta_product_serial {
namespace {

// Subnormals to zero while this lives: a state that fades out would otherwise take a microcode assist
// at every operation.
class FlushSubnormals {
    unsigned saved = _mm_getcsr();

public:
    FlushSubnormals() { _mm_setcsr(saved | 0x8040); }
    ~FlushSubnormals() { _mm_setcsr(saved); }
};

inline __mmask16 tail(int n) { return n >= 16 ? 0xffff : (1u << n) - 1; }

AVX512 float sum_of_squares(const float* x, int n) {
    __m512 a = _mm512_setzero_ps(), b = a, c = a, d = a;
    int i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512 v0 = _mm512_loadu_ps(x + i), v1 = _mm512_loadu_ps(x + i + 16);
        const __m512 v2 = _mm512_loadu_ps(x + i + 32), v3 = _mm512_loadu_ps(x + i + 48);
        a = _mm512_fmadd_ps(v0, v0, a), b = _mm512_fmadd_ps(v1, v1, b);
        c = _mm512_fmadd_ps(v2, v2, c), d = _mm512_fmadd_ps(v3, v3, d);
    }
    for (; i < n; i += 16) {
        const __m512 v = _mm512_maskz_loadu_ps(tail(n - i), x + i);
        a = _mm512_fmadd_ps(v, v, a);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)));
}

// y = x * s
AVX512 void scale(const float* x, float* y, int n, float s) {
    const __m512 f = _mm512_set1_ps(s);
    for (int i = 0; i < n; i += 16) {
        const __mmask16 k = tail(n - i);
        _mm512_mask_storeu_ps(y + i, k, _mm512_mul_ps(_mm512_maskz_loadu_ps(k, x + i), f));
    }
}

// y += x * s
AVX512 inline void axpy(const float* x, float* y, int n, float s) {
    const __m512 f = _mm512_set1_ps(s);
    int i = 0;
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(_mm512_loadu_ps(x + i), f, _mm512_loadu_ps(y + i)));
    if (i < n) {
        const __mmask16 k = tail(n - i);
        _mm512_mask_storeu_ps(y + i, k, _mm512_fmadd_ps(_mm512_maskz_loadu_ps(k, x + i), f, _mm512_maskz_loadu_ps(k, y + i)));
    }
}

void normalise(const Args& a, const float* x, float* out) {
    scale(x, out, a.dk, a.l2norm ? 1.f / std::sqrt(sum_of_squares(x, a.dk) + a.eps) : 1.f);
}

// out = S^T x, for N vectors of columns, the last under the mask k; the sums stay in registers.
template <int N>
AVX512 void read_columns(const float* state, const float* x, float* out, int dk, int dv, __mmask16 k) {
    __m512 sum[N];
#pragma GCC unroll 4
    for (int n = 0; n < N; ++n) sum[n] = _mm512_setzero_ps();
    for (int i = 0; i < dk; ++i) {
        const float* row = state + size_t(i) * dv;
        const __m512 f = _mm512_set1_ps(x[i]);
#pragma GCC unroll 4
        for (int n = 0; n < N; ++n) sum[n] = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(n < N - 1 ? 0xffff : k, row + 16 * n), f, sum[n]);
    }
#pragma GCC unroll 4
    for (int n = 0; n < N; ++n) _mm512_mask_storeu_ps(out + 16 * n, n < N - 1 ? 0xffff : k, sum[n]);
}

void read(const float* state, const float* x, float* out, int dk, int dv) {
    for (int j = 0; j < dv; j += 64) {
        const int left = dv - j;
        if (left > 48) read_columns<4>(state + j, x, out + j, dk, dv, tail(left - 48));
        else if (left > 32) read_columns<3>(state + j, x, out + j, dk, dv, tail(left - 32));
        else if (left > 16) read_columns<2>(state + j, x, out + j, dk, dv, tail(left - 16));
        else read_columns<1>(state + j, x, out + j, dk, dv, tail(left));
    }
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

size_t scratch_floats(int nh, int dk, int dv) { return (size_t(nh) + 1) * dk + dv; }

void delta(const Args& a, int key0, int key1, float* scratch) {
    const FlushSubnormals flush;
    const int group = a.nv / a.nk, dk = a.dk, dv = a.dv;
    const float q_scale = 1.f / std::sqrt(float(dk));
    float *k = scratch, *q = k + size_t(a.nh) * dk, *delta = q + dk;
    for (int key = key0; key < key1; ++key)
        for (int t = 0; t < a.m; ++t) {
            const size_t token = size_t(t) * a.nk + key;
            for (int r = 0; r < a.nh; ++r) normalise(a, a.k + (token * a.nh + r) * dk, k + size_t(r) * dk);
            normalise(a, a.q + token * dk, q);
            scale(q, q, dk, q_scale);
            for (int h = 0; h < group; ++h) {
                const size_t head = a.periodic ? key + size_t(h) * a.nk : size_t(key) * group + h, gate = size_t(t) * a.nv + head;
                float* state = a.state + head * dk * dv;
                scale(state, state, dk * dv, std::exp(a.g[gate]));  // once a token
                for (int r = 0; r < a.nh; ++r) {
                    const float *kr = k + size_t(r) * dk, *v = a.v + (gate * a.nh + r) * dv;
                    const float beta = a.beta[gate * a.nh + r];
                    read(state, kr, delta, dk, dv);
                    for (int j = 0; j < dv; ++j) delta[j] = beta * (v[j] - delta[j]);
                    for (int i = 0; i < dk; ++i) axpy(delta, state + size_t(i) * dv, dv, kr[i]);
                }
                read(state, q, a.y + gate * dv, dk, dv);
            }
        }
}

}  // namespace gated_delta_product_serial
