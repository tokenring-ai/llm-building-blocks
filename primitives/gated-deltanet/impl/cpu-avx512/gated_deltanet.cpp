// The Gated DeltaNet recurrence with AVX-512F. Formulas and shapes: ../../SPEC.md; interface:
// gated_deltanet.h.
//
// Tokens are taken in blocks of C = 16 (the last block is what is left, so a single token is a block
// of 1). With D(i, j) = exp(g[j + 1] + .. + g[i]) and D(i) = exp(g[0] + .. + g[i]), a block that
// starts from the state S is
//
//   (I + A) U = beta (V - D(i) K S)     A(i, j) = beta[i] D(i, j) k[i] . k[j]     j < i
//   Y = D(i) Q S + L U                  L(i, j) = D(i, j) q[i] . k[j]             j <= i
//   S = D(C - 1) S + K^T (D(C - 1, i) U)
//
// which reads the state once or twice and writes it once for all C tokens. The products of decays are
// built by multiplication: as differences of running sums of g they would lose the small decays that
// follow a large one.
#include "gated_deltanet.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"  // GCC 12 and 13, inside its own intrinsics
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
#include <immintrin.h>

#include <cmath>
#include <utility>

#define AVX512 __attribute__((target("avx512f")))

namespace gated_deltanet_avx512 {
namespace {

constexpr int C16 = 16;

// Subnormals to zero while this lives: a state that fades out would otherwise take a microcode assist
// at every operation.
class FlushSubnormals {
    unsigned saved = _mm_getcsr();

public:
    FlushSubnormals() { _mm_setcsr(saved | 0x8040); }
    ~FlushSubnormals() { _mm_setcsr(saved); }
};

// A block's keys and queries, shared by the value heads of one key head. kt and qt are [dk][16], a
// token a column; the products are kk[i][j] = k[i] . k[j] and qk[i][j] = q[i] . k[j].
struct Keys {
    float *kt, *qt;
    alignas(64) float kk[C16][C16], qk[C16][C16];
};

// A block's coefficients for one value head.
struct Head {
    alignas(64) float a[C16][C16], l[C16][C16];
    float beta[C16], decay[C16], decay_q[C16], rest[C16];  // D(i), D(i) * q's scale, D(C - 1, i)
};

AVX512 float inverse_norm(const float* x, int n, float eps) {
    __m512d s = _mm512_setzero_pd();
    for (int i = 0; i < n; i += 8) {
        const __m256 f = _mm512_castps512_ps256(_mm512_maskz_loadu_ps(n - i >= 8 ? 0xff : (1u << (n - i)) - 1, x + i));
        const __m512d d = _mm512_cvtps_pd(f);
        s = _mm512_fmadd_pd(d, d, s);
    }
    return float(1.0 / std::sqrt(_mm512_reduce_add_pd(s) + eps));
}

// q and k rows of one key head, `stride` floats from a token to the next.
AVX512 void prepare_keys(const float* q, const float* k, size_t stride, int c, int dk, bool l2norm, float eps, Keys& o) {
    for (int t = 0; t < C16; ++t) {
        if (t >= c) {
            for (int i = 0; i < dk; ++i) o.kt[i * C16 + t] = o.qt[i * C16 + t] = 0.f;
            continue;
        }
        const float *qr = q + t * stride, *kr = k + t * stride;
        const float qf = l2norm ? inverse_norm(qr, dk, eps) : 1.f, kf = l2norm ? inverse_norm(kr, dk, eps) : 1.f;
        for (int i = 0; i < dk; ++i) {
            o.kt[i * C16 + t] = kr[i] * kf;
            o.qt[i * C16 + t] = qr[i] * qf;
        }
    }
    for (int part = 0; part < 2; ++part) {
        const float* left = part ? o.qt : o.kt;
        __m512 sum[C16];
        for (int i = 0; i < c; ++i) sum[i] = _mm512_setzero_ps();
        for (int r = 0; r < dk; ++r) {
            const __m512 kr = _mm512_loadu_ps(o.kt + r * C16);
            for (int i = 0; i < c; ++i) sum[i] = _mm512_fmadd_ps(_mm512_set1_ps(left[r * C16 + i]), kr, sum[i]);
        }
        for (int i = 0; i < c; ++i) _mm512_store_ps(part ? o.qk[i] : o.kk[i], sum[i]);
    }
}

void prepare_head(const float* g, const float* beta, size_t stride, int c, float scale, const Keys& keys, Head& o) {
    float d[C16], all = 1.f;  // d[j] = D(i, j)
    for (int i = 0; i < c; ++i) {
        const float e = std::exp(g[i * stride]), b = beta[i * stride];
        all *= e;
        for (int j = 0; j < i; ++j) d[j] *= e;
        d[i] = 1.f;
        for (int j = 0; j < i; ++j) o.a[i][j] = b * d[j] * keys.kk[i][j];
        for (int j = 0; j <= i; ++j) o.l[i][j] = scale * d[j] * keys.qk[i][j];
        o.beta[i] = b;
        o.decay[i] = all;
        o.decay_q[i] = scale * all;
    }
    for (int i = 0; i < c; ++i) o.rest[i] = d[i];
}

// Loads and stores of 16 columns; with NV = 1, those of the mask.
template <int NV>
AVX512 inline __m512 load(const float* p, __mmask16 mask) {
    return NV == 1 ? _mm512_maskz_loadu_ps(mask, p) : _mm512_loadu_ps(p);
}
template <int NV>
AVX512 inline void store(float* p, __m512 x, __mmask16 mask) {
    NV == 1 ? _mm512_mask_storeu_ps(p, mask, x) : _mm512_storeu_ps(p, x);
}

// ks = K S and, if BOTH, qs = Q S, over 16 NV columns. The sums are locals so that they stay in registers.
template <int C, int NV, bool BOTH>
AVX512 void read_state(const float* state, int dk, int dv, const float* kt, const float* qt, __m512 (*ks)[NV],
                       __m512 (*qs)[NV], __mmask16 mask) {
    __m512 a[C][NV], b[C][NV];
#pragma GCC unroll 16
    for (int t = 0; t < C; ++t)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) a[t][n] = b[t][n] = _mm512_setzero_ps();
    for (int r = 0; r < dk; ++r) {
        const float *kr = kt + r * C16, *qr = qt + r * C16;
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) {
            const __m512 s = load<NV>(state + size_t(r) * dv + 16 * n, mask);
#pragma GCC unroll 16
            for (int t = 0; t < C; ++t) {
                a[t][n] = _mm512_fmadd_ps(_mm512_set1_ps(kr[t]), s, a[t][n]);
                if (BOTH) b[t][n] = _mm512_fmadd_ps(_mm512_set1_ps(qr[t]), s, b[t][n]);
            }
        }
    }
#pragma GCC unroll 16
    for (int t = 0; t < C; ++t)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) {
            ks[t][n] = a[t][n];
            if (BOTH) qs[t][n] = b[t][n];
        }
}

// R state rows: S = decay S + K^T w.
template <int C, int NV, int R>
AVX512 inline void update_rows(float* state, int dv, const float* kt, const __m512 (*w)[NV], __m512 decay, __mmask16 mask) {
    __m512 s[R][NV];
#pragma GCC unroll 8
    for (int i = 0; i < R; ++i)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) s[i][n] = _mm512_mul_ps(load<NV>(state + size_t(i) * dv + 16 * n, mask), decay);
#pragma GCC unroll 16
    for (int t = 0; t < C; ++t)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) {
            const __m512 x = w[t][n];
#pragma GCC unroll 8
            for (int i = 0; i < R; ++i) s[i][n] = _mm512_fmadd_ps(_mm512_set1_ps(kt[i * C16 + t]), x, s[i][n]);
        }
#pragma GCC unroll 8
    for (int i = 0; i < R; ++i)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) store<NV>(state + size_t(i) * dv + 16 * n, s[i][n], mask);
}

// C tokens of 16 NV columns of one value head (NV = 1: the columns of `mask`).
template <int C, int NV>
AVX512 void block(float* state, int dk, int dv, const float* v, float* y, size_t stride, const Keys& keys, const Head& h,
                  __mmask16 mask) {
    __m512 u[C][NV], out[C][NV];
    // together where the sums fit the registers
    constexpr bool BOTH = C * NV <= 8;
    read_state<C, NV, BOTH>(state, dk, dv, keys.kt, keys.qt, u, out, mask);
    if (!BOTH) read_state<C, NV, false>(state, dk, dv, keys.qt, keys.qt, out, nullptr, mask);
    // U by forward substitution, and Y
#pragma GCC unroll 8
    for (int n = 0; n < NV; ++n) {
#pragma GCC unroll 16
        for (int t = 0; t < C; ++t) {
            const __m512 read = _mm512_mul_ps(u[t][n], _mm512_set1_ps(h.decay[t]));
            u[t][n] = _mm512_mul_ps(_mm512_sub_ps(load<NV>(v + t * stride + 16 * n, mask), read), _mm512_set1_ps(h.beta[t]));
        }
#pragma GCC unroll 16
        for (int j = 0; j < C; ++j)
#pragma GCC unroll 16
            for (int t = j + 1; t < C; ++t) u[t][n] = _mm512_fnmadd_ps(_mm512_set1_ps(h.a[t][j]), u[j][n], u[t][n]);
#pragma GCC unroll 16
        for (int t = 0; t < C; ++t) out[t][n] = _mm512_mul_ps(out[t][n], _mm512_set1_ps(h.decay_q[t]));
#pragma GCC unroll 16
        for (int j = 0; j < C; ++j) {
            const __m512 x = u[j][n];
#pragma GCC unroll 16
            for (int t = j; t < C; ++t) out[t][n] = _mm512_fmadd_ps(_mm512_set1_ps(h.l[t][j]), x, out[t][n]);
        }
#pragma GCC unroll 16
        for (int t = 0; t < C; ++t) {
            store<NV>(y + t * stride + 16 * n, out[t][n], mask);
            u[t][n] = _mm512_mul_ps(u[t][n], _mm512_set1_ps(h.rest[t]));
        }
    }
    // the state, eight vectors at a time
    const __m512 decay = _mm512_set1_ps(h.decay[C - 1]);
    constexpr int ROWS = 8 / NV;
    int r = 0;
    for (; r + ROWS <= dk; r += ROWS)
        update_rows<C, NV, ROWS>(state + size_t(r) * dv, dv, keys.kt + r * C16, u, decay, mask);
    for (; r < dk; ++r) update_rows<C, NV, 1>(state + size_t(r) * dv, dv, keys.kt + r * C16, u, decay, mask);
}

// All columns of one value head for a block of C tokens.
template <int C>
AVX512 void head_block(float* state, int dk, int dv, const float* v, float* y, size_t stride, const Keys& keys, const Head& h) {
    constexpr int NV = C == 1 ? 8 : C == 2 ? 4 : C <= 4 ? 2 : 1;
    int col = 0;
    if (NV > 1)
        for (; col + 16 * NV <= dv; col += 16 * NV) block<C, NV>(state + col, dk, dv, v + col, y + col, stride, keys, h, 0xffff);
    for (; col < dv; col += 16)
        block<C, 1>(state + col, dk, dv, v + col, y + col, stride, keys, h, dv - col >= 16 ? 0xffff : (1u << (dv - col)) - 1);
}

using HeadBlock = void (*)(float*, int, int, const float*, float*, size_t, const Keys&, const Head&);
template <int... I>
constexpr HeadBlock pick(int c, std::integer_sequence<int, I...>) {
    constexpr HeadBlock table[] = {head_block<I + 1>...};
    return table[c - 1];
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

size_t scratch_floats(int dk) { return size_t(2) * dk * C16; }

void delta(const Args& a, int key0, int key1, float* scratch) {
    const FlushSubnormals flush;
    Keys keys;
    keys.kt = scratch;
    keys.qt = scratch + size_t(a.dk) * C16;
    Head h;
    const float scale = 1.f / std::sqrt(float(a.dk));
    const int group = a.nv / a.nk;
    const size_t qs = size_t(a.nk) * a.dk, vs = size_t(a.nv) * a.dv;
    // one key head at a time over all tokens, so that its value heads' states stay in the cache
    for (int key = key0; key < key1; ++key)
        for (int t = 0; t < a.m; t += C16) {
            const int c = a.m - t < C16 ? a.m - t : C16;
            const size_t qo = t * qs + size_t(key) * a.dk;
            prepare_keys(a.q + qo, a.k + qo, qs, c, a.dk, a.l2norm, a.eps, keys);
            const HeadBlock run = pick(c, std::make_integer_sequence<int, C16>());
            for (int i = 0; i < group; ++i) {
                const size_t head = a.periodic ? key + size_t(i) * a.nk : size_t(key) * group + i;
                const size_t go = size_t(t) * a.nv + head, vo = t * vs + head * a.dv;
                prepare_head(a.g + go, a.beta + go, a.nv, c, scale, keys, h);
                run(a.state + head * a.dk * a.dv, a.dk, a.dv, a.v + vo, a.y + vo, vs, keys, h);
            }
        }
}

}  // namespace gated_deltanet_avx512
