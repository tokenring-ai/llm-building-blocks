// See joined_step.h. Tokens are taken in blocks of up to 16, and a block one key head at a time: the convolution of its queries and keys, then
// for each value head that reads it the convolution of its values, the recurrence, the norm and the gate. What passes between them stays in
// a few KB of scratch.
//
// The recurrence for a block of C tokens (a single token is a block of 1): with D(i, j) = exp(g[j + 1] + .. + g[i]) and
// D(i) = exp(g[0] + .. + g[i]), from the state S
//
//   (I + A) U = beta (V - D(i) K S)     A(i, j) = beta[i] D(i, j) k[i] . k[j]     j < i
//   Y = D(i) Q S + L U                  L(i, j) = D(i, j) q[i] . k[j]             j <= i
//   S = D(C - 1) S + K^T (D(C - 1, i) U)
//
// The products of decays are built by multiplication: as differences of running sums of g they would lose the small decays that follow a
// large one.
#include "joined_step.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"  // GCC 12 and 13, inside its own intrinsics
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
#include <immintrin.h>

#include <cmath>
#include <utility>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE __attribute__((target("avx512f"), always_inline)) inline

namespace gated_deltanet_step_avx512 {
namespace {

constexpr int C16 = 16, MOST_TAPS = 8;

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

INLINE __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : __mmask16((1u << n) - 1); }

INLINE __m512 exp16(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896340736f)), 0x08);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
    return _mm512_scalef_ps(_mm512_add_ps(p, _mm512_set1_ps(1.f)), n);
}
INLINE __m512 silu(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.f);
    return _mm512_mul_ps(x, _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), x)))));
}
// The weights of 16 channels, w[channel][taps], turned: out[tap] holds that tap of all of them.
template <int K>
INLINE void turn(const float* w, int n, __m512* out) {
    if (n >= 16) {
        if (K == 4) {
            const __m512i even = _mm512_set_epi32(28, 24, 20, 16, 12, 8, 4, 0, 28, 24, 20, 16, 12, 8, 4, 0);
            const __m512 a = _mm512_loadu_ps(w), b = _mm512_loadu_ps(w + 16), c = _mm512_loadu_ps(w + 32), d = _mm512_loadu_ps(w + 48);
            for (int i = 0; i < K; ++i) {
                const __m512i at = _mm512_add_epi32(even, _mm512_set1_epi32(i));
                out[i] = _mm512_shuffle_f32x4(_mm512_permutex2var_ps(a, at, b), _mm512_permutex2var_ps(c, at, d), 0x44);
            }
            return;
        }
        const __m512i at = _mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_epi32(K));
        for (int i = 0; i < K; ++i) out[i] = _mm512_i32gather_ps(at, w + i, 4);
        return;
    }
    alignas(64) float lanes[K][16] = {};
    for (int c = 0; c < n; ++c)
        for (int i = 0; i < K; ++i) lanes[i][c] = w[c * K + i];
    for (int i = 0; i < K; ++i) out[i] = _mm512_load_ps(lanes[i]);
}

// Channels [c0, c1) of c tokens, `stride` floats from one to the next: y [c][`to`] from channel c0 on. The history moves on.
template <int K>
AVX512 void convolve(const float* x, size_t stride, const float* weights, float* history, int c, int c0, int c1, float* y, size_t to) {
    for (int at = c0; at < c1; at += 16) {
        const __mmask16 mask = first(c1 - at);
        __m512 weight[K], past[K];
        turn<K>(weights + size_t(at) * K, c1 - at, weight);
        for (int i = 0; i < K - 1; ++i) past[i] = _mm512_maskz_loadu_ps(mask, history + i * stride + at);
        for (int t = 0; t < c; ++t) {
            const __m512 now = _mm512_maskz_loadu_ps(mask, x + t * stride + at);
            __m512 sum = _mm512_mul_ps(weight[K - 1], now);
#pragma GCC unroll 8
            for (int i = 0; i < K - 1; ++i) sum = _mm512_fmadd_ps(weight[i], past[i], sum);
            _mm512_mask_storeu_ps(y + t * to + (at - c0), mask, silu(sum));
#pragma GCC unroll 8
            for (int i = 0; i < K - 2; ++i) past[i] = past[i + 1];
            past[K - 2] = now;
        }
        for (int i = 0; i < K - 1; ++i) _mm512_mask_storeu_ps(history + i * stride + at, mask, past[i]);
    }
}
using Convolve = void (*)(const float*, size_t, const float*, float*, int, int, int, float*, size_t);
constexpr Convolve CONVOLVE[MOST_TAPS + 1] = {nullptr, nullptr, convolve<2>, convolve<3>, convolve<4>, convolve<5>, convolve<6>, convolve<7>, convolve<8>};

AVX512 void norm_and_gate(const float* y, const float* z, const float* norm, int n, float eps, float* out) {
    const __m512 scale = _mm512_set1_ps(inverse_norm(y, n, eps * float(n)) * std::sqrt(float(n)));
    for (int i = 0; i < n; i += 16) {
        const __mmask16 mask = first(n - i);
        const __m512 x = _mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(mask, y + i), scale), _mm512_maskz_loadu_ps(mask, norm + i));
        _mm512_mask_storeu_ps(out + i, mask, _mm512_mul_ps(x, silu(_mm512_maskz_loadu_ps(mask, z + i))));
    }
}

// q and k rows of one key head, `stride` floats from a token to the next.
AVX512 void prepare_keys(const float* q, const float* k, size_t stride, int c, int dk, float eps, Keys& o) {
    for (int t = 0; t < C16; ++t) {
        if (t >= c) {
            for (int i = 0; i < dk; ++i) o.kt[i * C16 + t] = o.qt[i * C16 + t] = 0.f;
            continue;
        }
        const float *qr = q + t * stride, *kr = k + t * stride;
        const float qf = inverse_norm(qr, dk, eps), kf = inverse_norm(kr, dk, eps);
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

// alpha and b: a token's to the next `stride` floats.
void prepare_head(const float* alpha, const float* b, size_t stride, int c, float a, float dt, float scale, const Keys& keys, Head& o) {
    float d[C16], all = 1.f;  // d[j] = D(i, j)
    for (int i = 0; i < c; ++i) {
        const double x = double(alpha[i * stride]) + dt;
        const float e = float(std::exp(a * (x > 40 ? x : std::log1p(std::exp(x))))), beta = float(1 / (1 + std::exp(-double(b[i * stride]))));
        all *= e;
        for (int j = 0; j < i; ++j) d[j] *= e;
        d[i] = 1.f;
        for (int j = 0; j < i; ++j) o.a[i][j] = beta * d[j] * keys.kk[i][j];
        for (int j = 0; j <= i; ++j) o.l[i][j] = scale * d[j] * keys.qk[i][j];
        o.beta[i] = beta;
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

size_t scratch_floats(int dk, int dv) { return size_t(C16) * (4 * size_t(dk) + 2 * size_t(dv)); }

void step(const Args& a, int key0, int key1, float* scratch) {
    const FlushSubnormals flush;
    Keys keys;
    Head h;
    const int dk = a.dk, dv = a.dv, group = a.nv / a.nk, first_value = 2 * a.nk * dk;
    keys.kt = scratch, keys.qt = keys.kt + size_t(dk) * C16;
    float *const q = keys.qt + size_t(dk) * C16, *const k = q + size_t(dk) * C16, *const v = k + size_t(dk) * C16, *const y = v + size_t(dv) * C16;
    const float scale = 1.f / std::sqrt(float(dk));
    const size_t channels = size_t(first_value) + size_t(a.nv) * dv, outs = size_t(a.nv) * dv;
    const Convolve conv = CONVOLVE[a.taps];
    // one key head at a time over all tokens, so that its value heads' states stay in the cache
    for (int key = key0; key < key1; ++key)
        for (int t = 0; t < a.m; t += C16) {
            const int c = a.m - t < C16 ? a.m - t : C16;
            const float* x = a.qkv + t * channels;
            conv(x, channels, a.conv, a.history, c, key * dk, (key + 1) * dk, q, dk);
            conv(x, channels, a.conv, a.history, c, (a.nk + key) * dk, (a.nk + key + 1) * dk, k, dk);
            prepare_keys(q, k, dk, c, dk, a.eps, keys);
            const HeadBlock run = pick(c, std::make_integer_sequence<int, C16>());
            for (int i = 0; i < group; ++i) {
                const int head = a.periodic ? key + i * a.nk : key * group + i;
                const size_t row = size_t(t) * a.nv + head;
                conv(x, channels, a.conv, a.history, c, first_value + head * dv, first_value + (head + 1) * dv, v, dv);
                prepare_head(a.alpha + row, a.b + row, a.nv, c, a.a[head], a.dt[head], scale, keys, h);
                run(a.state + size_t(head) * dk * dv, dk, dv, v, y, dv, keys, h);
                for (int j = 0; j < c; ++j) {
                    const size_t at = (t + j) * outs + size_t(head) * dv;
                    norm_and_gate(y + size_t(j) * dv, a.z + at, a.norm, dv, a.eps_out, a.out + at);
                }
            }
        }
}

}  // namespace gated_deltanet_step_avx512
