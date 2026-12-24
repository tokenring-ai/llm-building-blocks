// The Gated Delta Product recurrence with AVX-512F. Formulas and shapes: ../../SPEC.md; interface:
// gated_delta_product.h.
//
// The m nh updates are taken as one row of steps, in blocks of C = 16 (the last block is what is left;
// keys of fewer than 128 channels take shorter ones).
// A step decays the state first if it is its token's first, and is followed by a query if it is its
// token's last, so a block may begin and end inside a token. With D(i, j) the product of the decays of
// the steps j + 1 .. i and D(i) that of the steps 0 .. i, a block that starts from the state S is
//
//   (I + A) U = beta (V - D(i) K S)     A(i, j) = beta[i] D(i, j) k[i] . k[j]     j < i
//   Y = D(i) Q S + L U                  L(i, j) = D(i, j) q[i] . k[j]             j <= i, i a token's last
//   S = D(C - 1) S + K^T (D(C - 1, i) U)
//
// which reads the state once and writes it once for all C steps. The products of decays are built by
// multiplication: as differences of running sums of g they would lose the small decays that follow a
// large one.
#include "gated_delta_product.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"  // GCC 12 and 13, inside its own intrinsics
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <utility>

#define AVX512 __attribute__((target("avx512f")))

namespace gated_delta_product_avx512 {
namespace {

constexpr int C16 = 16;          // steps of a block
constexpr int ROWS = 2 * C16;    // its keys and queries
constexpr int ONE_PASS = 28;     // rows whose sums fit the registers beside a vector of the state

// Subnormals to zero while this lives: a state that fades out would otherwise take a microcode assist
// at every operation.
class FlushSubnormals {
    unsigned saved = _mm_getcsr();

public:
    FlushSubnormals() { _mm_setcsr(saved | 0x8040); }
    ~FlushSubnormals() { _mm_setcsr(saved); }
};

// A block of c steps, n of them the last of their token.
struct Steps {
    int c, n;
    int last[C16];  // the step of query i
};

// A block's keys and queries, shared by the value heads of one key head. x is [dk][ROWS]: a step's key a
// column, then the queries from column c on; dots[i][j] = x[i] . k[j].
struct Keys {
    float* x;
    alignas(64) float dots[ROWS][C16];
};

// A block's coefficients for one value head.
struct Head {
    alignas(64) float a[C16][C16], l[C16][C16];
    float beta[C16], decay[C16], decay_q[C16], rest[C16];  // D(i), D(i) * q's scale by query, D(C - 1, i)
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

// Sixteen rows of n values become columns of `to`, whose rows are ROWS apart; a null row gives zeros.
AVX512 void transpose(const float* const* rows, const float* factor, int n, float* to) {
    for (int i = 0; i < n; i += 16) {
        const __mmask16 k = n - i >= 16 ? 0xffff : (1u << (n - i)) - 1;
        __m512 a[16], b[16];
#pragma GCC unroll 16
        for (int r = 0; r < 16; ++r)
            a[r] = rows[r] ? _mm512_mul_ps(_mm512_maskz_loadu_ps(k, rows[r] + i), _mm512_set1_ps(factor[r])) : _mm512_setzero_ps();
#pragma GCC unroll 4
        for (int r = 0; r < 16; r += 4) {  // 4 x 4 within the 128-bit parts
            const __m512 l0 = _mm512_unpacklo_ps(a[r], a[r + 1]), h0 = _mm512_unpackhi_ps(a[r], a[r + 1]);
            const __m512 l1 = _mm512_unpacklo_ps(a[r + 2], a[r + 3]), h1 = _mm512_unpackhi_ps(a[r + 2], a[r + 3]);
            b[r] = _mm512_shuffle_ps(l0, l1, 0x44), b[r + 1] = _mm512_shuffle_ps(l0, l1, 0xee);
            b[r + 2] = _mm512_shuffle_ps(h0, h1, 0x44), b[r + 3] = _mm512_shuffle_ps(h0, h1, 0xee);
        }
#pragma GCC unroll 4
        for (int c = 0; c < 4; ++c) {  // then the parts themselves
            const __m512 p = _mm512_shuffle_f32x4(b[c], b[c + 4], 0x88), q = _mm512_shuffle_f32x4(b[c], b[c + 4], 0xdd);
            const __m512 x = _mm512_shuffle_f32x4(b[c + 8], b[c + 12], 0x88), y = _mm512_shuffle_f32x4(b[c + 8], b[c + 12], 0xdd);
            a[c] = _mm512_shuffle_f32x4(p, x, 0x88), a[c + 8] = _mm512_shuffle_f32x4(p, x, 0xdd);
            a[c + 4] = _mm512_shuffle_f32x4(q, y, 0x88), a[c + 12] = _mm512_shuffle_f32x4(q, y, 0xdd);
        }
        const int here = n - i < 16 ? n - i : 16;
        for (int r = 0; r < here; ++r) _mm512_storeu_ps(to + size_t(i + r) * ROWS, a[r]);
    }
}

// The sums of R rows with the block's keys, in four parts: their rounding goes into every step of the
// block, and a sum of 128 terms of one sign would round four times as much.
template <int R>
AVX512 void dots(const Keys& keys, int row0, int dk, float (*out)[C16]) {
    __m512 total[R];
#pragma GCC unroll 16
    for (int i = 0; i < R; ++i) total[i] = _mm512_setzero_ps();
    const int part = (dk + 3) / 4;
    for (int begin = 0; begin < dk; begin += part) {
        __m512 sum[R];
#pragma GCC unroll 16
        for (int i = 0; i < R; ++i) sum[i] = _mm512_setzero_ps();
        for (int r = begin; r < dk && r < begin + part; ++r) {
            const float* x = keys.x + size_t(r) * ROWS;
            const __m512 k = _mm512_loadu_ps(x);
#pragma GCC unroll 16
            for (int i = 0; i < R; ++i) sum[i] = _mm512_fmadd_ps(_mm512_set1_ps(x[row0 + i]), k, sum[i]);
        }
#pragma GCC unroll 16
        for (int i = 0; i < R; ++i) total[i] = _mm512_add_ps(total[i], sum[i]);
    }
#pragma GCC unroll 16
    for (int i = 0; i < R; ++i) _mm512_store_ps(out[i], total[i]);
}

// step0: the block's first step, counted from the call's first.
void prepare_keys(const Args& a, int key, size_t step0, const Steps& b, Keys& o) {
    const float* rows[ROWS + C16] = {};  // the end is there to be read as zeros
    float factor[ROWS + C16] = {};
    for (int i = 0; i < b.c; ++i)
        rows[i] = a.k + (((step0 + i) / a.nh * a.nk + key) * a.nh + (step0 + i) % a.nh) * a.dk;
    for (int i = 0; i < b.n; ++i) rows[b.c + i] = a.q + ((step0 + b.last[i]) / a.nh * a.nk + key) * a.dk;
    const int n = b.c + b.n;
    for (int i = 0; i < n; ++i) factor[i] = a.l2norm ? inverse_norm(rows[i], a.dk, a.eps) : 1.f;
    transpose(rows, factor, a.dk, o.x);
    if (n > C16) transpose(rows + C16, factor + C16, a.dk, o.x + C16);
    // groups of eight sums keep both multipliers busy
    for (int i = 0; i < n; i += 8) dots<8>(o, i, a.dk, o.dots + i);
}

void prepare_head(const Args& a, int head, size_t step0, const Steps& b, float scale, const Keys& keys, Head& o) {
    // d[j] = D(i, j). In double: with little decay, a rounding a token would add up over a long prompt.
    double d[C16], all = 1.;
    int query = 0;
    for (int i = 0; i < b.c; ++i) {
        const size_t token = (step0 + i) / a.nh, r = (step0 + i) % a.nh, gate = token * a.nv + head;
        if (r == 0) {
            const double e = std::exp(double(a.g[gate]));
            all *= e;
            for (int j = 0; j < i; ++j) d[j] *= e;
        }
        const float beta = a.beta[gate * a.nh + r];
        d[i] = 1.;
        for (int j = 0; j < i; ++j) o.a[i][j] = beta * float(d[j]) * keys.dots[i][j];
        o.beta[i] = beta;
        o.decay[i] = float(all);
        if (query < b.n && b.last[query] == i) {
            for (int j = 0; j <= i; ++j) o.l[query][j] = scale * float(d[j]) * keys.dots[b.c + query][j];
            o.decay_q[query++] = scale * float(all);
        }
    }
    for (int i = 0; i < b.c; ++i) o.rest[i] = float(d[i]);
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

// out = X S for R rows of X, over 16 NV columns. The sums are locals so that they stay in registers.
template <int R, int NV>
AVX512 void read_state(const float* state, int dk, int dv, const float* x, __m512* out, __mmask16 mask) {
    __m512 a[R][NV];
#pragma GCC unroll 32
    for (int t = 0; t < R; ++t)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) a[t][n] = _mm512_setzero_ps();
    for (int r = 0; r < dk; ++r) {
        const float* xr = x + size_t(r) * ROWS;
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) {
            const __m512 s = load<NV>(state + size_t(r) * dv + 16 * n, mask);
#pragma GCC unroll 32
            for (int t = 0; t < R; ++t) a[t][n] = _mm512_fmadd_ps(_mm512_set1_ps(xr[t]), s, a[t][n]);
        }
    }
#pragma GCC unroll 32
    for (int t = 0; t < R; ++t)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) out[t * NV + n] = a[t][n];
}

using Read = void (*)(const float*, int, int, const float*, __m512*, __mmask16);
template <int NV, int... I>
constexpr Read pick_read(int rows, std::integer_sequence<int, I...>) {
    constexpr Read table[] = {read_state<I + 1, NV>...};
    if (rows < 1 || rows > int(sizeof...(I))) __builtin_unreachable();
    return table[rows - 1];
}

// R state rows: S = decay S + K^T w.
template <int C, int NV, int R>
AVX512 inline void update_rows(float* state, int dv, const float* x, const __m512 (*w)[NV], __m512 decay, __mmask16 mask) {
    __m512 s[R][NV];
#pragma GCC unroll 8
    for (int i = 0; i < R; ++i)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) s[i][n] = _mm512_mul_ps(load<NV>(state + size_t(i) * dv + 16 * n, mask), decay);
#pragma GCC unroll 16
    for (int t = 0; t < C; ++t)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) {
            const __m512 wt = w[t][n];
#pragma GCC unroll 8
            for (int i = 0; i < R; ++i) s[i][n] = _mm512_fmadd_ps(_mm512_set1_ps(x[i * ROWS + t]), wt, s[i][n]);
        }
#pragma GCC unroll 8
    for (int i = 0; i < R; ++i)
#pragma GCC unroll 8
        for (int n = 0; n < NV; ++n) store<NV>(state + size_t(i) * dv + 16 * n, s[i][n], mask);
}

// C steps of 16 NV columns of one value head (NV = 1: the columns of `mask`). v and y are the columns'
// first values at each step and each query.
template <int C, int NV>
AVX512 void block(float* state, int dk, int dv, const float* const* v, float* const* y, int col, const Steps& b, const Keys& keys,
                  const Head& h, __mmask16 mask) {
    __m512 u[C][NV], out[C16][NV];
    {
        __m512 read[ROWS * NV];
        const int rows = C + b.n;
        if (rows <= ONE_PASS / NV) {
            pick_read<NV>(rows, std::make_integer_sequence<int, ONE_PASS / NV>())(state, dk, dv, keys.x, read, mask);
        } else {
            read_state<C, NV>(state, dk, dv, keys.x, read, mask);
            if (b.n) pick_read<NV>(b.n, std::make_integer_sequence<int, C>())(state, dk, dv, keys.x + C, read + C * NV, mask);
        }
#pragma GCC unroll 16
        for (int t = 0; t < C; ++t)
#pragma GCC unroll 8
            for (int n = 0; n < NV; ++n) u[t][n] = read[t * NV + n];
        for (int t = 0; t < b.n; ++t)
#pragma GCC unroll 8
            for (int n = 0; n < NV; ++n) out[t][n] = read[(C + t) * NV + n];
    }
    // U by forward substitution, and Y
#pragma GCC unroll 8
    for (int n = 0; n < NV; ++n) {
#pragma GCC unroll 16
        for (int t = 0; t < C; ++t) {
            const __m512 read = _mm512_mul_ps(u[t][n], _mm512_set1_ps(h.decay[t]));
            u[t][n] = _mm512_mul_ps(_mm512_sub_ps(load<NV>(v[t] + col + 16 * n, mask), read), _mm512_set1_ps(h.beta[t]));
        }
#pragma GCC unroll 16
        for (int j = 0; j < C; ++j)
#pragma GCC unroll 16
            for (int t = j + 1; t < C; ++t) u[t][n] = _mm512_fnmadd_ps(_mm512_set1_ps(h.a[t][j]), u[j][n], u[t][n]);
        for (int t = 0; t < b.n; ++t) {
            __m512 x = _mm512_mul_ps(out[t][n], _mm512_set1_ps(h.decay_q[t]));
            for (int j = 0; j <= b.last[t]; ++j) x = _mm512_fmadd_ps(_mm512_set1_ps(h.l[t][j]), u[j][n], x);
            store<NV>(y[t] + col + 16 * n, x, mask);
        }
#pragma GCC unroll 16
        for (int t = 0; t < C; ++t) u[t][n] = _mm512_mul_ps(u[t][n], _mm512_set1_ps(h.rest[t]));
    }
    // the state, eight vectors at a time
    const __m512 decay = _mm512_set1_ps(h.decay[C - 1]);
    constexpr int R = 8 / NV;
    int r = 0;
    for (; r + R <= dk; r += R) update_rows<C, NV, R>(state + size_t(r) * dv, dv, keys.x + r * ROWS, u, decay, mask);
    for (; r < dk; ++r) update_rows<C, NV, 1>(state + size_t(r) * dv, dv, keys.x + r * ROWS, u, decay, mask);
}

// All columns of one value head for a block of C steps.
template <int C>
AVX512 void head_block(float* state, int dk, int dv, const float* const* v, float* const* y, const Steps& b, const Keys& keys, const Head& h) {
    constexpr int NV = C <= 4 ? 4 : C <= 8 ? 2 : 1;
    int col = 0;
    if (NV > 1)
        for (; col + 16 * NV <= dv; col += 16 * NV) block<C, NV>(state + col, dk, dv, v, y, col, b, keys, h, 0xffff);
    for (; col < dv; col += 16)
        block<C, 1>(state + col, dk, dv, v, y, col, b, keys, h, dv - col >= 16 ? 0xffff : (1u << (dv - col)) - 1);
}

using HeadBlock = void (*)(float*, int, int, const float* const*, float* const*, const Steps&, const Keys&, const Head&);
template <int... I>
constexpr HeadBlock pick(int c, std::integer_sequence<int, I...>) {
    constexpr HeadBlock table[] = {head_block<I + 1>...};
    return table[c - 1];
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

size_t scratch_floats(int dk) { return size_t(dk) * ROWS; }

void delta(const Args& a, int key0, int key1, float* scratch) {
    const FlushSubnormals flush;
    Keys keys;
    keys.x = scratch;
    Head h;
    const float scale = 1.f / std::sqrt(float(a.dk));
    const int group = a.nv / a.nk;
    const size_t steps = size_t(a.m) * a.nh;
    // In a space of few dimensions the keys of a long block overlap, and U is large sums that cancel.
    const size_t block = std::min(std::max(a.dk / 8, 1), C16);
    // one key head at a time over all tokens, so that its value heads' states stay in the cache
    for (int key = key0; key < key1; ++key)
        for (size_t step0 = 0; step0 < steps; step0 += block) {
            Steps b;
            b.c = int(std::min(steps - step0, block));
            b.n = 0;
            for (int i = 0; i < b.c; ++i)
                if ((step0 + i + 1) % a.nh == 0) b.last[b.n++] = i;
            prepare_keys(a, key, step0, b, keys);
            const HeadBlock run = pick(b.c, std::make_integer_sequence<int, C16>());
            for (int i = 0; i < group; ++i) {
                const size_t head = a.periodic ? key + size_t(i) * a.nk : size_t(key) * group + i;
                const float* v[C16];
                float* y[C16];
                for (int t = 0; t < b.c; ++t) v[t] = a.v + (((step0 + t) / a.nh * a.nv + head) * a.nh + (step0 + t) % a.nh) * a.dv;
                for (int t = 0; t < b.n; ++t) y[t] = a.y + ((step0 + b.last[t]) / a.nh * a.nv + head) * a.dv;
                prepare_head(a, int(head), step0, b, scale, keys, h);
                run(a.state + head * a.dk * a.dv, a.dk, a.dv, v, y, b, keys, h);
            }
        }
}

}  // namespace gated_delta_product_avx512
