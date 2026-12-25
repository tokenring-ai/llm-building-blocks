// The Gated DeltaNet recurrence with NEON. Formulas and shapes: ../../SPEC.md; interface: gated_deltanet.h.
//
// Tokens are taken in blocks of C = 12 (the last block is what is left, so a single token is a block of 1). With
// D(i, j) = exp(g[j + 1] + .. + g[i]) and D(i) = exp(g[0] + .. + g[i]), a block that starts from the state S is
//
//   (I + A) U = beta (V - D(i) K S)     A(i, j) = beta[i] D(i, j) k[i] . k[j]     j < i
//   Y = D(i) Q S + L U                  L(i, j) = D(i, j) q[i] . k[j]             j <= i
//   S = D(C - 1) S + K^T (D(C - 1, i) U)
//
// A token by itself takes four operations for each number of the state, and a store; in a block it takes three, and all tokens
// share the store. The state is walked a few rows at a time, in the order of memory. The products of decays are built by multiplication: as differences of running sums of g they would lose the
// small decays that follow a large one.
#include "gated_deltanet.h"

#include <arm_neon.h>

#include <cmath>
#include <cstring>
#include <type_traits>
#include <utility>

#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace gated_deltanet_neon {
namespace {

constexpr int MOST = 12;       // tokens of a block
constexpr int LINES = 4;       // keys and queries that read eight rows of the state at once
constexpr int COLUMNS = 128;   // of the state taken at once

constexpr int least(int a, int b) { return a < b ? a : b; }

// A block's keys and queries, shared by the value heads of one key head.
struct Keys {
    float* lines;                              // [dk][2 C]: all keys, then all queries, one a column; read four at a time, past the end too
    float kk[MOST][MOST], qk[MOST][MOST];      // k[i] . k[j], q[i] . k[j]
};

// A block's coefficients for one value head.
struct Head {
    float a[MOST][MOST], l[MOST][MOST];
    float beta[MOST], decay[MOST], decay_q[MOST], rest[MOST];  // D(i), D(i) * q's scale, D(C - 1, i)
};

float inverse_norm(const float* x, int n, float eps) {
    float64x2_t s[4] = {vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0)};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        UNROLL for (int j = 0; j < 4; ++j) {
            const float64x2_t d = vcvt_f64_f32(vld1_f32(x + i + 2 * j));
            s[j] = vfmaq_f64(s[j], d, d);
        }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(s[0], s[1]), vaddq_f64(s[2], s[3])));
    for (; i < n; ++i) sum += double(x[i]) * x[i];
    return float(1.0 / std::sqrt(sum + double(eps)));
}

// q and k rows of one key head, `stride` floats from a token to the next.
template <int C>
void prepare_keys(const float* q, const float* k, size_t stride, int dk, bool l2norm, float eps, Keys& o) {
    for (int t = 0; t < C; ++t) {
        const float *kr = k + t * stride, *qr = q + t * stride;
        const float kf = l2norm ? inverse_norm(kr, dk, eps) : 1.f, qf = l2norm ? inverse_norm(qr, dk, eps) : 1.f;
        for (int i = 0; i < dk; ++i) o.lines[i * 2 * C + t] = kr[i] * kf, o.lines[i * 2 * C + C + t] = qr[i] * qf;
    }
    constexpr int V = (C + 3) / 4;
    for (int first = 0; first < 2 * C; first += LINES) {
        const int count = least(LINES, 2 * C - first);
        float32x4_t sum[LINES][V];
        for (int l = 0; l < LINES; ++l)
            for (int n = 0; n < V; ++n) sum[l][n] = vdupq_n_f32(0);
        for (int r = 0; r < dk; ++r) {
            const float* row = o.lines + r * 2 * C;
            float32x4_t key[V];
            float some[4 * V] = {};
            if constexpr (C % 4) std::memcpy(some, row, sizeof(float) * C);
            UNROLL for (int n = 0; n < V; ++n) key[n] = vld1q_f32((C % 4 ? some : row) + 4 * n);
            for (int l = 0; l < count; ++l)
                UNROLL for (int n = 0; n < V; ++n) sum[l][n] = vfmaq_n_f32(sum[l][n], key[n], row[first + l]);
        }
        for (int l = 0; l < count; ++l) {
            float all[4 * V];
            for (int n = 0; n < V; ++n) vst1q_f32(all + 4 * n, sum[l][n]);
            const int line = first + l;
            std::memcpy(line < C ? o.kk[line] : o.qk[line - C], all, sizeof(float) * C);
        }
    }
}

void prepare_head(const float* g, const float* beta, size_t stride, int c, float scale, const Keys& keys, Head& o) {
    float d[MOST], all = 1.f;  // d[j] = D(i, j)
    for (int i = 0; i < c; ++i) {
        const float e = float(std::exp(double(g[i * stride]))), b = beta[i * stride];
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

// Four floats, or the first `count` of them and zeros.
INLINE float32x4_t load(const float* p, int count) {
    if (count >= 4) return vld1q_f32(p);
    float some[4] = {};
    std::memcpy(some, p, size_t(count) * 4);
    return vld1q_f32(some);
}
INLINE void store(float* p, float32x4_t x, int count) {
    if (count >= 4) return vst1q_f32(p, x);
    float some[4];
    vst1q_f32(some, x);
    std::memcpy(p, some, size_t(count) * 4);
}
// a + b x[LANE]. As an intrinsic, GCC 13 makes it a copy of the lane, kept in memory, and a multiplication.
template <int LANE>
INLINE float32x4_t fma_lane(float32x4_t a, float32x4_t b, float32x4_t x) {
    __asm__("fmla %0.4s, %1.4s, %2.s[%3]" : "+w"(a) : "w"(b), "w"(x), "i"(LANE));
    return a;
}
INLINE float32x4_t fma_lane(float32x4_t a, float32x4_t b, float32x4_t x, int lane) {  // the lane a constant once its loop is unrolled
    return lane == 0 ? fma_lane<0>(a, b, x) : lane == 1 ? fma_lane<1>(a, b, x) : lane == 2 ? fma_lane<2>(a, b, x) : fma_lane<3>(a, b, x);
}

// Adds `columns` of R rows of the state, `dv` floats apart, times L keys or queries to the sums, `width` floats apart.
template <int R, int L>
void read_rows(const float* state, int dv, int columns, const float* lines, int line_stride, float* sums, int width) {
    constexpr int Q = (L + 3) / 4;
    float32x4_t x[R][Q];
    UNROLL for (int r = 0; r < R; ++r)
        UNROLL for (int i = 0; i < Q; ++i) x[r][i] = vld1q_f32(lines + r * line_stride + 4 * i);
    for (int c = 0; c < columns; c += 4) {
        float32x4_t s[R], sum[L];
        UNROLL for (int r = 0; r < R; ++r) s[r] = load(state + size_t(r) * dv + c, columns - c);
        UNROLL for (int l = 0; l < L; ++l) sum[l] = vld1q_f32(sums + l * width + c);
        UNROLL for (int r = 0; r < R; ++r)
            UNROLL for (int l = 0; l < L; ++l) sum[l] = fma_lane(sum[l], s[r], x[r][l / 4], l % 4);
        UNROLL for (int l = 0; l < L; ++l) vst1q_f32(sums + l * width + c, sum[l]);
    }
}

// R rows of the state: S = decay * S + K^T w, with w [C][width].
template <int R, int C>
void update_rows(float* state, int dv, int columns, const float* lines, const float* w, int width, float decay) {
    constexpr int Q = (C + 3) / 4;
    float32x4_t k[R][Q];
    UNROLL for (int r = 0; r < R; ++r)
        UNROLL for (int i = 0; i < Q; ++i) k[r][i] = vld1q_f32(lines + r * 2 * C + 4 * i);
    for (int c = 0; c < columns; c += 4) {
        float32x4_t s[R];
        UNROLL for (int r = 0; r < R; ++r) s[r] = vmulq_n_f32(load(state + size_t(r) * dv + c, columns - c), decay);
        UNROLL for (int t = 0; t < C; ++t) {
            const float32x4_t x = vld1q_f32(w + t * width + c);
            UNROLL for (int r = 0; r < R; ++r) s[r] = fma_lane(s[r], x, k[r][t / 4], t % 4);
        }
        UNROLL for (int r = 0; r < R; ++r) store(state + size_t(r) * dv + c, s[r], columns - c);
    }
}

// Some columns of one value head for a block of C tokens. `sums` [2 C][COLUMNS]: K S, which become U, and Q S.
template <int C>
void some_columns(float* state, int dk, int dv, int columns, const float* v, float* y, size_t stride, const Keys& keys, const Head& h, float* sums) {
    std::memset(sums, 0, size_t(2 * C) * COLUMNS * sizeof(float));
    constexpr int REST = 2 * C % LINES;
    const auto read = [&](auto rows, int r) {
        constexpr int R = decltype(rows)::value;
        for (int l = 0; l + LINES <= 2 * C; l += LINES)
            read_rows<R, LINES>(state + size_t(r) * dv, dv, columns, keys.lines + r * 2 * C + l, 2 * C, sums + l * COLUMNS, COLUMNS);
        if constexpr (REST != 0)
            read_rows<R, REST>(state + size_t(r) * dv, dv, columns, keys.lines + r * 2 * C + 2 * C - REST, 2 * C, sums + (2 * C - REST) * COLUMNS, COLUMNS);
    };
    int r = 0;
    for (; r + 8 <= dk; r += 8) read(std::integral_constant<int, 8>(), r);
    for (; r < dk; ++r) read(std::integral_constant<int, 1>(), r);
    // U by forward substitution, and Y
    for (int c = 0; c < columns; c += 4) {
        float32x4_t u[C];
        for (int t = 0; t < C; ++t) {
            float32x4_t x = vfmsq_n_f32(load(v + t * stride + c, columns - c), vld1q_f32(sums + t * COLUMNS + c), h.decay[t]);
            x = vmulq_n_f32(x, h.beta[t]);
            for (int j = 0; j < t; ++j) x = vfmsq_n_f32(x, u[j], h.a[t][j]);
            u[t] = x;
            float32x4_t o = vmulq_n_f32(vld1q_f32(sums + (C + t) * COLUMNS + c), h.decay_q[t]);
            for (int j = 0; j <= t; ++j) o = vfmaq_n_f32(o, u[j], h.l[t][j]);
            store(y + t * stride + c, o, columns - c);
        }
        for (int t = 0; t < C; ++t) vst1q_f32(sums + t * COLUMNS + c, vmulq_n_f32(u[t], h.rest[t]));
    }
    r = 0;
    for (; r + 4 <= dk; r += 4) update_rows<4, C>(state + size_t(r) * dv, dv, columns, keys.lines + r * 2 * C, sums, COLUMNS, h.decay[C - 1]);
    for (; r < dk; ++r) update_rows<1, C>(state + size_t(r) * dv, dv, columns, keys.lines + r * 2 * C, sums, COLUMNS, h.decay[C - 1]);
}
template <int C>
void head_block(float* state, int dk, int dv, const float* v, float* y, size_t stride, const Keys& keys, const Head& h, float* sums) {
    for (int c = 0; c < dv; c += COLUMNS) some_columns<C>(state + c, dk, dv, least(COLUMNS, dv - c), v + c, y + c, stride, keys, h, sums);
}

struct Block {
    decltype(&prepare_keys<1>) keys;
    decltype(&head_block<1>) head;
};
template <int... I>
Block pick(int c, std::integer_sequence<int, I...>) {
    static constexpr Block table[] = {{prepare_keys<I + 1>, head_block<I + 1>}...};
    return table[c - 1];
}

}  // namespace

size_t scratch_floats(int dk) { return size_t(2) * MOST * (dk + size_t(COLUMNS)) + 4; }

void delta(const Args& a, int key0, int key1, float* scratch) {
    Keys keys;
    keys.lines = scratch + size_t(2) * MOST * COLUMNS;
    Head h;
    const float scale = 1.f / std::sqrt(float(a.dk));
    const int group = a.nv / a.nk;
    const size_t qs = size_t(a.nk) * a.dk, vs = size_t(a.nv) * a.dv;
    // one key head at a time over all tokens, so that its value heads' states stay in the cache
    for (int key = key0; key < key1; ++key)
        for (int t = 0; t < a.m; t += MOST) {
            const int c = least(a.m - t, MOST);
            const size_t qo = t * qs + size_t(key) * a.dk;
            const Block run = pick(c, std::make_integer_sequence<int, MOST>());
            run.keys(a.q + qo, a.k + qo, qs, a.dk, a.l2norm, a.eps, keys);
            for (int i = 0; i < group; ++i) {
                const size_t head = a.periodic ? key + size_t(i) * a.nk : size_t(key) * group + i;
                const size_t go = size_t(t) * a.nv + head, vo = t * vs + head * a.dv;
                prepare_head(a.g + go, a.beta + go, a.nv, c, scale, keys, h);
                run.head(a.state + head * a.dk * a.dv, a.dk, a.dv, a.v + vo, a.y + vo, vs, keys, h, scratch);
            }
        }
}

}  // namespace gated_deltanet_neon
