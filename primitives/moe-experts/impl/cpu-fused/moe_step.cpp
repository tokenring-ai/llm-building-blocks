// See moe_step.h.
//
// - `route`: the router's matrix times all tokens, 4 rows by up to 6 tokens at a time (one token: row by row), then for each token
//   the scores, the picks one after another, and the shared expert's share, with which the sum of y begins.
// - `experts` sorts the picks by expert and takes one expert at a time: its tokens are gathered and go through the three
//   matrices together. One token: row by row, straight from the bytes. More: four rows by up to 1024 columns, which fit in the
//   first-level cache, are decoded to float32 once and multiplied with all of them, 6 tokens at a time.
#include "moe_step.h"

#include <limits>

#include "weights.h"

namespace moe_step {
namespace {

constexpr int ROWS = 4, TOKENS = 6;  // a tile: 24 sums, a register each
constexpr int COLS = 1024;           // columns decoded at a time
constexpr int GROUP = 16 * TOKENS;   // tokens of one expert taken at a time
constexpr int AHEAD = 8192;          // bytes prefetched ahead of a single token's product

struct Scratch {
    float* logits;   // [m][rows of the router, rounded up to ROWS]
    float *score, *choice;  // of one token's experts [n]
    int32_t* start;  // [n + 1]: where the picks of each expert end in `pick`, once sorted
    int32_t* pick;   // [m k]: t k + j, by expert
    float *x, *g, *u, *d;  // a group's hidden states [][h], gate and up [][ffn], down [][h]
    float* rows;     // decoded weights [ROWS][COLS]
    size_t bytes;
};
int router_rows(const Layer& l) { return (l.n + (l.shared_gate != nullptr) + ROWS - 1) / ROWS * ROWS; }

Scratch carve(void* p, const Layer& l, int k, int m) {
    char *base = static_cast<char*>(p), *at = base;
    const auto take = [&](size_t bytes) {
        char* was = at;
        at += (bytes + 63) & ~size_t(63);
        return was;
    };
    const auto floats = [&](size_t count) { return reinterpret_cast<float*>(take(count * 4)); };
    const size_t group = size_t(m) * k < GROUP ? size_t(m) * k : GROUP;
    Scratch s;
    s.logits = floats(size_t(m) * router_rows(l));
    s.score = floats((size_t(l.n) + 15) / 16 * 16), s.choice = floats((size_t(l.n) + 15) / 16 * 16);
    s.start = reinterpret_cast<int32_t*>(take((size_t(l.n) + 1) * 4));
    s.pick = reinterpret_cast<int32_t*>(take(size_t(m) * k * 4));
    s.x = floats(group * l.h), s.g = floats(group * l.ffn), s.u = floats(group * l.ffn), s.d = floats(group * l.h);
    s.rows = floats(ROWS * COLS);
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

// ---- Products ----

// The sums of four registers.
AVX512 INLINE __m128 sums(__m512 a, __m512 b, __m512 c, __m512 d) {
    const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    const __m512 cd = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    const __m512 all = _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee));
    const __m256 two = _mm256_add_ps(_mm512_castps512_ps256(all), _mm512_extractf32x8_ps(all, 1));
    return _mm_add_ps(_mm256_castps256_ps128(two), _mm256_extractf128_ps(two, 1));
}

// y[t][0..3] += the four rows w[r] times x[t], for T tokens. cols is a multiple of 16.
template <int T>
AVX512 void tile(const float* const (&w)[ROWS], int cols, const float* x, size_t ldx, float* y, size_t ldy) {
    __m512 s[T][ROWS];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int r = 0; r < ROWS; ++r) s[t][r] = _mm512_setzero_ps();
    for (int j = 0; j < cols; j += 16) {
        __m512 a[ROWS];
        UNROLL for (int r = 0; r < ROWS; ++r) a[r] = _mm512_loadu_ps(w[r] + j);
        UNROLL for (int t = 0; t < T; ++t) {
            const __m512 v = _mm512_loadu_ps(x + t * ldx + j);
            UNROLL for (int r = 0; r < ROWS; ++r) s[t][r] = _mm512_fmadd_ps(a[r], v, s[t][r]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t)
        _mm_storeu_ps(y + t * ldy, _mm_add_ps(_mm_loadu_ps(y + t * ldy), sums(s[t][0], s[t][1], s[t][2], s[t][3])));
}
template <int T = TOKENS>
void tiles(const float* const (&w)[ROWS], int cols, const float* x, size_t ldx, int m, float* y, size_t ldy) {
    for (; m >= T; m -= T, x += T * ldx, y += T * ldy) tile<T>(w, cols, x, ldx, y, ldy);
    if constexpr (T > 1) {
        if (m) tiles<T - 1>(w, cols, x, ldx, m, y, ldy);
    }
}

// One row of weights times one token.
template <Type T>
AVX512 float dot(const Row& row, int k, const float* x) {
    __m512 s[4];
    UNROLL for (int i = 0; i < 4; ++i) s[i] = _mm512_setzero_ps();
    if constexpr (T == Q8_0) {  // 32 columns before their scale: memory is the limit, and this leaves more of the core to it
        const uint8_t* w = row.data;
        for (int j = 0; j < k; j += 256, w += 272, x += 256) {
            UNROLL for (int b = 0; b < 272; b += 64) _mm_prefetch(reinterpret_cast<const char*>(w + AHEAD + b), _MM_HINT_T0);
            const int blocks = k - j < 256 ? (k - j) / 32 : 8;
            alignas(32) float d[8];
            q8_scales(w, blocks, d);
            for (int b = 0; b < blocks; ++b) {
                __m512 v = _mm512_mul_ps(codes16(w + 34 * b + 2), _mm512_loadu_ps(x + 32 * b));
                v = _mm512_fmadd_ps(codes16(w + 34 * b + 18), _mm512_loadu_ps(x + 32 * b + 16), v);
                s[b & 3] = _mm512_fmadd_ps(v, _mm512_set1_ps(d[b]), s[b & 3]);
            }
        }
    } else {
        // Q4_K goes block by block, each time with the lines of one further on: a whole row's at once are more than a core has in flight.
        const int step = T == Q4_K ? 256 : k;
        for (int c = 0; c < k; c += step) {
            if (T == Q4_K)
                UNROLL for (int b = 0; b < 144; b += 64) _mm_prefetch(reinterpret_cast<const char*>(row.data + c / 256 * 144 + AHEAD + b), _MM_HINT_T0);
            decode<T>(row, c, step, [&](int j, __m512 v) AVX512 INLINE_LAMBDA { s[j / 16 % 4] = _mm512_fmadd_ps(v, _mm512_loadu_ps(x + c + j), s[j / 16 % 4]); });
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}

// y [m][n] = x [m][k] times the matrix of expert e. n is a multiple of ROWS.
template <Type T>
AVX512 void mul(const Stack& s, int e, int n, int k, const float* x, int m, float* y, float* rows) {
    const size_t bytes = row_bytes(T, k), first = size_t(e) * n;
    const auto row = [&](int r) {
        return Row{s.data + (first + r) * bytes, T == NVFP4 ? s.scale + (first + r) * (k / 16) : nullptr, T == NVFP4 ? 1.f / s.global[e] : 1.f};
    };
    if (m == 1) {
        for (int r = 0; r < n; ++r) y[r] = dot<T>(row(r), k, x);
        return;
    }
    std::memset(y, 0, size_t(m) * n * 4);
    const float* const w[ROWS] = {rows, rows + COLS, rows + 2 * COLS, rows + 3 * COLS};
    for (int r = 0; r < n; r += ROWS)
        for (int j = 0; j < k; j += COLS) {
            const int cols = k - j < COLS ? k - j : COLS;
            for (int i = 0; i < ROWS; ++i) {
                const uint8_t* next = row(r + i + ROWS).data + row_bytes(T, j);
                for (size_t b = 0; b < row_bytes(T, cols); b += 64) _mm_prefetch(reinterpret_cast<const char*>(next + b), _MM_HINT_T0);
                decode<T>(row(r + i), j, cols, [&](int c, __m512 v) AVX512 INLINE_LAMBDA { _mm512_store_ps(rows + i * COLS + c, v); });
            }
            tiles(w, cols, x + j, k, m, y + r, n);
        }
}

// logits [m][ld]: x times the router's rows and the shared expert's gate; rows past them repeat the last.
AVX512 void router(const Layer& l, const float* x, int m, float* logits, int ld) {
    const int last = l.n - 1 + (l.shared_gate != nullptr);
    const auto row = [&](int r) { return r < l.n ? l.router + size_t(r) * l.h : l.shared_gate ? l.shared_gate : l.router + size_t(l.n - 1) * l.h; };
    std::memset(logits, 0, size_t(m) * ld * 4);
    for (int r = 0; r <= last; r += ROWS) {
        const float* w[ROWS] = {row(r), row(r + 1), row(r + 2), row(r + 3)};
        for (int j = 0; j < l.h; j += COLS) {
            const float* const part[ROWS] = {w[0] + j, w[1] + j, w[2] + j, w[3] + j};
            tiles(part, l.h - j < COLS ? l.h - j : COLS, x + j, l.h, m, logits + r, ld);
        }
    }
}

// ---- The choice ----

AVX512 void choose(const float* logits, const float* bias, int n, const Choice& c, int32_t* idx, float* weight, float* s, float* choice) {
    const __m512 none = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const auto part = [n](int i) { return n - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (n - i)) - 1); };
    __m512 most = none, sum = _mm512_setzero_ps();
    if (c.score == SOFTMAX)
        for (int i = 0; i < n; i += 16) most = _mm512_max_ps(most, _mm512_mask_loadu_ps(none, part(i), logits + i));
    most = _mm512_set1_ps(_mm512_reduce_max_ps(most));
    for (int i = 0; i < n; i += 16) {
        const __m512 v = _mm512_maskz_loadu_ps(part(i), logits + i);
        const __m512 e = c.score == SOFTMAX ? exp16(_mm512_sub_ps(v, most)) : sigmoid(v);
        sum = _mm512_mask_add_ps(sum, part(i), sum, e);
        _mm512_store_ps(s + i, e);
    }
    const __m512 over = _mm512_set1_ps(c.score == SOFTMAX ? 1.f / _mm512_reduce_add_ps(sum) : 1.f);
    for (int i = 0; i < n; i += 16) {
        const __m512 e = _mm512_mul_ps(_mm512_load_ps(s + i), over);
        _mm512_store_ps(s + i, e);
        __m512 with = bias ? _mm512_add_ps(e, _mm512_maskz_loadu_ps(part(i), bias + i)) : e;
        with = _mm512_mask_mov_ps(with, _mm512_cmp_ps_mask(with, none, _CMP_NGT_UQ), _mm512_set1_ps(-3.4e38f));  // not a number: last
        _mm512_store_ps(choice + i, _mm512_mask_mov_ps(none, part(i), with));
    }
    double total = 0;
    for (int j = 0; j < c.k; ++j) {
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
        choice[idx[j]] = -std::numeric_limits<float>::infinity();
        total += weight[j];
    }
    const float all = float(total + c.eps);
    for (int j = 0; j < c.k; ++j) weight[j] = (c.norm ? weight[j] / all : weight[j]) * c.scale;
}

// ---- The experts ----

// g = silu(g) * u
AVX512 void gated(float* g, const float* u, size_t count) {
    for (size_t i = 0; i < count; i += 16) {
        const __m512 v = _mm512_load_ps(g + i);
        _mm512_store_ps(g + i, _mm512_mul_ps(_mm512_mul_ps(v, sigmoid(v)), _mm512_load_ps(u + i)));
    }
}
// y += w * d
AVX512 void add(float* y, float w, const float* d, int h) {
    const __m512 a = _mm512_set1_ps(w);
    for (int i = 0; i < h; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(a, _mm512_loadu_ps(d + i), _mm512_loadu_ps(y + i)));
}
AVX512 float sigmoid_of(float v) { return _mm512_cvtss_f32(sigmoid(_mm512_set1_ps(v))); }

template <Type T>
void run(const Layer& l, int k, const float* x, int m, const int32_t* idx, const float* weight, float* y, const Scratch& s) {
    const int n = l.n, h = l.h, ffn = l.ffn;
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
            const float* in = s.x;
            if (c == 1) in = x + size_t(pick[0] / k) * h;
            else for (int i = 0; i < c; ++i) std::memcpy(s.x + size_t(i) * h, x + size_t(pick[i] / k) * h, size_t(h) * 4);
            mul<T>(l.gate, e, ffn, h, in, c, s.g, s.rows);
            mul<T>(l.up, e, ffn, h, in, c, s.u, s.rows);
            gated(s.g, s.u, size_t(c) * ffn);
            mul<T>(l.down, e, h, ffn, s.g, c, s.d, s.rows);
            for (int i = 0; i < c; ++i) add(y + size_t(pick[i] / k) * h, weight[pick[i]], s.d + size_t(i) * h, h);
            at += c;
        }
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
}

size_t scratch_bytes(const Layer& l, int k, int m) { return carve(nullptr, l, k, m).bytes; }

void route(const Layer& l, const Choice& c, const float* x, const float* shared, int m, int32_t* idx, float* weight, float* y, void* scratch) {
    const Scratch s = carve(scratch, l, c.k, m);
    const int ld = router_rows(l);
    router(l, x, m, s.logits, ld);
    std::memset(y, 0, size_t(m) * l.h * 4);
    for (int t = 0; t < m; ++t) {
        const float* logits = s.logits + size_t(t) * ld;
        choose(logits, l.bias, l.n, c, idx + size_t(t) * c.k, weight + size_t(t) * c.k, s.score, s.choice);
        if (shared) add(y + size_t(t) * l.h, l.shared_gate ? sigmoid_of(logits[l.n]) : 1.f, shared + size_t(t) * l.h, l.h);
    }
}

void experts(const Layer& l, int k, const float* x, int m, const int32_t* idx, const float* weight, float* y, void* scratch) {
    const Scratch s = carve(scratch, l, k, m);
    switch (l.type) {
        case Q8_0: return run<Q8_0>(l, k, x, m, idx, weight, y, s);
        case Q4_K: return run<Q4_K>(l, k, x, m, idx, weight, y, s);
        case Q6_K: return run<Q6_K>(l, k, x, m, idx, weight, y, s);
        case NVFP4: return run<NVFP4>(l, k, x, m, idx, weight, y, s);
    }
}

void step(const Layer& l, const Choice& c, const float* x, const float* shared, int m, int32_t* idx, float* weight, float* y, void* scratch) {
    route(l, c, x, shared, m, idx, weight, y, scratch);
    experts(l, c.k, x, m, idx, weight, y, scratch);
}

}  // namespace moe_step
