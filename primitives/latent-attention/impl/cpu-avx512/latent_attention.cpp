// See latent_attention.h.
//
// All heads of a token read the same rows, so both halves of the work are matrix products, and CHUNK
// rows at a time go through both while they are in the cache of the core:
//
//   logits [rows][heads]  = rows [rows][width] . queries [width][heads]
//   sums   [heads][latent] += weights [heads][rows] . rows [rows][latent]
//
// The softmax goes along: the weights of a chunk are relative to the largest logit so far, and when a
// chunk raises that, the sums before it are scaled down. Rows are widened to float32 and closed up into
// the chunk first; with many heads that costs next to nothing, and makes both operations one loop.
#include "latent_attention.h"

#include <algorithm>
#include <immintrin.h>
#include <limits>

#define AVX512 __attribute__((target("avx512f")))
#define AVX512_INLINE AVX512 __attribute__((always_inline)) inline

namespace latent_attention_avx512 {
namespace {

constexpr int CHUNK = 96;    // rows; a multiple of 6 and more, the rows of a score tile
constexpr int SEGMENT = 64;  // columns summed before they are added to the logit: short sums round less
constexpr int RUN = 32;       // chunks summed before they are added to the total, for the same reason
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

inline int up16(int v) { return (v + 15) / 16 * 16; }
inline float* aligned(float* p) { return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(p) + 63) & ~uintptr_t(63)); }

struct Shape {
    int heads, latent, rope;
    int H, L, D;  // heads and latent filled up to 16, and a whole row: both parts filled up
    Shape(int h, int l, int r) : heads(h), latent(l), rope(r), H(up16(h)), L(up16(l)), D(up16(l) + up16(r)) {}
    size_t row_floats() const { return size_t(CHUNK) * D; }
    size_t logit_floats() const { return size_t(CHUNK) * H; }
    // of a token under way: its queries, largest logits, and sums of rows and of weights, of a run and in total
    size_t token_floats() const { return size_t(H) * (D + 1 + 2 * (L + 1)); }
    int group() const { return std::max(1, std::min(16, 256 / H)); }  // tokens that share a chunk: what the L2 cache holds
};

struct Token {
    float *q, *top, *sum, *weight, *total_sum, *total_weight;
    Token(float* p, const Shape& s)
        : q(p), top(q + size_t(s.H) * s.D), sum(top + s.H), weight(sum + size_t(s.H) * s.L), total_sum(weight + s.H),
          total_weight(total_sum + size_t(s.H) * s.L) {}
};

// Queries turned so that a row's value meets all heads at once: blocks of up to 64 heads, each
// [D][heads of the block], times the scale.
void begin(const float* ql, const float* qr, float scale, const Shape& s, Token& t) {
    float* out = t.q;
    for (int h0 = 0; h0 < s.H; h0 += 64) {
        const int width = std::min(64, s.H - h0), have = std::min(width, s.heads - h0);
        std::fill(out, out + size_t(width) * s.D, 0.f);
        for (int h = 0; h < have; ++h) {
            for (int d = 0; d < s.latent; ++d) out[size_t(d) * width + h] = ql[size_t(h0 + h) * s.latent + d] * scale;
            for (int d = 0; d < s.rope; ++d) out[size_t(s.L + d) * width + h] = qr[size_t(h0 + h) * s.rope + d] * scale;
        }
        out += size_t(width) * s.D;
    }
    std::fill(t.top, t.top + s.H, NEG_INF);
    std::fill(t.sum, t.sum + 2 * size_t(s.H) * (s.L + 1), 0.f);  // and all that follows
}

template <int CACHE>
AVX512_INLINE __m512 widen(const void* p, size_t at, __mmask16 k) {
    if constexpr (CACHE == 0) return _mm512_maskz_loadu_ps(k, static_cast<const float*>(p) + at);
    const uint16_t* h = static_cast<const uint16_t*>(p) + at;
    __m256i v;
    if (k == 0xffff) {
        v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h));
    } else {
        alignas(32) uint16_t part[16] = {};
        for (int i = 0; k >> i & 1; ++i) part[i] = h[i];
        v = _mm256_load_si256(reinterpret_cast<const __m256i*>(part));
    }
    if constexpr (CACHE == 1) return _mm512_cvtph_ps(v);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

template <int CACHE>
AVX512_INLINE void widen_part(const void* p, size_t row, int width, float* out) {
    const size_t at = row * width;
    int d = 0;
    for (; d + 16 <= width; d += 16) _mm512_store_ps(out + d, widen<CACHE>(p, at + d, 0xffff));
    if (d < width) _mm512_store_ps(out + d, widen<CACHE>(p, at + d, __mmask16((1u << (width - d)) - 1)));
}

// Rows first .. first + count - 1, or the rows a list names, as float32 [count][D].
template <int CACHE>
AVX512 void load_rows(const void* c, const void* kr, const Shape& s, const int32_t* list, int first, int count, float* out) {
    constexpr size_t BYTES = CACHE == 0 ? 4 : 2;
    for (int j = 0; j < count; ++j, out += s.D) {
        const size_t row = list ? size_t(list[j]) : size_t(first) + j;
        if (list && j + 4 < count) {
            const char* next = static_cast<const char*>(c) + size_t(list[j + 4]) * s.latent * BYTES;
            for (size_t b = 0; b < s.latent * BYTES; b += 64) _mm_prefetch(next + b, _MM_HINT_T0);
            next = static_cast<const char*>(kr) + size_t(list[j + 4]) * s.rope * BYTES;
            for (size_t b = 0; b < s.rope * BYTES; b += 64) _mm_prefetch(next + b, _MM_HINT_T0);
        }
        widen_part<CACHE>(c, row, s.latent, out);
        widen_part<CACHE>(kr, row, s.rope, out + s.L);
    }
}

// R rows against 16 Z heads. out [R][H].
template <int Z, int R>
AVX512_INLINE void score_tile(const float* q, const float* rows, int D, float* out, int H) {
    for (int d0 = 0; d0 < D; d0 += SEGMENT) {
        __m512 acc[R][Z];
        for (int r = 0; r < R; ++r)
            for (int z = 0; z < Z; ++z) acc[r][z] = _mm512_setzero_ps();
        for (int d = d0; d < std::min(D, d0 + SEGMENT); ++d) {
            __m512 v[Z];
#pragma GCC unroll 4
            for (int z = 0; z < Z; ++z) v[z] = _mm512_load_ps(q + size_t(d) * 16 * Z + 16 * z);
#pragma GCC unroll 16
            for (int r = 0; r < R; ++r) {
                const __m512 x = _mm512_set1_ps(rows[size_t(r) * D + d]);
#pragma GCC unroll 4
                for (int z = 0; z < Z; ++z) acc[r][z] = _mm512_fmadd_ps(v[z], x, acc[r][z]);
            }
        }
        for (int r = 0; r < R; ++r)
            for (int z = 0; z < Z; ++z) {
                float* o = out + size_t(r) * H + 16 * z;
                _mm512_store_ps(o, d0 ? _mm512_add_ps(_mm512_load_ps(o), acc[r][z]) : acc[r][z]);
            }
    }
}
template <int Z, int R>
AVX512 void score_block(const float* q, const float* rows, int count, int D, float* out, int H) {
    int j = 0;
    for (; j + R <= count; j += R) score_tile<Z, R>(q, rows + size_t(j) * D, D, out + size_t(j) * H, H);
    for (; j < count; ++j) score_tile<Z, 1>(q, rows + size_t(j) * D, D, out + size_t(j) * H, H);
}

// exp(x) for x <= 0, within about one unit in the last place; 0 below -80, which no sum here can show
// and which would lead to slow subnormal numbers.
AVX512_INLINE __m512 exp_negative(__m512 x) {
    const __mmask16 k = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-80.f), _CMP_GE_OQ);
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);  // ln 2 in two parts
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.f / 5040);  // Taylor: |r| <= 0.35, the term left out is below 6e-9
    for (float term : {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(term));
    return _mm512_maskz_scalef_ps(k, p, n);
}

// Logits [count][H] -> weights relative to the largest so far, and everything before them brought to that.
AVX512 void soften(float* logits, int count, const Shape& s, Token& t) {
    for (int h = 0; h < s.H; h += 16) {
        const __m512 old = _mm512_load_ps(t.top + h);
        __m512 top = old;
        for (int j = 0; j < count; ++j) top = _mm512_max_ps(top, _mm512_load_ps(logits + size_t(j) * s.H + h));
        __m512 sum = _mm512_setzero_ps();
        for (int j = 0; j < count; ++j) {
            float* at = logits + size_t(j) * s.H + h;
            const __m512 w = exp_negative(_mm512_sub_ps(_mm512_load_ps(at), top));
            _mm512_store_ps(at, w);
            sum = _mm512_add_ps(sum, w);
        }
        __mmask16 raised = _mm512_cmp_ps_mask(top, old, _CMP_GT_OQ);
        __m512 weight = _mm512_load_ps(t.weight + h);
        if (raised) {
            alignas(64) float factor[16];
            const __m512 f = _mm512_mask_mov_ps(_mm512_set1_ps(1.f), raised, exp_negative(_mm512_sub_ps(old, top)));
            _mm512_store_ps(factor, f);
            weight = _mm512_mul_ps(weight, f);
            _mm512_store_ps(t.total_weight + h, _mm512_mul_ps(_mm512_load_ps(t.total_weight + h), f));
            _mm512_store_ps(t.top + h, top);
            for (; raised; raised &= raised - 1) {
                const int i = __builtin_ctz(raised);
                for (float* row : {t.sum + size_t(h + i) * s.L, t.total_sum + size_t(h + i) * s.L})
                    for (int d = 0; d < s.L; d += 16) _mm512_store_ps(row + d, _mm512_mul_ps(_mm512_load_ps(row + d), _mm512_set1_ps(factor[i])));
            }
        }
        _mm512_store_ps(t.weight + h, _mm512_add_ps(weight, sum));
    }
}

// sum [R][16 Z columns] += weights [R] of `count` rows . rows
template <int Z, int R>
AVX512_INLINE void value_tile(const float* weights, int H, const float* rows, int D, int count, float* sum, int L) {
    __m512 acc[R][Z];
    for (int r = 0; r < R; ++r)
        for (int z = 0; z < Z; ++z) acc[r][z] = _mm512_setzero_ps();
    for (int j = 0; j < count; ++j) {
        __m512 v[Z];
#pragma GCC unroll 4
        for (int z = 0; z < Z; ++z) v[z] = _mm512_load_ps(rows + size_t(j) * D + 16 * z);
#pragma GCC unroll 16
        for (int r = 0; r < R; ++r) {
            const __m512 w = _mm512_set1_ps(weights[size_t(j) * H + r]);
#pragma GCC unroll 4
            for (int z = 0; z < Z; ++z) acc[r][z] = _mm512_fmadd_ps(v[z], w, acc[r][z]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int z = 0; z < Z; ++z) {
            float* o = sum + size_t(r) * L + 16 * z;
            _mm512_store_ps(o, _mm512_add_ps(_mm512_load_ps(o), acc[r][z]));
        }
}
template <int Z>
AVX512 void value_columns(const float* weights, const float* rows, int count, const Shape& s, float* sum) {
    int h = 0;
    for (; h + 6 <= s.heads; h += 6) value_tile<Z, 6>(weights + h, s.H, rows, s.D, count, sum + size_t(h) * s.L, s.L);
    for (; h < s.heads; ++h) value_tile<Z, 1>(weights + h, s.H, rows, s.D, count, sum + size_t(h) * s.L, s.L);
}

void step(const float* rows, int count, const Shape& s, Token& t, float* logits) {
    for (int h0 = 0; h0 < s.H; h0 += 64) {
        const float* q = t.q + size_t(h0) * s.D;
        switch (std::min(64, s.H - h0) / 16) {  // R fills the 32 registers
            case 1: score_block<1, 16>(q, rows, count, s.D, logits + h0, s.H); break;
            case 2: score_block<2, 12>(q, rows, count, s.D, logits + h0, s.H); break;
            case 3: score_block<3, 8>(q, rows, count, s.D, logits + h0, s.H); break;
            default: score_block<4, 6>(q, rows, count, s.D, logits + h0, s.H);
        }
    }
    soften(logits, count, s, t);
    for (int d = 0; d < s.L; d += 64) switch (std::min(64, s.L - d) / 16) {
            case 1: value_columns<1>(logits, rows + d, count, s, t.sum + d); break;
            case 2: value_columns<2>(logits, rows + d, count, s, t.sum + d); break;
            case 3: value_columns<3>(logits, rows + d, count, s, t.sum + d); break;
            default: value_columns<4>(logits, rows + d, count, s, t.sum + d);
        }
}

// The sums of a run into the total.
AVX512 void end_run(const Shape& s, Token& t) {
    const size_t all = size_t(s.H) * (s.L + 1);  // the weights are behind the rows, in both
    for (size_t i = 0; i < all; i += 16) {
        _mm512_store_ps(t.total_sum + i, _mm512_add_ps(_mm512_load_ps(t.total_sum + i), _mm512_load_ps(t.sum + i)));
        _mm512_store_ps(t.sum + i, _mm512_setzero_ps());
    }
}

void finish(const Shape& s, Token& t, float* y) {
    end_run(s, t);
    for (int h = 0; h < s.heads; ++h) {
        const float inverse = t.total_weight[h] > 0.f ? 1.f / t.total_weight[h] : 0.f;  // 0: a token that reads nothing
        for (int d = 0; d < s.latent; ++d) y[size_t(h) * s.latent + d] = t.total_sum[size_t(h) * s.L + d] * inverse;
    }
}

template <int CACHE>
void run(const float* ql, const float* qr, const void* c, const void* kr, const int32_t* idx, int m, int n, int k, int heads,
         int latent, int rope, float scale, float* y, float* scratch) {
    const Shape s(heads, latent, rope);
    float* rows = aligned(scratch);
    float* logits = rows + s.row_floats();
    float* tokens = logits + s.logit_floats();
    const int group = idx ? 1 : s.group();
    const size_t out = size_t(heads) * latent;
    for (int g = 0; g < m; g += group) {
        const int have = std::min(group, m - g);
        const auto token = [&](int i) { return Token(tokens + i * s.token_floats(), s); };
        for (int i = 0; i < have; ++i) {
            Token t = token(i);
            begin(ql + (g + i) * out, qr + size_t(g + i) * heads * rope, scale, s, t);
        }
        const int32_t* list = idx ? idx + size_t(g) * k : nullptr;
        int seen = n - m + g + have;  // by the last of them
        if (list) seen = int(std::find_if(list, list + k, [](int32_t j) { return j < 0; }) - list);
        for (int j = 0; j < seen; j += CHUNK) {
            const int count = std::min(CHUNK, seen - j);
            load_rows<CACHE>(c, kr, s, list ? list + j : nullptr, j, count, rows);
            for (int i = 0; i < have; ++i) {
                const int mine = std::min(count, seen - (have - 1 - i) - j);
                Token t = token(i);
                if (mine > 0) step(rows, mine, s, t, logits);
                if (j / CHUNK % RUN == RUN - 1) end_run(s, t);
            }
        }
        for (int i = 0; i < have; ++i) {
            Token t = token(i);
            finish(s, t, y + (g + i) * out);
        }
    }
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

size_t scratch_floats(int heads, int latent, int rope) {
    const Shape s(heads, latent, rope);
    return 16 + s.row_floats() + s.logit_floats() + s.group() * s.token_floats();
}

void dense(const float* ql, const float* qr, const void* c, const void* kr, int cache, int m, int n, int heads,
           int latent, int rope, float scale, float* y, float* scratch) {
    (cache == 0 ? run<0> : cache == 1 ? run<1> : run<2>)(ql, qr, c, kr, nullptr, m, n, 0, heads, latent, rope, scale, y, scratch);
}

void indexed(const float* ql, const float* qr, const void* c, const void* kr, int cache, const int32_t* idx, int m, int k,
             int heads, int latent, int rope, float scale, float* y, float* scratch) {
    (cache == 0 ? run<0> : cache == 1 ? run<1> : run<2>)(ql, qr, c, kr, idx, m, 0, k, heads, latent, rope, scale, y, scratch);
}

}  // namespace latent_attention_avx512
