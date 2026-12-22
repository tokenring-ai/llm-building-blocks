// See latent_attention_amx.h.
//
// All heads of a token read the same rows, so both halves of the work are matrix products, and CHUNK
// rows at a time go through both while they are in the cache of the core:
//
//   logits [rows][heads]  = rows [rows][width] . queries [width][heads]
//   sums   [heads][latent] += weights [heads][rows] . rows [rows][latent]
//
// A tile instruction multiplies bfloat16 numbers and adds up in float32. A bfloat16 holds 8 bits of a value;
// so every factor is a sum of such pieces, each the rounded rest of those before it: three for a query or a
// weight (24 bits, all of a float32), and one, two or three for a row of a bfloat16, float16 or float32
// cache. Products of pieces that together are below a float32's last bit are left out.
//
// The softmax goes along: the weights of a chunk are relative to the largest logit so far, and when a
// chunk raises that, the sums before it are scaled down.
#include "latent_attention_amx.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <sys/syscall.h>
#include <unistd.h>

#define TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,amx-tile,amx-bf16")))
#define TARGET_INLINE TARGET __attribute__((always_inline)) inline

namespace latent_attention_amx {
namespace {

constexpr int CHUNK = 128;  // rows; a multiple of 32
constexpr int RUN = 32;     // chunks summed before they are added to the total: short sums round less
constexpr int Q = 3;        // pieces of a query or a weight
constexpr int TILE = 512;   // bfloat16s of a tile, 16 rows of 32
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

// Pieces of a row, by the type of the cache. Piece i of a row meets the first Q - i pieces of the other factor.
constexpr int pieces(int cache) { return cache == 2 ? 1 : cache == 1 ? 2 : 3; }

inline int up(int v, int to) { return (v + to - 1) / to * to; }

struct Shape {
    int heads, latent, rope;
    int H, L, D;  // heads filled up to 16, latent to 32, and a whole row, each part filled up to 32
    Shape(int h, int l, int r) : heads(h), latent(l), rope(r), H(up(h, 16)), L(up(l, 32)), D(up(l, 32) + up(r, 32)) {}
    // in floats:
    size_t rows() const { return size_t(3) * CHUNK * D / 2; }
    size_t pairs() const { return size_t(3) * CHUNK * L / 2; }
    size_t logits() const { return size_t(CHUNK) * H; }
    size_t weights() const { return size_t(Q) * CHUNK * H / 2; }
    size_t queries() const { return size_t(Q) * H * D / 2; }
    size_t token() const { return queries() + size_t(H) * (1 + 2 * (L + 1)); }
    int group() const { return std::max(1, std::min(16, 256 / H)); }  // tokens that share a chunk
};

// What a chunk needs. Tiles lie one behind the other, each the 1,024 bytes of one tile register.
struct Work {
    uint16_t* rows;     // [piece][CHUNK][D]
    uint16_t* pairs;    // [16 columns][32 rows][piece][tile: 16 pairs of rows, 16 columns, the two rows]
    float* logits;      // [CHUNK][H], then the weights
    uint16_t* weights;  // [16 heads][32 rows][piece][tile: 16 heads, 32 rows]
};
struct Token {
    uint16_t* q;  // [16 heads][32 columns][piece][tile: 16 pairs of columns, 16 heads, the two columns]
    float *top, *sum, *weight, *total_sum, *total_weight;  // sums of a run of chunks, and of all before it
    Token(float* p, const Shape& s)
        : q(reinterpret_cast<uint16_t*>(p)), top(p + s.queries()), sum(top + s.H), weight(sum + size_t(s.H) * s.L),
          total_sum(weight + s.H), total_weight(total_sum + size_t(s.H) * s.L) {}
};

TARGET_INLINE __m512 widen_bf16(__m256i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)); }

// Rounds 32 floats to bfloat16 and leaves what was lost in their place.
TARGET_INLINE __m512i take_piece(__m512& lo, __m512& hi) {
    const __m512i p = reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(hi, lo));
    lo = _mm512_sub_ps(lo, widen_bf16(_mm512_castsi512_si256(p)));
    hi = _mm512_sub_ps(hi, widen_bf16(_mm512_extracti64x4_epi64(p, 1)));
    return p;
}

TARGET_INLINE void transpose16(__m512i (&r)[16]) {
    __m512i t[16];
    for (int i = 0; i < 16; i += 2) t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]), t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    for (int i = 0; i < 16; i += 4)
        for (int j = 0; j < 2; ++j) {
            r[i + 2 * j] = _mm512_unpacklo_epi64(t[i + j], t[i + 2 + j]);
            r[i + 2 * j + 1] = _mm512_unpackhi_epi64(t[i + j], t[i + 2 + j]);
        }
    for (int j = 0; j < 4; ++j) {
        const __m512i a = _mm512_shuffle_i32x4(r[j], r[4 + j], 0x88), b = _mm512_shuffle_i32x4(r[8 + j], r[12 + j], 0x88);
        const __m512i c = _mm512_shuffle_i32x4(r[j], r[4 + j], 0xdd), d = _mm512_shuffle_i32x4(r[8 + j], r[12 + j], 0xdd);
        t[j] = _mm512_shuffle_i32x4(a, b, 0x88), t[8 + j] = _mm512_shuffle_i32x4(a, b, 0xdd);
        t[4 + j] = _mm512_shuffle_i32x4(c, d, 0x88), t[12 + j] = _mm512_shuffle_i32x4(c, d, 0xdd);
    }
    std::copy(t, t + 16, r);
}

inline __mmask16 first(int count) { return count >= 16 ? 0xffff : count <= 0 ? 0 : __mmask16((1u << count) - 1); }

TARGET void begin(const float* ql, const float* qr, float scale, const Shape& s, Token& t) {
    const __m512 by = _mm512_set1_ps(scale);
    uint16_t* out = t.q;
    for (int h0 = 0; h0 < s.H; h0 += 16)
        for (int d0 = 0; d0 < s.D; d0 += 32) {
            __m512i piece[Q][16];
            for (int i = 0; i < 16; ++i) {
                const int h = h0 + i;
                const bool content = d0 < s.L;
                const int width = content ? s.latent : s.rope, d = content ? d0 : d0 - s.L;
                const __mmask16 k0 = h < s.heads ? first(width - d) : 0, k1 = h < s.heads ? first(width - d - 16) : 0;
                const float* from = (content ? ql : qr) + size_t(h) * width + d;
                __m512 lo = _mm512_maskz_mul_ps(k0, _mm512_maskz_loadu_ps(k0, from), by);
                __m512 hi = _mm512_maskz_mul_ps(k1, _mm512_maskz_loadu_ps(k1, from + 16), by);
                for (int p = 0; p < Q; ++p) piece[p][i] = take_piece(lo, hi);
            }
            for (int p = 0; p < Q; ++p) {
                transpose16(piece[p]);  // a pair of columns is one 32-bit element
                for (int i = 0; i < 16; ++i, out += 32) _mm512_store_si512(out, piece[p][i]);
            }
        }
    std::fill(t.top, t.top + s.H, NEG_INF);
    std::fill(t.sum, t.sum + 2 * size_t(s.H) * (s.L + 1), 0.f);  // and all that follows
}

// `width` values of a row -> its pieces, each filled up to 32.
template <int CACHE>
TARGET_INLINE void load_part(const void* p, size_t row, int width, uint16_t* out, size_t next_piece) {
    for (int d = 0; d < width; d += 32) {
        const size_t at = row * width + d;
        const int left = width - d;
        if constexpr (CACHE == 0) {
            const float* v = static_cast<const float*>(p) + at;
            __m512 lo = _mm512_maskz_loadu_ps(first(left), v), hi = _mm512_maskz_loadu_ps(first(left - 16), v + 16);
            for (int i = 0; i < 3; ++i) _mm512_store_si512(out + d + i * next_piece, take_piece(lo, hi));
        } else {
            const __mmask32 k = left >= 32 ? 0xffffffffu : (1u << left) - 1;
            const __m512i v = _mm512_maskz_loadu_epi16(k, static_cast<const uint16_t*>(p) + at);
            if constexpr (CACHE == 2) {
                _mm512_store_si512(out + d, v);
            } else {
                __m512 lo = _mm512_cvtph_ps(_mm512_castsi512_si256(v)), hi = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v, 1));
                for (int i = 0; i < 2; ++i) _mm512_store_si512(out + d + i * next_piece, take_piece(lo, hi));
            }
        }
    }
}

// Rows first .. first + count - 1, or the rows a list names, in both forms; filled up with zeros to a multiple of 32.
template <int CACHE>
TARGET void load_rows(const void* c, const void* kr, const Shape& s, const int32_t* list, int first_row, int count, const Work& w) {
    constexpr int P = pieces(CACHE);
    constexpr size_t BYTES = CACHE == 0 ? 4 : 2;
    const size_t next_piece = size_t(CHUNK) * s.D;
    const int all = up(count, 32);
    for (int j = 0; j < count; ++j) {
        const size_t row = list ? size_t(list[j]) : size_t(first_row) + j;
        if (list && j + 6 < count) {
            const char* next = static_cast<const char*>(c) + size_t(list[j + 6]) * s.latent * BYTES;
            for (size_t b = 0; b < s.latent * BYTES; b += 64) _mm_prefetch(next + b, _MM_HINT_T0);
            next = static_cast<const char*>(kr) + size_t(list[j + 6]) * s.rope * BYTES;
            for (size_t b = 0; b < s.rope * BYTES; b += 64) _mm_prefetch(next + b, _MM_HINT_T0);
        }
        load_part<CACHE>(c, row, s.latent, w.rows + size_t(j) * s.D, next_piece);
        load_part<CACHE>(kr, row, s.rope, w.rows + size_t(j) * s.D + s.L, next_piece);
    }
    for (int p = 0; p < P; ++p) std::fill(w.rows + p * next_piece + size_t(count) * s.D, w.rows + p * next_piece + size_t(all) * s.D, uint16_t(0));
    for (int p = 0; p < P; ++p)
        for (int j = 0; j < all; j += 2) {
            const uint16_t* a = w.rows + p * next_piece + size_t(j) * s.D;
            const uint16_t* b = a + s.D;
            for (int d = 0; d < s.L; d += 16) {
                const __m512i lo = _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(a + d)));
                const __m512i hi = _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(b + d)));
                uint16_t* to = w.pairs + ((size_t(d / 16) * (CHUNK / 32) + j / 32) * P + p) * TILE + j % 32 / 2 * 32;
                _mm512_store_si512(to, _mm512_or_si512(lo, _mm512_slli_epi32(hi, 16)));
            }
        }
}

// 32 rows against 16 heads, or 32 if TWO.
template <int P, bool TWO>
TARGET_INLINE void score_tiles(const uint16_t* q, const uint16_t* rows, const Shape& s, float* out) {
    const size_t next_piece = size_t(CHUNK) * s.D, next_heads = size_t(s.D / 32) * Q * TILE;
    const size_t stride = size_t(s.D) * 2;
    _tile_zero(0);
    _tile_zero(2);
    if (TWO) {
        _tile_zero(1);
        _tile_zero(3);
    }
    for (int d = 0; d < s.D; d += 32, q += Q * TILE)
#pragma GCC unroll 3
        for (int p = 0; p < P; ++p) {
            _tile_loadd(4, rows + p * next_piece + d, stride);
            _tile_loadd(5, rows + p * next_piece + 16 * size_t(s.D) + d, stride);
#pragma GCC unroll 3
            for (int i = 0; i < Q - p; ++i) {
                _tile_loadd(6, q + i * TILE, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(2, 5, 6);
                if (TWO) {
                    _tile_loadd(7, q + next_heads + i * TILE, 64);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_dpbf16ps(3, 5, 7);
                }
            }
        }
    const size_t to = size_t(s.H) * 4;
    _tile_stored(0, out, to);
    _tile_stored(2, out + 16 * size_t(s.H), to);
    if (TWO) {
        _tile_stored(1, out + 16, to);
        _tile_stored(3, out + 16 * size_t(s.H) + 16, to);
    }
}

// exp(x) for x <= 0, within about one unit in the last place; 0 below -80, which no sum here can show
// and which would lead to slow subnormal numbers.
TARGET_INLINE __m512 exp_negative(__m512 x) {
    const __mmask16 k = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-80.f), _CMP_GE_OQ);
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);  // ln 2 in two parts
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.f / 5040);  // Taylor: |r| <= 0.35, the term left out is below 6e-9
    for (float term : {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(term));
    return _mm512_maskz_scalef_ps(k, p, n);
}

// Logits [count][H] -> weights relative to the largest so far, and everything before them brought to that.
TARGET void soften(float* logits, int count, const Shape& s, Token& t) {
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

// Weights [rows][H] -> pieces, turned to [heads][rows].
TARGET void turn_weights(const float* from, int all, const Shape& s, uint16_t* out) {
    for (int h = 0; h < s.H; h += 16)
        for (int j = 0; j < all; j += 32) {
            __m512i half[2][16];
            for (int i = 0; i < 32; ++i) half[i / 16][i % 16] = _mm512_load_si512(from + size_t(j + i) * s.H + h);
            transpose16(half[0]);
            transpose16(half[1]);
            uint16_t* to = out + (size_t(h / 16) * (CHUNK / 32) + j / 32) * Q * TILE;
            for (int i = 0; i < 16; ++i) {
                __m512 lo = _mm512_castsi512_ps(half[0][i]), hi = _mm512_castsi512_ps(half[1][i]);
                for (int p = 0; p < Q; ++p) _mm512_store_si512(to + p * TILE + i * 32, take_piece(lo, hi));
            }
        }
}

// 16 heads, or 32 if TWO, by 32 columns: sum += weights . rows
template <int P, bool TWO>
TARGET_INLINE void value_tiles(const uint16_t* weights, const uint16_t* pairs, int all, float* sum, int L) {
    constexpr size_t NEXT = size_t(CHUNK / 32) * TILE;  // of one piece, to the next 16 columns or heads
    _tile_zero(0);
    _tile_zero(1);
    if (TWO) {
        _tile_zero(2);
        _tile_zero(3);
    }
    for (int j = 0; j < all; j += 32, weights += Q * TILE, pairs += P * TILE)
#pragma GCC unroll 3
        for (int p = 0; p < P; ++p) {
            _tile_loadd(6, pairs + p * TILE, 64);
            _tile_loadd(7, pairs + NEXT * P + p * TILE, 64);
#pragma GCC unroll 3
            for (int i = 0; i < Q - p; ++i) {
                _tile_loadd(4, weights + i * TILE, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(1, 4, 7);
                if (TWO) {
                    _tile_loadd(5, weights + NEXT * Q + i * TILE, 64);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
            }
        }
    alignas(64) float part[TWO ? 2 : 1][16][32];
    _tile_stored(0, part[0], 128);
    _tile_stored(1, part[0][0] + 16, 128);
    if (TWO) {
        _tile_stored(2, part[TWO], 128);
        _tile_stored(3, part[TWO][0] + 16, 128);
    }
    for (int h = 0; h < (TWO ? 32 : 16); ++h)
        for (int d = 0; d < 32; d += 16) {
            float* o = sum + size_t(h) * L + d;
            _mm512_store_ps(o, _mm512_add_ps(_mm512_load_ps(o), _mm512_load_ps(part[h / 16][h % 16] + d)));
        }
}

template <int P>
TARGET void step(const Work& w, int count, const Shape& s, Token& t) {
    const int all = up(count, 32);
    for (int h = 0; h < s.H; h += 32)
        for (int j = 0; j < all; j += 32) {
            const uint16_t* q = t.q + size_t(h / 16) * (s.D / 32) * Q * TILE;
            const uint16_t* rows = w.rows + size_t(j) * s.D;
            float* out = w.logits + size_t(j) * s.H + h;
            if (h + 16 < s.H) score_tiles<P, true>(q, rows, s, out);
            else score_tiles<P, false>(q, rows, s, out);
        }
    soften(w.logits, count, s, t);
    std::fill(w.logits + size_t(count) * s.H, w.logits + size_t(all) * s.H, 0.f);
    turn_weights(w.logits, all, s, w.weights);
    for (int h = 0; h < s.H; h += 32)
        for (int d = 0; d < s.L; d += 32) {
            const uint16_t* weights = w.weights + size_t(h / 16) * (CHUNK / 32) * Q * TILE;
            const uint16_t* pairs = w.pairs + size_t(d / 16) * (CHUNK / 32) * P * TILE;
            float* sum = t.sum + size_t(h) * s.L + d;
            if (h + 16 < s.H) value_tiles<P, true>(weights, pairs, all, sum, s.L);
            else value_tiles<P, false>(weights, pairs, all, sum, s.L);
        }
}

// The sums of a run into the total.
TARGET void end_run(const Shape& s, Token& t) {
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

TARGET void configure() {
    struct alignas(64) {
        uint8_t palette = 1, start_row = 0, zero[14] = {};
        uint16_t bytes[16] = {64, 64, 64, 64, 64, 64, 64, 64};
        uint8_t rows[16] = {16, 16, 16, 16, 16, 16, 16, 16};
    } config;
    _tile_loadconfig(&config);
}
TARGET void release() { _tile_release(); }

template <int CACHE>
void run(const float* ql, const float* qr, const void* c, const void* kr, const int32_t* idx, int m, int n, int k, int heads,
         int latent, int rope, float scale, float* y, float* scratch) {
    const Shape s(heads, latent, rope);
    float* p = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(scratch) + 63) & ~uintptr_t(63));
    Work w;
    w.rows = reinterpret_cast<uint16_t*>(p), p += s.rows();
    w.pairs = reinterpret_cast<uint16_t*>(p), p += s.pairs();
    w.logits = p, p += s.logits();
    w.weights = reinterpret_cast<uint16_t*>(p), p += s.weights();
    const auto token = [&](int i) { return Token(p + i * s.token(), s); };
    const int group = idx ? 1 : s.group();
    const size_t out = size_t(heads) * latent;
    configure();
    for (int g = 0; g < m; g += group) {
        const int have = std::min(group, m - g);
        for (int i = 0; i < have; ++i) {
            Token t = token(i);
            begin(ql + (g + i) * out, qr + size_t(g + i) * heads * rope, scale, s, t);
        }
        const int32_t* list = idx ? idx + size_t(g) * k : nullptr;
        int seen = n - m + g + have;  // by the last of them
        if (list) seen = int(std::find_if(list, list + k, [](int32_t j) { return j < 0; }) - list);
        for (int j = 0; j < seen; j += CHUNK) {
            const int count = std::min(CHUNK, seen - j);
            load_rows<CACHE>(c, kr, s, list ? list + j : nullptr, j, count, w);
            for (int i = 0; i < have; ++i) {
                const int mine = std::min(count, seen - (have - 1 - i) - j);
                Token t = token(i);
                if (mine > 0) step<pieces(CACHE)>(w, mine, s, t);
                if (j / CHUNK % RUN == RUN - 1) end_run(s, t);
            }
        }
        for (int i = 0; i < have; ++i) {
            Token t = token(i);
            finish(s, t, y + (g + i) * out);
        }
    }
    release();
}

}  // namespace

bool available() {
    static const bool ok = [] {
        unsigned a = 7, b, c = 0, d;
        __asm__("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
        const bool amx = (d >> 22 & 1) && (d >> 24 & 1);  // AMX-BF16, AMX-TILE
        // ARCH_REQ_XCOMP_PERM for the tile data
        return amx && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512bf16") && syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    }();
    return ok;
}

size_t scratch_floats(int heads, int latent, int rope) {
    const Shape s(heads, latent, rope);
    return 16 + s.rows() + s.pairs() + s.logits() + s.weights() + s.group() * s.token();
}

void dense(const float* ql, const float* qr, const void* c, const void* kr, int cache, int m, int n, int heads,
           int latent, int rope, float scale, float* y, float* scratch) {
    (cache == 0 ? run<0> : cache == 1 ? run<1> : run<2>)(ql, qr, c, kr, nullptr, m, n, 0, heads, latent, rope, scale, y, scratch);
}

void indexed(const float* ql, const float* qr, const void* c, const void* kr, int cache, const int32_t* idx, int m, int k,
             int heads, int latent, int rope, float scale, float* y, float* scratch) {
    (cache == 0 ? run<0> : cache == 1 ? run<1> : run<2>)(ql, qr, c, kr, idx, m, 0, k, heads, latent, rope, scale, y, scratch);
}

}  // namespace latent_attention_amx
