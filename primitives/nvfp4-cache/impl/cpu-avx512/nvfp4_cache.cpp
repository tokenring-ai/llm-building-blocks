// Encoding takes a block of 16 channels at a time. Attention takes several tokens together, up to about 1 MB of outputs, and
// walks once over the union of their lists, 64 positions at a time. For each 64 positions and head of the cache:
//
//   1. the logits: 6 queries by 64 keys at a time from a decoded and transposed copy of the keys, or, for a few
//      queries, plain dot products straight from the codes;
//   2. their exponentials, as e^s = 2^i e^f, for the positions that are on a query's own list. A row of outputs has a power of two in
//      front, which grows with the largest i seen so far. Growing it multiplies by a power of two, which is exact, so the
//      order in which the logits rise costs no accuracy;
//   3. weights times values, 6 queries by 64 channels at a time.
//
// The outputs are divided by the sum of the weights at the end.
//
// Two channels share a byte. So inside, 32 channels are two vectors, the 16 even ones and the 16 odd ones: a table lookup
// in the low and one in the high halves of 16 bytes give both, without a shuffle. Queries and outputs are kept in that order too.
#include "nvfp4_cache.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE AVX512 __attribute__((always_inline)) inline

namespace nvfp4_cache_avx512 {
namespace {

constexpr int STEP = 64;             // positions taken together
constexpr int FEW = 12;              // up to this many queries a cache head: dot products from the codes
constexpr int AHEAD = 8;             // positions that are fetched ahead
constexpr int NOTHING = -(1 << 28);  // the exponent of a row that has seen nothing yet

// What the 128 codes of a scale stand for: E4M3 without a sign. The last is no number and stands for 0 here.
struct Scales {
    float f[128];
    constexpr Scales() : f() {
        for (int c = 0; c < 127; ++c) {
            float x = c < 8 ? float(c) / 512 : float(8 + c % 8) / 1024;
            for (int e = 1; e < c / 8; ++e) x *= 2;
            f[c] = c < 8 ? x : x * 2;
        }
    }
};
constexpr Scales SCALE;
static_assert(SCALE.f[1] == 1.f / 512 && SCALE.f[8] == 1.f / 64 && SCALE.f[56] == 1.f && SCALE.f[126] == 448.f);

INLINE __m512 e2m1() {
    return _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
}

int row_bytes(int dim) { return dim / 16 * 9; }
int padded(int dim) { return (dim + 31) & ~31; }
int tokens_together(const Shape& s) {
    const size_t token = size_t(s.heads) * padded(s.dim) * 4;
    return int(std::max<size_t>(1, std::min<size_t>(size_t(s.m), (size_t(1) << 20) / token)));
}

// ---- Encoding ----

// x >= 0 to the nearest E4M3 number, halves to even, as its code; 126 at most.
inline uint8_t scale_code(float x) {
    if (!(x < 448.f)) return 126;
    if (x < 0x1p-6f) return uint8_t(_mm_cvtss_si32(_mm_set_ss(x * 512.f)));  // 8 is the code of 2^-6
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7ffff + (u >> 20 & 1);
    return uint8_t(std::min<uint32_t>((u >> 20) - (120 << 3), 126));
}

AVX512 void encode_row(const float* x, int dim, uint8_t* out) {
    const __m512 magnitude = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    uint8_t* scales = out + dim / 2;
    for (int b = 0; b < dim / 16; ++b) {
        const __m512 v = _mm512_loadu_ps(x + 16 * b);
        const __m512 a = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), _mm512_castps_si512(magnitude)));
        const uint8_t code = scale_code(_mm512_reduce_max_ps(a) / 6.f);
        scales[b] = code;
        if (!code) {
            std::memset(out + 8 * b, 0, 8);
            continue;
        }
        const __m512 r = _mm512_div_ps(a, _mm512_set1_ps(SCALE.f[code]));
        // The middle between two codes goes to the even one: up from 0.75, 1.75 and 3.5, down from the others.
        __m512i c = _mm512_setzero_si512();
        const __m512i one = _mm512_set1_epi32(1);
        constexpr float down[4] = {0.25f, 1.25f, 2.5f, 5.f}, up[3] = {0.75f, 1.75f, 3.5f};
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) c = _mm512_mask_add_epi32(c, _mm512_cmp_ps_mask(r, _mm512_set1_ps(down[i]), _CMP_GT_OQ), c, one);
#pragma GCC unroll 3
        for (int i = 0; i < 3; ++i) c = _mm512_mask_add_epi32(c, _mm512_cmp_ps_mask(r, _mm512_set1_ps(up[i]), _CMP_GE_OQ), c, one);
        c = _mm512_mask_add_epi32(c, _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_LT_OQ), c, _mm512_set1_epi32(8));
        const __m512i pairs = _mm512_or_si512(c, _mm512_srli_epi64(c, 28));  // the odd channel of a pair to bits 4 .. 7 of the even one
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 8 * b), _mm512_cvtepi64_epi8(pairs));
    }
}

// ---- Reading a row ----

struct Row {
    const uint8_t* codes;
    const uint8_t* scales;
};

// Channels c .. c + 31, the even and the odd ones; with half set only c .. c + 15, and zeros.
template <bool HALF>
INLINE void load(const Row& r, int c, __m512& even, __m512& odd) {
    const __m128i* p = reinterpret_cast<const __m128i*>(r.codes + c / 2);
    const __m512i b = _mm512_cvtepu8_epi32(HALF ? _mm_loadl_epi64(p) : _mm_loadu_si128(p));
    const uint8_t* d = r.scales + c / 16;
    const __m512 first = _mm512_set1_ps(SCALE.f[d[0] & 127]);
    const __m512 scale = HALF ? _mm512_maskz_mov_ps(0x00ff, first) : _mm512_mask_broadcastss_ps(first, 0xff00, _mm_load_ss(&SCALE.f[d[1] & 127]));
    even = _mm512_mul_ps(_mm512_permutexvar_ps(b, e2m1()), scale);  // it looks at the low four bits only
    odd = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b, 4), e2m1()), scale);
}

// dim floats to and from the inner order.
AVX512 void split(const float* x, int dim, float* out) {
    const __m512i e = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i o = _mm512_or_si512(e, _mm512_set1_epi32(1));
    for (int c = 0; c < dim; c += 32) {
        const __m512 a = _mm512_loadu_ps(x + c), b = c + 16 < dim ? _mm512_loadu_ps(x + c + 16) : _mm512_setzero_ps();
        _mm512_store_ps(out + c, _mm512_permutex2var_ps(a, e, b));
        _mm512_store_ps(out + c + 16, _mm512_permutex2var_ps(a, o, b));
    }
}
AVX512 void join(__m512 even, __m512 odd, bool half, float* out) {
    const __m512i a = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    _mm512_storeu_ps(out, _mm512_permutex2var_ps(even, a, odd));
    if (!half) _mm512_storeu_ps(out + 16, _mm512_permutex2var_ps(even, _mm512_add_epi32(a, _mm512_set1_epi32(8)), odd));
}

// One head of the cache.
struct Head {
    const uint8_t* p;
    size_t stride;
    int dim;
    Row row(int j) const { return {p + size_t(j) * stride, p + size_t(j) * stride + dim / 2}; }
    void prefetch(int j) const {
        for (int b = 0; b < row_bytes(dim); b += 64) _mm_prefetch(p + size_t(j) * stride + b, _MM_HINT_T0);
        _mm_prefetch(p + size_t(j) * stride + row_bytes(dim) - 1, _MM_HINT_T0);
    }
};
Head head_of(const uint8_t* cache, const Shape& s, int kv) {
    return {cache + size_t(kv) * row_bytes(s.dim), size_t(s.kv_heads) * row_bytes(s.dim), s.dim};
}

INLINE void transpose(__m512 (&a)[16]) {
    __m512 b[16];
#pragma GCC unroll 8
    for (int i = 0; i < 16; i += 2) {
        b[i] = _mm512_unpacklo_ps(a[i], a[i + 1]);
        b[i + 1] = _mm512_unpackhi_ps(a[i], a[i + 1]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 16; i += 4)
#pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            const __m512d x = _mm512_castps_pd(b[i + k]), y = _mm512_castps_pd(b[i + k + 2]);
            a[i + 2 * k] = _mm512_castpd_ps(_mm512_unpacklo_pd(x, y));
            a[i + 2 * k + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(x, y));
        }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const __m512 p = _mm512_shuffle_f32x4(a[i], a[i + 4], 0x88), q = _mm512_shuffle_f32x4(a[i], a[i + 4], 0xdd);
        const __m512 r = _mm512_shuffle_f32x4(a[i + 8], a[i + 12], 0x88), s = _mm512_shuffle_f32x4(a[i + 8], a[i + 12], 0xdd);
        b[i] = _mm512_shuffle_f32x4(p, r, 0x88);
        b[i + 8] = _mm512_shuffle_f32x4(p, r, 0xdd);
        b[i + 4] = _mm512_shuffle_f32x4(q, s, 0x88);
        b[i + 12] = _mm512_shuffle_f32x4(q, s, 0xdd);
    }
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) a[i] = b[i];
}

// The keys at `at` -> out [padded dim][64], zeros where there is no key.
AVX512 void transposed(const Head& k, const int32_t* at, int count, int dim, float* out) {
    for (int g = 0; g < STEP; g += 16) {
        for (int i = g; i < std::min(g + 16, count); ++i) k.prefetch(at[i]);
        for (int c = 0; c < dim; c += 32) {
            const bool half = c + 16 >= dim;
            __m512 a[16], b[16];
            for (int i = 0; i < 16; ++i) {
                if (g + i >= count) a[i] = b[i] = _mm512_setzero_ps();
                else if (half) load<true>(k.row(at[g + i]), c, a[i], b[i]);
                else load<false>(k.row(at[g + i]), c, a[i], b[i]);
            }
            transpose(a);
            transpose(b);
            for (int i = 0; i < 16; ++i) _mm512_store_ps(out + (c + i) * STEP + g, a[i]);
            for (int i = 0; i < 16; ++i) _mm512_store_ps(out + (c + 16 + i) * STEP + g, b[i]);
        }
    }
}

// The values at `at`, [count][padded dim].
AVX512 void decoded(const Head& v, const int32_t* at, int count, int dim, float* out) {
    for (int j = 0; j < count; ++j) {
        if (j + AHEAD < count) v.prefetch(at[j + AHEAD]);
        const Row r = v.row(at[j]);
        for (int c = 0; c < dim; c += 32) {
            __m512 a, b;
            if (c + 16 >= dim) load<true>(r, c, a, b);
            else load<false>(r, c, a, b);
            _mm512_store_ps(out + j * padded(dim) + c, a);
            _mm512_store_ps(out + j * padded(dim) + c + 16, b);
        }
    }
}

// ---- 1. Logits ----

// s[r][0..63] = q[r] . key for R queries.
template <int R>
AVX512 void logits_tile(const float* const* q, const float* keys, int width, float* s) {
    __m512 a[R][4];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) a[r][i] = _mm512_setzero_ps();
    for (int d = 0; d < width; ++d) {
        __m512 k[4];
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) k[i] = _mm512_load_ps(keys + d * STEP + 16 * i);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m512 x = _mm512_set1_ps(q[r][d]);
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) a[r][i] = _mm512_fmadd_ps(x, k[i], a[r][i]);
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) _mm512_store_ps(s + r * STEP + 16 * i, a[r][i]);
}

// The 16 sums of 16 vectors.
INLINE __m512 sums(__m512 (&a)[16]) {
    __m512 b[8], c[4];
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) b[i] = _mm512_add_ps(_mm512_unpacklo_ps(a[2 * i], a[2 * i + 1]), _mm512_unpackhi_ps(a[2 * i], a[2 * i + 1]));
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const __m512d x = _mm512_castps_pd(b[2 * i]), y = _mm512_castps_pd(b[2 * i + 1]);
        c[i] = _mm512_add_ps(_mm512_castpd_ps(_mm512_unpacklo_pd(x, y)), _mm512_castpd_ps(_mm512_unpackhi_pd(x, y)));
    }
    // c[i] holds, four times over, parts of the sums 4 i .. 4 i + 3
    const __m512 p = _mm512_add_ps(_mm512_shuffle_f32x4(c[0], c[1], 0x88), _mm512_shuffle_f32x4(c[0], c[1], 0xdd));
    const __m512 q = _mm512_add_ps(_mm512_shuffle_f32x4(c[2], c[3], 0x88), _mm512_shuffle_f32x4(c[2], c[3], 0xdd));
    return _mm512_add_ps(_mm512_shuffle_f32x4(p, q, 0x88), _mm512_shuffle_f32x4(p, q, 0xdd));
}

// The same for R <= FEW queries straight from the codes, K keys at a time.
template <int R, int K>
AVX512 void logits_dot(const float* const* q, const Head& k, const int32_t* at, int count, int dim, float* s) {
    static_assert(R * K <= 16, "one sum for each query and key");
    for (int g = 0; g < count; g += K) {
        const int have = std::min(K, count - g);
        __m512 a[16];
#pragma GCC unroll 16
        for (int i = 0; i < 16; ++i) a[i] = _mm512_setzero_ps();
        Row row[K];
        for (int i = 0; i < K; ++i) {
            row[i] = k.row(at[g + std::min(i, have - 1)]);
            if (g + i + AHEAD < count) k.prefetch(at[g + i + AHEAD]);
        }
        const auto channels = [&](int c, auto half) __attribute__((always_inline, target("avx512f"))) {
#pragma GCC unroll 16
            for (int i = 0; i < K; ++i) {
                __m512 even, odd;
                load<decltype(half)::value>(row[i], c, even, odd);
#pragma GCC unroll 16
                for (int r = 0; r < R; ++r) {
                    a[r * K + i] = _mm512_fmadd_ps(even, _mm512_load_ps(q[r] + c), a[r * K + i]);
                    a[r * K + i] = _mm512_fmadd_ps(odd, _mm512_load_ps(q[r] + c + 16), a[r * K + i]);
                }
            }
        };
        int c = 0;
        for (; c + 16 < dim; c += 32) channels(c, std::false_type());
        if (c < dim) channels(c, std::true_type());
        alignas(64) float t[16];
        _mm512_store_ps(t, sums(a));
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < have; ++i) s[r * STEP + g + i] = t[r * K + i];
    }
}

// ---- 2. Weights ----

// One row of 64 logits -> weights times 2^-exponent, 0 for those not in `seen`; adds them to `sum`.
AVX512 void weights(float* s, uint64_t seen, float scale, float* out, int width, float* sum, int* exponent) {
    __m512 p[4];
    __m512i e[4];
    __m512i top = _mm512_set1_epi32(NOTHING);
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const __mmask16 on = __mmask16(seen >> (16 * i));
        const __m512 x = _mm512_mul_ps(_mm512_maskz_load_ps(on, s + 16 * i), _mm512_set1_ps(scale));
        const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 f = _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.62e4p-1f), x);  // ln 2 in two parts, the first with few bits
        f = _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.7f7d1cp-20f), f);
        __m512 y = _mm512_set1_ps(1.f / 5040.f);
#pragma GCC unroll 8
        for (int j = 0; j < 7; ++j) {
            constexpr float c[7] = {1.f / 720.f, 1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f, 1.f, 1.f};
            y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(c[j]));
        }
        p[i] = y;
        e[i] = _mm512_cvtps_epi32(k);
        top = _mm512_mask_max_epi32(top, on, top, e[i]);
    }
    const int largest = _mm512_reduce_max_epi32(top);
    if (largest > *exponent) {
        const __m512 down = _mm512_set1_ps(float(*exponent - largest));
        for (int c = 0; c < width; c += 16) _mm512_store_ps(out + c, _mm512_scalef_ps(_mm512_load_ps(out + c), down));
        *sum = _mm512_cvtss_f32(_mm512_scalef_ps(_mm512_set1_ps(*sum), down));
        *exponent = largest;
    }
    __m512 total = _mm512_setzero_ps();
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const __m512 w = _mm512_maskz_scalef_ps(__mmask16(seen >> (16 * i)), p[i], _mm512_cvtepi32_ps(_mm512_sub_epi32(e[i], _mm512_set1_epi32(*exponent))));
        _mm512_store_ps(s + 16 * i, w);
        total = _mm512_add_ps(total, w);
    }
    *sum += _mm512_reduce_add_ps(total);
}

// ---- 3. Weights times values ----

// y[r][c .. c + 32 V) += sum over j of w[r][j] * value j, for R queries. The values are decoded already, or not.
template <bool DECODED, bool HALF, int R, int V>
AVX512 void values_tile(const float* w, const float* floats, const Row* rows, int c, int count, int width, float* const* y) {
    __m512 a[R][2 * V];
#pragma GCC unroll 12
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 2 * V; ++i) a[r][i] = _mm512_setzero_ps();  // y is added at the end: over a long cache that rounds less
    for (int j = 0; j < count; ++j) {
        __m512 v[2 * V];
#pragma GCC unroll 2
        for (int i = 0; i < V; ++i) {
            if (DECODED) {
                v[2 * i] = _mm512_load_ps(floats + size_t(j) * width + c + 32 * i);
                v[2 * i + 1] = _mm512_load_ps(floats + size_t(j) * width + c + 32 * i + 16);
            } else {
                load<HALF>(rows[j], c + 32 * i, v[2 * i], v[2 * i + 1]);
            }
        }
#pragma GCC unroll 12
        for (int r = 0; r < R; ++r) {
            const __m512 x = _mm512_set1_ps(w[r * STEP + j]);
#pragma GCC unroll 4
            for (int i = 0; i < 2 * V; ++i) a[r][i] = _mm512_fmadd_ps(x, v[i], a[r][i]);
        }
    }
#pragma GCC unroll 12
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 2 * V; ++i) _mm512_store_ps(y[r] + c + 16 * i, _mm512_add_ps(_mm512_load_ps(y[r] + c + 16 * i), a[r][i]));
}

// ---- One step of the union of the lists ----

struct Work {
    float* y;        // [token][heads][padded dim]
    float* q;        // the same
    float* sum;      // [token][heads]
    int* exponent;   // [token][heads]
    float* keys;     // [padded dim][64]
    float* values;   // [64][padded dim]
    float* s;        // [queries of a cache head][64]
    int* next;       // [token]: how far its list is read
    uint64_t* seen;  // [token]: which of the 64 positions are on its list
};

// Calls f with a constant R for a number of queries from 1 to MAX.
template <int MAX, class F>
INLINE void with_count(int n, F&& f) {
    if constexpr (MAX > 0) {
        if (n == MAX) f(std::integral_constant<int, MAX>());
        else with_count<MAX - 1>(n, f);
    }
}

AVX512 void step(const Shape& s, const uint8_t* ks, const uint8_t* vs, const int32_t* at, int count, int tokens, int first_kv, int count_kv, const Work& w) {
    const int group = s.heads / s.kv_heads, rows = tokens * group, width = padded(s.dim);
    const bool few = rows <= FEW;
    for (int kv = first_kv; kv < first_kv + count_kv; ++kv) {
        const Head k = head_of(ks, s, kv), v = head_of(vs, s, kv);
        const auto place = [&](int r) { return size_t(r / group) * s.heads + kv * group + r % group; };
        if (few) {
            const float* in[FEW];
            for (int r = 0; r < rows; ++r) in[r] = w.q + place(r) * width;
            with_count<FEW>(rows, [&](auto R) __attribute__((target("avx512f"))) { logits_dot<R.value, 16 / R.value>(in, k, at, count, s.dim, w.s); });
        } else {
            transposed(k, at, count, s.dim, w.keys);
            for (int r = 0; r < rows; r += 6) {
                const float* in[6];
                const int tile = std::min(6, rows - r);
                for (int i = 0; i < tile; ++i) in[i] = w.q + place(r + i) * width;
                with_count<6>(tile, [&](auto R) __attribute__((target("avx512f"))) { logits_tile<R.value>(in, w.keys, width, w.s + r * STEP); });
            }
        }
        for (int r = 0; r < rows; ++r) {
            const size_t i = place(r);
            if (w.seen[r / group]) weights(w.s + r * STEP, w.seen[r / group], s.scale, w.y + i * width, width, w.sum + i, w.exponent + i);
            else std::memset(w.s + r * STEP, 0, STEP * sizeof(float));
        }
        if (few) {
            Row row[STEP];
            float* out[FEW];
            for (int r = 0; r < rows; ++r) out[r] = w.y + place(r) * width;
            for (int j = 0; j < count; j += 16) {  // by 16 positions, which stay in the first cache while the channels are walked
                const int n = std::min(16, count - j);
                for (int i = 0; i < n; ++i) {
                    row[i] = v.row(at[j + i]);
                    v.prefetch(at[j + i]);
                }
                with_count<FEW>(rows, [&](auto R) __attribute__((target("avx512f"))) {
                    constexpr int V = R.value <= 6 ? 2 : 1;
                    int c = 0;
                    for (; c + 32 * V <= s.dim; c += 32 * V) values_tile<false, false, R.value, V>(w.s + j, nullptr, row, c, n, width, out);
                    if (V == 2 && c + 32 <= s.dim) values_tile<false, false, R.value, 1>(w.s + j, nullptr, row, c, n, width, out), c += 32;
                    if (c < s.dim) values_tile<false, true, R.value, 1>(w.s + j, nullptr, row, c, n, width, out);
                });
            }
        } else {
            decoded(v, at, count, s.dim, w.values);
            for (int r = 0; r < rows; r += 6) {
                float* out[6];
                const int tile = std::min(6, rows - r);
                for (int i = 0; i < tile; ++i) out[i] = w.y + place(r + i) * width;
                with_count<6>(tile, [&](auto R) __attribute__((target("avx512f"))) {
                    int c = 0;
                    for (; c + 64 <= width; c += 64) values_tile<true, false, R.value, 2>(w.s + r * STEP, w.values, nullptr, c, count, width, out);
                    if (c < width) values_tile<true, false, R.value, 1>(w.s + r * STEP, w.values, nullptr, c, count, width, out);
                });
            }
        }
    }
}

// The next positions, 64 at most, that are on the list of some token, and on whose.
AVX512 int next_positions(const Shape& s, const int32_t* idx, int tokens, const Work& w, int32_t* at) {
    const auto list = [&](int t) { return idx + size_t(t) * s.k; };
    if (tokens == 1) {
        int n = 0;
        for (int& i = w.next[0]; n < STEP && i < s.k && list(0)[i] >= 0; ++i) at[n++] = list(0)[i];
        w.seen[0] = n == STEP ? ~uint64_t(0) : (uint64_t(1) << n) - 1;
        return n;
    }
    std::memset(w.seen, 0, size_t(tokens) * sizeof(uint64_t));
    int first = INT32_MAX, n = 0;
    for (int t = 0; t < tokens; ++t)
        if (w.next[t] < s.k && list(t)[w.next[t]] >= 0) first = std::min(first, list(t)[w.next[t]]);
    // Positions first .. first + 511 as bits: those of all lists together, cut off after 64 of them, and those of each.
    if (first == INT32_MAX) return 0;
    uint64_t any[8] = {};
    for (int t = 0; t < tokens; ++t)
        for (int i = w.next[t]; i < s.k && i < w.next[t] + STEP && list(t)[i] >= 0 && list(t)[i] - first < 512; ++i) {
            const int j = list(t)[i] - first;
            any[j / 64] |= uint64_t(1) << j % 64;
        }
    uint8_t slot[512];
    int end = first;
    for (int word = 0; word < 8 && n < STEP; ++word)
        for (uint64_t bits = any[word]; bits && n < STEP; bits &= bits - 1) {
            const int j = word * 64 + __builtin_ctzll(bits);
            slot[j] = uint8_t(n);
            at[n++] = first + j;
            end = first + j + 1;
        }
    for (int t = 0; t < tokens; ++t)
        for (int& i = w.next[t]; i < s.k && list(t)[i] >= 0 && list(t)[i] < end; ++i) w.seen[t] |= uint64_t(1) << slot[list(t)[i] - first];
    return n;
}

size_t lines(size_t bytes) { return (bytes + 63) & ~size_t(63); }

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void encode(const float* x, int64_t rows, int dim, uint8_t* out) {
    for (int64_t i = 0; i < rows; ++i) encode_row(x + i * dim, dim, out + i * row_bytes(dim));
}

AVX512 void decode(const uint8_t* in, int64_t rows, int dim, float* x) {
    for (int64_t i = 0; i < rows; ++i) {
        const Row r = {in + i * row_bytes(dim), in + i * row_bytes(dim) + dim / 2};
        for (int c = 0; c < dim; c += 32) {
            __m512 even, odd;
            if (c + 16 >= dim) load<true>(r, c, even, odd);
            else load<false>(r, c, even, odd);
            join(even, odd, c + 16 >= dim, x + i * dim + c);
        }
    }
}

size_t scratch_bytes(const Shape& s) {
    const size_t tokens = size_t(tokens_together(s)), rows = tokens * s.heads, width = padded(s.dim);
    return 2 * rows * width * 4 + 2 * lines(rows * 4) + 2 * STEP * width * 4 + rows / s.kv_heads * STEP * 4 + lines(tokens * 4) + lines(tokens * 8);
}

AVX512 void attend(const Shape& s, const float* q, const uint8_t* keys, const uint8_t* values, const int32_t* idx, float* y, void* scratch,
                   int first_kv, int count_kv) {
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);  // flush to zero, denormals are zero: weights fade into the subnormals, which are slow
    const int together = tokens_together(s), width = padded(s.dim), group = s.heads / s.kv_heads;
    const size_t rows = size_t(together) * s.heads;
    char* free = static_cast<char*>(scratch);
    const auto take = [&](size_t bytes) {
        char* p = free;
        free += lines(bytes);
        return static_cast<void*>(p);
    };
    Work w;
    w.y = static_cast<float*>(take(rows * width * 4));
    w.q = static_cast<float*>(take(rows * width * 4));
    w.sum = static_cast<float*>(take(rows * 4));
    w.exponent = static_cast<int*>(take(rows * 4));
    w.keys = static_cast<float*>(take(size_t(STEP) * width * 4));
    w.values = static_cast<float*>(take(size_t(STEP) * width * 4));
    w.s = static_cast<float*>(take(rows / s.kv_heads * STEP * 4));
    w.next = static_cast<int*>(take(size_t(together) * 4));
    w.seen = static_cast<uint64_t*>(take(size_t(together) * 8));

    for (int t = 0; t < s.m; t += together) {
        const int tokens = std::min(together, s.m - t);
        const auto each_row = [&](auto&& f) {
            for (int i = 0; i < tokens; ++i)
                for (int h = first_kv * group; h < (first_kv + count_kv) * group; ++h) f(size_t(i) * s.heads + h);
        };
        each_row([&](size_t r) {
            w.sum[r] = 0.f;
            w.exponent[r] = NOTHING;
            split(q + (size_t(t) * s.heads + r) * s.dim, s.dim, w.q + r * width);
        });
        std::memset(w.y, 0, size_t(tokens) * s.heads * width * 4);
        std::memset(w.next, 0, size_t(tokens) * 4);
        int32_t at[STEP];
        while (const int count = next_positions(s, idx + size_t(t) * s.k, tokens, w, at)) step(s, keys, values, at, count, tokens, first_kv, count_kv, w);
        each_row([&](size_t r) __attribute__((target("avx512f"))) {
            const __m512 total = _mm512_set1_ps(w.sum[r] > 0.f ? w.sum[r] : 1.f);  // an empty list gives 0
            for (int c = 0; c < s.dim; c += 32)
                join(_mm512_div_ps(_mm512_load_ps(w.y + r * width + c), total), _mm512_div_ps(_mm512_load_ps(w.y + r * width + c + 16), total),
                     c + 16 >= s.dim, y + (size_t(t) * s.heads + r) * s.dim + c);
        });
    }
    _mm_setcsr(csr);
}

}  // namespace nvfp4_cache_avx512
