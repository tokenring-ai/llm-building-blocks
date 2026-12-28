// See dense_ffn.h. Three ways, by the number of tokens and the weights:
//
//   few     row by row: 16 rows of gate, the same of up, the activation, on to the next 16. A weight is decoded once for all tokens.
//   panels  32 rows by 256 columns of weights decoded to float32, with the 32 rows side by side, times all tokens of a block
//   tiles   bfloat16 and NVFP4 on AMX: 32 rows by as many columns as the L2 cache allows as tiles of bfloat16, times the activations as three bfloat16 each
//           (one for ffn_bf16), which together hold a float32 exactly
//
// What joining the steps saves: x is normalised and laid out once for gate and up; the activation takes 32 finished rows while they are in
// the cache, and its result goes straight into the layout that the product with down reads.
//
// The block layouts of Q8_0 and Q4_K are ggml's (MIT, see LICENSE).
#include "dense_ffn.h"

#include <cpuid.h>
#include <cstring>
#include <immintrin.h>
#include <initializer_list>
#include <sys/syscall.h>
#include <unistd.h>

#define FEATURES "avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi"
#define AVX512 __attribute__((target(FEATURES)))
#define AMX __attribute__((target(FEATURES ",avx512bf16,amx-tile,amx-bf16")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace dense_ffn {
namespace {

bool have_amx = false;

constexpr int TOKENS = 256;            // of a batch at a time
constexpr int ROWS = 32, COLS = 256;   // a panel
constexpr int CHUNK = 32;              // columns of a tile
constexpr int L2 = 1280;               // KiB of tiles that a block of columns may have: the caches of CPUs with AMX hold 2 MiB

int least(int a, int b) { return a < b ? a : b; }
int up(int a, int b) { return (a + b - 1) / b; }
size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

size_t row_bytes(Type type, int k) {
    return type == Q8_0 ? size_t(k) / 32 * 34 : type == Q4_K ? size_t(k) / 256 * 144 : type == BF16 ? size_t(k) * 2 : size_t(k) / 2;
}

// ---- Arithmetic between the products ----

AVX512 INLINE __m512 set(float v) { return _mm512_set1_ps(v); }

AVX512 INLINE __m512 exp(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, set(130.f)), set(-150.f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, set(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(n, set(1.42860677e-6f), _mm512_fnmadd_ps(n, set(0.693145752f), x));
    __m512 p = set(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, set(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, set(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, set(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, set(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, set(5.0000001201e-1f));
    p = _mm512_add_ps(_mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r), set(1.f));
    return _mm512_scalef_ps(p, n);  // infinite or subnormal where it must be
}
AVX512 INLINE __m512 negative(__m512 v) { return _mm512_xor_ps(v, set(-0.f)); }
AVX512 INLINE __m512 sigmoid(__m512 v) { return _mm512_div_ps(set(1.f), _mm512_add_ps(set(1.f), exp(negative(v)))); }

// The probability that a normal number is below v, without losing the digits of a small one: for v < 0 it is exp(-z^2) f / 2 with z = -v / sqrt(2)
// and f = exp(z^2) erfc(z), a smooth function; (1 + 2 z) f is a polynomial of (z - 2) / (z + 2), fitted for 0 <= z < 14.5.
AVX512 INLINE __m512 normal_cdf(__m512 v) {
    const __m512 a = _mm512_min_ps(_mm512_abs_ps(v), set(20.f)), z = _mm512_mul_ps(a, set(0.707106781f));
    const __m512 q = _mm512_div_ps(_mm512_sub_ps(z, set(2.f)), _mm512_add_ps(z, set(2.f)));
    constexpr float c[11] = {1.2769783735275269f,     -0.09276380389928818f,   -0.16603216528892517f,   0.16405026614665985f,     -0.054197270423173904f, -0.008020716719329357f,
                             0.0086186733096838f, 0.0012000622227787971f, -0.0012573242420330644f, -0.00028997877961955965f, 6.554174615303054e-05f};
    __m512 p = set(c[10]);
    UNROLL for (int i = 9; i >= 0; --i) p = _mm512_fmadd_ps(p, q, set(c[i]));
    p = _mm512_div_ps(p, _mm512_fmadd_ps(z, set(2.f), set(1.f)));
    const __m512 square = _mm512_mul_ps(a, a), rest = _mm512_fmsub_ps(a, a, square);  // a^2 exactly
    __m512 e = exp(_mm512_mul_ps(square, set(-0.5f)));
    e = _mm512_fnmadd_ps(e, _mm512_mul_ps(rest, set(0.5f)), e);
    const __m512 below = _mm512_mul_ps(_mm512_mul_ps(p, e), set(0.5f));
    return _mm512_mask_sub_ps(below, _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GT_OQ), set(1.f), below);
}

struct Activation {
    Act act;
    float limit;
};
AVX512 INLINE __m512 activate(const Activation& a, __m512 g, __m512 u) {
    const __m512 limit = set(a.limit);  // first in min and max: they return their second operand if one is a NaN
    if (a.act >= SILU_CLAMPED) u = _mm512_min_ps(limit, _mm512_max_ps(negative(limit), u));
    switch (a.act) {
        case SILU: return _mm512_mul_ps(_mm512_mul_ps(g, sigmoid(g)), u);
        case GELU: return _mm512_mul_ps(_mm512_mul_ps(g, normal_cdf(g)), u);
        case GELU_TANH: {  // 0.5 (1 + tanh(z)) is sigmoid(2 z)
            const __m512 cube = _mm512_mul_ps(_mm512_mul_ps(g, g), _mm512_mul_ps(g, set(0.044715f)));
            return _mm512_mul_ps(_mm512_mul_ps(g, sigmoid(_mm512_mul_ps(_mm512_add_ps(g, cube), set(1.59576912f)))), u);
        }
        case SILU_CLAMPED: g = _mm512_min_ps(limit, g); return _mm512_mul_ps(_mm512_mul_ps(g, sigmoid(g)), u);
        case SILU_CLAMPED_AFTER: return _mm512_mul_ps(_mm512_min_ps(limit, _mm512_mul_ps(g, sigmoid(g))), u);
        default: g = _mm512_min_ps(limit, g); return _mm512_mul_ps(_mm512_mul_ps(g, sigmoid(_mm512_mul_ps(g, set(1.702f)))), _mm512_add_ps(u, set(1.f)));
    }
}

// The nearest bfloat16, halves to even, subnormal ones included (vcvtneps2bf16 makes those zero).
AVX512 INLINE __m512 to_bf16(__m512 v) {
    const __m512i b = _mm512_castps_si512(v), odd = _mm512_and_si512(_mm512_srli_epi32(b, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_add_epi32(b, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), odd));
    return _mm512_castsi512_ps(_mm512_and_si512(r, _mm512_set1_epi32(int32_t(0xffff0000))));
}

// What a token's activations are multiplied with to be normalised, and its gate.
struct Token {
    float norm, gate;
};
AVX512 Token of_token(const Block& b, const float* x) {
    __m512 squares[2], dots[2];
    UNROLL for (int i = 0; i < 2; ++i) squares[i] = dots[i] = _mm512_setzero_ps();
    if (!b.norm_weight && !b.token_gate) return {1.f, 1.f};
    for (int j = 0; j < b.h; j += 16) {
        const int i = j / 16 % 2;
        __m512 v = _mm512_loadu_ps(x + j);
        if (b.norm_weight) {
            squares[i] = _mm512_fmadd_ps(v, v, squares[i]);
            v = _mm512_mul_ps(v, _mm512_loadu_ps(b.norm_weight + j));
        }
        if (b.token_gate) dots[i] = _mm512_fmadd_ps(v, _mm512_loadu_ps(b.token_gate + j), dots[i]);
    }
    Token t = {1.f, 1.f};
    if (b.norm_weight) t.norm = 1.f / __builtin_sqrtf(_mm512_reduce_add_ps(_mm512_add_ps(squares[0], squares[1])) / float(b.h) + b.eps);
    if (b.token_gate) t.gate = _mm512_cvtss_f32(sigmoid(set(_mm512_reduce_add_ps(_mm512_add_ps(dots[0], dots[1])) * t.norm)));
    return t;
}
// 16 normalised activations.
AVX512 INLINE __m512 input(const Block& b, const float* x, int j, float norm, bool rounded) {
    __m512 v = _mm512_loadu_ps(x + j);
    if (b.norm_weight) v = _mm512_mul_ps(_mm512_mul_ps(v, _mm512_loadu_ps(b.norm_weight + j)), set(norm));
    return rounded ? to_bf16(v) : v;
}
AVX512 INLINE __m512 output(__m512 d, float gate, const float* residual, bool rounded) {
    if (rounded) d = to_bf16(d);
    return residual ? _mm512_fmadd_ps(d, set(gate), _mm512_loadu_ps(residual)) : _mm512_mul_ps(d, set(gate));
}

// ---- Reading weights ----

AVX512 INLINE float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// The eight 6-bit scales and minimums of a Q4_K block, a byte each: twelve bytes in, two times eight out.
INLINE void q4k_scales(const uint8_t* block, uint64_t& scale, uint64_t& minus) {
    uint32_t a, b, c;
    std::memcpy(&a, block + 4, 4);
    std::memcpy(&b, block + 8, 4);
    std::memcpy(&c, block + 12, 4);
    const auto join = [](uint32_t low, uint32_t high) { return uint64_t(high) << 32 | low; };
    scale = join(a & 0x3f3f3f3f, (c & 0x0f0f0f0f) | (a >> 2 & 0x30303030));
    minus = join(b & 0x3f3f3f3f, (c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030));
}

// Every positive E4M3 number as float32; the codes in NVFP4's scales are never negative or NaN.
struct Table {
    alignas(64) float value[128];
    constexpr Table() : value() {
        for (int c = 0; c < 128; ++c) {
            const int e = c >> 3, f = c & 7;
            float v = e ? float(8 + f) : float(f);
            for (int i = e ? e : 1; i < 10; ++i) v /= 2;
            for (int i = 10; i < e; ++i) v *= 2;
            value[c] = v;
        }
    }
};
constexpr Table e4m3;

// The values of the 16 E2M1 codes.
AVX512 INLINE __m512 e2m1() {
    return _mm512_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
}
AVX512 INLINE __m512 widen(__m256i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)); }

// ---- A few tokens: sums[t][r] = row r . x[t] ----

template <int T>
AVX512 INLINE void store_dots(const __m512 (&s)[T][4], float* y, size_t ldy, float by) {
    UNROLL for (int t = 0; t < T; ++t)
        y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[t][0], s[t][1]), _mm512_add_ps(s[t][2], s[t][3]))) * by;
}
#define ZERO_SUMS(s) UNROLL for (int t = 0; t < T; ++t) UNROLL for (int i = 0; i < 4; ++i) s[t][i] = _mm512_setzero_ps()

template <int T>
AVX512 void dot_q8_0(const Matrix&, const uint8_t* w, size_t, int k, const float* x, float* y, size_t ldy) {
    __m512 s[T][2];
    UNROLL for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = _mm512_setzero_ps();
    for (int j = 0; j < k; j += 32, w += 34) {
        _mm_prefetch(reinterpret_cast<const char*>(w + 1024), _MM_HINT_T0);
        const __m512 d = set(half(w));
        const __m512 a = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w + 2)))));
        const __m512 b = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w + 18)))));
        UNROLL for (int t = 0; t < T; ++t) {
            s[t][0] = _mm512_fmadd_ps(a, _mm512_loadu_ps(x + size_t(t) * k + j), s[t][0]);
            s[t][1] = _mm512_fmadd_ps(b, _mm512_loadu_ps(x + size_t(t) * k + j + 16), s[t][1]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(_mm512_add_ps(s[t][0], s[t][1]));
}

// A sub-block has only 16 different weights: they are a register, and its codes look them up.
template <int T>
AVX512 void dot_q4_k(const Matrix&, const uint8_t* w, size_t, int k, const float* x, float* y, size_t ldy) {
    const __m512 code = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512 s[T][4];
    ZERO_SUMS(s);
    for (int j = 0; j < k; j += 256, w += 144) {
        for (int i = 0; i < 192; i += 64) _mm_prefetch(reinterpret_cast<const char*>(w + 1024 + i), _MM_HINT_T0);
        uint64_t sc, mn;
        q4k_scales(w, sc, mn);
        alignas(32) float scales[8], minuses[8];
        _mm256_store_ps(scales, _mm256_mul_ps(_mm256_set1_ps(half(w)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(sc))))));
        _mm256_store_ps(minuses, _mm256_mul_ps(_mm256_set1_ps(half(w + 2)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(mn))))));
        for (int p = 0; p < 4; ++p) {
            const __m512 low = _mm512_fmsub_ps(code, set(scales[2 * p]), set(minuses[2 * p]));
            const __m512 high = _mm512_fmsub_ps(code, set(scales[2 * p + 1]), set(minuses[2 * p + 1]));
            UNROLL for (int h = 0; h < 2; ++h) {
                // permutexvar reads the low four bits of each index
                const __m512i q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(w + 16 + 32 * p + 16 * h)));
                const __m512 a = _mm512_permutexvar_ps(q, low), b = _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), high);
                UNROLL for (int t = 0; t < T; ++t) {
                    const float* xt = x + size_t(t) * k + j + 64 * p + 16 * h;
                    s[t][h] = _mm512_fmadd_ps(a, _mm512_loadu_ps(xt), s[t][h]);
                    s[t][2 + h] = _mm512_fmadd_ps(b, _mm512_loadu_ps(xt + 32), s[t][2 + h]);
                }
            }
        }
    }
    store_dots<T>(s, y, ldy, 1.f);
}

// Each group of 16 columns is one register: its 8 bytes are broadcast, and vpmultishiftqb puts code i
// into the low bits of dword i.
template <int T>
AVX512 void dot_nvfp4(const Matrix& w, const uint8_t* q, size_t r, int k, const float* x, float* y, size_t ldy) {
    const uint8_t* scale = w.scale8 + r * (k / 16);
    const __m512i nibble = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    const __m512 value = e2m1();
    __m512 s[T][4];
    ZERO_SUMS(s);
    const auto step = [&](int j, int i) __attribute__((always_inline, target(FEATURES))) {
        int64_t codes;
        std::memcpy(&codes, q + j / 2, 8);
        const __m512i index = _mm512_multishift_epi64_epi8(nibble, _mm512_set1_epi64(codes));
        const __m512 v = _mm512_mul_ps(_mm512_permutexvar_ps(index, value), set(e4m3.value[scale[j / 16] & 127]));
        UNROLL for (int t = 0; t < T; ++t) s[t][i] = _mm512_fmadd_ps(v, _mm512_loadu_ps(x + size_t(t) * k + j), s[t][i]);
    };
    int j = 0;
    for (; j + 64 <= k; j += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(q + j / 2 + 1024), _MM_HINT_T0);
        step(j, 0), step(j + 16, 1), step(j + 32, 2), step(j + 48, 3);
    }
    for (; j < k; j += 16) step(j, j / 16 % 4);
    store_dots<T>(s, y, ldy, 1.f / w.global_scale);
}

// Four rows at a time: rows of bfloat16 are long, and the hardware fetches four of them ahead.
template <int T>
AVX512 void dot_bf16(const Matrix&, const uint8_t* w8, size_t, int k, const float* x, float* y, size_t ldy) {
    const uint16_t* w = reinterpret_cast<const uint16_t*>(w8);
    __m512 s[T][4];
    ZERO_SUMS(s);
    for (int j = 0; j < k; j += 16) {
        __m512 a[4];
        UNROLL for (int r = 0; r < 4; ++r) a[r] = widen(_mm256_loadu_si256((const __m256i*)(w + size_t(r) * k + j)));
        UNROLL for (int t = 0; t < T; ++t) {
            const __m512 v = _mm512_loadu_ps(x + size_t(t) * k + j);
            UNROLL for (int r = 0; r < 4; ++r) s[t][r] = _mm512_fmadd_ps(a[r], v, s[t][r]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t)
        UNROLL for (int r = 0; r < 4; ++r) y[t * ldy + r] = _mm512_reduce_add_ps(s[t][r]);
}

// 16 rows from r0 on times m <= T tokens -> sums [m][16]
template <int T>
void sixteen(Type type, const Matrix& w, int r0, int k, const float* x, int m, float* sums) {
    if constexpr (T > 1) {
        if (m < T) return sixteen<T - 1>(type, w, r0, k, x, m, sums);
    }
    const auto dot = type == Q8_0 ? dot_q8_0<T> : type == Q4_K ? dot_q4_k<T> : type == NVFP4 ? dot_nvfp4<T> : dot_bf16<T>;
    const size_t stride = row_bytes(type, k);
    for (int r = 0; r < 16; r += type == BF16 ? 4 : 1) dot(w, static_cast<const uint8_t*>(w.W) + size_t(r0 + r) * stride, size_t(r0 + r), k, x, sums + r, 16);
}

constexpr int FEW = 6;  // the most tokens of this way

AVX512 void front_rows(const Block& b, const float* v, int m, int first, int last, float* a, bool rounded) {
    alignas(64) float g[FEW][16], u[FEW][16];
    const Activation act = {b.act, b.limit};
    for (int r = first; r < last; r += 16) {
        sixteen<FEW>(b.type, b.gate, r, b.h, v, m, g[0]);
        sixteen<FEW>(b.type, b.up, r, b.h, v, m, u[0]);
        for (int t = 0; t < m; ++t) {
            __m512 gate = _mm512_load_ps(g[t]), up = _mm512_load_ps(u[t]);
            if (rounded) gate = to_bf16(gate), up = to_bf16(up);
            const __m512 f = activate(act, gate, up);
            _mm512_storeu_ps(a + size_t(t) * b.ffn + r, rounded ? to_bf16(f) : f);
        }
    }
}
AVX512 void back_rows(const Block& b, const float* a, const float* c, int m, int first, int last, const float* residual, float* y, bool rounded) {
    alignas(64) float d[FEW][16];
    for (int r = first; r < last; r += 16) {
        sixteen<FEW>(b.type, b.down, r, b.ffn, a, m, d[0]);
        for (int t = 0; t < m; ++t) {
            const size_t at = size_t(t) * b.h + r;
            _mm512_storeu_ps(y + at, output(_mm512_load_ps(d[t]), c[t], residual ? residual + at : nullptr, rounded));
        }
    }
}
AVX512 void normalize_rows(const Block& b, const float* x, int m, float* v, float* c, bool rounded) {
    for (int t = 0; t < m; ++t, x += b.h, v += b.h) {
        const Token token = of_token(b, x);
        for (int j = 0; j < b.h; j += 16) _mm512_storeu_ps(v + j, input(b, x, j, token.norm, rounded));
        c[t] = token.gate;
    }
}

// ---- Panels ----

struct Panel {
    alignas(64) float w[COLS][ROWS];
};

// 16 bytes at `at` of each of 16 rows -> four registers of four bytes a row: dword r is row r's.
AVX512 INLINE void transpose(const uint8_t* const* rows, size_t at, __m512i* out) {
    __m512i v[4];
    UNROLL for (int i = 0; i < 4; ++i) {
        v[i] = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)(rows[i] + at)));
        v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)(rows[i + 4] + at)), 1);
        v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)(rows[i + 8] + at)), 2);
        v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)(rows[i + 12] + at)), 3);
    }
    const __m512i a = _mm512_unpacklo_epi32(v[0], v[1]), b = _mm512_unpackhi_epi32(v[0], v[1]);
    const __m512i c = _mm512_unpacklo_epi32(v[2], v[3]), d = _mm512_unpackhi_epi32(v[2], v[3]);
    out[0] = _mm512_unpacklo_epi64(a, c);
    out[1] = _mm512_unpackhi_epi64(a, c);
    out[2] = _mm512_unpacklo_epi64(b, d);
    out[3] = _mm512_unpackhi_epi64(b, d);
}

// The low byte (at most 63 here) of 16 quadwords, as dwords.
AVX512 INLINE __m512i low_bytes(__m512i a, __m512i b) {
    const __m512i byte = _mm512_set1_epi64(63);
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(_mm512_and_si512(a, byte))), _mm512_cvtepi64_epi32(_mm512_and_si512(b, byte)), 1);
}

// The scale, and for Q4_K the minimum, of every 32 columns of the panel's rows.
template <Type F>
AVX512 INLINE void panel_scales(const uint8_t* const* rows, int cols, float (*scale)[ROWS], float (*minus)[ROWS]) {
    if constexpr (F == Q8_0) {
        for (int g = 0; g < cols / 32; ++g) {
            alignas(64) uint16_t h[ROWS];
            for (int r = 0; r < ROWS; ++r) std::memcpy(&h[r], rows[r] + 34 * g, 2);
            for (int r = 0; r < ROWS; r += 16) _mm512_store_ps(scale[g] + r, _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(h + r))));
        }
    } else {
        alignas(64) uint64_t sc[ROWS], mn[ROWS];
        alignas(64) uint32_t h[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            std::memcpy(&h[r], rows[r], 4);
            q4k_scales(rows[r], sc[r], mn[r]);
        }
        for (int r = 0; r < ROWS; r += 16) {
            const __m512i both = _mm512_load_si512(h + r);
            const __m512 d = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(both));
            const __m512 dmin = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(both, 16)));
            __m512i s0 = _mm512_load_si512(sc + r), s1 = _mm512_load_si512(sc + r + 8);
            __m512i m0 = _mm512_load_si512(mn + r), m1 = _mm512_load_si512(mn + r + 8);
            for (int g = 0; g < 8; ++g) {
                _mm512_store_ps(scale[g] + r, _mm512_mul_ps(d, _mm512_cvtepi32_ps(low_bytes(s0, s1))));
                _mm512_store_ps(minus[g] + r, _mm512_mul_ps(dmin, _mm512_cvtepi32_ps(low_bytes(m0, m1))));
                s0 = _mm512_srli_epi64(s0, 8), s1 = _mm512_srli_epi64(s1, 8);
                m0 = _mm512_srli_epi64(m0, 8), m1 = _mm512_srli_epi64(m1, 8);
            }
        }
    }
}

// Byte B of each dword, signed.
template <int B>
AVX512 INLINE __m512 column(__m512i v) {
    return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 24 - 8 * B), 24));
}

// Four columns of 16 rows, w = scale * code - minus.
AVX512 INLINE void store4(float (*w)[ROWS], __m512i v, __m512 scale, __m512 minus) {
    _mm512_store_ps(w[0], _mm512_fmsub_ps(column<0>(v), scale, minus));
    _mm512_store_ps(w[1], _mm512_fmsub_ps(column<1>(v), scale, minus));
    _mm512_store_ps(w[2], _mm512_fmsub_ps(column<2>(v), scale, minus));
    _mm512_store_ps(w[3], _mm512_fmsub_ps(column<3>(v), scale, minus));
}

// The panel of 32 rows from rows[r] on. `scales`: the same rows' FP8 scales.
template <Type F>
AVX512 void decode(const uint8_t* const* rows, const uint8_t* const* scales, float global, int cols, Panel& p) {
    const size_t bytes = row_bytes(F, COLS);
    for (int r = 0; r < ROWS; ++r)
        for (size_t i = 0; i < bytes; i += 64) _mm_prefetch(reinterpret_cast<const char*>(rows[r] + bytes + i), _MM_HINT_T0);
    alignas(64) float scale[COLS / 32][ROWS], minus[COLS / 32][ROWS];
    if constexpr (F == Q8_0 || F == Q4_K) panel_scales<F>(rows, cols, scale, minus);
    const __m512i low = _mm512_set1_epi8(15);
    __m512i v[4];
    for (int r = 0; r < ROWS; r += 16) {
        const auto w = [&](int col) { return reinterpret_cast<float(*)[ROWS]>(&p.w[col][r]); };
        if constexpr (F == Q8_0) {
            for (int j = 0; j < cols; j += 16) {
                transpose(rows + r, j / 32 * 34 + 2 + j % 32, v);
                const __m512 s = _mm512_load_ps(scale[j / 32] + r);
                UNROLL for (int i = 0; i < 4; ++i) store4(w(j + 4 * i), v[i], s, _mm512_setzero_ps());
            }
        } else if constexpr (F == Q4_K) {
            for (int j = 0; j < COLS; j += j % 32 ? 48 : 16) {  // the first of each 64 columns' two sub-blocks
                transpose(rows + r, 16 + j / 64 * 32 + j % 64, v);
                const int g = j / 32;
                const __m512 s0 = _mm512_load_ps(scale[g] + r), m0 = _mm512_load_ps(minus[g] + r);
                const __m512 s1 = _mm512_load_ps(scale[g + 1] + r), m1 = _mm512_load_ps(minus[g + 1] + r);
                UNROLL for (int i = 0; i < 4; ++i) {
                    store4(w(j + 4 * i), _mm512_and_si512(v[i], low), s0, m0);
                    store4(w(j + 4 * i + 32), _mm512_and_si512(_mm512_srli_epi16(v[i], 4), low), s1, m1);
                }
            }
        } else if constexpr (F == NVFP4) {
            for (int j = 0; j < cols; j += 16) {
                alignas(64) uint64_t q[16];
                alignas(64) float s[16];
                for (int i = 0; i < 16; ++i) std::memcpy(&q[i], rows[r + i] + j / 2, 8), s[i] = e4m3.value[scales[r + i][j / 16] & 127];
                const __m512 value = e2m1(), by = _mm512_div_ps(_mm512_load_ps(s), set(global));
                const __m512i a = _mm512_load_si512(q), b = _mm512_load_si512(q + 8), even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
                __m512i codes[2] = {_mm512_permutex2var_epi32(a, even, b), _mm512_permutex2var_epi32(a, _mm512_add_epi32(even, _mm512_set1_epi32(1)), b)};
                UNROLL for (int h = 0; h < 2; ++h)
                    UNROLL for (int c = 0; c < 8; ++c, codes[h] = _mm512_srli_epi32(codes[h], 4))
                        _mm512_store_ps(p.w[j + 8 * h + c] + r, _mm512_mul_ps(_mm512_permutexvar_ps(codes[h], value), by));
            }
        } else {
            for (int j = 0; j < cols; j += 8) {
                transpose(rows + r, size_t(j) * 2, v);
                UNROLL for (int i = 0; i < 4; ++i) {
                    _mm512_store_ps(p.w[j + 2 * i] + r, _mm512_castsi512_ps(_mm512_slli_epi32(v[i], 16)));
                    _mm512_store_ps(p.w[j + 2 * i + 1] + r, _mm512_castsi512_ps(_mm512_and_si512(v[i], _mm512_set1_epi32(int32_t(0xffff0000)))));
                }
            }
        }
    }
}

// sums[t] += the panel times x[t], for T tokens. The panel's own sum starts at zero: adding its 256
// products one by one to a total that is already large would round each of them to the total's size.
template <int T>
AVX512 void panel_tile(const Panel& p, int cols, const float* x, float* sums) {
    __m512 s[T][2];
    UNROLL for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = _mm512_setzero_ps();
    for (int j = 0; j < cols; ++j) {
        const __m512 a = _mm512_load_ps(p.w[j]), b = _mm512_load_ps(p.w[j] + 16);
        UNROLL for (int t = 0; t < T; ++t) {
            const __m512 v = set(x[t * COLS + j]);
            s[t][0] = _mm512_fmadd_ps(a, v, s[t][0]);
            s[t][1] = _mm512_fmadd_ps(b, v, s[t][1]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) {
        _mm512_store_ps(sums + t * ROWS, _mm512_add_ps(s[t][0], _mm512_load_ps(sums + t * ROWS)));
        _mm512_store_ps(sums + t * ROWS + 16, _mm512_add_ps(s[t][1], _mm512_load_ps(sums + t * ROWS + 16)));
    }
}
template <int T>
void panel_tiles(const Panel& p, int cols, const float* x, int m, float* sums) {
    int t = 0;
    for (; t + T <= m; t += T) panel_tile<T>(p, cols, x + t * COLS, sums + size_t(t) * ROWS);
    if constexpr (T > 1) {
        if (t < m) panel_tiles<(T > 8 ? 8 : T / 2)>(p, cols, x + t * COLS, m - t, sums + size_t(t) * ROWS);
    }
}

// Activations of the panels, [columns / 256][m][256]: a tile's tokens are next to each other, whatever the width.
size_t panel_floats(int k, int m) { return size_t(up(k, COLS)) * m * COLS; }

// 32 rows from r0 on times all tokens -> sums [m][32]. Absent rows repeat the first.
template <Type F>
void panel_rows(const Matrix& w, int r0, int n, int k, const float* x, int m, Panel& panel, float* sums) {
    const uint8_t *rows[ROWS], *scales[ROWS];
    for (int i = 0; i < ROWS; ++i) {
        const size_t r = r0 + i < n ? r0 + i : r0;
        rows[i] = static_cast<const uint8_t*>(w.W) + r * row_bytes(F, k);
        scales[i] = F == NVFP4 ? w.scale8 + r * (k / 16) : nullptr;
    }
    std::memset(sums, 0, size_t(m) * ROWS * 4);
    for (int j = 0; j < k; j += COLS) {
        const int cols = least(COLS, k - j);
        decode<F>(rows, scales, w.global_scale, cols, panel);
        panel_tiles<14>(panel, cols, x + size_t(j) * m, m, sums);
        for (int i = 0; i < ROWS; ++i) rows[i] += row_bytes(F, COLS), scales[i] += F == NVFP4 ? COLS / 16 : 0;
    }
}

template <Type F>
AVX512 void panels(const Block& b, const float* x, int m, const float* residual, float* y, bool rounded, uint8_t* scratch) {
    const auto take = [&](size_t bytes) {
        uint8_t* at = scratch;
        scratch += aligned(bytes);
        return at;
    };
    Panel& panel = *reinterpret_cast<Panel*>(take(sizeof(Panel)));
    float *g = reinterpret_cast<float*>(take(TOKENS * ROWS * 4)), *u = reinterpret_cast<float*>(take(TOKENS * ROWS * 4));
    float *c = reinterpret_cast<float*>(take(TOKENS * 4)), *v = reinterpret_cast<float*>(take(panel_floats(b.h, m) * 4)), *a = reinterpret_cast<float*>(take(0));
    for (int t = 0; t < m; ++t) {
        const float* from = x + size_t(t) * b.h;
        const Token token = of_token(b, from);
        c[t] = token.gate;
        for (int j = 0; j < b.h; j += 16) _mm512_store_ps(v + (size_t(j / COLS) * m + t) * COLS + j % COLS, input(b, from, j, token.norm, rounded));
    }
    const Activation act = {b.act, b.limit};
    for (int r = 0; r < b.ffn; r += ROWS) {
        panel_rows<F>(b.gate, r, b.ffn, b.h, v, m, panel, g);
        panel_rows<F>(b.up, r, b.ffn, b.h, v, m, panel, u);
        for (int t = 0; t < m; ++t)
            for (int i = 0; i < least(ROWS, b.ffn - r); i += 16) {
                __m512 gate = _mm512_load_ps(g + t * ROWS + i), up = _mm512_load_ps(u + t * ROWS + i);
                if (rounded) gate = to_bf16(gate), up = to_bf16(up);
                const __m512 f = activate(act, gate, up);
                _mm512_store_ps(a + (size_t(r / COLS) * m + t) * COLS + r % COLS + i, rounded ? to_bf16(f) : f);
            }
    }
    for (int r = 0; r < b.h; r += ROWS) {
        panel_rows<F>(b.down, r, b.h, b.ffn, a, m, panel, g);
        for (int t = 0; t < m; ++t)
            for (int i = 0; i < least(ROWS, b.h - r); i += 16) {
                const size_t at = size_t(t) * b.h + r + i;
                _mm512_storeu_ps(y + at, output(_mm512_load_ps(g + t * ROWS + i), c[t], residual ? residual + at : nullptr, rounded));
            }
    }
}

// ---- Tiles ----

// 16 x 16 dwords: r[j] becomes dword j of the 16.
AVX512 INLINE void transpose16(__m512i* r) {
    __m512i t[16];
    UNROLL for (int i = 0; i < 8; ++i) {
        t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    UNROLL for (int i = 0; i < 4; ++i) {
        r[4 * i] = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    UNROLL for (int h = 0; h < 2; ++h)
        UNROLL for (int i = 0; i < 4; ++i) {
            t[8 * h + i] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0x88);
            t[8 * h + i + 4] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0xdd);
        }
    UNROLL for (int i = 0; i < 8; ++i) {
        r[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
    }
}

using Tile = uint16_t[16][32];  // 16 tokens by 32 columns, or 16 pairs of columns by 16 rows by the pair

// The weights of 16 rows, `rows` of them there, and 32 columns, or 16 if not `whole`.
AVX512 INLINE void tile_bf16(const uint8_t* const* at, int rows, bool whole, Tile& to) {
    __m512i r[16];
    for (int i = 0; i < 16; ++i) r[i] = i < rows ? _mm512_maskz_loadu_epi16(whole ? ~0u : 0xffffu, at[i]) : _mm512_setzero_si512();
    transpose16(r);
    UNROLL for (int i = 0; i < 16; ++i) _mm512_store_si512(to[i], r[i]);
}
// NVFP4 codes times their FP8 scales are bfloat16 exactly.
AVX512 INLINE void tile_nvfp4(const uint8_t* const* at, const uint8_t* const* scales, int rows, bool whole, Tile& to) {
    const __m512 value = e2m1();
    alignas(64) uint8_t none[16] = {};
    const uint8_t* from[16];
    alignas(64) uint8_t last[16][16];
    alignas(64) float scale[2][16] = {};
    for (int i = 0; i < 16; ++i) {
        from[i] = i < rows ? at[i] : none;
        if (i >= rows) continue;
        scale[0][i] = e4m3.value[scales[i][0] & 127];
        if (whole) scale[1][i] = e4m3.value[scales[i][1] & 127];
        else std::memset(last[i], 0, 16), std::memcpy(last[i], at[i], 8), from[i] = last[i];
    }
    __m512i v[4];
    transpose(from, 0, v);
    UNROLL for (int i = 0; i < 4; ++i) {
        const __m512 s = _mm512_load_ps(scale[i / 2]);
        UNROLL for (int b = 0; b < 4; ++b) {  // a byte is a pair; vpermps reads the low four bits
            const __m512i q = _mm512_srli_epi32(v[i], 8 * b);
            const __m512i first = _mm512_castps_si512(_mm512_mul_ps(_mm512_permutexvar_ps(q, value), s));
            const __m512i second = _mm512_castps_si512(_mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), value), s));
            _mm512_store_si512(to[4 * i + b], _mm512_mask_blend_epi16(0xaaaaaaaa, _mm512_srli_epi32(first, 16), second));
        }
    }
}

// 32 rows from r0 on and the tiles of columns first .. last - 1. Meanwhile the 16 rows to come are fetched, those of `next` last:
// 16 short pieces are more than the hardware follows.
AVX512 void tile_rows(Type type, const Matrix& w, int r0, int n, int k, int first, int last, const uint8_t* next, Tile (*to)[2]) {
    const size_t stride = row_bytes(type, k), bytes = row_bytes(type, CHUNK);
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ahead = h == 0 ? static_cast<const uint8_t*>(w.W) + size_t(r0 + 16) * stride : next;
        const int start = r0 + 16 * h, rows = start < n ? 16 : 0;
        const uint8_t *at[16] = {}, *scales[16] = {};
        for (int i = 0; i < rows; ++i) {
            at[i] = static_cast<const uint8_t*>(w.W) + size_t(start + i) * stride + first * bytes;
            if (type == NVFP4) scales[i] = w.scale8 + size_t(start + i) * (k / 16) + first * 2;
        }
        for (int c = first; c < last; ++c) {
            const bool whole = (c + 1) * CHUNK <= k;
            for (int i = 0; i < 16; ++i) _mm_prefetch(reinterpret_cast<const char*>(ahead + i * stride + c * bytes), _MM_HINT_T0);
            if (type == NVFP4) tile_nvfp4(at, scales, rows, whole, to[c - first][h]);
            else tile_bf16(at, rows, whole, to[c - first][h]);
            for (int i = 0; i < rows; ++i) at[i] += bytes, scales[i] += type == NVFP4 ? 2 : 0;
        }
    }
}

// The activations as tiles, [block of `steps` tiles][16 tokens][tile][part]; the last block may be shorter.
template <int PARTS>
struct Tokens {
    Tile* x;
    int tiles, groups, steps;
    Tile* at(int c, int t) const {  // the first part
        const int block = c / steps, wide = least(steps, tiles - block * steps);
        return x + (size_t(block) * steps * groups + size_t(t / 16) * wide + c % steps) * PARTS;
    }
};
// Tiles of a block of columns: those of all tokens and of 32 rows of weights stay in the L2 cache.
int block_steps(int parts, int m, int tiles) { return least(tiles, L2 / (2 + up(m, 16) * parts)); }
template <int PARTS>
size_t token_bytes(int k, int m) {
    return size_t(up(k, CHUNK)) * up(m, 16) * PARTS * sizeof(Tile);
}

AMX INLINE __m512i narrow(__m512 a, __m512 b) { return (__m512i)_mm512_cvtne2ps_pbh(b, a); }

// 32 columns of one token as PARTS bfloat16, each what the earlier ones leave, rounded.
template <int PARTS>
AMX INLINE void split(__m512 a, __m512 b, Tile* to, int t) {
    UNROLL for (int p = 0; p < PARTS; ++p) {
        const __m512i v = narrow(a, b);
        _mm512_store_si512(to[p][t % 16], v);
        if (p + 1 < PARTS) {
            a = _mm512_sub_ps(a, widen(_mm512_castsi512_si256(v)));
            b = _mm512_sub_ps(b, widen(_mm512_extracti64x4_epi64(v, 1)));
        }
    }
}

struct alignas(64) TileConfig {
    uint8_t palette = 1, start = 0, none[14] = {};
    uint16_t width[16] = {64, 64, 64, 64, 64, 64, 64, 64};
    uint8_t height[16] = {};
};
// Tiles 0 to 3: sums of 2 x 16 tokens by 2 x 16 rows; 4, 5: tokens; 6, 7: weights.
AMX void configure(int tokens0, int tokens1) {
    TileConfig c;
    const uint8_t a = uint8_t(tokens0), b = uint8_t(tokens1 ? tokens1 : 1);
    const uint8_t r[8] = {a, a, b, b, a, b, 16, 16};
    std::memcpy(c.height, r, 8);
    _tile_loadconfig(&c);
}

// 32 rows of weights times all tokens, over `steps` tiles of columns; x: those of token 0. Added to sums [m][32], or put there.
template <int PARTS>
AMX void multiply(const Tile (*w)[2], int steps, const Tile* x, int m, float* sums, bool add, int (&config)[2]) {
    constexpr size_t LD = ROWS * 4;
    for (int t = 0; t < m; t += 32, sums += 32 * ROWS) {
        const int n0 = least(16, m - t), n1 = m - t > 16 ? least(16, m - t - 16) : 0;
        if (config[0] != n0 || config[1] != n1) configure(config[0] = n0, config[1] = n1);
        const Tile *a0 = x + size_t(t / 16) * steps * PARTS, *a1 = a0 + steps * PARTS;
        float* second = sums + 16 * ROWS;
        if (add) {
            _tile_loadd(0, sums, LD);
            _tile_loadd(1, sums + 16, LD);
            if (n1) _tile_loadd(2, second, LD);
            if (n1) _tile_loadd(3, second + 16, LD);
        } else {
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
        }
        for (int c = 0; c < steps; ++c) {
            _tile_loadd(6, w[c][0], 64);
            _tile_loadd(7, w[c][1], 64);
            UNROLL for (int p = 0; p < PARTS; ++p) {
                _tile_loadd(4, a0[c * PARTS + p], 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(1, 4, 7);
                if (n1) {
                    _tile_loadd(5, a1[c * PARTS + p], 64);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
            }
        }
        _tile_stored(0, sums, LD);
        _tile_stored(1, sums + 16, LD);
        if (n1) _tile_stored(2, second, LD);
        if (n1) _tile_stored(3, second + 16, LD);
    }
}

template <int PARTS>
AMX void tiles(const Block& b, const float* x, int m, const float* residual, float* y, uint8_t* scratch) {
    constexpr bool ROUNDED = PARTS == 1;
    const auto take = [&](size_t bytes) {
        uint8_t* at = scratch;
        scratch += aligned(bytes);
        return at;
    };
    const int groups = up(m, 16), ch = up(b.h, CHUNK), cf = up(b.ffn, CHUNK), sh = block_steps(PARTS, m, ch), sf = block_steps(PARTS, m, cf);
    auto* w = reinterpret_cast<Tile(*)[2]>(take(size_t(sh > sf ? sh : sf) * 2 * sizeof(Tile)));
    float* gate = reinterpret_cast<float*>(take(TOKENS * 4));
    const Tokens<PARTS> v = {reinterpret_cast<Tile*>(take(token_bytes<PARTS>(b.h, m))), ch, groups, sh};
    const Tokens<PARTS> a = {reinterpret_cast<Tile*>(take(token_bytes<PARTS>(b.ffn, m))), cf, groups, sf};
    float* sums = reinterpret_cast<float*>(take(0));  // [32 rows][gate, up][m][32], then [32 rows][m][32] of down
    const size_t strip = size_t(m) * ROWS;
    int config[2] = {0, 0};
    const auto row = [&](const Matrix& w, int r, int k) { return static_cast<const uint8_t*>(w.W) + r * row_bytes(b.type, k); };

    for (int t = 0; t < m; ++t) {
        const float* from = x + size_t(t) * b.h;
        const Token token = of_token(b, from);
        gate[t] = token.gate;
        for (int c = 0; c < ch; ++c) {
            const int j = c * CHUNK;
            split<PARTS>(input(b, from, j, token.norm, false), j + 16 < b.h ? input(b, from, j + 16, token.norm, false) : _mm512_setzero_ps(), v.at(c, t), t);
        }
    }

    const Activation act = {b.act, b.limit};
    const __m512 by_gate = set(b.type == NVFP4 ? 1.f / b.gate.global_scale : 1.f), by_up = set(b.type == NVFP4 ? 1.f / b.up.global_scale : 1.f);
    for (int c0 = 0; c0 < ch; c0 += sh) {
        const int c1 = least(ch, c0 + sh);
        for (int r = 0; r < b.ffn; r += ROWS) {
            float *g = sums + size_t(r / ROWS) * 2 * strip, *u = g + strip;
            tile_rows(b.type, b.gate, r, b.ffn, b.h, c0, c1, row(b.up, r, b.h), w);
            multiply<PARTS>(w, c1 - c0, v.at(c0, 0), m, g, c0 > 0, config);
            tile_rows(b.type, b.up, r, b.ffn, b.h, c0, c1, row(b.gate, r + ROWS, b.h), w);
            multiply<PARTS>(w, c1 - c0, v.at(c0, 0), m, u, c0 > 0, config);
            if (c1 < ch) continue;
            for (int t = 0; t < m; ++t) {
                __m512 f[2];
                UNROLL for (int i = 0; i < 2; ++i) {
                    __m512 gs = _mm512_mul_ps(_mm512_load_ps(g + t * ROWS + 16 * i), by_gate), us = _mm512_mul_ps(_mm512_load_ps(u + t * ROWS + 16 * i), by_up);
                    if constexpr (ROUNDED) gs = to_bf16(gs), us = to_bf16(us);
                    f[i] = activate(act, gs, us);
                }
                if (r + 16 >= b.ffn) f[1] = _mm512_setzero_ps();
                split<PARTS>(f[0], f[1], a.at(r / ROWS, t), t);
            }
        }
    }

    const __m512 by = set(b.type == NVFP4 ? 1.f / b.down.global_scale : 1.f);
    for (int c0 = 0; c0 < cf; c0 += sf) {
        const int c1 = least(cf, c0 + sf);
        for (int r = 0; r < b.h; r += ROWS) {
            float* d = sums + size_t(r / ROWS) * strip;
            tile_rows(b.type, b.down, r, b.h, b.ffn, c0, c1, row(b.down, r + ROWS, b.ffn), w);
            multiply<PARTS>(w, c1 - c0, a.at(c0, 0), m, d, c0 > 0, config);
            if (c1 < cf) continue;
            for (int t = 0; t < m; ++t)
                for (int i = 0; i < least(ROWS, b.h - r); i += 16) {
                    const size_t at = size_t(t) * b.h + r + i;
                    _mm512_storeu_ps(y + at, output(_mm512_mul_ps(_mm512_load_ps(d + t * ROWS + i), by), gate[t], residual ? residual + at : nullptr, ROUNDED));
                }
        }
    }
    _tile_release();
}

// ---- Which way ----

bool on_tiles(const Block& b, int m) { return have_amx && (b.type == NVFP4 || b.type == BF16) && m >= (b.type == NVFP4 ? 5 : 7); }
bool on_rows(const Block& b, int m) { return m <= (b.type == NVFP4 ? 4 : FEW); }

size_t block_bytes(const Block& b, int m, bool rounded) {
    if (on_tiles(b, m)) {
        const size_t v = rounded ? token_bytes<1>(b.h, m) : token_bytes<3>(b.h, m), a = rounded ? token_bytes<1>(b.ffn, m) : token_bytes<3>(b.ffn, m);
        const size_t sums = size_t(up(b.ffn, ROWS)) * 2 > size_t(up(b.h, ROWS)) ? size_t(up(b.ffn, ROWS)) * 2 : size_t(up(b.h, ROWS));
        const int parts = rounded ? 1 : 3, sh = block_steps(parts, m, up(b.h, CHUNK)), sf = block_steps(parts, m, up(b.ffn, CHUNK));
        return size_t(sh > sf ? sh : sf) * 2 * sizeof(Tile) + aligned(TOKENS * 4) + aligned(v) + aligned(a) + sums * m * ROWS * 4;
    }
    if (on_rows(b, m)) return aligned(size_t(m) * b.h * 4) + aligned(size_t(m) * b.ffn * 4) + 64;
    return sizeof(Panel) + 2 * aligned(TOKENS * ROWS * 4) + aligned(TOKENS * 4) + aligned(panel_floats(b.h, m) * 4) + panel_floats(b.ffn, m) * 4;
}

void run(const Block& b, const float* x, int m, const float* residual, float* y, bool rounded, void* scratch) {
    uint8_t* s = static_cast<uint8_t*>(scratch);
    for (int t = 0; t < m; t += TOKENS) {
        const int now = least(TOKENS, m - t);
        const size_t at = size_t(t) * b.h;
        const float* r = residual ? residual + at : nullptr;
        if (on_tiles(b, now)) {
            (rounded ? tiles<1> : tiles<3>)(b, x + at, now, r, y + at, s);
        } else if (on_rows(b, now)) {
            float *v = reinterpret_cast<float*>(s), *a = reinterpret_cast<float*>(s + aligned(size_t(now) * b.h * 4));
            float* c = reinterpret_cast<float*>(s + aligned(size_t(now) * b.h * 4) + aligned(size_t(now) * b.ffn * 4));
            normalize_rows(b, x + at, now, v, c, rounded);
            front_rows(b, v, now, 0, b.ffn, a, rounded);
            back_rows(b, a, c, now, 0, b.h, r, y + at, rounded);
        } else {
            const auto way = b.type == Q8_0 ? panels<Q8_0> : b.type == Q4_K ? panels<Q4_K> : b.type == NVFP4 ? panels<NVFP4> : panels<BF16>;
            way(b, x + at, now, r, y + at, rounded, s);
        }
    }
}

}  // namespace

bool available() {
    for (const bool has : {bool(__builtin_cpu_supports("avx2")), bool(__builtin_cpu_supports("fma")), bool(__builtin_cpu_supports("avx512f")), bool(__builtin_cpu_supports("avx512bw")),
                           bool(__builtin_cpu_supports("avx512dq")), bool(__builtin_cpu_supports("avx512vl")), bool(__builtin_cpu_supports("avx512vbmi"))})
        if (!has) return false;
    unsigned a, b, c, d;
    have_amx = __builtin_cpu_supports("avx512bf16") && __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d >> 22 & 1) && (d >> 24 & 1)  // AMX-BF16, AMX-TILE
               && syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
    return true;
}

size_t scratch_bytes(const Block& b, int m) {
    size_t most = 0;
    for (const bool rounded : {false, true})
        for (const int t : {least(m, FEW), m > TOKENS ? m % TOKENS : m, least(m, TOKENS)})
            if (t && block_bytes(b, t, rounded) > most) most = block_bytes(b, t, rounded);
    return most;
}

void ffn(const Block& b, const float* x, int m, const float* residual, float* y, void* scratch) { run(b, x, m, residual, y, false, scratch); }
void ffn_bf16(const Block& b, const float* x, int m, const float* residual, float* y, void* scratch) { run(b, x, m, residual, y, true, scratch); }

void normalize(const Block& b, const float* x, int m, float* v, float* c) { normalize_rows(b, x, m, v, c, false); }
void front(const Block& b, const float* v, int m, int first, int last, float* a) {
    for (int t = 0; t < m; t += FEW) front_rows(b, v + size_t(t) * b.h, least(FEW, m - t), first, last, a + size_t(t) * b.ffn, false);
}
void back(const Block& b, const float* a, const float* c, int m, int first, int last, const float* residual, float* y) {
    for (int t = 0; t < m; t += FEW) {
        const size_t at = size_t(t) * b.h;
        back_rows(b, a + size_t(t) * b.ffn, c + t, least(FEW, m - t), first, last, residual ? residual + at : nullptr, y + at, false);
    }
}

}  // namespace dense_ffn
