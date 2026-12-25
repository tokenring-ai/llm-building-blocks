// See attention_residuals.h.
//
// A read goes over the sources twice, all of them side by side: first for their lengths and their products with the
// query, then for the sum. The sources are not normalised in memory: their factors go into the weights. The merge does a
// batch of tokens at a time: the messages and the gate's inputs, the product with `down`, and then a block of
// channels after the other, for which the two other products and the mix stay in the L1 or L2 cache.
#include "attention_residuals.h"
#include "dense_matmul.h"

#include <cmath>
#include <immintrin.h>
#include <initializer_list>

#define AVX512 __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl")))
#define AVX512_BF16 __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512bf16")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace attention_residuals {
namespace {

constexpr int TOKENS = 64;     // of a merge at a time
constexpr int CHANNELS = 256;  // of a merge's outputs at a time
constexpr int FEW = 4;         // tokens up to here take the gate's outputs 16 rows at a time, more go to dense_matmul
constexpr int BLOCK = 1024;    // a sum of squares starts again after so many channels: small ones after a huge one lose precision
constexpr int PASS = 6;        // sources side by side in the first pass

int least(int a, int b) { return a < b ? a : b; }

AVX512 INLINE __mmask16 first(int n) { return n >= 16 ? 0xffff : __mmask16((1u << n) - 1); }

// The squared lengths of N sources and their products with q. U: registers for each sum, so that no addition waits.
template <int N, int U>
AVX512 void measure(const float* const* v, const float* q, int h, float* square, float* dot) {
    __m512 ss[N][U], dt[N][U];
    UNROLL for (int i = 0; i < N; ++i)
        UNROLL for (int u = 0; u < U; ++u) ss[i][u] = dt[i][u] = _mm512_setzero_ps();
    int c = 0;
    for (; c + 16 * U <= h; c += 16 * U)
        UNROLL for (int u = 0; u < U; ++u) {
            const __m512 b = _mm512_loadu_ps(q + c + 16 * u);
            UNROLL for (int i = 0; i < N; ++i) {
                const __m512 a = _mm512_loadu_ps(v[i] + c + 16 * u);
                ss[i][u] = _mm512_fmadd_ps(a, a, ss[i][u]);
                dt[i][u] = _mm512_fmadd_ps(a, b, dt[i][u]);
            }
        }
    for (; c < h; c += 16) {
        const __mmask16 some = first(h - c);
        const __m512 b = _mm512_maskz_loadu_ps(some, q + c);
        UNROLL for (int i = 0; i < N; ++i) {
            const __m512 a = _mm512_maskz_loadu_ps(some, v[i] + c);
            ss[i][0] = _mm512_fmadd_ps(a, a, ss[i][0]);
            dt[i][0] = _mm512_fmadd_ps(a, b, dt[i][0]);
        }
    }
    UNROLL for (int i = 0; i < N; ++i) {
        UNROLL for (int u = 1; u < U; ++u) {
            ss[i][0] = _mm512_add_ps(ss[i][0], ss[i][u]);
            dt[i][0] = _mm512_add_ps(dt[i][0], dt[i][u]);
        }
        square[i] = _mm512_reduce_add_ps(ss[i][0]);
        dot[i] = _mm512_reduce_add_ps(dt[i][0]);
    }
}

// out = the sum of N sources times their weights, added to what is there or not. Returns the sum of its squares.
template <int N>
AVX512 float add_up(const float* const* v, const float* weight, int h, float* out, bool add) {
    __m512 w[N], square[4], total = _mm512_setzero_ps();
    UNROLL for (int i = 0; i < N; ++i) w[i] = _mm512_set1_ps(weight[i]);
    UNROLL for (int u = 0; u < 4; ++u) square[u] = _mm512_setzero_ps();
    const __mmask16 old = add ? 0xffff : 0;
    int c = 0;
    for (; c + 64 <= h; c += 64) {
        UNROLL for (int u = 0; u < 4; ++u) {
            const int at = c + 16 * u;
            __m512 o = _mm512_fmadd_ps(w[0], _mm512_loadu_ps(v[0] + at), _mm512_maskz_loadu_ps(old, out + at));
            UNROLL for (int i = 1; i < N; ++i) o = _mm512_fmadd_ps(w[i], _mm512_loadu_ps(v[i] + at), o);
            _mm512_storeu_ps(out + at, o);
            square[u] = _mm512_fmadd_ps(o, o, square[u]);
        }
        if (c % BLOCK == BLOCK - 64) {
            total = _mm512_add_ps(total, _mm512_add_ps(_mm512_add_ps(square[0], square[1]), _mm512_add_ps(square[2], square[3])));
            UNROLL for (int u = 0; u < 4; ++u) square[u] = _mm512_setzero_ps();
        }
    }
    for (; c < h; c += 16) {
        const __mmask16 some = first(h - c);
        __m512 o = _mm512_maskz_loadu_ps(old & some, out + c);
        UNROLL for (int i = 0; i < N; ++i) o = _mm512_fmadd_ps(w[i], _mm512_maskz_loadu_ps(some, v[i] + c), o);
        _mm512_mask_storeu_ps(out + c, some, o);
        square[0] = _mm512_fmadd_ps(o, o, square[0]);  // zeros after the last channel
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(total, _mm512_add_ps(_mm512_add_ps(square[0], square[1]), _mm512_add_ps(square[2], square[3]))));
}

float factor(float square, int h, float eps) { return 1.f / std::sqrt(square / float(h) + eps); }

// u, and the sum of its squares.
float attend(const float* slots, const Sources& s, const float* q, float* u) {
    const float* v[MAX_SOURCES];
    float square[MAX_SOURCES], a[MAX_SOURCES], length[MAX_SOURCES], most = -INFINITY, sum = 0;
    for (int i = 0; i < s.n; ++i) v[i] = slots + size_t(s.slot[i]) * s.h;
    for (int i = 0; i < s.n; i += PASS) switch (s.n - i) {
            case 1: measure<1, 4>(v + i, q, s.h, square + i, a + i); break;
            case 2: measure<2, 4>(v + i, q, s.h, square + i, a + i); break;
            case 3: measure<3, 3>(v + i, q, s.h, square + i, a + i); break;
            case 4: measure<4, 2>(v + i, q, s.h, square + i, a + i); break;
            case 5: measure<5, 2>(v + i, q, s.h, square + i, a + i); break;
            default: measure<6, 2>(v + i, q, s.h, square + i, a + i);
        }
    for (int i = 0; i < s.n; ++i) {
        length[i] = factor(square[i], s.h, s.eps);
        a[i] *= length[i] * s.scale;
        most = std::fmax(most, a[i]);
    }
    for (int i = 0; i < s.n; ++i) sum += a[i] = std::exp(a[i] - most);
    for (int i = 0; i < s.n; ++i) a[i] = a[i] / sum * (s.normalize_values ? length[i] : 1.f);
    float all = 0;
    for (int i = 0; i < s.n; i += 8) switch (s.n - i) {
            case 1: all = add_up<1>(v + i, a + i, s.h, u, i > 0); break;
            case 2: all = add_up<2>(v + i, a + i, s.h, u, i > 0); break;
            case 3: all = add_up<3>(v + i, a + i, s.h, u, i > 0); break;
            case 4: all = add_up<4>(v + i, a + i, s.h, u, i > 0); break;
            case 5: all = add_up<5>(v + i, a + i, s.h, u, i > 0); break;
            case 6: all = add_up<6>(v + i, a + i, s.h, u, i > 0); break;
            case 7: all = add_up<7>(v + i, a + i, s.h, u, i > 0); break;
            default: all = add_up<8>(v + i, a + i, s.h, u, i > 0);
        }
    return all;
}

AVX512 float sum_of_squares(const float* x, int h) {
    __m512 s[4], total = _mm512_setzero_ps();
    UNROLL for (int u = 0; u < 4; ++u) s[u] = _mm512_setzero_ps();
    int c = 0;
    for (; c + 64 <= h; c += 64) {
        UNROLL for (int u = 0; u < 4; ++u) {
            const __m512 v = _mm512_loadu_ps(x + c + 16 * u);
            s[u] = _mm512_fmadd_ps(v, v, s[u]);
        }
        if (c % BLOCK == BLOCK - 64) {
            total = _mm512_add_ps(total, _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
            UNROLL for (int u = 0; u < 4; ++u) s[u] = _mm512_setzero_ps();
        }
    }
    for (; c < h; c += 16) {
        const __m512 v = _mm512_maskz_loadu_ps(first(h - c), x + c);
        s[0] = _mm512_fmadd_ps(v, v, s[0]);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(total, _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3]))));
}

AVX512 void scaled(const float* x, float by, const float* norm, int h, float* out) {
    const __m512 f = _mm512_set1_ps(by);
    for (int c = 0; c < h; c += 16) {
        const __mmask16 some = first(h - c);
        __m512 v = _mm512_mul_ps(_mm512_maskz_loadu_ps(some, x + c), f);
        if (norm) v = _mm512_mul_ps(v, _mm512_maskz_loadu_ps(some, norm + c));
        _mm512_mask_storeu_ps(out + c, some, v);
    }
}

// exp(2 x) - 1, to float32's precision for small x too. Beyond +-10 as at 10, where tanh is 1 in float32.
AVX512 INLINE __m512 expm1_twice(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-10.f)), _mm512_set1_ps(10.f));
    x = _mm512_add_ps(x, x);
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);  // ln 2 in two parts
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.f / 5040);
    for (const float k : {720.f, 120.f, 24.f, 6.f, 2.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1 / k));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, r), r, r);
    const __m512 one = _mm512_set1_ps(1.f), power = _mm512_scalef_ps(one, n);
    return _mm512_fmadd_ps(p, power, _mm512_sub_ps(power, one));
}

// (1 - tanh f) dest + tanh(g) msg, with tanh x = e / (e + 2) for e = exp(2 x) - 1 and one division for both.
AVX512 INLINE __m512 mixed(__m512 f, __m512 g, __m512 dest, __m512 msg) {
    const __m512 two = _mm512_set1_ps(2.f), e = expm1_twice(g);
    const __m512 a = _mm512_add_ps(expm1_twice(f), two), b = _mm512_add_ps(e, two);
    const __m512 all = _mm512_fmadd_ps(_mm512_mul_ps(e, a), msg, _mm512_mul_ps(_mm512_mul_ps(two, b), dest));
    return _mm512_div_ps(all, _mm512_mul_ps(a, b));
}

AVX512 void combine(const float* f, const float* g, const float* dest, const float* msg, int h, float* out) {
    for (int c = 0; c < h; c += 16) {
        const __mmask16 some = first(h - c);
        _mm512_mask_storeu_ps(out + c, some,
                              mixed(_mm512_maskz_loadu_ps(some, f + c), _mm512_maskz_loadu_ps(some, g + c),
                                    _mm512_maskz_loadu_ps(some, dest + c), _mm512_maskz_loadu_ps(some, msg + c)));
    }
}

// The sum of each of 16 registers.
AVX512 INLINE __m512 sums(__m512* s) {
    UNROLL for (int i = 0; i < 16; i += 2) s[i] = _mm512_add_ps(_mm512_unpacklo_ps(s[i], s[i + 1]), _mm512_unpackhi_ps(s[i], s[i + 1]));
    UNROLL for (int i = 0; i < 16; i += 4) {
        const __m512d a = _mm512_castps_pd(s[i]), b = _mm512_castps_pd(s[i + 2]);
        s[i] = _mm512_add_ps(_mm512_castpd_ps(_mm512_unpacklo_pd(a, b)), _mm512_castpd_ps(_mm512_unpackhi_pd(a, b)));
    }
    UNROLL for (int i = 0; i < 16; i += 8)
        s[i] = _mm512_add_ps(_mm512_shuffle_f32x4(s[i], s[i + 4], 0x88), _mm512_shuffle_f32x4(s[i], s[i + 4], 0xdd));
    return _mm512_add_ps(_mm512_shuffle_f32x4(s[0], s[8], 0x88), _mm512_shuffle_f32x4(s[0], s[8], 0xdd));
}

// 16 rows of W, or the first `rows` of them, times z, which has zeros up to a multiple of 32.
AVX512_BF16 INLINE __m512 product16(const uint16_t* w, int rows, int rank, const uint16_t* z) {
    __m512 s[16];
    const int all = rank / 32 * 32;
    const __mmask32 rest = (1u << (rank - all)) - 1;
    UNROLL for (int r = 0; r < 16; ++r) {
        s[r] = _mm512_setzero_ps();
        if (r >= rows) continue;
        const uint16_t* row = w + size_t(r) * rank;
        _mm_prefetch((const char*)(row + 2048), _MM_HINT_T0);
        _mm_prefetch((const char*)(row + 2048 + 32), _MM_HINT_T0);
        for (int j = 0; j < all; j += 32) s[r] = _mm512_dpbf16_ps(s[r], (__m512bh)_mm512_loadu_si512(z + j), (__m512bh)_mm512_loadu_si512(row + j));
        if (rest) s[r] = _mm512_dpbf16_ps(s[r], (__m512bh)_mm512_loadu_si512(z + all), (__m512bh)_mm512_maskz_loadu_epi16(rest, row + all));
    }
    return sums(s);
}

// The gate's two products and the mix for one token. `rounded`: room for z in bfloat16, to a multiple of 32.
AVX512_BF16 void gated(const Gate& gate, const float* z, uint16_t* rounded, const float* dest, const float* msg, int h, float* out) {
    for (int j = 0; j < gate.rank; j += 32) {
        const int left = gate.rank - j;
        const __m512 a = _mm512_maskz_loadu_ps(first(left), z + j), b = _mm512_maskz_loadu_ps(left > 16 ? first(left - 16) : 0, z + j + 16);
        _mm512_storeu_si512(rounded + j, (__m512i)_mm512_cvtne2ps_pbh(b, a));
    }
    for (int c = 0; c < h; c += 16) {
        const int n = least(16, h - c);
        const size_t at = size_t(c) * gate.rank;
        const __m512 f = product16(gate.forget + at, n, gate.rank, rounded), g = product16(gate.gain + at, n, gate.rank, rounded);
        const __mmask16 some = first(n);
        _mm512_mask_storeu_ps(out + c, some, mixed(f, g, _mm512_maskz_loadu_ps(some, dest + c), _mm512_maskz_loadu_ps(some, msg + c)));
    }
}

size_t whole(size_t bytes) { return (bytes + 63) / 64 * 64; }

size_t product_bytes(int m, int h, int rank) {
    const dense_matmul::Matrix down{dense_matmul::BF16, rank, 2 * h, nullptr}, up{dense_matmul::BF16, CHANNELS, rank, nullptr};
    const size_t a = dense_matmul::scratch_bytes(down, m), b = dense_matmul::scratch_bytes(up, m);
    return a > b ? a : b;
}

}  // namespace

bool available() { return dense_matmul::available(); }

void read(const float* slots, const Sources& s, const float* q, float* u) { attend(slots, s, q, u); }

void read_norm(const float* slots, const Sources& s, const float* q, const float* norm, float* x) {
    const float square = attend(slots, s, q, x);
    scaled(x, factor(square, s.h, s.eps), norm, s.h, x);
}

size_t merge_scratch_bytes(int m, int h, int rank) {
    const size_t t = least(m, TOKENS);
    return whole(t * h * 4) + whole(t * h * 8) + whole(t * rank * 4) + 2 * whole(t * CHANNELS * 4) + product_bytes(int(t), h, rank);
}

void merge_bf16(const float* slots, size_t stride, int m, const Sources& s, const float* q, const float* dest, const Gate& gate,
                float* merged, void* scratch) {
    const size_t h = s.h, rank = gate.rank;
    auto* at = static_cast<uint8_t*>(scratch);
    const auto take = [&](size_t floats) {
        auto* p = reinterpret_cast<float*>(at);
        at += whole(floats * 4);
        return p;
    };
    const size_t batch = least(m, TOKENS);
    float *msg = take(batch * h), *pair = take(batch * 2 * h), *z = take(batch * rank), *f = take(batch * CHANNELS), *g = take(batch * CHANNELS);
    for (int t0 = 0; t0 < m; t0 += TOKENS) {
        const int now = least(TOKENS, m - t0);
        const float* d = dest + t0 * h;
        for (int t = 0; t < now; ++t) {
            float* to = pair + t * 2 * h;
            const float square = attend(slots + (t0 + t) * stride, s, q, msg + t * h);
            scaled(d + t * h, factor(sum_of_squares(d + t * h, s.h), s.h, s.eps), nullptr, s.h, to);
            scaled(msg + t * h, factor(square, s.h, s.eps), nullptr, s.h, to + h);
        }
        dense_matmul::mul_bf16({dense_matmul::BF16, gate.rank, 2 * s.h, gate.down}, pair, now, z, rank, at);
        if (now <= FEW) {
            for (int t = 0; t < now; ++t) gated(gate, z + t * rank, static_cast<uint16_t*>(static_cast<void*>(at)), d + t * h, msg + t * h, s.h, merged + (t0 + t) * h);
            continue;
        }
        for (int c = 0; c < s.h; c += CHANNELS) {
            const int n = least(CHANNELS, s.h - c);
            dense_matmul::mul_bf16({dense_matmul::BF16, n, gate.rank, gate.forget + c * rank}, z, now, f, CHANNELS, at);
            dense_matmul::mul_bf16({dense_matmul::BF16, n, gate.rank, gate.gain + c * rank}, z, now, g, CHANNELS, at);
            for (int t = 0; t < now; ++t)
                combine(f + t * CHANNELS, g + t * CHANNELS, d + t * h + c, msg + t * h + c, n, merged + (t0 + t) * h + c);
        }
    }
}

}  // namespace attention_residuals
