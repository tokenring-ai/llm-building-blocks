// See short_convolution.h.
//
// Up to FEW tokens: 16 channels after another, each through all tokens, with weights and history in registers. More: token after token over
// WIDE channels at a time, whose weights are turned once from [channels][taps] to [taps][channels] and whose last inputs lie in a small
// ring of rows. The sums are the same. `Block`: token after token.
#include "short_convolution.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE __attribute__((target("avx512f"), always_inline)) inline

namespace short_convolution {
namespace {

constexpr int FEW = 32;     // tokens that are done 16 channels after another
constexpr int WIDE = 2048;  // channels at a time for more tokens: 8 KB of a row, so that the memory is read in long runs
constexpr int WIDE_BLOCK = 512, MOST_TAPS = 8;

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
// To the nearest bfloat16, halves to even; stays float32.
INLINE __m512 round_bf16(__m512 x) {
    const __m512i bits = _mm512_castps_si512(x), odd = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(bits, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff))), _mm512_set1_epi32(int(0xffff0000))));
}

// The input of the convolution at in[0 .. 15]; `gated`: the channel's number in the third row is 2 * channels further on.
template <Form F>
INLINE __m512 input(__mmask16 mask, const float* in, int channels) {
    const __m512 v = _mm512_maskz_loadu_ps(mask, in);
    if (F == Form::gated) return _mm512_mul_ps(v, _mm512_maskz_loadu_ps(mask, in + 2 * size_t(channels)));
    return F == Form::silu_bf16 ? round_bf16(v) : v;
}
template <Form F>
INLINE __m512 output(__mmask16 mask, __m512 sum, const float* in, int channels) {
    if (F == Form::gated) return _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, in + channels), sum);
    return F == Form::silu_bf16 ? round_bf16(silu(sum)) : silu(sum);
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

template <Form F, int K>
AVX512 void by_channels(const Convolution& a, const float* in, float* history, float* y, int c0, int c1) {
    const size_t channels = a.channels, step = F == Form::gated ? 3 * channels : channels;
    for (int c = c0; c < c1; c += 16) {
        const __mmask16 mask = first(c1 - c);
        __m512 weight[K], past[K];
        turn<K>(a.weight + size_t(c) * K, c1 - c, weight);
        for (int i = 0; i < K - 1; ++i) past[i] = _mm512_maskz_loadu_ps(mask, history + i * channels + c);
        for (int t = 0; t < a.m; ++t) {
            const float* row = in + t * step + c;
            const __m512 now = input<F>(mask, row, a.channels);
            __m512 sum = _mm512_mul_ps(weight[K - 1], now);
#pragma GCC unroll 8
            for (int i = 0; i < K - 1; ++i) sum = _mm512_fmadd_ps(weight[i], past[i], sum);
            _mm512_mask_storeu_ps(y + t * channels + c, mask, output<F>(mask, sum, row, a.channels));
#pragma GCC unroll 8
            for (int i = 0; i < K - 2; ++i) past[i] = past[i + 1];
            past[K - 2] = now;
        }
        for (int i = 0; i < K - 1; ++i) _mm512_mask_storeu_ps(history + i * channels + c, mask, past[i]);
    }
}

template <Form F, int K>
AVX512 void by_tokens(const Convolution& a, const float* in, float* history, float* y, int c0, int c1) {
    const size_t channels = a.channels, step = F == Form::gated ? 3 * channels : channels;
    alignas(64) float weight[K][WIDE], ring[K][WIDE];  // row r of the history with the inputs after it is ring[r % K]
    for (int from = c0; from < c1; from += WIDE) {
        const int n = std::min(WIDE, c1 - from);
        for (int c = 0; c < n; c += 16) {
            __m512 w[K];
            turn<K>(a.weight + size_t(from + c) * K, n - c, w);
            for (int i = 0; i < K; ++i) _mm512_store_ps(weight[i] + c, w[i]);
        }
        for (int i = 0; i < K - 1; ++i) std::memcpy(ring[i], history + i * channels + from, size_t(n) * sizeof(float));
        for (int t = 0; t < a.m; ++t) {
            const float* past[K];
            for (int i = 0; i < K - 1; ++i) past[i] = ring[(t + i) % K];
            float* const now = ring[(t + K - 1) % K];
            const float* row = in + t * step + from;
            float* const out = y + t * channels + from;
            for (int c = 0; c < n; c += 16) {
                const __mmask16 mask = first(n - c);
                const __m512 v = input<F>(mask, row + c, a.channels);
                _mm512_store_ps(now + c, v);
                __m512 sum = _mm512_mul_ps(_mm512_load_ps(weight[K - 1] + c), v);
#pragma GCC unroll 8
                for (int i = 0; i < K - 1; ++i) sum = _mm512_fmadd_ps(_mm512_load_ps(weight[i] + c), _mm512_load_ps(past[i] + c), sum);
                _mm512_mask_storeu_ps(out + c, mask, output<F>(mask, sum, row + c, a.channels));
            }
        }
        for (int i = 0; i < K - 1; ++i) std::memcpy(history + i * channels + from, ring[(a.m + i) % K], size_t(n) * sizeof(float));
    }
}

template <Form F, int K>
void run(const Convolution& a, const float* in, float* history, float* y, int c0, int c1) {
    (a.m <= FEW ? by_channels<F, K> : by_tokens<F, K>)(a, in, history, y, c0, c1);
}
using Run = void (*)(const Convolution&, const float*, float*, float*, int, int);
template <Form F>
constexpr Run RUN[MOST_TAPS + 1] = {nullptr, nullptr, run<F, 2>, run<F, 3>, run<F, 4>, run<F, 5>, run<F, 6>, run<F, 7>, run<F, 8>};

// y = sum over lag of (weight[lag] + own) x[lag], n channels. With `number`, channels c .. c + 15 share own[lag][number[c / 16]]; without it
// own[lag] has a number for each channel.
template <int K>
AVX512 void dynamic(const float* const* x, const float* const* weight, const float* const* own, const int* number, int n, float* y) {
    for (int c = 0; c < n; c += 16) {
        const __mmask16 mask = first(n - c);
        __m512 sum = _mm512_setzero_ps();
#pragma GCC unroll 8
        for (int lag = 0; lag < K; ++lag) {
            const __m512 more = number ? _mm512_set1_ps(own[lag][number[c / 16]]) : _mm512_maskz_loadu_ps(mask, own[lag] + c);
            const __m512 w = _mm512_add_ps(_mm512_maskz_loadu_ps(mask, weight[lag] + c), more), v = _mm512_maskz_loadu_ps(mask, x[lag] + c);
            sum = lag ? _mm512_fmadd_ps(w, v, sum) : _mm512_mul_ps(w, v);
        }
        _mm512_mask_storeu_ps(y + c, mask, sum);
    }
}
using Dynamic = void (*)(const float* const*, const float* const*, const float* const*, const int*, int, float*);
constexpr Dynamic DYNAMIC[MOST_TAPS + 1] = {nullptr, dynamic<1>, dynamic<2>, dynamic<3>, dynamic<4>, dynamic<5>, dynamic<6>, dynamic<7>, dynamic<8>};

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void convolve(Form form, const Convolution& c, const float* in, float* history, float* y, int c0, int c1) {
    const Run* table = form == Form::silu ? RUN<Form::silu> : form == Form::gated ? RUN<Form::gated> : RUN<Form::silu_bf16>;
    table[c.taps](c, in, history, y, c0, c1);
}

void convolve(const Block& b, const float* x, float* y, int c0, int c1) {
    const size_t channels = b.channels, groups = b.channels / b.group;
    const bool whole = b.group % 16 == 0 && c0 % 16 == 0;  // 16 channels at a time share their number of `own`
    for (int from = c0; from < c1; from += WIDE_BLOCK) {
        const int n = std::min(WIDE_BLOCK, c1 - from);
        int number[WIDE_BLOCK / 16];
        for (int i = 0; i < WIDE_BLOCK / 16; ++i) number[i] = (from + 16 * i) / b.group;
        for (int t = 0, taps = 0; t < b.m; ++t) {
            taps = t && b.segment[t] == b.segment[t - 1] ? std::min(taps + 1, b.taps) : 1;  // inputs of its own block
            alignas(64) float spread[MOST_TAPS][WIDE_BLOCK];
            const float *rows[MOST_TAPS], *weight[MOST_TAPS], *own[MOST_TAPS];
            for (int lag = 0; lag < taps; ++lag) {
                rows[lag] = x + (t - lag) * channels + from;
                weight[lag] = b.weight + (size_t(b.side) * b.taps + lag) * channels + from;
                own[lag] = b.own + ((size_t(t) * b.sides + b.side) * b.taps + lag) * groups;
                if (whole) continue;
                for (int c = 0; c < n; ++c) spread[lag][c] = own[lag][(from + c) / b.group];
                own[lag] = spread[lag];
            }
            DYNAMIC[taps](rows, weight, own, whole ? number : nullptr, n, y + t * channels + from);
        }
    }
}

}  // namespace short_convolution
