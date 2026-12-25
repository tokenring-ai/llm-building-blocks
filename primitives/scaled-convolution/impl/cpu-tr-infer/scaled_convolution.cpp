// Token after token. Static weights are turned first, from [channels][taps] to [taps][channels], 512 channels at a time.
#include "scaled_convolution.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f")))

namespace scaled_convolution {
namespace {

constexpr int WIDE = 512, MOST_TAPS = 8;

__mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : __mmask16((1u << n) - 1); }

// y = scale (x + sum over i of rows[i] (weights[i] + own[i])), n channels; own may be null.
template <int K>
AVX512 void token(const float* x, const float* const* rows, const float* const* weights, const float* own, float scale, int n, float* y) {
    __m512 more[K];
    if (own)
        for (int i = 0; i < K; ++i) more[i] = _mm512_set1_ps(own[K - 1 - i]);
    const __m512 by = _mm512_set1_ps(scale);
    for (int c = 0; c < n; c += 16) {
        const __mmask16 mask = first(n - c);
        __m512 v = _mm512_maskz_loadu_ps(mask, x + c);
#pragma GCC unroll 8
        for (int i = 0; i < K; ++i) {
            __m512 w = _mm512_maskz_loadu_ps(mask, weights[i] + c);
            if (own) w = _mm512_add_ps(w, more[i]);
            v = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, rows[i] + c), w, v);
        }
        _mm512_mask_storeu_ps(y + c, mask, _mm512_mul_ps(v, by));
    }
}
using Token = void (*)(const float*, const float* const*, const float* const*, const float*, float, int, float*);
constexpr Token TOKEN[MOST_TAPS + 1] = {nullptr, nullptr, token<2>, token<3>, token<4>, token<5>, token<6>, token<7>, token<8>};

// [n][taps] -> [taps][WIDE]
AVX512 void by_tap(const float* w, int n, int taps, float (*out)[WIDE]) {
    int c = 0;
    if (taps == 4) {
        const __m512i even = _mm512_set_epi32(28, 24, 20, 16, 12, 8, 4, 0, 28, 24, 20, 16, 12, 8, 4, 0);
        for (; c + 16 <= n; c += 16) {
            const __m512 a = _mm512_loadu_ps(w + 4 * c), b = _mm512_loadu_ps(w + 4 * c + 16), d = _mm512_loadu_ps(w + 4 * c + 32), e = _mm512_loadu_ps(w + 4 * c + 48);
            for (int i = 0; i < 4; ++i) {
                const __m512i at = _mm512_add_epi32(even, _mm512_set1_epi32(i));
                const __m512 low = _mm512_permutex2var_ps(a, at, b), high = _mm512_permutex2var_ps(d, at, e);
                _mm512_store_ps(out[i] + c, _mm512_shuffle_f32x4(low, high, 0x44));
            }
        }
    }
    for (; c < n; ++c)
        for (int i = 0; i < taps; ++i) out[i][c] = w[c * taps + i];
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void convolve(const Convolution& a, const float* x, float* history, float* y, int c0, int c1) {
    const int past = a.taps - 1, size = a.heads ? a.channels / a.heads : a.channels;
    const Token run = TOKEN[a.taps];
    const int wide = a.heads ? c1 - c0 : WIDE;
    for (int c = c0; c < c1; c += wide) {
        const int n = std::min(wide, c1 - c);
        // Row i of the history with the tokens after it, from channel c.
        const auto row = [&](int i) { return i < past ? history + size_t(i) * a.channels + c : x + size_t(i - past) * a.channels + c; };
        alignas(64) float turned[MOST_TAPS][WIDE];
        const float* weights[MOST_TAPS];
        if (!a.heads) by_tap(a.weight + size_t(c) * a.taps, n, a.taps, turned);
        for (int i = 0; i < a.taps; ++i) weights[i] = a.heads ? a.weight + size_t(past - i) * a.channels + c : turned[i];
        for (int t = 0; t < a.m; ++t) {
            const float* rows[MOST_TAPS];
            for (int i = 0; i < a.taps; ++i) rows[i] = row(t + i);
            float* out = y + size_t(t) * a.channels + c;
            if (!a.heads) {
                run(rows[past], rows, weights, nullptr, a.scale, n, out);
                continue;
            }
            for (int from = 0; from < n;) {  // the channels of one head after another
                const int head = (c + from) / size, count = std::min(n - from, (head + 1) * size - (c + from));
                const float *in[MOST_TAPS], *w[MOST_TAPS];
                for (int i = 0; i < a.taps; ++i) in[i] = rows[i] + from, w[i] = weights[i] + from;
                run(in[past], in, w, a.own + (size_t(t) * a.heads + head) * a.taps, a.scale, count, out + from);
                from += count;
            }
        }
        for (int i = 0; i < past; ++i) std::memmove(history + size_t(i) * a.channels + c, row(a.m + i), size_t(n) * sizeof(float));
    }
}

}  // namespace scaled_convolution
