// convolve: 64 channels at a time, their weights transposed to [tap][channel]; then 4 rows at a time, with their sums in registers.
#include "conformer_convolution.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <type_traits>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE AVX512 __attribute__((always_inline)) inline

namespace conformer_convolution {
namespace {

constexpr int VECTORS = 4, BLOCK = 16 * VECTORS;  // channels taken together
constexpr int ROWS = 4;

INLINE __mmask16 first_of(int n) { return n >= 16 ? __mmask16(0xffff) : n <= 0 ? __mmask16(0) : __mmask16((1u << n) - 1); }

INLINE __m512 exponential(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693145752f), x);  // ln 2 in two parts
    r = _mm512_fnmadd_ps(k, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
    return _mm512_scalef_ps(_mm512_add_ps(p, _mm512_set1_ps(1.f)), k);
}
INLINE __m512 sigmoid(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exponential(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

struct Constants {  // of a block of channels
    alignas(64) float bias[BLOCK], scale[BLOCK], shift[BLOCK];
    bool norm, silu;
};

// R rows of V vectors of channels; `from` is the input row of tap 0 of the first of them. Taps lo .. hi - 1.
template <int R, int V>
AVX512 void rows(const float* from, size_t channels, const float* w, int lo, int hi, const Constants& k, int count, float* y) {
    __m512 sum[R][V];
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) sum[r][i] = _mm512_load_ps(k.bias + 16 * i);
    const __mmask16 last = first_of(count - 16 * (V - 1));
    const auto mask = [&](int i) __attribute__((always_inline)) { return i == V - 1 ? last : __mmask16(0xffff); };
    for (int j = lo; j < hi; ++j) {
        __m512 by[V];
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) by[i] = _mm512_load_ps(w + size_t(j) * BLOCK + 16 * i);
        const float* x = from + j * ptrdiff_t(channels);
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
            for (int i = 0; i < V; ++i) {
                const float* at = x + r * channels + 16 * i;
                sum[r][i] = _mm512_fmadd_ps(by[i], i == V - 1 ? _mm512_maskz_loadu_ps(last, at) : _mm512_loadu_ps(at), sum[r][i]);
            }
    }
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) {
            __m512 z = sum[r][i];
            if (k.norm) z = _mm512_fmadd_ps(z, _mm512_load_ps(k.scale + 16 * i), _mm512_load_ps(k.shift + 16 * i));
            if (k.silu) z = _mm512_mul_ps(z, sigmoid(z));
            _mm512_mask_storeu_ps(y + r * channels + 16 * i, mask(i), z);
        }
}
template <int R>
AVX512 void rows(const float* from, size_t channels, const float* w, int lo, int hi, const Constants& k, int count, float* y) {
    if (count > 48) rows<R, 4>(from, channels, w, lo, hi, k, count, y);
    else if (count > 32) rows<R, 3>(from, channels, w, lo, hi, k, count, y);
    else if (count > 16) rows<R, 2>(from, channels, w, lo, hi, k, count, y);
    else rows<R, 1>(from, channels, w, lo, hi, k, count, y);
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

AVX512 void gate(int channels, int valid, const float* x, float* y, int first, int count) {
    for (int r = first; r < first + count; ++r) {
        float* to = y + size_t(r) * channels;
        if (r >= valid) {
            std::memset(to, 0, size_t(channels) * sizeof(float));
            continue;
        }
        const float *a = x + size_t(r) * 2 * channels, *b = a + channels;
        for (int c = 0; c < channels; c += 16) {
            const __mmask16 mask = first_of(channels - c);
            _mm512_mask_storeu_ps(to + c, mask, _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, a + c), sigmoid(_mm512_maskz_loadu_ps(mask, b + c))));
        }
    }
}

size_t scratch_bytes(const Convolution& c) { return size_t(c.taps) * BLOCK * sizeof(float); }

AVX512 void convolve(const Convolution& s, int n, const float* x, const float* weight, const float* bias, const float* norm_scale,
                     const float* norm_shift, float* y, void* scratch, int first, int count) {
    float* const w = static_cast<float*>(scratch);
    const size_t channels = size_t(s.channels);
    const int end = first + count;
    for (int c0 = 0; c0 < s.channels; c0 += BLOCK) {
        const int have = std::min(BLOCK, s.channels - c0);
        Constants k = {};
        k.norm = norm_scale, k.silu = s.silu;
        for (int c = 0; c < have; ++c) {
            for (int j = 0; j < s.taps; ++j) w[size_t(j) * BLOCK + c] = weight[(size_t(c0) + c) * s.taps + j];
            k.bias[c] = bias[c0 + c];
            if (k.norm) k.scale[c] = norm_scale[c0 + c], k.shift[c] = norm_shift[c0 + c];
        }
        for (int r = first; r < end;) {
            const float* from = x + (ptrdiff_t(r) - s.before) * ptrdiff_t(channels) + c0;
            float* to = y + size_t(r) * channels + c0;
            // Taps that lie within the clip for all of the rows; the first and the last rows of the clip go one by one.
            const bool inside = r >= s.before && r + ROWS - 1 + s.taps - 1 - s.before < n && r + ROWS <= end;
            if (inside) rows<ROWS>(from, channels, w, 0, s.taps, k, have, to);
            else rows<1>(from, channels, w, std::max(0, s.before - r), std::min(s.taps, n - r + s.before), k, have, to);
            r += inside ? ROWS : 1;
        }
    }
}

}  // namespace conformer_convolution
