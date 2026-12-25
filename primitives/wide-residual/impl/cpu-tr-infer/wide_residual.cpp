// A token's streams are gone over once: every group of columns is written, added up for the reads and squared while it is in
// registers. A second pass, over the block input alone, normalises it.
#include "wide_residual.h"

#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <utility>

#define AVX512 __attribute__((target("avx512f")))
#define AVX512_INLINE __attribute__((target("avx512f"), always_inline)) inline

namespace wide_residual_cpu {
namespace {

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

struct Weights {
    float keep[MAX_HC], take[MAX_HC], read[2][MAX_HC];
};

// Every CHUNK columns the sums of squares are put aside: a float32 sum of thousands of numbers loses too much.
constexpr int CHUNK = 1024;

// U vectors of columns from c on. All streams are loaded before one is stored: they often lie a multiple of 4096 bytes apart, and
// the processor would hold back the load of one for the store of another.
template <int HC, int READS, int ADDS, int U>
AVX512_INLINE void columns(float* streams, int h, const float* y, const float* y2, const Weights& w, float* const* x, int c,
                           __mmask16 mask, __m512 (&squares)[2][4]) {
    __m512 v[HC][U];
#pragma GCC unroll 8
    for (int s = 0; s < HC; ++s)
#pragma GCC unroll 4
        for (int u = 0; u < U; ++u) v[s][u] = _mm512_maskz_loadu_ps(mask, streams + size_t(s) * h + c + 16 * u);
    if (ADDS) {
#pragma GCC unroll 4
        for (int u = 0; u < U; ++u) {
            __m512 add = _mm512_maskz_loadu_ps(mask, y + c + 16 * u);
            if (ADDS == 2) add = _mm512_add_ps(add, _mm512_maskz_loadu_ps(mask, y2 + c + 16 * u));
#pragma GCC unroll 8
            for (int s = 0; s < HC; ++s)
                v[s][u] = _mm512_fmadd_ps(v[s][u], _mm512_set1_ps(w.keep[s]), _mm512_mul_ps(add, _mm512_set1_ps(w.take[s])));
        }
#pragma GCC unroll 8
        for (int s = 0; s < HC; ++s)
#pragma GCC unroll 4
            for (int u = 0; u < U; ++u) _mm512_mask_storeu_ps(streams + size_t(s) * h + c + 16 * u, mask, v[s][u]);
    }
#pragma GCC unroll 2
    for (int r = 0; r < READS; ++r)
#pragma GCC unroll 4
        for (int u = 0; u < U; ++u) {
            __m512 z = _mm512_mul_ps(v[0][u], _mm512_set1_ps(w.read[r][0]));
#pragma GCC unroll 8
            for (int s = 1; s < HC; ++s) z = _mm512_fmadd_ps(v[s][u], _mm512_set1_ps(w.read[r][s]), z);
            _mm512_mask_storeu_ps(x[r] + c + 16 * u, mask, z);
            squares[r][u] = _mm512_fmadd_ps(z, z, squares[r][u]);
        }
}

AVX512 void normalise(float* x, const float* norm, int h, float by) {
    const __m512 r = _mm512_set1_ps(by);
    for (int c = 0; c < h; c += 16) {
        const __mmask16 mask = h - c >= 16 ? 0xffff : __mmask16((1u << (h - c)) - 1);
        const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(mask, x + c), r), _mm512_maskz_loadu_ps(mask, norm + c));
        _mm512_mask_storeu_ps(x + c, mask, v);
    }
}

// Streams are only read if ADDS is 0. rows: null for the tokens in order.
template <int HC, int READS, int ADDS>
AVX512 void tokens(float* streams, const int* rows, const Write* write, int m, int h, const Read* reads, float eps, const Weights& w) {
    constexpr int U = ADDS ? 2 : 4;
    for (int t = 0; t < m; ++t) {
        float* token = streams + size_t(rows ? rows[t] : t) * HC * h;
        const float *y = ADDS ? write->y + size_t(t) * h : nullptr, *y2 = ADDS == 2 ? write->y2 + size_t(t) * h : nullptr;
        float* x[2] = {};
        for (int r = 0; r < READS; ++r) x[r] = reads[r].x + size_t(t) * h;
        __m512 total[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        for (int c = 0; c < h;) {
            const int end = h - c < CHUNK ? h : c + CHUNK;
            __m512 squares[2][4];
            for (auto& r : squares)
                for (__m512& s : r) s = _mm512_setzero_ps();
            for (; c + 16 * U <= end; c += 16 * U) columns<HC, READS, ADDS, U>(token, h, y, y2, w, x, c, 0xffff, squares);
            for (; c + 16 <= end; c += 16) columns<HC, READS, ADDS, 1>(token, h, y, y2, w, x, c, 0xffff, squares);
            if (c < end) columns<HC, READS, ADDS, 1>(token, h, y, y2, w, x, c, __mmask16((1u << (end - c)) - 1), squares);
            c = end;
            for (int r = 0; r < READS; ++r)
                total[r] = _mm512_add_ps(total[r], _mm512_add_ps(_mm512_add_ps(squares[r][0], squares[r][1]), _mm512_add_ps(squares[r][2], squares[r][3])));
        }
        for (int r = 0; r < READS; ++r) normalise(x[r], reads[r].norm, h, 1.f / std::sqrt(_mm512_reduce_add_ps(total[r]) / float(h) + eps));
    }
}

using Tokens = void (*)(float*, const int*, const Write*, int, int, const Read*, float, const Weights&);

template <int... I>  // I = streams - 1
Tokens choose(int hc, int reads, int adds, std::integer_sequence<int, I...>) {
    static constexpr Tokens all[][3][3] = {{{nullptr, tokens<I + 1, 0, 1>, tokens<I + 1, 0, 2>},
                                            {tokens<I + 1, 1, 0>, tokens<I + 1, 1, 1>, tokens<I + 1, 1, 2>},
                                            {tokens<I + 1, 2, 0>, tokens<I + 1, 2, 1>, tokens<I + 1, 2, 2>}}...};
    return all[hc - 1][reads][adds];
}

void run(float* streams, const int* rows, const Write* write, int m, int hc, int h, const Read* reads, int n_reads, float eps) {
    Weights w = {};
    for (int s = 0; s < hc; ++s) {
        if (write) {
            w.keep[s] = 1.f - write->max_forget * sigmoid(-write->retain[s]);
            w.take[s] = 2.f * sigmoid(write->weights[s]);
        }
        for (int r = 0; r < n_reads; ++r) w.read[r][s] = sigmoid(reads[r].weights[s]);
    }
    const int adds = !write ? 0 : write->y2 ? 2 : 1;
    if (const Tokens f = choose(hc, n_reads, adds, std::make_integer_sequence<int, MAX_HC>())) f(streams, rows, write, m, h, reads, eps, w);
}

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

void read(const float* streams, const int* rows, int m, int hc, int h, const Read* reads, int n_reads, float eps) {
    run(const_cast<float*>(streams), rows, nullptr, m, hc, h, reads, n_reads, eps);
}
void write_read(float* streams, const Write& w, int m, int hc, int h, const Read* reads, int n_reads, float eps) {
    run(streams, nullptr, &w, m, hc, h, reads, n_reads, eps);
}

}  // namespace wide_residual_cpu
