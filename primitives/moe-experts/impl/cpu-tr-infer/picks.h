// What both operations share: the scratch memory, the picks sorted by expert, and the gating.
#pragma once
#include <cstring>

#include "decode.h"

namespace moe_tr_infer {
namespace {

constexpr int GROUP = 96;   // picks of one expert taken at a time, at most
constexpr int PANEL = 4;    // rows decoded at a time
constexpr int COLS = 1024;  // columns decoded at a time

constexpr int least(int a, int b) { return a < b ? a : b; }

struct Scratch {
    int32_t* start;     // [n + 1]: where the picks of each expert end in `pick`, once sorted
    int32_t* pick;      // [m k]: t k + j, by expert
    float *x, *g, *u, *d;  // a group's hidden states [][h], gate and up [][ffn], down [][h]
    float* xs;          // the scales of a group's rounded activations [][max(h, ffn) / 16]
    float* panel;       // decoded weights [PANEL][COLS], or what `few_tokens` makes of its tokens
    size_t bytes;
};
inline Scratch carve(void* p, int m, int n, int k, int h, int ffn) {
    char *base = static_cast<char*>(p), *at = base;
    const auto take = [&](size_t bytes) {
        char* was = at;
        at += (bytes + 63) & ~size_t(63);
        return was;
    };
    const size_t group = size_t(m) * k < GROUP ? size_t(m) * k : GROUP;
    const auto floats = [&](size_t count) { return reinterpret_cast<float*>(take(count * 4)); };
    Scratch s;
    s.start = reinterpret_cast<int32_t*>(take((size_t(n) + 1) * 4));
    s.pick = reinterpret_cast<int32_t*>(take(size_t(m) * k * 4));
    s.x = floats(group * h), s.g = floats(group * ffn), s.u = floats(group * ffn), s.d = floats(group * h);
    const size_t wider = size_t(h > ffn ? h : ffn);
    s.xs = floats(group * (wider / 16));
    s.panel = floats(wider * 4 > PANEL * COLS ? wider * 4 : PANEL * COLS);
    s.bytes = size_t(at - base);
    return s;
}

// Calls take(expert, picks, count) for groups of up to G <= GROUP picks of one expert, each t k + j.
template <int G, class F>
void by_expert(const Scratch& s, const int32_t* idx, int m, int n, int k, F take) {
    const size_t picks = size_t(m) * k;
    std::memset(s.start, 0, (size_t(n) + 1) * 4);
    for (size_t p = 0; p < picks; ++p)
        if (idx[p] >= 0 && idx[p] < n) ++s.start[idx[p] + 1];
    for (int e = 0; e < n; ++e) s.start[e + 1] += s.start[e];
    for (size_t p = 0; p < picks; ++p)
        if (idx[p] >= 0 && idx[p] < n) s.pick[s.start[idx[p]]++] = int32_t(p);
    for (int e = 0, at = 0; e < n; ++e)
        for (; at < s.start[e]; at = least(s.start[e], at + G)) take(e, s.pick + at, least(G, s.start[e] - at));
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
// silu(g) * u
AVX512 INLINE __m512 gated(__m512 g, __m512 u) {
    const __m512 below = _mm512_add_ps(_mm512_set1_ps(1.f), exp16(_mm512_sub_ps(_mm512_setzero_ps(), g)));
    return _mm512_mul_ps(_mm512_div_ps(g, below), u);
}

// exp(v) - 1 for v <= 0, to a few units in its last place
AVX512 INLINE __m512 expm1(__m512 v) {
    v = _mm512_max_ps(v, _mm512_set1_ps(-128.f));
    const __m512 one = _mm512_set1_ps(1.f), e = _mm512_roundscale_ps(_mm512_mul_ps(v, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(e, _mm512_set1_ps(0.693145752f), v);
    r = _mm512_fnmadd_ps(e, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.f / 5040);
    const float c[] = {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f};
    UNROLL for (int i = 0; i < 5; ++i) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c[i]));
    const __m512 power = _mm512_scalef_ps(one, e);
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, r), r, r);  // exp(r) - 1
    return _mm512_fmadd_ps(p, power, _mm512_sub_ps(power, one));
}
// (limit tanh(max(u, 0) / limit))^2; tanh(z) = -d / (2 + d) with d = exp(-2 z) - 1
AVX512 INLINE __m512 clamped_relu2(__m512 u, float limit) {
    const __m512 d = expm1(_mm512_mul_ps(_mm512_max_ps(u, _mm512_setzero_ps()), _mm512_set1_ps(-2.f / limit)));
    const __m512 v = _mm512_mul_ps(_mm512_set1_ps(-limit), _mm512_div_ps(d, _mm512_add_ps(_mm512_set1_ps(2.f), d)));
    return _mm512_mul_ps(v, v);
}

// y += w * d; h is a multiple of 16.
AVX512 inline void add(float* y, float w, const float* d, int h) {
    const __m512 a = _mm512_set1_ps(w);
    for (int i = 0; i < h; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(a, _mm512_load_ps(d + i), _mm512_loadu_ps(y + i)));
}

}  // namespace
}  // namespace moe_tr_infer
