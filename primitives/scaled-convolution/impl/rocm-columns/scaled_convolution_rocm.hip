// See scaled_convolution_rocm.h.
//
// A thread has 4 channels of up to TOKENS tokens. It asks for all their inputs at once and then computes, instead of going from
// token to token. Only the first tokens need the history, so the thread that has read it also writes the new one.
#include "scaled_convolution_rocm.h"

#include <string>
#include <type_traits>

namespace {

thread_local std::string g_err;

constexpr int TOKENS = 8;  // that a thread computes, at least taps - 1
constexpr int GROUP = 64;

struct F4 {
    float v[4];
};

// p[0..3]; with ODD, only the first `left` of them exist and the others are 0.
template <bool ODD>
__device__ __forceinline__ F4 load4(const float* p, int left) {
    if (!ODD || left >= 4) return *reinterpret_cast<const F4*>(p);
    F4 r = {};
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < left) r.v[i] = p[i];
    return r;
}
template <bool ODD>
__device__ __forceinline__ void store4(float* p, const F4& f, int left) {
    if (!ODD || left >= 4) {
        *reinterpret_cast<F4*>(p) = f;
        return;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < left) p[i] = f.v[i];
}

// Grid (channels / (4 GROUP), m / TOKENS). ODD: channels, or those of a head, are no multiple of 4.
template <int TAPS, bool OWN, bool ODD>
__global__ void __launch_bounds__(GROUP) block(scr_convolution a, const float* __restrict__ x, float* __restrict__ history, float* __restrict__ y) {
    constexpr int BEFORE = TAPS - 1;
    const int n = a.channels, c = int(blockIdx.x * GROUP + threadIdx.x) * 4, left = n - c;
    const int t0 = int(blockIdx.y) * TOKENS, tokens = min(TOKENS, a.m - t0);
    if (left <= 0) return;
    F4 in[BEFORE + TOKENS], w[TAPS], more[OWN ? TOKENS : 1][TAPS];  // in: the inputs before the first token, then those of the tokens
#pragma unroll
    for (int i = 0; i < BEFORE; ++i) in[i] = load4<ODD>((t0 ? x + size_t(t0 + i - BEFORE) * n : history + size_t(i) * n) + c, left);
#pragma unroll
    for (int t = 0; t < TOKENS; ++t)
        if (t < tokens) in[BEFORE + t] = load4<ODD>(x + size_t(t0 + t) * n + c, left);
    if constexpr (OWN) {
#pragma unroll
        for (int lag = 0; lag < TAPS; ++lag) w[lag] = load4<ODD>(a.weight + size_t(lag) * n + c, left);
        const int size = n / a.heads;
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (t >= tokens) break;
            const float* row = a.own + size_t(t0 + t) * a.heads * TAPS;
#pragma unroll
            for (int k = 0; k < (ODD ? 4 : 1); ++k) {
                struct Taps {
                    float v[TAPS];
                };
                const Taps one = *reinterpret_cast<const Taps*>(row + min(c + k, n - 1) / size * TAPS);
#pragma unroll
                for (int i = 0; i < TAPS * (ODD ? 1 : 4); ++i) more[t][i % TAPS].v[ODD ? k : i / TAPS] = one.v[i % TAPS];
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int lag = 0; lag < TAPS; ++lag) w[lag].v[k] = a.weight[size_t(ODD ? min(c + k, n - 1) : c + k) * TAPS + BEFORE - lag];
    }
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        if (t >= tokens) break;
        F4 sum = in[BEFORE + t];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int lag = 0; lag < TAPS; ++lag)
                sum.v[k] = fmaf(OWN ? w[lag].v[k] + more[OWN ? t : 0][lag].v[k] : w[lag].v[k], in[BEFORE + t - lag].v[k], sum.v[k]);
            sum.v[k] *= a.scale;
        }
        store4<ODD>(y + size_t(t0 + t) * n + c, sum, left);
    }
    if (t0 == 0) {
        F4 last[BEFORE];
#pragma unroll
        for (int i = 0; i < BEFORE; ++i) {
            const int row = a.m + i;  // of the history and x, one after the other
            last[i] = load4<ODD>((row < BEFORE ? history + size_t(row) * n : x + size_t(row - BEFORE) * n) + c, left);
        }
        // All are read before the first is written: with few tokens the new rows are old ones moved up.
#pragma unroll
        for (int i = 0; i < BEFORE; ++i) store4<ODD>(history + size_t(i) * n + c, last[i], left);
    }
}

template <int TAPS = 2>
void launch(const scr_convolution& a, const float* x, float* history, float* y, hipStream_t s) {
    if constexpr (TAPS <= 8) {
        if (a.taps != TAPS) return launch<TAPS + 1>(a, x, history, y, s);
        const bool odd = (a.heads ? a.channels / a.heads : a.channels) % 4;
        const dim3 grid((a.channels + 4 * GROUP - 1) / (4 * GROUP), (a.m + TOKENS - 1) / TOKENS);
        if (a.heads && odd) block<TAPS, true, true><<<grid, GROUP, 0, s>>>(a, x, history, y);
        else if (a.heads) block<TAPS, true, false><<<grid, GROUP, 0, s>>>(a, x, history, y);
        else if (odd) block<TAPS, false, true><<<grid, GROUP, 0, s>>>(a, x, history, y);
        else block<TAPS, false, false><<<grid, GROUP, 0, s>>>(a, x, history, y);
    }
}

}  // namespace

extern "C" const char* scaled_convolution_rocm_error() { return g_err.c_str(); }

extern "C" int scaled_convolution_rocm(const scr_convolution* c, const float* x, float* history, float* y, hipStream_t stream) {
    if (c->taps < 2 || c->taps > 8) return g_err = "2 to 8 taps", 1;
    if (c->m < 1 || c->channels < 1 || c->heads < 0 || (c->heads && c->channels % c->heads)) return g_err = "heads must divide channels", 1;
    launch(*c, x, history, y, stream);
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (g_err = hipGetErrorString(e), 1);
}
