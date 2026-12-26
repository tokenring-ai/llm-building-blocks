// See short_convolution_rocm.h.
//
// A thread has 4 channels of TOKENS tokens. It asks for all their inputs at once and then computes, instead of going from token to
// token. In a long batch it goes on with the next TOKENS a few times, so that fewer inputs are read by two threads. The tokens before its first one are inputs as well, so the groups do not wait for each other. Only the first tokens need the
// history, so the thread that has read it also writes the new one.
#include "short_convolution_rocm.h"

#include <string>
#include <type_traits>

namespace {

using Form = ShortConvolutionForm;
constexpr int TOKENS = 8;  // at least taps - 1
constexpr int GROUP = 64;

thread_local std::string g_err;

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

__device__ __forceinline__ float round_bf16(float v) {  // halves to even; stays float32
    const uint32_t bits = __float_as_uint(v);
    return __uint_as_float((bits + 0x7fffu + (bits >> 16 & 1u)) & 0xffff0000u);
}

struct Job {
    ShortConvolution c;
    const float* in;
    float* history;
    float* y;
    int turns;  // how often a thread computes TOKENS tokens
};

// Grid (channels / (4 GROUP), m / (TOKENS turns)). ODD: channels is no multiple of 4.
template <Form F, int K, bool ODD>
__global__ void __launch_bounds__(GROUP) causal(const Job job) {
    constexpr int BEFORE = K - 1;
    const int n = job.c.channels, m = job.c.m, c = int(blockIdx.x * GROUP + threadIdx.x) * 4, left = n - c;
    const int first = int(blockIdx.y) * TOKENS * job.turns, end = min(m, first + TOKENS * job.turns);
    if (left <= 0) return;
    const auto input = [&](int t) {  // of a token, as it goes into the sum
        const float* at = job.in + size_t(t) * (F == Form::gated ? 3 : 1) * n + c;
        F4 r = load4<ODD>(at, left);
        if constexpr (F == Form::gated) {
            const F4 x = load4<ODD>(at + 2 * size_t(n), left);
#pragma unroll
            for (int k = 0; k < 4; ++k) r.v[k] = __fmul_rn(r.v[k], x.v[k]);
        } else if constexpr (F == Form::silu_bf16) {
#pragma unroll
            for (float& v : r.v) v = round_bf16(v);
        }
        return r;
    };
    F4 in[BEFORE + TOKENS], w[K], after[TOKENS];  // in: the BEFORE inputs before a token t0, then those of the TOKENS from t0 on
    if (first) {
#pragma unroll
        for (int i = 0; i < BEFORE; ++i) in[i] = input(first + i - BEFORE);
    } else {
#pragma unroll
        for (int i = 0; i < BEFORE; ++i) in[i] = load4<ODD>(job.history + size_t(i) * n + c, left);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int i = 0; i < K; ++i) w[i].v[k] = job.c.weight[size_t(ODD ? min(c + k, n - 1) : c + k) * K + i];
    for (int t0 = first; t0 < end; t0 += TOKENS) {
        const int tokens = min(TOKENS, end - t0);
#pragma unroll
        for (int t = 0; t < TOKENS; ++t)
            if (t < tokens) {
                in[BEFORE + t] = input(t0 + t);
                if (F == Form::gated) after[t] = load4<ODD>(job.in + (size_t(t0 + t) * 3 + 1) * n + c, left);
            }
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (t >= tokens) break;
            F4 out;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = w[K - 1].v[k] * in[t + K - 1].v[k];
#pragma unroll
                for (int i = 0; i < K - 1; ++i) v = fmaf(w[i].v[k], in[t + i].v[k], v);
                v = F == Form::gated ? v * after[t].v[k] : v / (1.f + expf(-v));
                out.v[k] = F == Form::silu_bf16 ? round_bf16(v) : v;
            }
            store4<ODD>(job.y + size_t(t0 + t) * n + c, out, left);
        }
#pragma unroll
        for (int i = 0; i < BEFORE; ++i) in[i] = in[TOKENS + i];
    }
    if (first) return;
    F4 last[BEFORE];
#pragma unroll
    for (int i = 0; i < BEFORE; ++i) {
        const int row = m + i;  // of the history and the inputs, one after the other
        last[i] = row < BEFORE ? load4<ODD>(job.history + size_t(row) * n + c, left) : input(row - BEFORE);
    }
    // All are read before the first is written: with few tokens the new rows are old ones moved up.
#pragma unroll
    for (int i = 0; i < BEFORE; ++i) store4<ODD>(job.history + size_t(i) * n + c, last[i], left);
}

// Grid as for `causal`. ODD: `group` is no multiple of 4, so that 4 channels may be of several groups.
template <int K, bool ODD>
__global__ void __launch_bounds__(GROUP) inside(const BlockConvolution b, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int BEFORE = K - 1;
    const int n = b.channels, c = int(blockIdx.x * GROUP + threadIdx.x) * 4, left = n - c, groups = n / b.group;
    const int t0 = int(blockIdx.y) * TOKENS, tokens = min(TOKENS, b.m - t0);
    if (left <= 0) return;
    F4 in[BEFORE + TOKENS], w[K], own[TOKENS][K];
    int segment[BEFORE + TOKENS], group[4];
#pragma unroll
    for (int i = 0; i < BEFORE + TOKENS; ++i) {
        const int t = t0 + i - BEFORE;  // one before the first token has the first one's number, but is not looked at
        if (t >= b.m) break;
        in[i] = load4<ODD>(x + size_t(max(t, 0)) * n + c, left);
        segment[i] = b.segment[max(t, 0)];
    }
#pragma unroll
    for (int lag = 0; lag < K; ++lag) w[lag] = load4<ODD>(b.weight + (size_t(b.side) * K + lag) * n + c, left);
#pragma unroll
    for (int k = 0; k < 4; ++k) group[k] = (ODD ? min(c + k, n - 1) : c) / b.group;
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        if (t >= tokens) break;
#pragma unroll
        for (int lag = 0; lag < K; ++lag) {
            const float* row = b.own + ((size_t(t0 + t) * b.sides + b.side) * K + lag) * groups;
            const float first = row[group[0]];
#pragma unroll
            for (int k = 0; k < 4; ++k) own[t][lag].v[k] = ODD && k ? row[group[k]] : first;
        }
    }
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        if (t >= tokens) break;
        F4 out = {};
        bool same = true;
#pragma unroll
        for (int lag = 0; lag < K; ++lag) {
            same = same && t0 + t >= lag && segment[BEFORE + t - lag] == segment[BEFORE + t];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                out.v[k] = same ? fmaf(w[lag].v[k] + own[t][lag].v[k], in[BEFORE + t - lag].v[k], out.v[k]) : out.v[k];
        }
        store4<ODD>(y + size_t(t0 + t) * n + c, out, left);
    }
}

// go(std::integral_constant<int, taps>()) for taps from K to 8.
template <int K, class F>
void with_taps(int taps, F&& go) {
    if constexpr (K <= 8) {
        if (taps == K) go(std::integral_constant<int, K>());
        else with_taps<K + 1>(taps, go);
    }
}
dim3 grid_of(int m, int channels, int tokens) { return dim3((channels + 4 * GROUP - 1) / (4 * GROUP), (m + tokens - 1) / tokens); }

// More turns read fewer inputs twice. But once input and output outgrow the last cache (32 MiB of a Radeon 8060S), it is faster if the
// threads that run at the same time have rows next to each other.
int turns_of(const ShortConvolution& c) {
    if (c.m < 128 || size_t(c.m) * c.channels * 8 > size_t(32) << 20) return 1;
    return c.m < 256 ? 2 : 4;
}

int fail(const char* why) {
    g_err = why;
    return 1;
}
int launched() {
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : fail(hipGetErrorString(e));
}

template <Form F>
void launch(const Job& job, hipStream_t stream) {
    const dim3 grid = grid_of(job.c.m, job.c.channels, TOKENS * job.turns);
    with_taps<2>(job.c.taps, [&](auto k) {
        if (job.c.channels % 4) causal<F, k, true><<<grid, GROUP, 0, stream>>>(job);
        else causal<F, k, false><<<grid, GROUP, 0, stream>>>(job);
    });
}

}  // namespace

const char* short_convolution_rocm_error() { return g_err.c_str(); }

int short_convolution_rocm(ShortConvolutionForm form, const ShortConvolution& c, const float* in, float* history, float* y, hipStream_t stream) {
    if (c.taps < 2 || c.taps > 8) return fail("2 to 8 taps");
    if (c.m < 1 || c.channels < 1) return fail("sizes");
    const Job job = {c, in, history, y, turns_of(c)};
    if (form == Form::silu) launch<Form::silu>(job, stream);
    else if (form == Form::silu_bf16) launch<Form::silu_bf16>(job, stream);
    else launch<Form::gated>(job, stream);
    return launched();
}

int block_convolution_rocm(const BlockConvolution& b, const float* x, float* y, hipStream_t stream) {
    if (b.taps < 1 || b.taps > 8) return fail("1 to 8 taps");
    if (b.m < 1 || b.channels < 1 || b.group < 1 || b.channels % b.group || b.side < 0 || b.side >= b.sides) return fail("sizes");
    const dim3 grid = grid_of(b.m, b.channels, TOKENS);
    with_taps<1>(b.taps, [&](auto k) {
        if (b.group % 4) inside<k, true><<<grid, GROUP, 0, stream>>>(b, x, y);
        else inside<k, false><<<grid, GROUP, 0, stream>>>(b, x, y);
    });
    return launched();
}
