// See short_convolution_cuda.h.
//
// `causal`: a thread for each channel, a block of threads for a few tokens, which keeps the last inputs in registers. The tokens before its
// first one are inputs as well, so the blocks do not wait for each other; the block of the first tokens reads the history and, at its
// end, replaces it. `inside`: a thread for each number of the output.
#include "short_convolution_cuda.h"

#include <algorithm>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the stream runs its
// last blocks. PDL_WAIT, the first statement of every kernel, waits for that one's writes and then lets the next one in.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif

namespace {

using Form = ShortConvolutionForm;
constexpr int THREADS = 256, MOST_TAPS = 8;
constexpr int MOST_BLOCKS = 4096;  // of `inside`; with more numbers each takes several

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float round_bf16(float v) {  // halves to even; stays float32
    const uint32_t bits = __float_as_uint(v);
    return __uint_as_float((bits + 0x7fffu + (bits >> 16 & 1u)) & 0xffff0000u);
}

// Tokens of a block of `causal`. At least taps - 1, or a block would read the history while the first one replaces it. Few are quicker, as long
// as the blocks all fit on the card.
int rows_of(const ShortConvolution& c) { return c.m <= 128 && c.taps <= 5 ? 4 : 8; }

struct Job {
    ShortConvolution c;
    int rows;
    const float* in;
    float* history;
    float* y;
};

// Grid (channels / THREADS, m / rows).
template <Form F, int K>
__global__ void __launch_bounds__(THREADS) causal(Job job) {
    PDL_WAIT();
    const int channels = job.c.channels, m = job.c.m;
    const int ch = blockIdx.x * THREADS + threadIdx.x, from = blockIdx.y * job.rows, to = min(m, from + job.rows);
    if (ch >= channels) return;
    const auto input = [&](int t) {
        const float* at = job.in + size_t(t) * (F == Form::gated ? 3 : 1) * channels + ch;
        if constexpr (F == Form::gated) {
            return at[0] * at[2 * size_t(channels)];
        } else if constexpr (F == Form::silu_bf16) {
            return round_bf16(at[0]);
        } else {
            return at[0];
        }
    };
    float weight[K], past[K];  // past[K - 1]: the token's own input
#pragma unroll
    for (int i = 0; i < K; ++i) weight[i] = job.c.weight[size_t(ch) * K + i];
#pragma unroll
    for (int i = 0; i < K - 1; ++i) past[i] = from ? input(from - (K - 1) + i) : job.history[size_t(i) * channels + ch];
    for (int t = from; t < to; ++t) {
        past[K - 1] = input(t);
        float v = weight[K - 1] * past[K - 1];
#pragma unroll
        for (int i = 0; i < K - 1; ++i) v = fmaf(weight[i], past[i], v);
        if constexpr (F == Form::gated) {
            v *= job.in[(size_t(t) * 3 + 1) * channels + ch];
        } else {
            v *= 1.f / (1.f + expf(-v));
            if constexpr (F == Form::silu_bf16) {
                v = round_bf16(v);
            }
        }
        job.y[size_t(t) * channels + ch] = v;
#pragma unroll
        for (int i = 0; i < K - 1; ++i) past[i] = past[i + 1];
    }
    if (from) return;
    if (m > job.rows) {  // more tokens than this block has done
#pragma unroll
        for (int i = 0; i < K - 1; ++i) past[i] = input(m - (K - 1) + i);
    }
#pragma unroll
    for (int i = 0; i < K - 1; ++i) job.history[size_t(i) * channels + ch] = past[i];
}

// Grid of up to MOST_BLOCKS blocks.
__global__ void __launch_bounds__(THREADS) inside(BlockConvolution b, const float* __restrict__ x, float* __restrict__ y) {
    PDL_WAIT();
    const int groups = b.channels / b.group, total = b.m * b.channels;
    for (long long at = blockIdx.x * THREADS + threadIdx.x; at < total; at += gridDim.x * THREADS) {
        const int t = int(at) / b.channels, ch = int(at) % b.channels;
        const float* weight = b.weight + size_t(b.side) * b.taps * b.channels + ch;
        const float* own = b.own + (size_t(t) * b.sides + b.side) * b.taps * groups + ch / b.group;
        float v = 0.f;
        for (int lag = 0; lag < b.taps; ++lag) {
            if (t < lag || b.segment[t - lag] != b.segment[t]) break;
            v = fmaf(weight[size_t(lag) * b.channels] + own[size_t(lag) * groups], x[at - (long long)lag * b.channels], v);
        }
        y[at] = v;
    }
}

template <class... P, class... A>
void launch(void (*kernel)(P...), dim3 grid, cudaStream_t stream, A... args) {
    int device = 0, major = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(THREADS);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = major >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, args...), "launch");
}

using Causal = void (*)(Job);
template <Form F>
Causal causal_of(int taps) {
    static const Causal of[MOST_TAPS + 1] = {nullptr, nullptr, causal<F, 2>, causal<F, 3>, causal<F, 4>, causal<F, 5>, causal<F, 6>, causal<F, 7>, causal<F, 8>};
    return of[taps];
}

template <class F>
int guard(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

const char* short_convolution_cuda_error() { return g_err.c_str(); }

int short_convolution_cuda(ShortConvolutionForm form, const ShortConvolution& c, const float* in, float* history, float* y, cudaStream_t stream) {
    return guard([&] {
        if (c.taps < 2 || c.taps > MOST_TAPS) throw std::runtime_error("2 to 8 taps");
        const int rows = rows_of(c), parts = (c.m + rows - 1) / rows;
        if (c.m < 1 || parts > 65535 || c.channels < 1) throw std::runtime_error("sizes");
        const Causal kernel = form == Form::silu ? causal_of<Form::silu>(c.taps) : form == Form::gated ? causal_of<Form::gated>(c.taps) : causal_of<Form::silu_bf16>(c.taps);
        launch(kernel, dim3((c.channels + THREADS - 1) / THREADS, parts), stream, Job{c, rows, in, history, y});
    });
}

int block_convolution_cuda(const BlockConvolution& b, const float* x, float* y, cudaStream_t stream) {
    return guard([&] {
        if (b.taps < 1 || b.taps > MOST_TAPS) throw std::runtime_error("1 to 8 taps");
        if (b.m < 1 || b.m > 65535 || b.channels < 1 || b.channels > 32768 || b.group < 1 || b.channels % b.group || b.side < 0 || b.side >= b.sides)
            throw std::runtime_error("sizes");
        launch(inside, dim3(std::min(MOST_BLOCKS, (b.m * b.channels + THREADS - 1) / THREADS)), stream, b, x, y);
    });
}
