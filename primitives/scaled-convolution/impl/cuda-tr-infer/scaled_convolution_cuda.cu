// See scaled_convolution_cuda.h.
//
// Up to 5 tokens: one kernel, `walk`, a thread for each channel, which goes through the tokens and then moves the history on. More:
// `each`, a thread for each channel of each token, then `advance` for the history.
#include "scaled_convolution_cuda.h"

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

constexpr int THREADS = 256, MOST_TAPS = 8;
constexpr int FEW = 5;  // tokens that `walk` takes: one launch, but the tokens wait for each other

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Job {
    ScaledConvolution c;
    const float* x;
    float* history;
    float* y;

    // Channel ch of row i of the history with the tokens after it.
    __device__ __forceinline__ float input(int i, int ch) const {
        return i < c.taps - 1 ? history[size_t(i) * c.channels + ch] : x[size_t(i - (c.taps - 1)) * c.channels + ch];
    }
    __device__ __forceinline__ void output(int t, int ch) const {
        const size_t at = size_t(t) * c.channels + ch;
        float v = x[at];
        if (!c.heads) {
            for (int i = 0; i < c.taps; ++i) v = fmaf(input(t + i, ch), c.weight[size_t(ch) * c.taps + i], v);
        } else {
            const float* own = c.own + (size_t(t) * c.heads + ch / (c.channels / c.heads)) * c.taps;
            for (int lag = c.taps - 1; lag >= 0; --lag) v = fmaf(input(t + c.taps - 1 - lag, ch), c.weight[size_t(lag) * c.channels + ch] + own[lag], v);
        }
        y[at] = v * c.scale;
    }
    // From the oldest on: with few tokens the new rows are old ones moved up, and each is read before it is written.
    __device__ __forceinline__ void move_on(int ch) const {
        for (int i = 0; i < c.taps - 1; ++i) history[size_t(i) * c.channels + ch] = input(c.m + i, ch);
    }
};

// Grid (channels / 256).
__global__ void __launch_bounds__(THREADS) walk(Job job) {
    PDL_WAIT();
    const int ch = blockIdx.x * THREADS + threadIdx.x;
    if (ch >= job.c.channels) return;
    for (int t = 0; t < job.c.m; ++t) job.output(t, ch);
    job.move_on(ch);
}
// Grid (channels / 256, m).
__global__ void __launch_bounds__(THREADS) each(Job job) {
    PDL_WAIT();
    const int ch = blockIdx.x * THREADS + threadIdx.x;
    if (ch < job.c.channels) job.output(blockIdx.y, ch);
}
// Grid (channels / 256).
__global__ void __launch_bounds__(THREADS) advance(Job job) {
    PDL_WAIT();
    const int ch = blockIdx.x * THREADS + threadIdx.x;
    if (ch < job.c.channels) job.move_on(ch);
}

void launch(void (*kernel)(Job), dim3 grid, cudaStream_t stream, const Job& job) {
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
    check(cudaLaunchKernelEx(&cfg, kernel, job), "launch");
}

}  // namespace

const char* scaled_convolution_cuda_error() { return g_err.c_str(); }

int scaled_convolution_cuda(const ScaledConvolution& c, const float* x, float* history, float* y, cudaStream_t stream) {
    try {
        if (c.taps < 2 || c.taps > MOST_TAPS) throw std::runtime_error("2 to 8 taps");
        if (c.m < 1 || c.m > 65535 || c.channels < 1 || (c.heads && c.channels % c.heads)) throw std::runtime_error("sizes");
        const Job job = {c, x, history, y};
        const int blocks = (c.channels + THREADS - 1) / THREADS;
        if (c.m <= FEW) {
            launch(walk, dim3(blocks), stream, job);
        } else {
            launch(each, dim3(blocks, c.m), stream, job);
            launch(advance, dim3(blocks), stream, job);
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
