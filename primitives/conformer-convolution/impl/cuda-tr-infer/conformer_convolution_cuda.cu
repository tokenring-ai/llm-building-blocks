// See conformer_convolution_cuda.h. In both kernels a thread has one channel. In `convolve` it computes 8 rows at a time, so that a number of
// the input is read once for all of the rows that need it, while the terms of each row are still added in the order of the taps.
#include "conformer_convolution_cuda.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

constexpr int THREADS = 256, ROWS = 8;
constexpr int MOST_BLOCKS = 65535;

constexpr int up(int a, int b) { return (a + b - 1) / b; }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void gate_rows(int n, int channels, int valid, const float* __restrict__ x, float* __restrict__ y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    for (int r = blockIdx.y; r < n; r += gridDim.y) {
        const float* row = x + size_t(r) * 2 * channels;
        y[size_t(r) * channels + c] = r < valid ? row[c] * sigmoid(row[channels + c]) : 0.f;
    }
}

// TAPS: their number, for which the weights stay in registers; 0: any.
template <int TAPS>
__global__ void convolve(ConformerConvolution s, int n, const float* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ bias,
                         const float* __restrict__ norm_scale, const float* __restrict__ norm_shift, float* __restrict__ y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= s.channels) return;
    const int taps = TAPS ? TAPS : s.taps;
    const float* const from = weight + size_t(c) * taps;
    float w[TAPS + 1];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) w[j] = from[j];
    const float b = bias[c], scale = norm_scale ? norm_scale[c] : 1.f, shift = norm_scale ? norm_shift[c] : 0.f;
    for (int r0 = blockIdx.y * ROWS; r0 < n; r0 += gridDim.y * ROWS) {
        float sum[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) sum[i] = b;
        const auto input = [&](int step) {  // the row that is `step` rows after the first one that row r0 sees
            const int r = r0 - s.before + step;
            return r >= 0 && r < n ? x[size_t(r) * s.channels + c] : 0.f;
        };
        if constexpr (TAPS > 0) {
#pragma unroll
            for (int step = 0; step < TAPS + ROWS - 1; ++step) {
                const float v = input(step);
#pragma unroll
                for (int i = 0; i < ROWS; ++i)
                    if (step >= i && step - i < TAPS) sum[i] += w[step - i] * v;
            }
        } else {
            for (int step = 0; step < taps + ROWS - 1; ++step) {
                const float v = input(step);
#pragma unroll
                for (int i = 0; i < ROWS; ++i)
                    if (step >= i && step - i < taps) sum[i] += from[step - i] * v;
            }
        }
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (r0 + i >= n) break;
            float z = sum[i];
            if (norm_scale) z = z * scale + shift;
            if (s.silu) z = z * sigmoid(z);
            y[size_t(r0 + i) * s.channels + c] = z;
        }
    }
}

thread_local std::string g_err;

void demand(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("conformer convolution: ") + what);
}
template <class F>
int guard(F&& f) {
    try {
        f();
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("launch: ") + cudaGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

const char* conformer_convolution_cuda_error() { return g_err.c_str(); }

int conformer_convolution_cuda_gate(int n, int channels, int valid, const float* x, float* y, cudaStream_t stream) {
    return guard([&] {
        demand(n >= 1 && channels >= 1 && valid >= 0 && valid <= n, "sizes");
        gate_rows<<<dim3(up(channels, THREADS), std::min(n, MOST_BLOCKS)), THREADS, 0, stream>>>(n, channels, valid, x, y);
    });
}

int conformer_convolution_cuda_convolve(const ConformerConvolution& c, int n, const float* x, const float* weight, const float* bias,
                                        const float* norm_scale, const float* norm_shift, float* y, cudaStream_t stream) {
    return guard([&] {
        demand(n >= 1 && c.channels >= 1 && c.taps >= 1 && c.before >= 0 && c.before < c.taps, "sizes");
        demand(!norm_scale == !norm_shift, "both parts of the norm, or none");
        const dim3 blocks(up(c.channels, THREADS), std::min(up(n, ROWS), MOST_BLOCKS));
        if (c.taps == 9) convolve<9><<<blocks, THREADS, 0, stream>>>(c, n, x, weight, bias, norm_scale, norm_shift, y);
        else if (c.taps == 31) convolve<31><<<blocks, THREADS, 0, stream>>>(c, n, x, weight, bias, norm_scale, norm_shift, y);
        else convolve<0><<<blocks, THREADS, 0, stream>>>(c, n, x, weight, bias, norm_scale, norm_shift, y);
    });
}
