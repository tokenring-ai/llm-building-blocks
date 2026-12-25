// See conv_subsampling_cuda.h.
//
// The masks and the ReLU are part of the convolutions: input frames that do not count are not used, output frames that do not count are
// written as zeros.
//
// each: a depthwise convolution. A thread computes one bin of one channel in one frame after the other.
//
// full: all other convolutions, as the matrix product of the weights [out][in * kernel * kernel] with, for each output bin, the numbers
// under the kernel. A block takes 64 output channels and 256 bins; 32 of the terms at a time go to shared memory, where each number is
// used by all threads that need it. A warp computes 8 channels, a thread 8 bins of them. Float32 throughout.
#include "conv_subsampling_cuda.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

constexpr int WARPS = 8, OUT = 8, BINS = 8;  // channels of a warp and bins of a thread
constexpr int CHANNELS = WARPS * OUT, PLACES = 32 * BINS, TERMS = 32;
constexpr size_t MOST_BLOCKS = 65535;

constexpr size_t up(size_t a, size_t b) { return (a + b - 1) / b; }

__global__ void each(ConvSubsampling c, ConvSubsamplingSize to, const float* __restrict__ x, const float* __restrict__ weight,
                     const float* __restrict__ bias, float* __restrict__ y) {
    const size_t total = size_t(c.out) * to.frames * to.bins;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
        const int bin = int(i % to.bins);
        const size_t line = i / to.bins;
        const int frame = int(line % to.frames), channel = int(line / to.frames);
        if (frame >= to.valid) {
            y[i] = 0.f;
            continue;
        }
        const float* w = weight + size_t(channel) * c.kernel * c.kernel;
        const int row0 = c.stride * frame - c.pad, column0 = c.stride * bin - c.pad;
        const float* from = x + (size_t(channel) * c.frames + row0) * c.bins + column0;
        float sum = bias[channel];
        for (int a = max(0, -row0); a < min(c.kernel, c.valid - row0); ++a)
            for (int b = max(0, -column0); b < min(c.kernel, c.bins - column0); ++b) sum += w[a * c.kernel + b] * from[a * c.bins + b];
        y[i] = c.relu ? fmaxf(sum, 0.f) : sum;
    }
}

__device__ __forceinline__ void copy4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(unsigned(__cvta_generic_to_shared(shared))), "l"(global));
}
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(unsigned(__cvta_generic_to_shared(shared))), "l"(global));
}
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_all;\n" ::); }

__global__ void __launch_bounds__(WARPS * 32) full(ConvSubsampling c, ConvSubsamplingSize to, bool plain, const float* __restrict__ x,
                                                   const float* __restrict__ weight, const float* __restrict__ bias, float* __restrict__ y) {
    __shared__ __align__(16) float w[CHANNELS][TERMS];
    __shared__ __align__(16) float seen[TERMS][PLACES];
    static_assert(PLACES == WARPS * 32, "a place for each thread");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int channel0 = blockIdx.y * CHANNELS;
    const size_t place0 = size_t(blockIdx.x) * PLACES, places = size_t(to.valid) * to.bins;
    const int squares = c.kernel * c.kernel, terms = c.in * squares;
    // What the kernel sees at this thread's place starts here in the input; at a place that does not count it sees nothing.
    const size_t place = place0 + threadIdx.x;
    const int row0 = c.stride * int(place / to.bins) - c.pad, column0 = c.stride * int(place % to.bins) - c.pad;
    const int rows = place < places ? c.valid : 0;

    float sum[OUT][BINS];
#pragma unroll
    for (int o = 0; o < OUT; ++o) {
        const int channel = channel0 + warp * OUT + o;
        const float b = channel < c.out ? bias[channel] : 0.f;
#pragma unroll
        for (int i = 0; i < BINS; ++i) sum[o][i] = b;
    }

    int from = 0, down = 0, across = 0;  // the input channel, and the place within the kernel, of the next term
    for (int term0 = 0; term0 < terms; term0 += TERMS) {
#pragma unroll
        for (int i = 0; i < CHANNELS * TERMS / (WARPS * 32); ++i) {
            const int e = i * WARPS * 32 + threadIdx.x, channel = channel0 + e / TERMS, term = term0 + e % TERMS;
            if (channel < c.out && term < terms) copy4(&w[0][e], weight + size_t(channel) * terms + term);
            else w[0][e] = 0.f;
        }
        if (plain) {
#pragma unroll
            for (int i = 0; i < TERMS * PLACES / 4 / (WARPS * 32); ++i) {
                const int e = i * WARPS * 32 + threadIdx.x, t = e / (PLACES / 4), at = e % (PLACES / 4) * 4;
                float* const to = &seen[t][at];
                if (term0 + t < terms && place0 + at < places) copy16(to, x + size_t(term0 + t) * c.frames * c.bins + place0 + at);
                else *reinterpret_cast<float4*>(to) = {0.f, 0.f, 0.f, 0.f};
            }
        } else {
#pragma unroll 8
            for (int t = 0; t < TERMS; ++t) {  // a thread copies for its own place
                float* const to = &seen[t][threadIdx.x];
                const int row = row0 + down, column = column0 + across;
                if (from < c.in && row >= 0 && row < rows && column >= 0 && column < c.bins) copy4(to, x + (size_t(from) * c.frames + row) * c.bins + column);
                else *to = 0.f;
                if (++across == c.kernel) across = 0, ++down;
                if (down == c.kernel) down = 0, ++from;
            }
        }
        copies_wait();
        __syncthreads();
        const int now = min(TERMS, terms - term0);
#pragma unroll 2
        for (int t = 0; t < now; t += 4) {
            float4 a[OUT];
#pragma unroll
            for (int o = 0; o < OUT; ++o) a[o] = *reinterpret_cast<const float4*>(&w[warp * OUT + o][t]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v[BINS];
#pragma unroll
                for (int i = 0; i < BINS; ++i) v[i] = seen[t + j][i * 32 + lane];
#pragma unroll
                for (int o = 0; o < OUT; ++o) {
                    const float by = j == 0 ? a[o].x : j == 1 ? a[o].y : j == 2 ? a[o].z : a[o].w;
#pragma unroll
                    for (int i = 0; i < BINS; ++i) sum[o][i] += by * v[i];
                }
            }
        }
        __syncthreads();
    }

    const size_t all = size_t(to.frames) * to.bins;
#pragma unroll
    for (int o = 0; o < OUT; ++o) {
        const int channel = channel0 + warp * OUT + o;
#pragma unroll
        for (int i = 0; i < BINS; ++i) {
            const size_t place = place0 + i * 32 + lane;
            if (channel < c.out && place < all) y[channel * all + place] = place >= places ? 0.f : c.relu ? fmaxf(sum[o][i], 0.f) : sum[o][i];
        }
    }
}

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void demand(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("subsampling: ") + what);
}
int length(int size, const ConvSubsampling& c) {
    const int room = size + c.pad + c.pad_end - c.kernel;
    return room < 0 ? 0 : room / c.stride + 1;
}

}  // namespace

const char* conv_subsampling_cuda_error() { return g_err.c_str(); }

ConvSubsamplingSize conv_subsampling_cuda_size(const ConvSubsampling& c) {
    const int frames = length(c.frames, c);
    return {frames, length(c.bins, c), std::min(frames, length(c.valid, c))};
}

int conv_subsampling_cuda(const ConvSubsampling& c, const float* x, const float* weight, const float* bias, float* y, cudaStream_t stream) {
    try {
        demand(c.in >= 1 && c.out >= 1 && c.frames >= 1 && c.bins >= 1 && c.kernel >= 1 && c.stride >= 1 && c.pad >= 0 && c.pad_end >= 0, "sizes");
        demand(c.valid >= 1 && c.valid <= c.frames, "between 1 and all of the frames count");
        demand(!c.depthwise || c.in == c.out, "a depthwise convolution keeps the number of channels");
        const ConvSubsamplingSize to = conv_subsampling_cuda_size(c);
        const size_t places = size_t(to.frames) * to.bins;
        if (places == 0) return 0;
        if (c.depthwise) {
            each<<<unsigned(std::min(up(places * c.out, 256), MOST_BLOCKS)), 256, 0, stream>>>(c, to, x, weight, bias, y);
        } else {
            demand(up(c.out, CHANNELS) <= MOST_BLOCKS && up(places, PLACES) <= size_t(INT_MAX), "too large");
            // The kernel sees just one number, and whole channels can be copied by 16 bytes.
            const bool plain = c.kernel == 1 && c.stride == 1 && c.pad == 0 && c.pad_end == 0 && size_t(c.frames) * c.bins % 4 == 0 && uintptr_t(x) % 16 == 0;
            full<<<dim3(unsigned(up(places, PLACES)), unsigned(up(c.out, CHANNELS))), WARPS * 32, 0, stream>>>(c, to, plain, x, weight, bias, y);
        }
        check(cudaGetLastError(), "launch");
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
