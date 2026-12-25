// See conformer_convolution_rocm.h.
//
// In both kernels a thread has 4 channels next to each other. In `convolve` it computes ROWS rows of them together and goes over the taps up
// to 8 at a time, with a window of the input in registers. So it reads a number of the input once for all the rows that need it, and any
// number of taps takes the same registers. The terms of a row are added in the order of the taps, the bias last.
#include "conformer_convolution_rocm.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

constexpr int THREADS = 64, ROWS = 8;

typedef float Four __attribute__((ext_vector_type(4), aligned(4)));  // anywhere in memory

constexpr size_t up(size_t a, size_t b) { return (a + b - 1) / b; }

// Which 4 channels a thread has. The last ones of a row are moved back until they fit, and computed twice; NARROW rows have fewer than 4.
template <bool NARROW>
struct Channels {
    int c, all;

    __device__ __forceinline__ Channels(int four, int all) : c(NARROW ? 0 : min(4 * four, all - 4)), all(all) {}
    __device__ __forceinline__ Four load(const float* row) const {
        if (!NARROW) return *reinterpret_cast<const Four*>(row + c);
        return {row[0], row[min(1, all - 1)], row[min(2, all - 1)], 0.f};
    }
    __device__ __forceinline__ void store(float* row, Four v) const {
        if (!NARROW) *reinterpret_cast<Four*>(row + c) = v;
        else
#pragma unroll
            for (int i = 0; i < 3; ++i)
                if (i < all) row[i] = v[i];
    }
};

__device__ __forceinline__ Four sigmoid(Four z) {
#pragma unroll
    for (int i = 0; i < 4; ++i) z[i] = 1.f / (1.f + expf(-z[i]));
    return z;
}

template <bool NARROW>
__global__ void __launch_bounds__(THREADS) gate(int n, int channels, int valid, const float* __restrict__ x, float* __restrict__ y) {
    const int fours = (channels + 3) / 4;
    const size_t e = size_t(blockIdx.x) * THREADS + threadIdx.x, r = e / fours;
    if (r >= size_t(n)) return;
    const Channels<NARROW> at(int(e % fours), channels);
    const float* row = x + r * 2 * channels;
    at.store(y + r * channels, r < size_t(valid) ? at.load(row) * sigmoid(at.load(row + channels)) : Four(0.f));
}

template <bool NARROW>
__global__ void __launch_bounds__(THREADS) convolve(ConformerConvolution s, int n, const float* __restrict__ x, const float* __restrict__ weight,
                                                    const float* __restrict__ bias, const float* __restrict__ norm_scale,
                                                    const float* __restrict__ norm_shift, float* __restrict__ y) {
    const int fours = (s.channels + 3) / 4;
    const size_t e = size_t(blockIdx.x) * THREADS + threadIdx.x, tile = e / fours;
    if (tile * ROWS >= size_t(n)) return;
    const Channels<NARROW> at(int(e % fours), s.channels);
    const int r0 = int(tile) * ROWS, first = r0 - s.before;
    const auto input = [&](int step) {  // zero outside of the clip
        const int r = first + step;
        return r >= 0 && r < n ? at.load(x + size_t(r) * s.channels) : Four(0.f);
    };
    Four in[ROWS + 8], sum[ROWS];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) sum[i] = Four(0.f);
#pragma unroll
    for (int i = 0; i < ROWS - 1; ++i) in[i] = input(i);
    const auto taps = [&](auto count, int j0) {
        constexpr int N = decltype(count)::value;
        Four w[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            in[ROWS - 1 + j] = input(ROWS - 1 + j0 + j);
#pragma unroll
            for (int k = 0; k < 4; ++k) w[j][k] = weight[size_t(NARROW ? min(k, s.channels - 1) : at.c + k) * s.taps + j0 + j];
        }
#pragma unroll
        for (int j = 0; j < N; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
#pragma unroll
                for (int k = 0; k < 4; ++k) sum[i][k] = fmaf(w[j][k], in[i + j][k], sum[i][k]);
#pragma unroll
        for (int i = 0; i < ROWS - 1; ++i) in[i] = in[i + N];
    };
    int j0 = 0;
    for (; j0 + 8 <= s.taps; j0 += 8) taps(std::integral_constant<int, 8>(), j0);
    if (s.taps & 4) taps(std::integral_constant<int, 4>(), j0), j0 += 4;
    if (s.taps & 2) taps(std::integral_constant<int, 2>(), j0), j0 += 2;
    if (s.taps & 1) taps(std::integral_constant<int, 1>(), j0);

    const Four b = at.load(bias), scale = norm_scale ? at.load(norm_scale) : Four(1.f), shift = norm_scale ? at.load(norm_shift) : Four(0.f);
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        if (r0 + i >= n) break;
        Four z = sum[i] + b;
        if (norm_scale)
#pragma unroll
            for (int k = 0; k < 4; ++k) z[k] = fmaf(z[k], scale[k], shift[k]);
        if (s.silu) z *= sigmoid(z);
        at.store(y + size_t(r0 + i) * s.channels, z);
    }
}

thread_local std::string g_err;

void demand(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("conformer convolution: ") + what);
}
// Blocks for `rows` rows, or tiles of rows, of fours of channels
unsigned blocks(size_t rows, int channels) {
    const size_t all = up(rows * up(channels, 4), THREADS);
    demand(all <= INT_MAX, "too large");
    return unsigned(all);
}
template <class F>
int guard(F&& f) {
    try {
        f();
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(std::string("launch: ") + hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

const char* conformer_convolution_rocm_error() { return g_err.c_str(); }

int conformer_convolution_rocm_gate(int n, int channels, int valid, const float* x, float* y, hipStream_t stream) {
    return guard([&] {
        demand(n >= 1 && channels >= 1 && valid >= 0 && valid <= n, "sizes");
        const unsigned grid = blocks(n, channels);
        if (channels < 4) gate<true><<<grid, THREADS, 0, stream>>>(n, channels, valid, x, y);
        else gate<false><<<grid, THREADS, 0, stream>>>(n, channels, valid, x, y);
    });
}

int conformer_convolution_rocm_convolve(const ConformerConvolution& c, int n, const float* x, const float* weight, const float* bias,
                                        const float* norm_scale, const float* norm_shift, float* y, hipStream_t stream) {
    return guard([&] {
        demand(n >= 1 && c.channels >= 1 && c.taps >= 1 && c.before >= 0 && c.before < c.taps, "sizes");
        demand(!norm_scale == !norm_shift, "both parts of the norm, or none");
        const unsigned grid = blocks(up(n, ROWS), c.channels);
        if (c.channels < 4) convolve<true><<<grid, THREADS, 0, stream>>>(c, n, x, weight, bias, norm_scale, norm_shift, y);
        else convolve<false><<<grid, THREADS, 0, stream>>>(c, n, x, weight, bias, norm_scale, norm_shift, y);
    });
}
