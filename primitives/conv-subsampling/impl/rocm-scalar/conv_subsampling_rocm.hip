// See conv_subsampling_rocm.h.
//
// The masks and the ReLU are part of the convolutions: input frames that do not count are not used, output frames that do not count are
// written as zeros. Float32 throughout. A thread always has 4 places, that is 4 bins of a frame next to each other.
//
// each: a depthwise convolution. A thread computes one channel.
//
// full: all others, as the matrix product of the weights [out][in * kernel * kernel] with the numbers under the kernel at each place. A
// wave has 128 places and CHANNELS output channels. The weights are the same for all lanes, so they come through the scalar cache into
// scalar registers; the input is in vector registers, 16 terms at a time. Nothing goes through the LDS, and no wave waits for another.
//
// few: the same for at most 16 terms, as over the one channel of a spectrogram: the input stays in registers for more channels.
#include "conv_subsampling_rocm.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

namespace {

constexpr int CHANNELS = 16, FEW_CHANNELS = 64, STEP = 16;

typedef float Four __attribute__((ext_vector_type(4), aligned(4)));  // anywhere in memory

__host__ __device__ constexpr size_t up(size_t a, size_t b) { return (a + b - 1) / b; }

struct Job {
    ConvSubsampling c;
    ConvSubsamplingSize to;
    const float *x, *weight, *bias;
    float* y;
};

// N numbers that all lanes of a wave want, in scalar registers. Address space 4 is memory that no one writes meanwhile.
template <int N>
struct Row {
    float v[N];
};
template <int N>
__device__ __forceinline__ Row<N> scalars(const float* p) {
    const auto* from = (const __attribute__((address_space(4))) float*)(p);
    Row<N> row;
#pragma unroll
    for (int i = 0; i < N; ++i) row.v[i] = from[i];
    return row;
}

// Where a thread's 4 places are. The last ones of a line are moved back until they fit, and computed twice; SHORT lines have fewer than 4.
template <bool SHORT>
struct Places {
    int first, line;

    __device__ __forceinline__ Places(int i, int line) : first(SHORT ? 0 : min(4 * i, line - 4)), line(line) {}
    __device__ __forceinline__ void store(float* row, Four v, int counted, bool relu) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = first + i >= counted ? 0.f : relu ? fmaxf(v[i], 0.f) : v[i];
        if (!SHORT) *reinterpret_cast<Four*>(row + first) = v;
        else
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (i < line) row[i] = v[i];
    }
};

// What a kernel of any shape sees: number i of term j. A place that does not count may see anything.
struct Seen {
    const Job& job;
    int row0, column0;

    __device__ __forceinline__ float at(int from, int down, int across, int i) const {
        const ConvSubsampling& c = job.c;
        const int row = row0 + down, column = column0 + across + i * c.stride;
        const float v = job.x[(size_t(from) * c.frames + min(max(row, 0), c.valid - 1)) * c.bins + min(max(column, 0), c.bins - 1)];
        return row >= 0 && row < c.valid && column >= 0 && column < c.bins ? v : 0.f;
    }
};

// Threads for a line of the output, lines, channels. KERNEL and STRIDE: 0 for any.
template <int KERNEL, int STRIDE, bool SHORT>
__global__ void __launch_bounds__(64) each(Job job) {
    const ConvSubsampling& c = job.c;
    const int kernel = KERNEL ? KERNEL : c.kernel, stride = STRIDE ? STRIDE : c.stride;
    const int fours = up(job.to.bins, 4);
    const size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t line = e / fours;
    if (line >= size_t(c.out) * job.to.frames) return;
    const int channel = int(line / job.to.frames), t = int(line % job.to.frames);
    const Places<SHORT> places(int(e % fours), job.to.bins);
    float* const to = job.y + line * job.to.bins;
    if (t >= job.to.valid) return places.store(to, Four(0.f), 0, false);
    const float* w = job.weight + size_t(channel) * kernel * kernel;
    const int row0 = stride * t - c.pad, column0 = stride * places.first - c.pad;
    const float* x = job.x + size_t(channel) * c.frames * c.bins;
    Four sum = Four(0.f);
    if (KERNEL) {
        constexpr int SPAN = KERNEL ? 3 * STRIDE + KERNEL : 1;  // columns that the 4 places see
        float v[KERNEL ? KERNEL : 1][SPAN], by[KERNEL ? KERNEL : 1][KERNEL ? KERNEL : 1];
#pragma unroll
        for (int a = 0; a < KERNEL; ++a) {
            const float* row = x + size_t(min(max(row0 + a, 0), c.valid - 1)) * c.bins;
#pragma unroll
            for (int b = 0; b < SPAN; ++b) v[a][b] = row[min(max(column0 + b, 0), c.bins - 1)];
#pragma unroll
            for (int b = 0; b < KERNEL; ++b) by[a][b] = w[a * KERNEL + b];
        }
#pragma unroll
        for (int a = 0; a < KERNEL; ++a) {
            const bool counts = row0 + a >= 0 && row0 + a < c.valid;
#pragma unroll
            for (int b = 0; b < KERNEL; ++b)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int column = column0 + b + i * STRIDE;
                    sum[i] = fmaf(by[a][b], counts && column >= 0 && column < c.bins ? v[a][b + i * STRIDE] : 0.f, sum[i]);
                }
        }
    } else {
        const Seen seen = {job, row0, column0};
        for (int a = 0; a < kernel; ++a)
            for (int b = 0; b < kernel; ++b)
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[i] = fmaf(w[a * kernel + b], seen.at(channel, a, b, i), sum[i]);
    }
    places.store(to, sum + job.bias[channel], INT_MAX, c.relu);
}

// Terms t0 to t0 + N - 1 at a thread's places. PLAIN: the kernel is one number and the input one line of places.
template <bool PLAIN, bool SHORT, int N>
__device__ __forceinline__ void terms(const Job& job, const Seen& seen, const Places<SHORT>& places, int t0, Four (&v)[N]) {
    const ConvSubsampling& c = job.c;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int term = t0 + j;
        if (PLAIN) {
            const float* row = job.x + size_t(term) * places.line;
            if (!SHORT) v[j] = *reinterpret_cast<const Four*>(row + places.first);
            else
#pragma unroll
                for (int i = 0; i < 4; ++i) v[j][i] = row[min(i, places.line - 1)];
        } else {
            const int square = c.kernel * c.kernel, from = term / square, down = term % square / c.kernel, across = term % c.kernel;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[j][i] = seen.at(from, down, across, i);
        }
    }
}
// Weight times input over them
template <int N>
__device__ __forceinline__ Four product(const Row<N>& w, const Four (&v)[N], Four sum) {
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] = fmaf(w.v[j], v[j][i], sum[i]);
    return sum;
}

// Grid (threads for all places, tiles of channels)
template <bool PLAIN, bool SHORT>
__global__ void __launch_bounds__(64) full(Job job) {
    const ConvSubsampling& c = job.c;
    const int line = PLAIN ? job.to.frames * job.to.bins : job.to.bins, fours = up(line, 4), all = c.in * c.kernel * c.kernel;
    const size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t = PLAIN ? 0 : int(e / fours), first = blockIdx.y * CHANNELS;
    if (PLAIN ? e >= size_t(fours) : t >= job.to.frames) return;
    const Places<SHORT> places(int(PLAIN ? e : e % fours), line);
    const int counted = PLAIN ? job.to.valid * job.to.bins : t < job.to.valid ? line : 0;
    const Seen seen = {job, c.stride * t - c.pad, c.stride * places.first - c.pad};
    Four sum[CHANNELS];
#pragma unroll
    for (Four& s : sum) s = Four(0.f);
    // A new sum for each step: one over thousands of terms is not accurate enough
    const auto step = [&](auto n, int t0) {
        constexpr int N = n;
        Four v[N];
        terms<PLAIN>(job, seen, places, t0, v);
#pragma unroll
        for (int o = 0; o < CHANNELS; ++o)
            sum[o] += product(scalars<N>(job.weight + size_t(min(first + o, c.out - 1)) * all + t0), v, Four(0.f));
    };
    int t0 = 0;
    for (; t0 + STEP <= all; t0 += STEP) step(std::integral_constant<int, STEP>(), t0);
    if (all & 8) step(std::integral_constant<int, 8>(), t0), t0 += 8;
    if (all & 4) step(std::integral_constant<int, 4>(), t0), t0 += 4;
    for (; t0 < all; ++t0) step(std::integral_constant<int, 1>(), t0);
#pragma unroll
    for (int o = 0; o < CHANNELS; ++o)
        if (first + o < c.out)
            places.store(job.y + (size_t(first + o) * job.to.frames + t) * job.to.bins, sum[o] + job.bias[first + o], counted, c.relu);
}

template <int N, bool PLAIN, bool SHORT>
__global__ void __launch_bounds__(64) few(Job job) {
    const ConvSubsampling& c = job.c;
    const int line = PLAIN ? job.to.frames * job.to.bins : job.to.bins, fours = up(line, 4);
    const size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t = PLAIN ? 0 : int(e / fours), first = blockIdx.y * FEW_CHANNELS;
    if (PLAIN ? e >= size_t(fours) : t >= job.to.frames) return;
    const Places<SHORT> places(int(PLAIN ? e : e % fours), line);
    const int counted = PLAIN ? job.to.valid * job.to.bins : t < job.to.valid ? line : 0;
    const Seen seen = {job, c.stride * t - c.pad, c.stride * places.first - c.pad};
    Four v[N];
    terms<PLAIN>(job, seen, places, 0, v);
    for (int o = first; o < min(first + FEW_CHANNELS, c.out); ++o) {
        const Four sum = product(scalars<N>(job.weight + size_t(o) * N), v, Four(0.f)) + scalars<1>(job.bias + o).v[0];
        places.store(job.y + (size_t(o) * job.to.frames + t) * job.to.bins, sum, counted, c.relu);
    }
}

thread_local std::string g_err;

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
void demand(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("subsampling: ") + what);
}
int length(int size, const ConvSubsampling& c) {
    const int room = size + c.pad + c.pad_end - c.kernel;
    return room < 0 ? 0 : room / c.stride + 1;
}

template <bool PLAIN, bool SHORT, int N = 1>
void launch(const Job& job, int all, size_t threads, hipStream_t stream) {
    if constexpr (N <= STEP) {
        if (all > STEP) full<PLAIN, SHORT><<<dim3(up(threads, 64), up(job.c.out, CHANNELS)), 64, 0, stream>>>(job);
        else if (all != N) launch<PLAIN, SHORT, N + 1>(job, all, threads, stream);
        else few<N, PLAIN, SHORT><<<dim3(up(threads, 64), up(job.c.out, FEW_CHANNELS)), 64, 0, stream>>>(job);
    }
}

}  // namespace

const char* conv_subsampling_rocm_error() { return g_err.c_str(); }

ConvSubsamplingSize conv_subsampling_rocm_size(const ConvSubsampling& c) {
    const int frames = length(c.frames, c);
    return {frames, length(c.bins, c), std::min(frames, length(c.valid, c))};
}

int conv_subsampling_rocm(const ConvSubsampling& c, const float* x, const float* weight, const float* bias, float* y, hipStream_t stream) {
    try {
        demand(c.in >= 1 && c.out >= 1 && c.frames >= 1 && c.bins >= 1 && c.kernel >= 1 && c.stride >= 1 && c.pad >= 0 && c.pad_end >= 0, "sizes");
        demand(c.valid >= 1 && c.valid <= c.frames, "between 1 and all of the frames count");
        demand(!c.depthwise || c.in == c.out, "a depthwise convolution keeps the number of channels");
        const Job job = {c, conv_subsampling_rocm_size(c), x, weight, bias, y};
        const size_t size = size_t(job.to.frames) * job.to.bins;
        if (size == 0) return 0;
        demand(size <= INT_MAX && size_t(c.in) * c.kernel * c.kernel <= INT_MAX, "too large");
        if (c.depthwise) {
            const dim3 grid(up(size_t(c.out) * job.to.frames * up(job.to.bins, 4), 64));
            if (job.to.bins < 4) each<0, 0, true><<<grid, 64, 0, stream>>>(job);
            else if (c.kernel == 3 && c.stride == 2) each<3, 2, false><<<grid, 64, 0, stream>>>(job);
            else each<0, 0, false><<<grid, 64, 0, stream>>>(job);
        } else {
            const int all = c.in * c.kernel * c.kernel;
            if (c.kernel == 1 && c.stride == 1 && c.pad == 0 && c.pad_end == 0) {
                if (size < 4) launch<true, true>(job, all, 1, stream);
                else launch<true, false>(job, all, up(size, 4), stream);
            } else {
                const size_t threads = job.to.frames * up(job.to.bins, 4);
                if (job.to.bins < 4) launch<false, true>(job, all, threads, stream);
                else launch<false, false>(job, all, threads, stream);
            }
        }
        check(hipGetLastError(), "launch");
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
