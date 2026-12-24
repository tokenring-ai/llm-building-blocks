#include "rows_matmul.h"
#include "rows_decode.cuh"

#include <algorithm>
#include <cstdio>

namespace gguf_rows {

// Every kernel may be launched while the one before it on the stream is still running: it waits here until that one has
// finished and its writes are visible, and lets the next kernel come up behind it. Before compute capability 9.0 there is no
// such launch, and nothing to wait for.
__device__ __forceinline__ void begin() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

constexpr int WARPS = 8;   // of a block of the kernels for a few tokens
constexpr int SIDE = 64;   // rows, tokens and columns of a tile of the kernel for many
constexpr int PITCH = SIDE + 4;  // keeps the staged rows aligned to 16 bytes and off each other's memory banks

// ---- up to 15 tokens: SPLIT warps share a row, and a lane decodes its share of the weights once for MT tokens; blockIdx.y counts
// the groups of MT. Every format's lane reads 32 columns at a time, except in Q4_K, Q5_K and Q6_K: there it reads its share of
// a superblock with aligned loads, which is faster.

template <int T>
constexpr bool by_superblock = T == 12 || T == 13 || T == 14;
template <int T>
constexpr int warp_columns = by_superblock<T> ? 256 : 1024;  // that a warp takes at a time

template <int T, int MT>
__device__ __forceinline__ void add_share(const uint8_t* row, const float* x, int k, int unit, int lane, float (&acc)[MT], int m) {
    if constexpr (T == 14 && MT == 1) {
        acc[0] += q6k_lane(row + unit * 210, x + unit * 256, lane);
    } else if constexpr (by_superblock<T> && MT == 1) {
        acc[0] += q45k_lane<T == 13>(row + unit * (T == 13 ? 176 : 144), x + unit * 256, lane);
    } else if constexpr (T == 14) {
        q6k_lane_mt<MT>(row + unit * 210, x + unit * 256, k, lane, acc, m);
    } else if constexpr (by_superblock<T>) {
        q45k_lane_mt<T == 13, MT>(row + unit * (T == 13 ? 176 : 144), x + unit * 256, k, lane, acc, m);
    } else {
        const int sub = unit * 32 + lane;
        if (sub >= k / 32) return;
        float w[32];
        decode32<T>(row, sub, w);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= m) break;
            const float4* xv = reinterpret_cast<const float4*>(x + size_t(t) * k + sub * 32);
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 v = xv[j];
                a = fmaf(w[4 * j], v.x, a);
                a = fmaf(w[4 * j + 1], v.y, a);
                a = fmaf(w[4 * j + 2], v.z, a);
                a = fmaf(w[4 * j + 3], v.w, a);
            }
            acc[t] += a;
        }
    }
}

template <int T, int SPLIT, int MT>
__global__ void __launch_bounds__(256, by_superblock<T> ? 4 : 1) few_tokens(const uint8_t* __restrict__ W, int n, int k, size_t stride, const float* __restrict__ x, int m, float* __restrict__ y) {
    begin();
    __shared__ float part[WARPS][MT];
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31, split = warp % SPLIT;
    const int row = int(blockIdx.x) * (WARPS / SPLIT) + warp / SPLIT;
    const int t0 = int(blockIdx.y) * MT, mt = min(MT, m - t0);
    const bool live = row < n;
    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.f;
    if (live) {
        const uint8_t* wr = W + size_t(row) * stride;
        const float* xv = x + size_t(t0) * k;
        const int units = (k + warp_columns<T> - 1) / warp_columns<T>;
        // For one token eight superblocks in flight: otherwise each would wait for the memory of the one before.
        constexpr int in_flight = MT == 1 && by_superblock<T> ? 8 : 1;
#pragma unroll in_flight
        for (int u = split; u < units; u += SPLIT) add_share<T, MT>(wr, xv, k, u, lane, acc, mt);
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = warp_sum(acc[t]);
    if constexpr (SPLIT == 1) {
        if (lane != 0 || !live) return;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < mt) y[size_t(t0 + t) * n + row] = acc[t];
        }
    } else {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < MT; ++t) part[warp][t] = acc[t];
        }
        __syncthreads();
        if (split != 0 || lane >= mt || !live) return;
        float sum = 0.f;
#pragma unroll
        for (int z = 0; z < SPLIT; ++z) sum += part[(warp / SPLIT) * SPLIT + z][lane];
        y[size_t(t0 + lane) * n + row] = sum;
    }
}

// ---- 16 tokens and more: tiles of 64 rows by 64 tokens. For each 64 columns 128 threads decode the weights into shared memory
// while the others bring the activations; then every thread multiplies 4 rows by 4 tokens.

template <int T>
__global__ void __launch_bounds__(256) tiles(const uint8_t* __restrict__ W, int n, int k, size_t stride, const float* __restrict__ x, int m, float* __restrict__ y) {
    begin();
    __shared__ alignas(16) float sw[SIDE][PITCH];  // [column][row]
    __shared__ alignas(16) float sx[SIDE][PITCH];  // [token][column]
    const int tid = int(threadIdx.x), tx = tid & 15, ty = tid >> 4;
    const int r0 = int(blockIdx.x) * SIDE, t0 = int(blockIdx.y) * SIDE;
    float acc[4][4] = {};
    for (int c0 = 0; c0 < k; c0 += SIDE) {
        if (tid < 128) {
            const int r = tid & (SIDE - 1), half = tid / SIDE, col = c0 + half * 32;
            float w[32];
            if (r0 + r >= n || col >= k) {
#pragma unroll
                for (int j = 0; j < 32; ++j) w[j] = 0.f;
            } else {
                decode32<T>(W + size_t(r0 + r) * stride, col / 32, w);
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) sw[half * 32 + j][r] = w[j];
        } else {
            for (int i = tid - 128; i < SIDE * SIDE; i += 128) {
                const int t = i / SIDE, c = i % SIDE;
                sx[t][c] = t0 + t < m && c0 + c < k ? x[size_t(t0 + t) * k + c0 + c] : 0.f;
            }
        }
        __syncthreads();
        float sum[4][4] = {};  // of these 64 columns: one running sum over thousands of columns would lose digits
#pragma unroll 4
        for (int c = 0; c < SIDE; c += 4) {
            float4 xv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = *reinterpret_cast<const float4*>(&sx[ty * 4 + i][c]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 wv = *reinterpret_cast<const float4*>(&sw[c + j][tx * 4]);
                const float w4[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = j == 0 ? xv[i].x : j == 1 ? xv[i].y : j == 2 ? xv[i].z : xv[i].w;
#pragma unroll
                    for (int r = 0; r < 4; ++r) sum[r][i] = fmaf(w4[r], v, sum[r][i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i / 4][i % 4] += sum[i / 4][i % 4];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = r0 + tx * 4 + r, t = t0 + ty * 4 + i;
            if (row < n && t < m) y[size_t(t) * n + row] = acc[r][i];
        }
    }
}

// ---- which kernel a call runs

struct Call {
    const uint8_t* W;
    int n, k;
    const float* x;
    int m;
    float* y;
    cudaStream_t stream;
    size_t stride;
    int sms;  // multiprocessors of the card
    bool dependent;  // whether kernels can be launched before the one ahead of them ends
    cudaError_t error = cudaSuccess;

    template <typename... KArgs, typename... Args>
    void launch(void (*kernel)(KArgs...), unsigned gx, unsigned gy, Args... args) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(gx, gy);
        cfg.blockDim = dim3(256);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = dependent ? 1 : 0;
        error = cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
    }
};

unsigned blocks(int n, int each) { return unsigned((n + each - 1) / each); }

template <int T, int SPLIT, int MT>
void run_few(Call& c) {
    c.launch(few_tokens<T, SPLIT, MT>, blocks(c.n, WARPS / SPLIT), blocks(c.m, MT), c.W, c.n, c.k, c.stride, c.x, c.m, c.y);
}

template <int T, int SPLIT>
void run_split(Call& c) {
    if (c.m == 1) run_few<T, SPLIT, 1>(c);
    else if (c.m == 2) run_few<T, SPLIT, 2>(c);
    else if (c.m <= 4) run_few<T, SPLIT, 4>(c);
    else if (c.m <= 6) run_few<T, SPLIT, 6>(c);
    else run_few<T, SPLIT, 8>(c);
}

template <int T>
void run(Call& c) {
    // A tile takes as long for one token as for 64, and as long alone as with others while there are fewer tiles than
    // multiprocessors; the other kernel's time goes with the number of products. The numbers are where the two were measured to meet.
    constexpr int outputs = by_superblock<T> ? 1400 : 520, tokens = by_superblock<T> ? 17 : 7;
    if (c.m >= tokens && size_t(c.n) * c.m >= size_t(outputs) * c.sms)
        return c.launch(tiles<T>, blocks(c.n, SIDE), blocks(c.m, SIDE), c.W, c.n, c.k, c.stride, c.x, c.m, c.y);
    // Warps a row: more where there are few rows, so that enough loads are in flight.
    const int units = blocks(c.k, warp_columns<T>);
    int split = by_superblock<T> && c.n >= 6144 ? 1 : by_superblock<T> && c.n >= 2560 ? 2 : 4;
    if (units < split) split = units == 1 ? 1 : units == 2 ? 2 : 4;
    if (split == 1) run_split<T, 1>(c);
    else if (split == 2) run_split<T, 2>(c);
    else run_split<T, 4>(c);
}

struct Format {
    int type, columns, bytes;
    void (*run)(Call&);
};
const Format formats[] = {
    {2, 32, 18, run<2>},     {3, 32, 20, run<3>},     {6, 32, 22, run<6>},     {7, 32, 24, run<7>},     {8, 32, 34, run<8>},     {20, 32, 18, run<20>},
    {10, 256, 84, run<10>},  {11, 256, 110, run<11>}, {12, 256, 144, run<12>}, {13, 256, 176, run<13>}, {14, 256, 210, run<14>}, {16, 256, 66, run<16>},
    {17, 256, 74, run<17>},  {18, 256, 98, run<18>},  {19, 256, 50, run<19>},  {21, 256, 110, run<21>}, {22, 256, 82, run<22>},  {23, 256, 136, run<23>},
    {29, 256, 56, run<29>},
};
const Format* find(int type) {
    for (const Format& f : formats)
        if (f.type == type) return &f;
    return nullptr;
}

thread_local char message[256];
int fail(const char* what) {
    std::snprintf(message, sizeof message, "%s", what);
    return 1;
}

}  // namespace gguf_rows

extern "C" {
const char* rows_matmul_error() { return gguf_rows::message; }

size_t rows_matmul_row_bytes(int type, int k) {
    const gguf_rows::Format* f = gguf_rows::find(type);
    return f && k > 0 && k % f->columns == 0 ? size_t(k / f->columns) * f->bytes : 0;
}

int rows_matmul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, cudaStream_t stream) {
    using namespace gguf_rows;
    const Format* f = find(type);
    if (!f) return fail("a type that is not supported");
    if (n < 1 || k < 1 || m < 1) return fail("sizes must be positive");
    if (k % f->columns) return fail("k is not a whole number of blocks");
    if (!W || !x || !y) return fail("a null pointer");
    if ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(x)) & 15) return fail("W and x must be aligned to 16 bytes");
    Call c{W, n, k, x, m, y, stream, rows_matmul_row_bytes(type, k), 0, false};
    int device = 0, major = 0;
    c.error = cudaGetDevice(&device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, device);
    c.dependent = major >= 9;
    if (c.error == cudaSuccess) f->run(c);
    return c.error == cudaSuccess ? 0 : fail(cudaGetErrorString(c.error));
}
}
