// The wide residual on CUDA. Formulas and shapes: ../../SPEC.md; interface: wide_residual_cuda.h.
//
// One block takes a token and goes over its streams once: a thread loads its columns of all streams, writes them, adds them up for
// the reads and keeps the sums in registers until the block has the sum of their squares. Nothing is loaded from memory twice.
#include "wide_residual_cuda.h"

#include <cstdint>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the
// stream runs its last blocks. PDL_WAIT, ahead of every read of a kernel, waits for that one's writes and then lets
// the next one in. On older cards both compile to a plain launch.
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

constexpr int MAX_HC = 8, MAX_THREADS = 1024;
constexpr int MANY = 64;  // tokens

struct Args {
    float* streams;
    const int* rows;
    const float *y, *y2, *write, *retain;
    WideResidualCudaRead reads[2];
    int hc, h;
    float max_forget, eps;
};

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}
// Sums of v[0 .. N - 1] over a block of up to 1024 threads; every thread gets them. The shared memory is used only once in a kernel.
template <int N>
__device__ __forceinline__ void block_sums(float (&v)[2]) {
    __shared__ float part[2][32], total[2];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = warp_sum(v[i]);
        if (lane == 0) part[i][warp] = v[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float all = warp_sum(lane < int(blockDim.x) / 32 ? part[i][lane] : 0.f);
            if (lane == 0) total[i] = all;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = total[i];
}

template <class T>
struct Wide;  // the columns a thread takes at a time
template <>
struct Wide<float> {
    static constexpr int N = 1;
    static __device__ __forceinline__ float zero() { return 0.f; }
    static __device__ __forceinline__ float add(float a, float b) { return a + b; }
    static __device__ __forceinline__ float times(float a, float b) { return a * b; }
    static __device__ __forceinline__ float mul(float a, float b) { return a * b; }
    static __device__ __forceinline__ float mul_add(float a, float b, float c) { return fmaf(a, b, c); }
    static __device__ __forceinline__ float squares(float a, float s) { return fmaf(a, a, s); }
};
template <>
struct Wide<float4> {
    static constexpr int N = 4;
    static __device__ __forceinline__ float4 zero() { return make_float4(0.f, 0.f, 0.f, 0.f); }
    static __device__ __forceinline__ float4 add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
    static __device__ __forceinline__ float4 times(float a, float4 b) { return make_float4(a * b.x, a * b.y, a * b.z, a * b.w); }
    static __device__ __forceinline__ float4 mul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
    static __device__ __forceinline__ float4 mul_add(float a, float4 b, float4 c) {
        return make_float4(fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w));
    }
    static __device__ __forceinline__ float squares(float4 a, float s) {
        return fmaf(a.w, a.w, fmaf(a.z, a.z, fmaf(a.y, a.y, fmaf(a.x, a.x, s))));
    }
};

// Grid: a block a token. V: float4 where rows allow it. HC: at least the number of streams, 4 or 8. A thread takes GROUPS groups of
// columns and keeps their sums in registers; with GROUPS = 0 it takes any number, and the sums go through memory.
template <class V, int HC, int GROUPS, bool WRITE, int READS>
__global__ void __launch_bounds__(MAX_THREADS) k_wide(const Args a) {
    PDL_WAIT();
    using W = Wide<V>;
    __shared__ float keep[HC], take[HC], weight[2][HC];
    const int tid = threadIdx.x, step = blockDim.x, hc = a.hc, h = a.h, n = h / W::N;
    if (tid < hc) {
        if (WRITE) {
            keep[tid] = 1.f - a.max_forget * sigmoid(-a.retain[tid]);
            take[tid] = 2.f * sigmoid(a.write[tid]);
        }
#pragma unroll
        for (int r = 0; r < READS; ++r) weight[r][tid] = sigmoid(a.reads[r].weights[tid]);
    }
    const size_t row = blockIdx.x, token = a.rows ? a.rows[row] : row;
    V* streams = reinterpret_cast<V*>(a.streams + token * hc * h);
    const V *y = nullptr, *y2 = nullptr;
    if (WRITE) {
        y = reinterpret_cast<const V*>(a.y + row * h);
        if (a.y2) y2 = reinterpret_cast<const V*>(a.y2 + row * h);
    }
    V* x[2] = {};
#pragma unroll
    for (int r = 0; r < READS; ++r) x[r] = reinterpret_cast<V*>(a.reads[r].x + row * h);

    float squares[2] = {0.f, 0.f};
    struct Columns {
        V v[HC], y, y2;
    };
    // All loads of a group are under way before the first of them is waited for.
    const auto load = [&](int c, Columns& in) {
#pragma unroll
        for (int s = 0; s < HC; ++s)
            if (s < hc) in.v[s] = streams[size_t(s) * n + c];
        if (WRITE) {
            in.y = y[c];
            if (y2) in.y2 = y2[c];
        }
    };
    const auto columns = [&](int c, Columns& in, V (&z)[2]) {
        if (WRITE && y2) in.y = W::add(in.y, in.y2);
        z[0] = z[1] = W::zero();
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            if (s >= hc) break;
            V v = in.v[s];
            if (WRITE) {
                v = W::mul_add(keep[s], v, W::times(take[s], in.y));
                streams[size_t(s) * n + c] = v;
            }
#pragma unroll
            for (int r = 0; r < READS; ++r) z[r] = W::mul_add(weight[r][s], v, z[r]);
        }
#pragma unroll
        for (int r = 0; r < READS; ++r) squares[r] = W::squares(z[r], squares[r]);
    };
    V z[2], kept[2][GROUPS ? GROUPS : 1];
    Columns in;
    if (GROUPS) {
        if (tid < n) load(tid, in);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < GROUPS; ++i) {
            const int c = tid + i * step;
            if (c < n) {
                if (i) load(c, in);
                columns(c, in, z);
#pragma unroll
                for (int r = 0; r < READS; ++r) kept[r][i] = z[r];
            }
        }
    } else {
        __syncthreads();
        for (int c = tid; c < n; c += step) {
            load(c, in);
            columns(c, in, z);
#pragma unroll
            for (int r = 0; r < READS; ++r) x[r][c] = z[r];
        }
    }
    if (READS == 0) return;
    block_sums<READS>(squares);
#pragma unroll
    for (int r = 0; r < READS; ++r) {
        const float by = rsqrtf(squares[r] / float(h) + a.eps);
        const V* norm = reinterpret_cast<const V*>(a.reads[r].norm);
        if (GROUPS) {
#pragma unroll
            for (int i = 0; i < GROUPS; ++i) {
                const int c = tid + i * step;
                if (c < n) x[r][c] = W::mul(W::times(by, kept[r][i]), norm[c]);
            }
        } else {
            for (int c = tid; c < n; c += step) x[r][c] = W::mul(W::times(by, x[r][c]), norm[c]);
        }
    }
}

thread_local std::string g_err;

int fail(const char* what) {
    g_err = std::string("wide residual: ") + what;
    return 1;
}

bool sm_90() {  // asked once a device: asking costs a tenth of a small launch
    thread_local int known = -1, major = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != known) {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        known = dev;
    }
    return major >= 9;
}

template <int HC, bool WRITE, int READS>
void (*choose(bool four, int groups))(Args) {
    if (!four) return k_wide<float, HC, 0, WRITE, READS>;
    return groups == 1 ? k_wide<float4, HC, 1, WRITE, READS> : groups == 2 ? k_wide<float4, HC, 2, WRITE, READS>
         : groups <= 4 ? k_wide<float4, HC, 4, WRITE, READS> : k_wide<float4, HC, 0, WRITE, READS>;
}

int groups_for(int n, int m) {
    const int least = (n + MAX_THREADS - 1) / MAX_THREADS;
    return least == 3 ? 4 : least == 1 && m > MANY ? 2 : least;
}

template <bool WRITE, int READS>
int launch(const Args& a, int m, cudaStream_t stream) {
    uintptr_t at = reinterpret_cast<uintptr_t>(a.streams) | reinterpret_cast<uintptr_t>(a.y) | reinterpret_cast<uintptr_t>(a.y2);
    for (int r = 0; r < READS; ++r) at |= reinterpret_cast<uintptr_t>(a.reads[r].x) | reinterpret_cast<uintptr_t>(a.reads[r].norm);
    const bool four = a.h % 4 == 0 && at % 16 == 0;
    // A thread takes one group of columns if a block can have that many threads. For many tokens two are better: more blocks fit
    // on the card.
    const int n = four ? a.h / 4 : a.h, groups = groups_for(n, m);
    const int threads = four && groups <= 4 ? ((n + groups - 1) / groups + 31) / 32 * 32 : MAX_THREADS;
    void (*kernel)(Args) = a.hc <= 4 ? choose<4, WRITE, READS>(four, groups) : choose<8, WRITE, READS>(four, groups);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(m);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = sm_90() ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, a);
    return e == cudaSuccess ? 0 : fail(cudaGetErrorString(e));
}

const char* wrong(int m, int hc, int h, int n_reads) {
    if (m < 1 || h < 1) return "m and h must be at least 1";
    if (m > 65535) return "at most 65,535 tokens a call";
    if (hc < 1 || hc > MAX_HC) return "1 to 8 streams";
    return n_reads > 2 ? "at most 2 reads" : nullptr;
}

}  // namespace

extern "C" {

const char* wide_residual_cuda_error() { return g_err.c_str(); }

int wide_residual_cuda_read(const float* streams, const int* rows, int m, int hc, int h, const WideResidualCudaRead* reads,
                            int n_reads, float eps, cudaStream_t stream) {
    if (const char* what = wrong(m, hc, h, n_reads)) return fail(what);
    if (n_reads < 1) return fail("at least 1 read");
    Args a = {const_cast<float*>(streams), rows, nullptr, nullptr, nullptr, nullptr, {}, hc, h, 0.f, eps};
    for (int r = 0; r < n_reads; ++r) a.reads[r] = reads[r];
    return n_reads == 1 ? launch<false, 1>(a, m, stream) : launch<false, 2>(a, m, stream);
}

int wide_residual_cuda_write_read(float* streams, const float* y, const float* y2, const float* write, const float* retain,
                                  float max_forget, int m, int hc, int h, const WideResidualCudaRead* reads, int n_reads,
                                  float eps, cudaStream_t stream) {
    if (const char* what = wrong(m, hc, h, n_reads)) return fail(what);
    if (n_reads < 0) return fail("the number of reads is negative");
    Args a = {streams, nullptr, y, y2, write, retain, {}, hc, h, max_forget, eps};
    for (int r = 0; r < n_reads; ++r) a.reads[r] = reads[r];
    return n_reads == 0 ? launch<true, 0>(a, m, stream) : n_reads == 1 ? launch<true, 1>(a, m, stream) : launch<true, 2>(a, m, stream);
}
}
