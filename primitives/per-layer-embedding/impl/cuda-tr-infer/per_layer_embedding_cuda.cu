// Per-layer embeddings from a token table on CUDA. Formulas and shapes: ../../SPEC.md; interface: per_layer_embedding_cuda.h.
//
// `inputs` and `add` are one kernel: a block takes a row, scales it to a size of 1 and adds it to another one.
#include "per_layer_embedding_cuda.h"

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

constexpr int MAX_THREADS = 1024;

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}
// The sum of v over a block of up to 1024 threads; every thread gets it. The shared memory is used only once in a kernel.
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[32], total;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (blockDim.x == 32) return v;
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const float all = warp_sum(lane < int(blockDim.x) / 32 ? part[lane] : 0.f);
        if (lane == 0) total = all;
    }
    __syncthreads();
    return total;
}

template <class T>
struct Wide;  // the columns a thread takes at a time
template <>
struct Wide<float> {
    static constexpr int N = 1;
    static __device__ __forceinline__ float times(float a, float b) { return a * b; }
    static __device__ __forceinline__ float mul(float a, float b) { return a * b; }
    static __device__ __forceinline__ float mul_add(float a, float b, float c) { return fmaf(a, b, c); }
    static __device__ __forceinline__ float each(float a, float b, float c) { return fmaf(a, b, c); }
    static __device__ __forceinline__ float squares(float a, float s) { return fmaf(a, a, s); }
};
template <>
struct Wide<float4> {
    static constexpr int N = 4;
    static __device__ __forceinline__ float4 times(float a, float4 b) { return make_float4(a * b.x, a * b.y, a * b.z, a * b.w); }
    static __device__ __forceinline__ float4 mul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
    static __device__ __forceinline__ float4 mul_add(float a, float4 b, float4 c) {
        return make_float4(fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w));
    }
    static __device__ __forceinline__ float4 each(float4 a, float4 b, float4 c) {
        return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w));
    }
    static __device__ __forceinline__ float squares(float4 a, float s) {
        return fmaf(a.w, a.w, fmaf(a.z, a.z, fmaf(a.y, a.y, fmaf(a.x, a.x, s))));
    }
};


// out = old * keep + y / sqrt(mean(y^2) * square + eps) * norm * by, a row of h numbers a block.
struct Rows {
    float* out;
    const float *old, *y, *norm;  // old: null for none
    int h;
    float keep, square, eps, by;
};

// V: float4 where rows allow it. A thread takes GROUPS groups of columns and keeps them in registers; with GROUPS = 0 it takes any
// number, and reads them twice.
template <class V, int GROUPS>
__global__ void __launch_bounds__(MAX_THREADS) k_rows(const Rows a) {
    PDL_WAIT();
    using W = Wide<V>;
    const int tid = threadIdx.x, step = blockDim.x, n = a.h / W::N;
    const size_t at = size_t(blockIdx.x) * n;
    const V *y = reinterpret_cast<const V*>(a.y) + at, *old = a.old ? reinterpret_cast<const V*>(a.old) + at : nullptr;
    const V* norm = reinterpret_cast<const V*>(a.norm);
    V* out = reinterpret_cast<V*>(a.out) + at;
    float sum = 0.f;
    V ys[GROUPS ? GROUPS : 1], olds[GROUPS ? GROUPS : 1], norms[GROUPS ? GROUPS : 1];
    if (GROUPS) {
#pragma unroll
        for (int i = 0; i < GROUPS; ++i) {
            const int c = tid + i * step;
            if (c >= n) continue;
            ys[i] = y[c], norms[i] = norm[c];
            if (old) olds[i] = old[c];
        }
#pragma unroll
        for (int i = 0; i < GROUPS; ++i)
            if (tid + i * step < n) sum = W::squares(ys[i], sum);
    } else {
        for (int c = tid; c < n; c += step) sum = W::squares(y[c], sum);
    }
    const float by = a.by * rsqrtf(block_sum(sum) / float(a.h) * a.square + a.eps);
    const auto write = [&](int c, V v, V w, V x) {
        const V scaled = W::times(by, v);
        out[c] = old ? W::each(scaled, w, W::times(a.keep, x)) : W::mul(scaled, w);
    };
    if (GROUPS) {
#pragma unroll
        for (int i = 0; i < GROUPS; ++i)
            if (tid + i * step < n) write(tid + i * step, ys[i], norms[i], olds[i]);
    } else {
        for (int c = tid; c < n; c += step) write(c, y[c], norm[c], old ? old[c] : V{});
    }
}

struct Gate {
    float* out;
    const float* a;
    const float* inputs;  // of the layer, the first token's
    int m, dim;
    size_t apart;  // numbers from one token's inputs to the next one's
};
__device__ __forceinline__ float gelu(float x) {  // x / 2 * (1 + tanh(u)) = x / (1 + exp(-2 u))
    return x * sigmoid(2.f * 0.7978845608028654f * fmaf(0.044715f * x * x, x, x));
}
__device__ __forceinline__ float4 gelu(float4 x) { return make_float4(gelu(x.x), gelu(x.y), gelu(x.z), gelu(x.w)); }

template <class V>
__global__ void k_gate(const Gate g) {
    PDL_WAIT();
    using W = Wide<V>;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x, n = g.dim / W::N;
    if (i >= g.m * n) return;
    const V a = reinterpret_cast<const V*>(g.a)[i], in = reinterpret_cast<const V*>(g.inputs + i / n * g.apart)[i % n];
    reinterpret_cast<V*>(g.out)[i] = W::mul(gelu(a), in);
}

thread_local std::string g_err;

int fail(const char* what) {
    g_err = std::string("per-layer embedding: ") + what;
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

template <class A>
int start(void (*kernel)(A), dim3 grid, int threads, const A& a, cudaStream_t stream) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = sm_90() ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, a);
    return e == cudaSuccess ? 0 : fail(cudaGetErrorString(e));
}

struct Shape {
    bool four;
    int groups, threads;
};
constexpr int MANY = 64;  // rows from which on blocks of half the size are better: more of them fit on the card
template <class... P>
Shape shape(int m, int h, P... arrays) {
    const uintptr_t at = (reinterpret_cast<uintptr_t>(arrays) | ...);
    Shape s;
    s.four = h % 4 == 0 && at % 16 == 0;
    const int n = s.four ? h / 4 : h, least = (n + MAX_THREADS - 1) / MAX_THREADS;
    s.groups = least == 3 ? 4 : least == 1 && m > MANY && n >= 512 ? 2 : least;
    s.threads = s.four && s.groups <= 4 ? ((n + s.groups - 1) / s.groups + 31) / 32 * 32 : n < MAX_THREADS ? (n + 31) / 32 * 32 : MAX_THREADS;
    return s;
}

void (*choose(const Shape& s))(Rows) {
    if (!s.four) return k_rows<float, 0>;
    return s.groups == 1 ? k_rows<float4, 1> : s.groups == 2 ? k_rows<float4, 2> : s.groups <= 4 ? k_rows<float4, 4> : k_rows<float4, 0>;
}

}  // namespace

extern "C" {

const char* per_layer_embedding_cuda_error() { return g_err.c_str(); }

int per_layer_embedding_cuda_inputs(const float* projected, const float* rows, const float* gain, int m, int layers, int dim, int hidden,
                                    float eps, float* out, cudaStream_t stream) {
    if (m < 1 || layers < 1 || dim < 1 || hidden < 1) return fail("m, layers, dim and hidden must be at least 1");
    if (int64_t(m) * layers > INT32_MAX) return fail("too many rows a call");
    const float half = rows ? 0.70710678118654752f : 1.f, square = 1.f / float(hidden);
    const Rows a = {out, rows, projected, gain, dim, sqrtf(float(dim) * 0.5f), square, eps, half * sqrtf(square)};
    const Shape s = shape(m * layers, dim, projected, rows, gain, out);
    return start(choose(s), dim3(m * layers), s.threads, a, stream);
}

int per_layer_embedding_cuda_gate(const float* a, const float* inputs, int m, int layers, int dim, int layer, float* out, cudaStream_t stream) {
    if (m < 1 || dim < 1 || layer < 0 || layer >= layers) return fail("m and dim must be at least 1, and the layer one of the layers");
    const Gate g = {out, a, inputs + size_t(layer) * dim, m, dim, size_t(layers) * dim};
    const bool four = dim % 4 == 0 && (reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(inputs) | reinterpret_cast<uintptr_t>(out)) % 16 == 0;
    const int64_t n = int64_t(m) * (four ? dim / 4 : dim), blocks = (n + 255) / 256;
    if (blocks > INT32_MAX) return fail("too many tokens a call");
    return start(four ? k_gate<float4> : k_gate<float>, dim3(unsigned(blocks)), n < 256 ? int(n + 31) / 32 * 32 : 256, g, stream);
}

int per_layer_embedding_cuda_add(float* x, const float* y, const float* norm, int m, int h, float eps, float scale, cudaStream_t stream) {
    if (m < 1 || h < 1) return fail("m and h must be at least 1");
    const Rows a = {x, x, y, norm, h, scale, 1.f, eps, scale};
    const Shape s = shape(m, h, x, y, norm);
    return start(choose(s), dim3(m), s.threads, a, stream);
}
}
