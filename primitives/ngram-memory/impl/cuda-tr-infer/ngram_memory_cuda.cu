// The n-gram memory on CUDA. Formulas and shapes: ../../SPEC.md; interface: ngram_memory_cuda.h.
//
// One block takes one stream of one token and goes over its row once: a thread keeps its columns in registers while the block adds
// up the four sums that the gate and the norms need, and then writes. Of inject_conv it leaves only two numbers a stream, the gate and
// the gate over the size of the gated value: what the filter sees of a token is that token's value times the second. The filter is a
// kernel of its own in small blocks, for its rows of history and weights are too much for the four processors that have the gates.
#include "ngram_memory_cuda.h"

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
enum Kind { PLAIN, NORMED, GATES };

struct Args {
    float* streams;
    const float *key, *value;
    const unsigned char* live;
    int m, hc, h;
    NgramMemoryCudaGate gate;
    NgramMemoryCudaNormed normed;
    NgramMemoryCudaConv conv;
    float2* scales;  // [m][hc]
};

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}
// Sums of v[0 .. N - 1] over a block of up to 1024 threads; every thread gets them. The shared memory is used only once in a kernel.
template <int N>
__device__ __forceinline__ void block_sums(float (&v)[N]) {
    __shared__ float part[N][32], total[N];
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
    static __device__ __forceinline__ float fill(float v) { return v; }
    static __device__ __forceinline__ float add(float a, float b) { return a + b; }
    static __device__ __forceinline__ float times(float a, float b) { return a * b; }
    static __device__ __forceinline__ float mul(float a, float b) { return a * b; }
    static __device__ __forceinline__ float mul_add(float a, float b, float c) { return fmaf(a, b, c); }
    static __device__ __forceinline__ float each(float a, float b, float c) { return fmaf(a, b, c); }
    static __device__ __forceinline__ float dot(float a, float b, float s) { return fmaf(a, b, s); }
    static __device__ __forceinline__ float of(const float* p, int stride) { return *p; }
    static __device__ __forceinline__ float silu(float v) { return v * sigmoid(v); }
    static __device__ __forceinline__ float squares(float a, float s) { return fmaf(a, a, s); }
};
template <>
struct Wide<float4> {
    static constexpr int N = 4;
    static __device__ __forceinline__ float4 fill(float v) { return make_float4(v, v, v, v); }
    static __device__ __forceinline__ float4 add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
    static __device__ __forceinline__ float4 times(float a, float4 b) { return make_float4(a * b.x, a * b.y, a * b.z, a * b.w); }
    static __device__ __forceinline__ float4 mul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
    static __device__ __forceinline__ float4 mul_add(float a, float4 b, float4 c) {
        return make_float4(fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w));
    }
    static __device__ __forceinline__ float4 each(float4 a, float4 b, float4 c) {
        return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w));
    }
    static __device__ __forceinline__ float dot(float4 a, float4 b, float s) {
        return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, s))));
    }
    static __device__ __forceinline__ float4 of(const float* p, int stride) { return make_float4(p[0], p[stride], p[2 * stride], p[3 * stride]); }
    static __device__ __forceinline__ float4 silu(float4 v) {
        return make_float4(v.x * sigmoid(v.x), v.y * sigmoid(v.y), v.z * sigmoid(v.z), v.w * sigmoid(v.w));
    }
    static __device__ __forceinline__ float squares(float4 a, float s) {
        return fmaf(a.w, a.w, fmaf(a.z, a.z, fmaf(a.y, a.y, fmaf(a.x, a.x, s))));
    }
};

// Grid: a block a stream of a token, the first stream of all tokens first. V: float4 where rows allow it. A thread takes GROUPS groups
// of columns and keeps them in registers; with GROUPS = 0 it takes any number, and reads them twice.
template <class V, int GROUPS, Kind KIND>
__global__ void __launch_bounds__(MAX_THREADS) k_gate(const Args a) {
    PDL_WAIT();
    using W = Wide<V>;
    const int token = blockIdx.x % a.m, s = blockIdx.x / a.m, tid = threadIdx.x, step = blockDim.x, h = a.h, n = h / W::N;
    if (a.live && !a.live[token]) return;
    const auto row = [](const float* p, size_t at) { return reinterpret_cast<const V*>(p + at); };
    const size_t own = size_t(s) * h, at = (size_t(token) * a.hc + s) * h;
    V* streams = reinterpret_cast<V*>(a.streams + at);
    const V *key = row(a.key, at), *value = row(a.value, size_t(token) * h);
    const V *key_norm = row(a.gate.key_norm, own), *query_norm = row(a.gate.query_norm, own);
    const V *key_bias = nullptr, *value_bias = nullptr, *gain = nullptr, *offset = nullptr;
    if (KIND == NORMED)
        key_bias = row(a.normed.key_bias, own), value_bias = row(a.normed.value_bias, 0), gain = row(a.normed.value_gain, 0), offset = row(a.normed.offset, own);

    float sum[4] = {0.f, 0.f, 0.f, 0.f};  // x * x, k * k, x * k * w, v * v
    V xs[GROUPS ? GROUPS : 1], vs[GROUPS ? GROUPS : 1];
    const auto load_value = [&](int c) {
        V v = value[c];
        if (KIND == NORMED) v = W::add(v, value_bias[c]);
        return v;
    };
    const auto columns = [&](int c, V& x, V& v) {
        x = streams[c];
        V k = key[c];
        const V kw = key_norm[c], qw = query_norm[c];
        if (KIND != PLAIN || GROUPS) v = load_value(c);
        if (KIND == NORMED) k = W::add(k, key_bias[c]);
        sum[0] = W::squares(x, sum[0]);
        sum[1] = W::squares(k, sum[1]);
        sum[2] = W::dot(W::mul(x, W::mul(kw, qw)), k, sum[2]);
        if (KIND != PLAIN) sum[3] = W::squares(v, sum[3]);
    };
    if (GROUPS) {
#pragma unroll
        for (int i = 0; i < GROUPS; ++i)
            if (tid + i * step < n) columns(tid + i * step, xs[i], vs[i]);
    } else {
        for (int c = tid; c < n; c += step) columns(c, xs[0], vs[0]);
    }
    block_sums<4>(sum);
    const float width = float(h), eps = a.gate.eps;
    const float match = sum[2] * rsqrtf(sum[0] / width + eps) * rsqrtf(sum[1] / width + eps) * rsqrtf(width);
    const float root = sqrtf(fmaxf(fabsf(match), 1e-6f));
    const float gate = sigmoid(match > 0.f ? root : match < 0.f ? -root : a.gate.zero_sign ? root : 0.f);
    float by = 0.f;
    if (KIND == NORMED) by = rsqrtf(sum[3] / width + eps);
    if (KIND == GATES) {
        if (tid == 0) a.scales[size_t(token) * a.hc + s] = make_float2(gate, gate * rsqrtf(gate * gate * (sum[3] / width) + eps));
        return;
    }
    const auto write = [&](int c, V x, V v) {
        if (KIND == PLAIN) {
            streams[c] = W::mul_add(gate, v, x);
        } else {
            const V off = offset[c], g = gain[c];
            streams[c] = W::each(W::mul(W::times(by, v), g), W::add(off, W::fill(gate)), x);
        }
    };
    if (GROUPS) {
#pragma unroll
        for (int i = 0; i < GROUPS; ++i)
            if (tid + i * step < n) write(tid + i * step, xs[i], vs[i]);
    } else {
        for (int c = tid; c < n; c += step) write(c, streams[c], load_value(c));
    }
}

// The four weights of each channel of a group, a tap each.
__device__ __forceinline__ void four_taps(const float* p, float (&w)[4]) { w[0] = p[0], w[1] = p[1], w[2] = p[2], w[3] = p[3]; }
__device__ __forceinline__ void four_taps(const float* p, float4 (&w)[4]) {
    const float4 *q = reinterpret_cast<const float4*>(p), a = q[0], b = q[1], c = q[2], d = q[3];
    w[0] = make_float4(a.x, b.x, c.x, d.x), w[1] = make_float4(a.y, b.y, c.y, d.y);
    w[2] = make_float4(a.z, b.z, c.z, d.z), w[3] = make_float4(a.w, b.w, c.w, d.w);
}

constexpr int TILE = 128;  // threads of a block of the filter
constexpr int AHEAD = 9;   // rows of the history that are loaded before one is waited for: all of them for 4 taps at a distance of 3

// The history after this call. A thread takes one group of columns of one stream, oldest row first.
template <class V>
__device__ __forceinline__ void keep_history(const Args& a, int s, int c, V norm) {
    using W = Wide<V>;
    const int n = a.h / W::N, past = (a.conv.kernel - 1) * a.conv.dilation;
    const size_t wide = size_t(a.hc) * n;
    V* history = reinterpret_cast<V*>(a.conv.history) + size_t(s) * n + c;
    const auto row = [&](int t) {
        const int from = t + a.m - past;  // the token whose row this becomes
        return from < 0 ? history[size_t(t + a.m) * wide]
                        : W::mul(W::times(a.scales[size_t(from) * a.hc + s].y, reinterpret_cast<const V*>(a.value)[size_t(from) * n + c]), norm);
    };
    for (int t = 0; t < past; t += AHEAD) {
        V rows[AHEAD];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i)
            if (t + i < past) rows[i] = row(t + i);
#pragma unroll
        for (int i = 0; i < AHEAD; ++i)
            if (t + i < past) history[size_t(t + i) * wide] = rows[i];
    }
}

// The filter. Grid: `tiles` blocks a stream of a token, the first stream of all tokens first. KERNEL: 4, or 0 for any. For one token, whose
// columns nobody else reads, the history moves on in the same kernel.
template <class V, int KERNEL, bool ONE>
__global__ void __launch_bounds__(TILE) k_conv(const Args a, int tiles) {
    PDL_WAIT();
    using W = Wide<V>;
    const int c = blockIdx.x % tiles * TILE + threadIdx.x, h = a.h, n = h / W::N;
    if (c >= n) return;
    const int row = blockIdx.x / tiles, token = row % a.m, s = row / a.m, kernel = KERNEL ? KERNEL : a.conv.kernel;
    const int dilation = a.conv.dilation, past = (kernel - 1) * dilation;
    const size_t own = size_t(s) * h;
    V* streams = reinterpret_cast<V*>(a.streams + (size_t(token) * a.hc + s) * h) + c;
    const V *value = reinterpret_cast<const V*>(a.value) + c, *history = reinterpret_cast<const V*>(a.conv.history) + size_t(s) * n + c;
    const float* weight = a.conv.weight + (own + size_t(c) * W::N) * kernel;
    const V norm = reinterpret_cast<const V*>(a.conv.norm + own)[c], v = value[size_t(token) * n], x = *streams;
    const float2 scale = a.scales[size_t(token) * a.hc + s];
    // What tap k reads, but for the norm of a token's row
    const auto seen = [&](int k) {
        const int from = token - (kernel - 1 - k) * dilation;
        return from < 0 ? history[size_t(past + from) * a.hc * n] : W::times(a.scales[size_t(from) * a.hc + s].y, value[size_t(from) * n]);
    };
    const auto of = [&](int k) { return token < (kernel - 1 - k) * dilation ? W::fill(1.f) : norm; };
    const V last = W::mul(W::times(scale.y, v), norm);
    V sum;
    if (KERNEL) {
        V w[4], rows[4];
        four_taps(weight, w);
#pragma unroll
        for (int k = 0; k < 3; ++k) rows[k] = seen(k);
        sum = W::mul(w[3], last);
#pragma unroll
        for (int k = 0; k < 3; ++k) sum = W::each(W::mul(w[k], rows[k]), of(k), sum);
    } else {
        sum = W::mul(W::of(weight + kernel - 1, kernel), last);
        for (int k = 0; k < kernel - 1; ++k) sum = W::each(W::mul(W::of(weight + k, kernel), seen(k)), of(k), sum);
    }
    if (ONE) keep_history<V>(a, s, c, norm);
    *streams = W::add(x, W::mul_add(scale.x, v, W::silu(sum)));
}

template <class V>
__global__ void __launch_bounds__(TILE) k_history(const Args a, int tiles) {
    PDL_WAIT();
    using W = Wide<V>;
    const int c = blockIdx.x % tiles * TILE + threadIdx.x, s = blockIdx.x / tiles;
    if (c < a.h / W::N) keep_history<V>(a, s, c, reinterpret_cast<const V*>(a.conv.norm)[size_t(s) * (a.h / W::N) + c]);
}

thread_local std::string g_err;

int fail(const char* what) {
    g_err = std::string("n-gram memory: ") + what;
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

template <class... T>
int start(void (*kernel)(Args, T...), int blocks, int threads, cudaStream_t stream, const Args& a, T... rest) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = sm_90() ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, a, rest...);
    return e == cudaSuccess ? 0 : fail(cudaGetErrorString(e));
}

template <Kind KIND>
void (*choose(bool four, int groups))(Args) {
    if (!four) return k_gate<float, 0, KIND>;
    return groups == 1 ? k_gate<float4, 1, KIND> : groups == 2 ? k_gate<float4, 2, KIND>
         : groups <= 4 ? k_gate<float4, 4, KIND> : k_gate<float4, 0, KIND>;
}

template <bool ONE>
void (*filter(bool four, int kernel))(Args, int) {
    return four ? (kernel == 4 ? k_conv<float4, 4, ONE> : k_conv<float4, 0, ONE>) : (kernel == 4 ? k_conv<float, 4, ONE> : k_conv<float, 0, ONE>);
}

struct Shape {
    bool four;
    int groups, threads;
};
constexpr int MANY = 64;  // tokens from which on smaller blocks are better: more of them fit on the card
template <class... P>
Shape shape(int m, int h, P... arrays) {
    const uintptr_t at = (reinterpret_cast<uintptr_t>(arrays) | ...);
    Shape s;
    s.four = h % 4 == 0 && at % 16 == 0;
    const int n = s.four ? h / 4 : h, least = (n + MAX_THREADS - 1) / MAX_THREADS;
    s.groups = least == 3 || (least < 4 && m >= MANY) ? 4 : least;
    s.threads = s.four && s.groups <= 4 ? ((n + s.groups - 1) / s.groups + 31) / 32 * 32 : n < MAX_THREADS ? (n + 31) / 32 * 32 : MAX_THREADS;
    return s;
}

const char* wrong(int m, int hc, int h) {
    if (m < 1 || hc < 1 || h < 1) return "m, hc and h must be at least 1";
    return int64_t(m) * hc > INT32_MAX ? "too many tokens a call" : nullptr;
}

}  // namespace

extern "C" {

const char* ngram_memory_cuda_error() { return g_err.c_str(); }

int ngram_memory_cuda_inject(float* streams, const float* key, const float* value, const unsigned char* live, int m, int hc, int h,
                             const NgramMemoryCudaGate* gate, cudaStream_t stream) {
    if (const char* what = wrong(m, hc, h)) return fail(what);
    const Args a = {streams, key, value, live, m, hc, h, *gate, {}, {}, nullptr};
    const Shape s = shape(m, h, streams, key, value, gate->key_norm, gate->query_norm);
    return start(choose<PLAIN>(s.four, s.groups), m * hc, s.threads, stream, a);
}

int ngram_memory_cuda_inject_norm(float* streams, const float* key, const float* value, const unsigned char* live, int m, int hc, int h,
                                  const NgramMemoryCudaGate* gate, const NgramMemoryCudaNormed* normed, cudaStream_t stream) {
    if (const char* what = wrong(m, hc, h)) return fail(what);
    const Args a = {streams, key, value, live, m, hc, h, *gate, *normed, {}, nullptr};
    const Shape s = shape(m, h, streams, key, value, gate->key_norm, gate->query_norm, normed->key_bias, normed->value_bias, normed->value_gain, normed->offset);
    return start(choose<NORMED>(s.four, s.groups), m * hc, s.threads, stream, a);
}

int ngram_memory_cuda_inject_conv(float* streams, const float* key, const float* value, int m, int hc, int h, const NgramMemoryCudaGate* gate,
                                  const NgramMemoryCudaConv* conv, float* scratch, cudaStream_t stream) {
    if (const char* what = wrong(m, hc, h)) return fail(what);
    if (conv->kernel < 2 || conv->dilation < 1) return fail("a kernel of at least 2 and a dilation of at least 1");
    if (int64_t(hc) * h > INT32_MAX / 2 || (int64_t(conv->kernel) - 1) * conv->dilation > INT32_MAX / 2) return fail("too wide or too long a history");
    const Args a = {streams, key, value, nullptr, m, hc, h, *gate, {}, *conv, reinterpret_cast<float2*>(scratch)};
    const Shape s = shape(m, h, streams, key, value, gate->key_norm, gate->query_norm, conv->weight, conv->norm, conv->history);
    if (reinterpret_cast<uintptr_t>(scratch) % 8 || !scratch) return fail("the scratch must start at a multiple of 8 bytes");
    const int tiles = ((s.four ? h / 4 : h) + TILE - 1) / TILE;
    if (int64_t(m) * hc * tiles > INT32_MAX) return fail("too many tokens a call");
    if (int rc = start(choose<GATES>(s.four, s.groups), m * hc, s.threads, stream, a)) return rc;
    if (int rc = m == 1 ? start(filter<true>(s.four, conv->kernel), hc * tiles, TILE, stream, a, tiles)
                        : start(filter<false>(s.four, conv->kernel), m * hc * tiles, TILE, stream, a, tiles))
        return rc;
    return m == 1 ? 0 : start(s.four ? k_history<float4> : k_history<float>, hc * tiles, TILE, stream, a, tiles);
}
}
