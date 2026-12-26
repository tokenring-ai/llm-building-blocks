// Per-layer embeddings from a token table on ROCm. Formulas and shapes: ../../SPEC.md; interface: per_layer_embedding_rocm.h.
//
// `inputs` and `add` are one kernel: a group takes a row, scales it to a size of 1 and adds it to another one. A thread has a few times
// four columns, asks for all of them at once and keeps them in registers until the group has the sum of the squares.
#include "per_layer_embedding_rocm.h"

#include <string>
#include <type_traits>

namespace {

constexpr int MAX_GROUP = 512, MAX_WAVES = MAX_GROUP / 32;

struct F4 {
    float v[4];
};
// p[0..3]; with ODD, only the first `left` of them exist and the others are 0.
template <bool ODD>
__device__ __forceinline__ F4 load4(const float* p, int left) {
    if (!ODD || left >= 4) return *reinterpret_cast<const F4*>(p);
    F4 r = {};
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < left) r.v[i] = p[i];
    return r;
}
template <bool ODD>
__device__ __forceinline__ void store4(float* p, const F4& f, int left) {
    if (!ODD || left >= 4) {
        *reinterpret_cast<F4*>(p) = f;
        return;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < left) p[i] = f.v[i];
}

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O>
__device__ __forceinline__ float across(float x) {
    const unsigned u = __float_as_uint(x);
    unsigned r;
    if constexpr (O == 1) {
        r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    } else if constexpr (O == 8) {
        r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    } else {
        static_assert(O == 16, "a wave has 32 lanes");
        r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    }
    return __uint_as_float(r);
}
__device__ __forceinline__ float wave_sum(float x) {
    x += across<1>(x);
    x += across<2>(x);
    x += across<4>(x);
    x += across<8>(x);
    return x + across<16>(x);
}
// The sum of x over a group; every thread gets it. The shared memory is used only once in a kernel.
__device__ __forceinline__ float group_sum(float x) {
    __shared__ float by_wave[MAX_WAVES];
    x = wave_sum(x);
    if (blockDim.x == 32) return x;
    if (threadIdx.x % 32 == 0) by_wave[threadIdx.x / 32] = x;
    __syncthreads();
    float all = 0.f;
    for (int i = 0; i < int(blockDim.x) / 32; ++i) all += by_wave[i];
    return all;
}

// out = old * keep + y / sqrt(mean(y^2) * square + eps) * norm * by, for rows of h numbers.
struct Rows {
    float* out;
    const float *old, *y, *norm;
    int h;
    float keep, square, eps, by;
};

// A group a row; grid (rows of a token, tokens). V > 0: the float4 of a row that a thread has. V = 0: any number of them, and it reads y twice.
template <int V, bool ODD, bool OLD>
__global__ void __launch_bounds__(MAX_GROUP) k_rows(const Rows a) {
    const int h = a.h, id = int(threadIdx.x) * 4, span = int(blockDim.x) * 4;
    const size_t at = (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * h;
    const float *y = a.y + at, *old = a.old + at;
    float* out = a.out + at;
    const auto squares = [](const F4& f, float s) {
#pragma unroll
        for (float v : f.v) s = fmaf(v, v, s);
        return s;
    };
    const auto scale = [&](float sum) { return a.by / sqrtf(group_sum(sum) / float(h) * a.square + a.eps); };
    const auto write = [&](int d, float by, const F4& v, const F4& w, const F4& x) {
        F4 r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.v[k] = OLD ? fmaf(by * v.v[k], w.v[k], a.keep * x.v[k]) : by * v.v[k] * w.v[k];
        store4<ODD>(out + d, r, h - d);
    };
    float sum = 0.f;
    if constexpr (V > 0) {
        F4 ys[V], norms[V], olds[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = id + i * span < h ? id + i * span : 0;  // a thread without columns loads others: a branch would wait
            ys[i] = load4<ODD>(y + d, h - d), norms[i] = load4<ODD>(a.norm + d, h - d);
            if (OLD) olds[i] = load4<ODD>(old + d, h - d);
        }
#pragma unroll
        for (int i = 0; i < V; ++i) sum = id + i * span < h ? squares(ys[i], sum) : sum;
        const float by = scale(sum);
#pragma unroll
        for (int i = 0; i < V; ++i)
            if (id + i * span < h) write(id + i * span, by, ys[i], norms[i], olds[i]);
    } else {
        for (int d = id; d < h; d += span) sum = squares(load4<ODD>(y + d, h - d), sum);
        const float by = scale(sum);
        for (int d = id; d < h; d += span)
            write(d, by, load4<ODD>(y + d, h - d), load4<ODD>(a.norm + d, h - d), OLD ? load4<ODD>(old + d, h - d) : F4{});
    }
}

struct Gate {
    float* out;
    const float* a;
    const float* inputs;  // of the layer, the first token's
    int dim;
    size_t apart;  // numbers from one token's inputs to the next one's
};
__device__ __forceinline__ float gelu(float x) {  // x / 2 * (1 + tanh(u)) = x / (1 + exp(-2 u))
    const float u = 0.7978845608028654f * fmaf(0.044715f * x * x, x, x);
    return x / (1.f + expf(-2.f * u));
}

// Four columns to a thread, grid (ceil(dim / (4 GATE)), m).
constexpr int GATE = 64;
template <bool ODD>
__global__ void __launch_bounds__(GATE) k_gate(const Gate g) {
    const int d = int(blockIdx.x * GATE + threadIdx.x) * 4, left = g.dim - d;
    if (left <= 0) return;
    const size_t t = blockIdx.y;
    F4 a = load4<ODD>(g.a + t * g.dim + d, left);
    const F4 in = load4<ODD>(g.inputs + t * g.apart + d, left);
#pragma unroll
    for (int k = 0; k < 4; ++k) a.v[k] = gelu(a.v[k]) * in.v[k];
    store4<ODD>(g.out + t * g.dim + d, a, left);
}

thread_local std::string g_err;
int fail(const char* what) {
    g_err = std::string("per-layer embedding: ") + what;
    return 1;
}
int launched() {
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : fail(hipGetErrorString(e));
}

template <bool OLD>
int launch(const Rows& a, dim3 grid, hipStream_t stream) {
    const auto go = [&](auto v, auto odd) {
        constexpr int own = 128 * (v ? int(v) : 1);  // columns of a wave
        const int waves = (a.h + own - 1) / own;
        k_rows<v, odd, OLD><<<grid, (waves < MAX_WAVES ? waves : MAX_WAVES) * 32, 0, stream>>>(a);
    };
    const std::integral_constant<int, 0> any;
    if (a.h % 4) go(any, std::true_type());
    else if (a.h <= 256 * MAX_WAVES) go(std::integral_constant<int, 2>(), std::false_type());
    else go(any, std::false_type());
    return launched();
}

}  // namespace

extern "C" {

const char* per_layer_embedding_rocm_error() { return g_err.c_str(); }

int per_layer_embedding_rocm_inputs(const float* projected, const float* rows, const float* gain, int m, int layers, int dim, int hidden,
                                    float eps, float* out, hipStream_t stream) {
    if (m < 1 || layers < 1 || dim < 1 || hidden < 1) return fail("m, layers, dim and hidden must be at least 1");
    const float half = rows ? 0.70710678118654752f : 1.f, square = 1.f / float(hidden);
    const Rows a = {out, rows, projected, gain, dim, sqrtf(float(dim) * 0.5f), square, eps, half * sqrtf(square)};
    return rows ? launch<true>(a, dim3(layers, m), stream) : launch<false>(a, dim3(layers, m), stream);
}

int per_layer_embedding_rocm_gate(const float* a, const float* inputs, int m, int layers, int dim, int layer, float* out, hipStream_t stream) {
    if (m < 1 || dim < 1 || layer < 0 || layer >= layers) return fail("m and dim must be at least 1, and the layer one of the layers");
    const Gate g = {out, a, inputs + size_t(layer) * dim, dim, size_t(layers) * dim};
    const dim3 grid((dim + 4 * GATE - 1) / (4 * GATE), m);
    if (dim % 4) k_gate<true><<<grid, GATE, 0, stream>>>(g);
    else k_gate<false><<<grid, GATE, 0, stream>>>(g);
    return launched();
}

int per_layer_embedding_rocm_add(float* x, const float* y, const float* norm, int m, int h, float eps, float scale, hipStream_t stream) {
    if (m < 1 || h < 1) return fail("m and h must be at least 1");
    const Rows a = {x, x, y, norm, h, scale, 1.f, eps, scale};
    return launch<true>(a, dim3(1, m), stream);
}
}
