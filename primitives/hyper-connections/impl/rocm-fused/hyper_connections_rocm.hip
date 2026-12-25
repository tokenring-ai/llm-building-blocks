// Hyper-connections on ROCm. Formulas and shapes: ../../SPEC.md; interface: hyper_connections_rocm.h.
//
// What takes the time is memory. A group takes a token, and a thread owns the same few columns of all its streams:
// it reads them once, keeps them in registers over the one or two sums that everybody waits for, and writes what comes
// of them. No operation takes more than one dispatch, which costs as much as the work of a few tokens.
#include "hyper_connections_rocm.h"

#include <algorithm>
#include <string>
#include <type_traits>

namespace {

thread_local std::string g_err;

constexpr int MAX_HC = 8, MAX_H = 16384;
constexpr int MAX_GROUP = 512, MAX_WAVES = MAX_GROUP / 32;

struct F4 {
    float v[4];
};
struct H4 {
    unsigned short v[4];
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
__device__ __forceinline__ F4 load4(const unsigned short* p, int left) {
    H4 a = {};
    if (!ODD || left >= 4) {
        const unsigned long long u = *reinterpret_cast<const unsigned long long __attribute__((aligned(2)))*>(p);
#pragma unroll
        for (int i = 0; i < 4; ++i) a.v[i] = static_cast<unsigned short>(u >> 16 * i);
    } else {
#pragma unroll
        for (int i = 0; i < 3; ++i)
            if (i < left) a.v[i] = p[i];
    }
    F4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.v[i] = __uint_as_float(unsigned(a.v[i]) << 16);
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
// To the nearest bfloat16, halves to even.
template <bool ODD>
__device__ __forceinline__ void store4(unsigned short* p, const F4& f, int left) {
    unsigned long long u = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = __float_as_uint(f.v[i]);
        u |= static_cast<unsigned long long>((b + 0x7fffu + (b >> 16 & 1u)) >> 16) << 16 * i;
    }
    if (!ODD || left >= 4) {
        *reinterpret_cast<unsigned long long __attribute__((aligned(2)))*>(p) = u;
        return;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < left) p[i] = static_cast<unsigned short>(u >> 16 * i);
}

// A value that is the same in all lanes, in a scalar register: addresses made of it then need no additions.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving the load of f behind this point: left alone, it loads a row, waits for it and uses it,
// one after the other.
template <class T>
__device__ __forceinline__ void loaded(T& x) { asm volatile("" : "+v"(x)); }
__device__ __forceinline__ void loaded(F4& f) { asm volatile("" : "+v"(f.v[0]), "+v"(f.v[1]), "+v"(f.v[2]), "+v"(f.v[3])); }
// Has the sums done before the loads that depend on `at`: with too many of those on their way, the compiler runs out of registers.
template <int N>
__device__ __forceinline__ void first(float (&sum)[N], int& at) {
#pragma unroll
    for (float& s : sum) loaded(s);
    loaded(at);
}

__device__ __forceinline__ float dot(const F4& a, const F4& b) {
    return fmaf(a.v[0], b.v[0], fmaf(a.v[1], b.v[1], fmaf(a.v[2], b.v[2], a.v[3] * b.v[3])));
}
// a + b c
__device__ __forceinline__ F4 add(const F4& a, float b, const F4& c) {
    F4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.v[i] = fmaf(b, c.v[i], a.v[i]);
    return r;
}
__device__ __forceinline__ F4 times(const F4& a, float b, const F4& c) {
    F4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] * b * c.v[i];
    return r;
}

__device__ __forceinline__ float sigmoid(float z) { return 1.f / (1.f + expf(-z)); }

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

// Lane i < N gets the sum of v[i] over the wave. v is used up. At each step half of the lanes take over half of the
// values, so that this costs about N additions and not 5 N.
template <int N, int O = 16>
__device__ __forceinline__ float sums_to_lanes(int lane, float* v) {
    if constexpr (O == 0) {
        return v[0];
    } else {
#pragma unroll
        for (int i = 0; i < O; ++i) {
            if (i + O < N) {
                const bool upper = lane & O;
                const float a = v[i], b = v[i + O];
                v[i] = (upper ? b : a) + across<O>(upper ? a : b);
            } else if (i < N) {
                v[i] += across<O>(v[i]);
            }
        }
        return sums_to_lanes<(N < O ? N : O), O / 2>(lane, v);
    }
}

// The sums of v[0 .. N) over the group, for every thread in `total`: two barriers. N is at most 96.
template <int N>
__device__ __forceinline__ void group_sums(float (&v)[N], float (&by_wave)[MAX_WAVES][N], float (&total)[N]) {
    const int id = int(threadIdx.x), lane = id % 32, wave = uniform(id / 32), waves = int(blockDim.x) / 32;
    const auto part = [&](auto first) {
        constexpr int F = first, COUNT = N - F < 32 ? N - F : 32;
        const float s = sums_to_lanes<COUNT>(lane, v + F);
        if (lane < COUNT) by_wave[wave][F + lane] = s;
    };
    part(std::integral_constant<int, 0>());
    if constexpr (N > 32) part(std::integral_constant<int, 32>());
    if constexpr (N > 64) part(std::integral_constant<int, 64>());
    __syncthreads();
    for (int n = id; n < N; n += waves * 32) {  // small groups have fewer threads than there are sums
        float s = 0.f;
        for (int i = 0; i < waves; ++i) s += by_wave[i][n];
        total[n] = s;
    }
    __syncthreads();
}
// One sum, for every thread.
__device__ __forceinline__ float group_sum(float v, float (&by_wave)[MAX_WAVES]) {
    v = wave_sum(v);
    if (threadIdx.x % 32 == 0) by_wave[threadIdx.x / 32] = v;
    __syncthreads();
    v = 0.f;
    for (int i = 0; i < int(blockDim.x) / 32; ++i) v += by_wave[i];
    return v;
}

// Calls f(i, d) for each float4 of a row that this thread owns: columns d to d + 3, its i-th. With V > 0 there are V calls,
// some perhaps for columns past the end: nothing then stands in the way of the loads.
template <int V, class F>
__device__ __forceinline__ void each_column(int h, F&& f) {
    const int span = int(blockDim.x) * 4;
    if constexpr (V > 0) {
#pragma unroll
        for (int i = 0; i < V; ++i) f(i, i * span + int(threadIdx.x) * 4);
    } else {
        for (int d = int(threadIdx.x) * 4; d < h; d += span) f(0, d);
    }
}

// ---- scalar gates

struct Pre {
    const float *streams, *W, *scale, *base, *norm;
    float *x, *post;
    int h;
    float mix_eps, rms_eps, gate_eps, magnitude;
};

template <int HC, int V, bool ODD>
__global__ void __launch_bounds__(MAX_GROUP) k_pre(Pre a) {
    constexpr int ROWS = 2 * HC, N = ROWS + 1;  // the products with the rows of W, then the sum of squares
    constexpr int AT_ONCE = HC <= 4 ? 2 : 1;    // streams that are loaded together
    __shared__ float by_wave[MAX_WAVES][N], total[N], squares_of[MAX_WAVES];
    const int id = int(threadIdx.x), h = a.h;
    const size_t t = blockIdx.x;
    const float* streams = a.streams + t * HC * h;
    float* x = a.x + t * h;
    F4 keep[V ? V : 1][HC];
    float sum[N] = {};
    each_column<V>(h, [&](int i, int d) {
        const bool in = d < h;
        int at = in ? d : 0;
        const int left = h - at;
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            F4 v = load4<ODD>(streams + size_t(j) * h + at, left), w[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) w[r] = load4<ODD>(a.W + (size_t(r) * HC + j) * h + at, left);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) loaded(w[r]);
            if (!in) v = {};
#pragma unroll
            for (int r = 0; r < ROWS; ++r) sum[r] += dot(w[r], v);
            sum[ROWS] += dot(v, v);
            keep[i][j] = v;
            if (j % AT_ONCE == AT_ONCE - 1) first(sum, at);
        }
    });
    group_sums(sum, by_wave, total);
    const float by = 1.f / sqrtf(total[ROWS] / float(HC * h) + a.mix_eps);
    float gate[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) gate[j] = sigmoid(total[j] * by * a.scale[0] + a.base[j]) + a.gate_eps;
    if (id < HC) a.post[t * HC + id] = a.magnitude * sigmoid(total[HC + id] * by * a.scale[1] + a.base[HC + id]) + a.gate_eps;

    F4 z[V ? V : 1];
    float squares = 0.f;
    each_column<V>(h, [&](int i, int d) {
        F4 v = {};
#pragma unroll
        for (int j = 0; j < HC; ++j) v = add(v, gate[j], V ? keep[i][j] : load4<ODD>(streams + size_t(j) * h + d, h - d));
        squares += dot(v, v);
        z[i] = v;
        if (!V) store4<ODD>(x + d, v, h - d);  // waits there for its norm
    });
    const float f = 1.f / sqrtf(group_sum(squares, squares_of) / float(h) + a.rms_eps);
    each_column<V>(h, [&](int i, int d) {
        if (d < h) store4<ODD>(x + d, times(V ? z[i] : load4<ODD>(x + d, h - d), f, load4<ODD>(a.norm + d, h - d)), h - d);
    });
}

// Group (g, t): SPAN columns of all streams of token t. Each group sums the squares of the whole row y, a few KB.
constexpr int SLICE = 256, SPAN = 4 * SLICE;
template <int HC, bool ODD>
__global__ void __launch_bounds__(SLICE) k_norm_post(float* __restrict__ streams, const float* __restrict__ y,
                                                     const float* __restrict__ post, const float* __restrict__ norm, int h, float eps) {
    __shared__ float by_wave[MAX_WAVES];
    const size_t t = blockIdx.y;
    const int d = int(blockIdx.x) * SPAN + int(threadIdx.x) * 4, at = d < h ? d : 0;
    streams += t * HC * h;
    y += t * h;
    F4 x[HC], u = load4<ODD>(y + at, h - at), w = load4<ODD>(norm + at, h - at);
#pragma unroll
    for (int j = 0; j < HC; ++j) x[j] = load4<ODD>(streams + size_t(j) * h + at, h - at);
    float squares = 0.f;
    each_column<0>(h, [&](int, int d) {
        const F4 v = load4<ODD>(y + d, h - d);
        squares += dot(v, v);
    });
    const float by = 1.f / sqrtf(group_sum(squares, by_wave) / float(h) + eps);
    if (d >= h) return;
    u = times(u, by, w);
#pragma unroll
    for (int j = 0; j < HC; ++j) store4<ODD>(streams + size_t(j) * h + d, add(x[j], post[t * HC + j], u), h - d);
}

// ---- channel gates

// The norms of all streams of a token, and its next gates. These are sums over products of the normalised numbers; a
// stream's factor can be taken out of them, and so all sums are formed on the one way through the streams: for each stream
// its squares and what it gives to each gate.
template <int HC, int V, bool ODD, bool ADD>
__global__ void __launch_bounds__(MAX_GROUP) k_norm(float* __restrict__ streams, const float* __restrict__ y, const float* __restrict__ post,
                                                    const float* __restrict__ norms, const float* __restrict__ inject, void* __restrict__ xn,
                                                    bool bf16, float* __restrict__ next_post, int h, float eps) {
    constexpr int N = HC + HC * HC;           // squares[s], then share[s][gate]
    constexpr int AT_ONCE = HC <= 4 ? 2 : 1;  // streams that are loaded together
    __shared__ float by_wave[MAX_WAVES][N], total[N];
    const int id = int(threadIdx.x);
    const size_t t = blockIdx.x;
    streams += t * HC * h;
    y += t * h;
    post += t * HC;
    next_post += t * HC;
    F4 keep[V ? V : 1][HC];
    float sum[N] = {}, gate[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) gate[s] = ADD ? post[s] : 0.f;
    each_column<V>(h, [&](int i, int d) {
        const bool in = d < h;
        int at = in ? d : 0;
        const int left = h - at;
        const F4 u = ADD ? load4<ODD>(y + at, left) : F4{};
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            F4 v = load4<ODD>(streams + size_t(s) * h + at, left), w = load4<ODD>(norms + size_t(s) * h + at, left), to[HC];
#pragma unroll
            for (int r = 0; r < HC; ++r) to[r] = load4<ODD>(inject + (size_t(r) * HC + s) * h + at, left);
#pragma unroll
            for (int r = 0; r < HC; ++r) loaded(to[r]);
            if (ADD) {
                v = add(v, gate[s], u);
                if (in) store4<ODD>(streams + size_t(s) * h + d, v, left);
            }
            if (!in) v = {};
            sum[s] += dot(v, v);
            v = times(v, 1.f, w);
#pragma unroll
            for (int r = 0; r < HC; ++r) sum[HC + s * HC + r] += dot(v, to[r]);
            keep[i][s] = v;
            if (s % AT_ONCE == AT_ONCE - 1) first(sum, at);
        }
    });
    group_sums(sum, by_wave, total);
    float by[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) by[s] = 1.f / sqrtf(total[s] / float(h) + eps);
    if (id < HC) {
        float z = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) z += total[HC + s * HC + id] * by[s];
        next_post[id] = 2.f * sigmoid(z / float(HC));
    }
    each_column<V>(h, [&](int i, int d) {
        if (d >= h) return;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const size_t at = size_t(s) * h + d;
            const F4 v = V ? keep[i][s] : times(load4<ODD>(streams + at, h - d), 1.f, load4<ODD>(norms + at, h - d));
            F4 r;
#pragma unroll
            for (int q = 0; q < 4; ++q) r.v[q] = v.v[q] * by[s];
            if (bf16) store4<ODD>(static_cast<unsigned short*>(xn) + t * HC * h + at, r, h - d);
            else store4<ODD>(static_cast<float*>(xn) + t * HC * h + at, r, h - d);
        }
    });
}

// Four channels of one token to a thread.
template <int HC, bool ODD, class T>
__global__ void __launch_bounds__(64) k_mix(const T* __restrict__ xn, const T* __restrict__ gates, float* __restrict__ x, int h) {
    const size_t t = blockIdx.y;
    const int d = int(blockIdx.x * 64 + threadIdx.x) * 4;
    if (d >= h) return;
    F4 a[HC], g[HC], v = {};
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        a[s] = load4<ODD>(xn + (t * HC + s) * h + d, h - d);
        g[s] = load4<ODD>(gates + (t * HC + s) * h + d, h - d);
    }
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int q = 0; q < 4; ++q) v.v[q] = fmaf(a[s].v[q], sigmoid(g[s].v[q]), v.v[q]);
#pragma unroll
    for (int q = 0; q < 4; ++q) v.v[q] *= 1.f / float(HC);
    store4<ODD>(x + t * h + d, v, h - d);
}

template <int HC, bool ODD>
__global__ void __launch_bounds__(64) k_post(float* __restrict__ streams, const float* __restrict__ y, const float* __restrict__ post,
                                             int h) {
    const size_t t = blockIdx.y;
    const int d = int(blockIdx.x * 64 + threadIdx.x) * 4;
    if (d >= h) return;
    streams += t * HC * h + d;
    const F4 u = load4<ODD>(y + t * h + d, h - d);
    F4 x[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) x[s] = load4<ODD>(streams + size_t(s) * h, h - d);
#pragma unroll
    for (int s = 0; s < HC; ++s) store4<ODD>(streams + size_t(s) * h, add(x[s], post[t * HC + s], u), h - d);
}

// ---- launches

bool bad(int m, int hc, int h) {
    if (m >= 1 && m <= (1 << 22) && hc >= 1 && hc <= MAX_HC && h >= 1 && h <= MAX_H) return false;
    g_err = "outside the limits: m " + std::to_string(m) + ", hc " + std::to_string(hc) + ", h " + std::to_string(h);
    return true;
}
int launched() {
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (g_err = hipGetErrorString(e), 1);
}

template <int I>
using Int = std::integral_constant<int, I>;

template <int HC = 1, class F>
void with_streams(int hc, F&& f) {
    if constexpr (HC <= MAX_HC) {
        if (hc == HC) f(Int<HC>());
        else with_streams<HC + 1>(hc, f);
    }
}
// f(Int<hc>, Int<V>, Int<ODD>, waves) for a kernel that takes a token in a group of `waves` waves. Measured: large groups that
// keep 8 columns a thread are the fastest, and where those do not reach, reading twice is faster than keeping more.
template <class F>
int with_shape(int hc, int h, F&& f) {
    with_streams(hc, [&](auto n) {
        if (h % 4 == 0 && h <= 8 * MAX_GROUP) f(n, Int<2>(), Int<0>(), (h + 255) / 256);
        else if (h % 4 == 0) f(n, Int<0>(), Int<0>(), MAX_WAVES);
        else f(n, Int<0>(), Int<1>(), MAX_WAVES);
    });
    return launched();
}

}  // namespace

extern "C" {

const char* hyper_connections_rocm_error() { return g_err.c_str(); }

int hyper_connections_rocm_pre(const float* streams, const float* W, const float* scale, const float* base, const float* norm,
                               int m, int hc, int h, float mix_eps, float rms_eps, float gate_eps, float magnitude, float* x,
                               float* post, hipStream_t stream) {
    if (bad(m, hc, h)) return 1;
    const Pre a = {streams, W, scale, base, norm, x, post, h, mix_eps, rms_eps, gate_eps, magnitude};
    return with_shape(hc, h, [&](auto n, auto v, auto odd, int waves) { k_pre<n, v, odd != 0><<<m, waves * 32, 0, stream>>>(a); });
}

int hyper_connections_rocm_norm_post(float* streams, const float* y, const float* post, const float* norm, int m, int hc, int h,
                                     float rms_eps, hipStream_t stream) {
    if (bad(m, hc, h)) return 1;
    const dim3 grid((h + SPAN - 1) / SPAN, m);
    with_streams(hc, [&](auto n) {
        if (h % 4) k_norm_post<n, true><<<grid, SLICE, 0, stream>>>(streams, y, post, norm, h, rms_eps);
        else k_norm_post<n, false><<<grid, SLICE, 0, stream>>>(streams, y, post, norm, h, rms_eps);
    });
    return launched();
}

int hyper_connections_rocm_norm_inject(float* streams, const float* y, const float* post, const float* norms, const float* inject,
                                       int m, int hc, int h, float rms_eps, void* xn, int xn_bf16, float* next_post,
                                       hipStream_t stream) {
    if (bad(m, hc, h)) return 1;
    return with_shape(hc, h, [&](auto n, auto v, auto odd, int waves) {
        if (y) k_norm<n, v, odd != 0, true><<<m, waves * 32, 0, stream>>>(streams, y, post, norms, inject, xn, xn_bf16 != 0, next_post, h, rms_eps);
        else k_norm<n, v, odd != 0, false><<<m, waves * 32, 0, stream>>>(streams, y, post, norms, inject, xn, xn_bf16 != 0, next_post, h, rms_eps);
    });
}

int hyper_connections_rocm_mix(const void* xn, const void* gates, int bf16, int m, int hc, int h, float* x, hipStream_t stream) {
    if (bad(m, hc, h)) return 1;
    const dim3 grid((h + 255) / 256, m);
    with_streams(hc, [&](auto n) {
        const auto go = [&](auto odd, auto* a) {
            using T = std::remove_pointer_t<decltype(a)>;
            k_mix<n, odd != 0, T><<<grid, 64, 0, stream>>>(static_cast<const T*>(xn), static_cast<const T*>(gates), x, h);
        };
        const auto type = [&](auto odd) {
            if (bf16) go(odd, static_cast<unsigned short*>(nullptr));
            else go(odd, static_cast<float*>(nullptr));
        };
        if (h % 4) type(Int<1>());
        else type(Int<0>());
    });
    return launched();
}

int hyper_connections_rocm_post(float* streams, const float* y, const float* post, int m, int hc, int h, hipStream_t stream) {
    if (bad(m, hc, h)) return 1;
    const dim3 grid((h + 255) / 256, m);
    with_streams(hc, [&](auto n) {
        if (h % 4) k_post<n, true><<<grid, 64, 0, stream>>>(streams, y, post, h);
        else k_post<n, false><<<grid, 64, 0, stream>>>(streams, y, post, h);
    });
    return launched();
}
}
