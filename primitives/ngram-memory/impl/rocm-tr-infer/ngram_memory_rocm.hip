// The n-gram memory on ROCm. Formulas and shapes: ../../SPEC.md; interface: ngram_memory_rocm.h.
//
// k_gate: a group takes one stream of one token and goes over its row once. A thread asks for all of its columns at once and keeps them
// in registers while the group adds up the four sums that the gate and the norms need, and then writes. For one token that is all of
// inject_conv, too: the filter then sees nothing but the history and the token itself.
//
// For more tokens it leaves two numbers a stream, the gate and the gate over the size of the gated value: what the filter sees of a
// token is that token's value times the second. k_filter has 4 channels of one token to a thread, and k_history then moves the history
// on. Threads with the inputs of several tokens, as in short-convolution, would need so many registers that few run at a time.
#include "ngram_memory_rocm.h"

#include <climits>
#include <cstdint>
#include <string>
#include <type_traits>

namespace {

constexpr int MAX_GROUP = 1024, MAX_WAVES = MAX_GROUP / 32;
enum Kind { PLAIN, NORMED, GATES, ONE };

struct Args {
    float* streams;
    const float *key, *value;
    const unsigned char* live;
    int m, hc, h;
    NgramMemoryRocmGate gate;
    NgramMemoryRocmNormed normed;
    NgramMemoryRocmConv conv;
    float2* scales;  // [m][hc]
};

struct F4 {
    float v[4];
};
#define FOUR(k) _Pragma("unroll") for (int k = 0; k < 4; ++k)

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
// The K weights of each of 4 channels, by tap.
template <int K, bool ODD>
__device__ __forceinline__ void taps4(const float* p, int left, F4 (&w)[K]) {
    struct Taps {
        float v[K];
    };
    FOUR(k) {
        const Taps one = reinterpret_cast<const Taps*>(p)[ODD ? min(k, left - 1) : k];
#pragma unroll
        for (int i = 0; i < K; ++i) w[i].v[k] = one.v[i];
    }
}

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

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
// The sums of each v[i] over the group; every thread gets them. The shared memory is used only once in a kernel.
template <int N>
__device__ __forceinline__ void group_sums(float (&v)[N]) {
    __shared__ float by_wave[N][MAX_WAVES];
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = wave_sum(v[i]);
        if (blockDim.x > 32 && lane == 0) by_wave[i][wave] = v[i];
    }
    if (blockDim.x == 32) return;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = wave_sum(lane < int(blockDim.x) / 32 ? by_wave[i][lane] : 0.f);
}

// 4 channels of the filter for one token, whose columns nobody else reads: the sum, and the history moved on. `seen`: the token's own row.
template <int K, int DILATION>
struct Past {
    static constexpr int ROWS = (K - 1) * DILATION;
    F4 w[K], rows[ROWS];
    template <bool ODD>
    __device__ __forceinline__ void load(const Args& a, int s, int c, int left) {
        const size_t wide = size_t(a.hc) * a.h, at = size_t(s) * a.h + c;
        taps4<K, ODD>(a.conv.weight + at * K, left, w);
#pragma unroll
        for (int t = 0; t < ROWS; ++t) rows[t] = load4<ODD>(a.conv.history + t * wide + at, left);
    }
    template <bool ODD>
    __device__ __forceinline__ F4 filter(const Args& a, int s, int c, int left, const F4& seen) const {
        const size_t wide = size_t(a.hc) * a.h, at = size_t(s) * a.h + c;
        F4 sum;
        FOUR(k) {
            sum.v[k] = w[K - 1].v[k] * seen.v[k];
#pragma unroll
            for (int i = 0; i < K - 1; ++i) sum.v[k] = fmaf(w[i].v[k], rows[i * DILATION].v[k], sum.v[k]);
        }
#pragma unroll
        for (int t = 0; t < ROWS; ++t) store4<ODD>(a.conv.history + t * wide + at, t + 1 < ROWS ? rows[t + 1] : seen, left);
        return sum;
    }
};
template <>
struct Past<0, 0> {  // any kernel and dilation
    template <bool ODD>
    __device__ __forceinline__ void load(const Args&, int, int, int) {}
    template <bool ODD>
    __device__ __forceinline__ F4 filter(const Args& a, int s, int c, int left, const F4& seen) const {
        const int kernel = a.conv.kernel, past = (kernel - 1) * a.conv.dilation;
        const size_t wide = size_t(a.hc) * a.h, at = size_t(s) * a.h + c;
        const float* weight = a.conv.weight + at * kernel;
        float* history = a.conv.history + at;
        const auto tap = [&](int i, int k) { return weight[(ODD ? min(k, left - 1) : k) * kernel + i]; };
        F4 sum;
        FOUR(k) sum.v[k] = tap(kernel - 1, k) * seen.v[k];
        for (int i = 0; i < kernel - 1; ++i) {
            const F4 row = load4<ODD>(history + size_t(i) * a.conv.dilation * wide, left);
            FOUR(k) sum.v[k] = fmaf(tap(i, k), row.v[k], sum.v[k]);
        }
        for (int t = 0; t < past; ++t) store4<ODD>(history + t * wide, t + 1 < past ? load4<ODD>(history + (t + 1) * wide, left) : seen, left);
        return sum;
    }
};

// Grid (hc, m). V > 0: the float4 of a row that a thread has. V = 0: any number of them, and it reads them twice. K, DILATION: of the
// filter, for ONE; 0 for any.
template <int V, Kind KIND, bool ODD, int K = 0, int DILATION = 0>
__global__ void __launch_bounds__(MAX_GROUP) k_gate(const Args a) {
    const int s = blockIdx.x, token = blockIdx.y, h = a.h, id = int(threadIdx.x) * 4, span = int(blockDim.x) * 4;
    if (a.live && !a.live[token]) return;
    const size_t own = size_t(s) * h, at = (size_t(token) * a.hc + s) * h;
    float* streams = a.streams + at;
    const float *key = a.key + at, *value = a.value + size_t(token) * h;

    struct Columns {
        F4 x, v, k, w, gain, offset;
        Past<K, DILATION> past;
    };
    float sum[4] = {0.f, 0.f, 0.f, 0.f};  // x * x, k * k, x * k * w, v * v
    const auto load = [&](Columns& f, int d) {
        const int left = h - d;
        f.x = load4<ODD>(streams + d, left), f.v = load4<ODD>(value + d, left), f.k = load4<ODD>(key + d, left);
        f.w = load4<ODD>(a.gate.key_norm + own + d, left);
        const F4 q = load4<ODD>(a.gate.query_norm + own + d, left);
        F4 kb, vb;
        if (KIND == NORMED) {
            kb = load4<ODD>(a.normed.key_bias + own + d, left), vb = load4<ODD>(a.normed.value_bias + d, left);
            f.gain = load4<ODD>(a.normed.value_gain + d, left), f.offset = load4<ODD>(a.normed.offset + own + d, left);
        }
        if (KIND == ONE) {
            f.past.template load<ODD>(a, s, d, left);
            f.gain = load4<ODD>(a.conv.norm + own + d, left);
        }
        FOUR(k) {
            f.w.v[k] *= q.v[k];
            if (KIND == NORMED) f.k.v[k] += kb.v[k], f.v.v[k] += vb.v[k];
        }
    };
    const auto add = [&](const Columns& f) {
        FOUR(k) {
            sum[0] = fmaf(f.x.v[k], f.x.v[k], sum[0]);
            sum[1] = fmaf(f.k.v[k], f.k.v[k], sum[1]);
            sum[2] = fmaf(f.x.v[k] * f.w.v[k], f.k.v[k], sum[2]);
            if (KIND != PLAIN) sum[3] = fmaf(f.v.v[k], f.v.v[k], sum[3]);
        }
    };
    Columns mine[V ? V : 1];
    if constexpr (V > 0) {
#pragma unroll
        for (int i = 0; i < V; ++i) load(mine[i], id + i * span < h ? id + i * span : 0);  // a thread without columns loads others: a branch would wait
#pragma unroll
        for (int i = 0; i < V; ++i)
            if (id + i * span < h) add(mine[i]);
    } else {
        for (int d = id; d < h; d += span) {
            load(mine[0], d);
            add(mine[0]);
        }
    }
    if constexpr (KIND == PLAIN) {
        float three[3] = {sum[0], sum[1], sum[2]};
        group_sums(three);
        sum[0] = three[0], sum[1] = three[1], sum[2] = three[2];
    } else {
        group_sums(sum);
    }

    const float width = float(h), eps = a.gate.eps;
    const float match = sum[2] / sqrtf(sum[0] / width + eps) / sqrtf(sum[1] / width + eps) / sqrtf(width);
    const float root = sqrtf(fmaxf(fabsf(match), 1e-6f));
    const float gate = sigmoid(match > 0.f ? root : match < 0.f ? -root : a.gate.zero_sign ? root : 0.f);
    float by = 1.f;
    if (KIND == NORMED) by = 1.f / sqrtf(sum[3] / width + eps);
    if (KIND == GATES || KIND == ONE) by = gate / sqrtf(gate * gate * (sum[3] / width) + eps);
    if (KIND == GATES) {
        if (threadIdx.x == 0) a.scales[size_t(token) * a.hc + s] = make_float2(gate, by);
        return;
    }
    const auto write = [&](const Columns& f, int d) {
        F4 r;
        if (KIND == ONE) {
            F4 seen;
            FOUR(k) seen.v[k] = by * f.v.v[k] * f.gain.v[k];
            r = f.past.template filter<ODD>(a, s, d, h - d, seen);
        }
        FOUR(k) {
            if (KIND == PLAIN) r.v[k] = fmaf(gate, f.v.v[k], f.x.v[k]);
            else if (KIND == NORMED) r.v[k] = fmaf(by * f.v.v[k] * f.gain.v[k], gate + f.offset.v[k], f.x.v[k]);
            else r.v[k] = f.x.v[k] + fmaf(gate, f.v.v[k], r.v[k] * sigmoid(r.v[k]));
        }
        store4<ODD>(streams + d, r, h - d);
    };
    if constexpr (V > 0) {
#pragma unroll
        for (int i = 0; i < V; ++i)
            if (id + i * span < h) write(mine[i], id + i * span);
    } else {
        for (int d = id; d < h; d += span) {
            load(mine[0], d);
            write(mine[0], d);
        }
    }
}

constexpr int TILE = 64;  // threads of a group of the filter

// Grid (h / (4 TILE), hc, m). K, DILATION: 0 for any.
template <int K, int DILATION, bool ODD>
__global__ void __launch_bounds__(TILE) k_filter(const Args a) {
    const int c = int(blockIdx.x * TILE + threadIdx.x) * 4, s = blockIdx.y, token = blockIdx.z, h = a.h, left = h - c;
    if (left <= 0) return;
    const int kernel = K ? K : a.conv.kernel, dilation = K ? DILATION : a.conv.dilation, past = (kernel - 1) * dilation;
    const size_t at = size_t(s) * h + c, wide = size_t(a.hc) * h;
    const F4 norm = load4<ODD>(a.conv.norm + at, left), v = load4<ODD>(a.value + size_t(token) * h + c, left);
    float* streams = a.streams + size_t(token) * wide + at;
    F4 r = load4<ODD>(streams, left), sum = {};
    const auto seen = [&](int i, float& by) {  // what tap i is multiplied with is `by` times this
        const int from = token - (kernel - 1 - i) * dilation;
        by = from < 0 ? 1.f : a.scales[size_t(from) * a.hc + s].y;
        F4 row = load4<ODD>(from < 0 ? a.conv.history + size_t(past + from) * wide + at : a.value + size_t(from) * h + c, left);
        return row;
    };
    const auto add = [&](int i, const F4& w, F4 row, float by) {
        const bool old = token < (kernel - 1 - i) * dilation;
        FOUR(k) sum.v[k] = fmaf(w.v[k], old ? row.v[k] : by * row.v[k] * norm.v[k], sum.v[k]);
    };
    if constexpr (K > 0) {  // all loads before the first wait
        F4 w[K], rows[K];
        float by[K];
        taps4<K, ODD>(a.conv.weight + at * K, left, w);
#pragma unroll
        for (int i = 0; i < K; ++i) rows[i] = seen(i, by[i]);
#pragma unroll
        for (int i = 0; i < K; ++i) add(i, w[i], rows[i], by[i]);
    } else {
        for (int i = 0; i < kernel; ++i) {
            F4 w;
            FOUR(k) w.v[k] = a.conv.weight[(at + (ODD ? min(k, left - 1) : k)) * kernel + i];
            float by;
            const F4 row = seen(i, by);
            add(i, w, row, by);
        }
    }
    const float gate = a.scales[size_t(token) * a.hc + s].x;
    FOUR(k) r.v[k] += fmaf(gate, v.v[k], sum.v[k] * sigmoid(sum.v[k]));
    store4<ODD>(streams, r, left);
}
// Its history. Grid (h / (4 TILE), hc). Oldest row first: a row is read before it is replaced.
template <bool ODD>
__global__ void __launch_bounds__(TILE) k_history(const Args a) {
    const int c = int(blockIdx.x * TILE + threadIdx.x) * 4, s = blockIdx.y, h = a.h, left = h - c;
    if (left <= 0) return;
    const int past = (a.conv.kernel - 1) * a.conv.dilation;
    const size_t at = size_t(s) * h + c, wide = size_t(a.hc) * h;
    const F4 norm = load4<ODD>(a.conv.norm + at, left);
    for (int t = 0; t < past; ++t) {
        const int from = t + a.m - past;  // the token whose row this becomes
        F4 row = load4<ODD>(from < 0 ? a.conv.history + size_t(t + a.m) * wide + at : a.value + size_t(from) * h + c, left);
        if (from >= 0) {
            const float by = a.scales[size_t(from) * a.hc + s].y;
            FOUR(k) row.v[k] = by * row.v[k] * norm.v[k];
        }
        store4<ODD>(a.conv.history + t * wide + at, row, left);
    }
}

thread_local std::string g_err;
int fail(const char* what) {
    g_err = std::string("n-gram memory: ") + what;
    return 1;
}
int launched() {
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : fail(hipGetErrorString(e));
}

// Groups of up to MAX_GROUP threads with 1 (ONE) or 2 float4 each if that is enough for a row, else rows are read twice.
template <Kind KIND, int K = 0, int DILATION = 0>
int gates(const Args& a, hipStream_t stream) {
    // With all rows of the history in registers a group may have more than the GPU grants it: on a Radeon 8060S one of 960 threads with 159
    // vector registers does not start, although the compiler allows it.
    if constexpr (KIND == ONE && K > 0) {
        if (a.h % 4 || a.h > 4 * MAX_GROUP) return gates<ONE>(a, stream);
    }
    const auto go = [&](auto v, auto odd) {
        constexpr int own = 128 * (v ? int(v) : 1);  // columns of a wave
        const int waves = (a.h + own - 1) / own;
        k_gate<v, KIND, odd, K, DILATION><<<dim3(a.hc, a.m), (waves < MAX_WAVES ? waves : MAX_WAVES) * 32, 0, stream>>>(a);
    };
    const std::false_type even;
    if (a.h % 4) go(std::integral_constant<int, 0>(), std::true_type());
    else if (KIND == ONE && a.h <= 4 * MAX_GROUP) go(std::integral_constant<int, 1>(), even);
    else if (a.h <= 8 * MAX_GROUP) go(std::integral_constant<int, 2>(), even);
    else go(std::integral_constant<int, 0>(), even);
    return launched();
}

template <bool ODD>
void filter(const Args& a, bool usual, hipStream_t stream) {
    const int tiles = (a.h + 4 * TILE - 1) / (4 * TILE);
    const dim3 grid(tiles, a.hc, a.m);
    if (usual) k_filter<4, 3, ODD><<<grid, TILE, 0, stream>>>(a);
    else k_filter<0, 0, ODD><<<grid, TILE, 0, stream>>>(a);
    k_history<ODD><<<dim3(tiles, a.hc), TILE, 0, stream>>>(a);
}

const char* wrong(int m, int hc, int h) { return m < 1 || hc < 1 || h < 1 ? "m, hc and h must be at least 1" : nullptr; }

}  // namespace

extern "C" {

const char* ngram_memory_rocm_error() { return g_err.c_str(); }

int ngram_memory_rocm_inject(float* streams, const float* key, const float* value, const unsigned char* live, int m, int hc, int h,
                             const NgramMemoryRocmGate* gate, hipStream_t stream) {
    if (const char* what = wrong(m, hc, h)) return fail(what);
    return gates<PLAIN>({streams, key, value, live, m, hc, h, *gate, {}, {}, nullptr}, stream);
}

int ngram_memory_rocm_inject_norm(float* streams, const float* key, const float* value, const unsigned char* live, int m, int hc, int h,
                                  const NgramMemoryRocmGate* gate, const NgramMemoryRocmNormed* normed, hipStream_t stream) {
    if (const char* what = wrong(m, hc, h)) return fail(what);
    return gates<NORMED>({streams, key, value, live, m, hc, h, *gate, *normed, {}, nullptr}, stream);
}

int ngram_memory_rocm_inject_conv(float* streams, const float* key, const float* value, int m, int hc, int h, const NgramMemoryRocmGate* gate,
                                  const NgramMemoryRocmConv* conv, float* scratch, hipStream_t stream) {
    if (const char* what = wrong(m, hc, h)) return fail(what);
    if (conv->kernel < 2 || conv->dilation < 1) return fail("a kernel of at least 2 and a dilation of at least 1");
    if ((int64_t(conv->kernel) - 1) * conv->dilation > INT32_MAX / 2) return fail("too long a history");
    const Args a = {streams, key, value, nullptr, m, hc, h, *gate, {}, *conv, reinterpret_cast<float2*>(scratch)};
    const bool usual = conv->kernel == 4 && conv->dilation == 3;
    if (m == 1) return usual ? gates<ONE, 4, 3>(a, stream) : gates<ONE>(a, stream);
    if (!scratch || reinterpret_cast<uintptr_t>(scratch) % 8) return fail("the scratch must start at a multiple of 8 bytes");
    if (gates<GATES>(a, stream)) return 1;
    if (h % 4) filter<true>(a, usual, stream);
    else filter<false>(a, usual, stream);
    return launched();
}
}
