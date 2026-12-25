// The wide residual on ROCm. Formulas and shapes: ../../SPEC.md; interface: wide_residual_rocm.h.
//
// What takes the time is memory. One group takes a token, and a thread owns the same few columns of all its streams: it loads them
// once, writes them back with the new output in them, and keeps only their sums for the reads, in registers, until the group has
// the sum of the squares.
//
// The weights do not depend on the token. There are at most 32 of them: each lane of a wave computes one sigmoid, and all lanes read them
// from there as scalars.
#include "wide_residual_rocm.h"

#include <string>
#include <type_traits>

namespace {

constexpr int MAX_HC = 8, MAX_GROUP = 512, MAX_WAVES = MAX_GROUP / 32;

struct Args {
    float* streams;
    const int* rows;
    const float *y, *y2, *write, *retain;
    WideResidualRocmRead reads[2];
    int h;
    float max_forget, eps;
};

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
// a x + b y
__device__ __forceinline__ F4 mix(float a, const F4& x, float b, const F4& y) {
    F4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.v[i] = fmaf(a, x.v[i], b * y.v[i]);
    return r;
}
__device__ __forceinline__ F4 add(const F4& a, const F4& b) { return {a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}; }
// s + a x
__device__ __forceinline__ F4 add(const F4& s, float a, const F4& x) {
    F4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.v[i] = fmaf(a, x.v[i], s.v[i]);
    return r;
}
__device__ __forceinline__ float squares(const F4& a, float s) {
#pragma unroll
    for (float v : a.v) s = fmaf(v, v, s);
    return s;
}

__device__ __forceinline__ float sigmoid(float z) { return 1.f / (1.f + expf(-z)); }

// The value of a lane, in a scalar register.
__device__ __forceinline__ float from_lane(float x, int lane) { return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), lane)); }

// Lane 8 g + s has the weight of stream s in group g: 0 and 1 of the reads, 2 of the write, 3 of what a stream keeps.
template <int HC, bool WRITE, int READS>
struct Weights {
    float read[2][HC], take[HC], keep[HC];

    __device__ __forceinline__ explicit Weights(const Args& a) {
        const int lane = threadIdx.x % 32, g = lane / 8, s = lane % 8;
        const float* from = g == 2 ? a.write : g == 3 ? a.retain : a.reads[g == 1 && READS == 2].weights;
        const bool there = s < HC && (g < 2 ? g < READS : WRITE);
        float z = there ? from[s] : 0.f;
        z = sigmoid(g == 3 ? -z : z);
        z = g == 2 ? 2.f * z : g == 3 ? fmaf(-a.max_forget, z, 1.f) : z;
#pragma unroll
        for (int i = 0; i < HC; ++i) {
#pragma unroll
            for (int r = 0; r < READS; ++r) read[r][i] = from_lane(z, 8 * r + i);
            if (WRITE) take[i] = from_lane(z, 16 + i), keep[i] = from_lane(z, 24 + i);
        }
    }
};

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

// Four columns of a token to a thread, in groups of 64.
template <int HC, bool ODD>
__global__ void __launch_bounds__(64) k_write(Args a) {
    const int h = a.h, d = int(blockIdx.x * 64 + threadIdx.x) * 4, at = d < h ? d : 0, left = h - at;
    const size_t t = blockIdx.y;
    float* streams = a.streams + t * HC * h + at;
    F4 v[HC], y = load4<ODD>(a.y + t * h + at, left);
#pragma unroll
    for (int s = 0; s < HC; ++s) v[s] = load4<ODD>(streams + size_t(s) * h, left);
    if (a.y2) y = add(y, load4<ODD>(a.y2 + t * h + at, left));
    const Weights<HC, true, 0> w(a);
    if (d >= h) return;
#pragma unroll
    for (int s = 0; s < HC; ++s) store4<ODD>(streams + size_t(s) * h, mix(w.keep[s], v[s], w.take[s], y), left);
}

// A group a token. V > 0: the float4 of a row that a thread owns, whose sums stay in registers. V = 0: any number of them, and the sums
// wait in x.
template <int HC, int V, bool ODD, bool WRITE, int READS>
__global__ void __launch_bounds__(MAX_GROUP) k_wide(Args a) {
    __shared__ float by_wave[MAX_WAVES][READS];
    const int h = a.h, id = int(threadIdx.x), span = int(blockDim.x) * 4;
    const size_t t = blockIdx.x, token = a.rows ? a.rows[t] : t;
    float* streams = a.streams + token * HC * h;
    const float* y = a.y + t * h;
    const float* y2 = a.y2 + t * h;
    const bool two = a.y2 != nullptr;

    struct Columns {
        F4 v[HC], y;
    };
    const auto load = [&](int at) {
        Columns c;
#pragma unroll
        for (int s = 0; s < HC; ++s) c.v[s] = load4<ODD>(streams + size_t(s) * h + at, h - at);
        if (WRITE) {
            c.y = load4<ODD>(y + at, h - at);
            if (two) c.y = add(c.y, load4<ODD>(y2 + at, h - at));
        }
        return c;
    };
    // The first loads are on their way while the weights are computed.
    Columns first = load(id * 4 < h ? id * 4 : 0);
    const Weights<HC, WRITE, READS> w(a);
    float sum[READS] = {};
    const auto columns = [&](Columns& c, int d, F4 (&z)[READS]) {
#pragma unroll
        for (F4& f : z) f = {};
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            if (WRITE) {
                c.v[s] = mix(w.keep[s], c.v[s], w.take[s], c.y);
                store4<ODD>(streams + size_t(s) * h + d, c.v[s], h - d);
            }
#pragma unroll
            for (int r = 0; r < READS; ++r) z[r] = add(z[r], w.read[r][s], c.v[s]);
        }
#pragma unroll
        for (int r = 0; r < READS; ++r) sum[r] = squares(z[r], sum[r]);
    };

    F4 kept[V ? V : 1][READS];
    if constexpr (V > 0) {
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = i * span + id * 4;
            if (d >= h) continue;
            if (i) first = load(d);
            columns(first, d, kept[i]);
        }
    } else {
        for (int d = id * 4; d < h; d += span) {
            if (d >= span) first = load(d);
            columns(first, d, kept[0]);
#pragma unroll
            for (int r = 0; r < READS; ++r) store4<ODD>(a.reads[r].x + t * h + d, kept[0][r], h - d);
        }
    }
#pragma unroll
    for (int r = 0; r < READS; ++r) {
        sum[r] = wave_sum(sum[r]);
        if (id % 32 == 0) by_wave[id / 32][r] = sum[r];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < READS; ++r) {
        float all = 0.f;
        for (int i = 0; i < int(blockDim.x) / 32; ++i) all += by_wave[i][r];
        const float by = 1.f / sqrtf(all / float(h) + a.eps);
        float* x = a.reads[r].x + t * h;
        const auto finish = [&](int d, F4 z) {
            const F4 n = load4<ODD>(a.reads[r].norm + d, h - d);
#pragma unroll
            for (int i = 0; i < 4; ++i) z.v[i] = z.v[i] * by * n.v[i];
            store4<ODD>(x + d, z, h - d);
        };
        if constexpr (V > 0) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const int d = i * span + id * 4;
                if (d < h) finish(d, kept[i][r]);
            }
        } else {
            for (int d = id * 4; d < h; d += span) finish(d, load4<ODD>(x + d, h - d));
        }
    }
}

thread_local std::string g_err;
int fail(const char* what) {
    g_err = std::string("wide residual: ") + what;
    return 1;
}
int launched() {
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : fail(hipGetErrorString(e));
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

constexpr int FEW = 2, MANY = 3;  // values of V, measured on a Radeon 8060S
template <bool WRITE, int READS>
int launch(const Args& a, int m, int hc, hipStream_t stream) {
    const int h = a.h;
    with_streams(hc, [&](auto n) {
        const auto go = [&](auto v, auto odd) {
            constexpr int own = 128 * (v ? int(v) : 1);  // columns of a wave
            const int waves = v == 0 ? MAX_WAVES : (h + own - 1) / own;
            k_wide<n, v, odd != 0, WRITE, READS><<<m, waves * 32, 0, stream>>>(a);
        };
        const int most = 4 * MAX_GROUP;
        if (h % 4) go(Int<0>(), Int<1>());
        else if (h <= FEW * most && m < 64) go(Int<FEW>(), Int<0>());
        else if (h <= MANY * most) go(Int<MANY>(), Int<0>());
        else go(Int<0>(), Int<0>());
    });
    return launched();
}

const char* wrong(int m, int hc, int h, int n_reads) {
    if (m < 1 || h < 1) return "m and h must be at least 1";
    if (hc < 1 || hc > MAX_HC) return "1 to 8 streams";
    return n_reads > 2 ? "at most 2 reads" : nullptr;
}

}  // namespace

extern "C" {

const char* wide_residual_rocm_error() { return g_err.c_str(); }

int wide_residual_rocm_read(const float* streams, const int* rows, int m, int hc, int h, const WideResidualRocmRead* reads,
                            int n_reads, float eps, hipStream_t stream) {
    if (const char* what = wrong(m, hc, h, n_reads)) return fail(what);
    if (n_reads < 1) return fail("at least 1 read");
    Args a = {const_cast<float*>(streams), rows, nullptr, nullptr, nullptr, nullptr, {}, h, 0.f, eps};
    for (int r = 0; r < n_reads; ++r) a.reads[r] = reads[r];
    return n_reads == 1 ? launch<false, 1>(a, m, hc, stream) : launch<false, 2>(a, m, hc, stream);
}

int wide_residual_rocm_write_read(float* streams, const float* y, const float* y2, const float* write, const float* retain,
                                  float max_forget, int m, int hc, int h, const WideResidualRocmRead* reads, int n_reads,
                                  float eps, hipStream_t stream) {
    if (const char* what = wrong(m, hc, h, n_reads)) return fail(what);
    if (n_reads < 0) return fail("the number of reads is negative");
    Args a = {streams, nullptr, y, y2, write, retain, {}, h, max_forget, eps};
    for (int r = 0; r < n_reads; ++r) a.reads[r] = reads[r];
    if (n_reads == 1) return launch<true, 1>(a, m, hc, stream);
    if (n_reads == 2) return launch<true, 2>(a, m, hc, stream);
    const dim3 grid((h + 255) / 256, m);
    with_streams(hc, [&](auto n) {
        if (h % 4) k_write<n, true><<<grid, 64, 0, stream>>>(a);
        else k_write<n, false><<<grid, 64, 0, stream>>>(a);
    });
    return launched();
}
}
