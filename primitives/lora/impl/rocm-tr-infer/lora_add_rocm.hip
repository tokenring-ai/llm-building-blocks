// See lora_add_rocm.h. t = scale * (a x), then y = y0 + b t, all in float32: beside the matrix that the adapter belongs to, both products are
// small, and most of their time is waiting for memory. So many loads are on their way together, and nothing is staged that would
// take a round of its own.
//
// - `a_rows`: 4 rows of a by up to 4 tokens a block, which shares out the columns.
// - `b_rows`: 256 rows of b by up to 8 tokens a block, a row a thread, with t in shared memory (LDS).
#include "lora_add_rocm.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

enum { F32 = 0, F16 = 1, BF16 = 30 };

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));

constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- Waves ----

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O, class T>
__device__ __forceinline__ T across(T x) {
    static_assert(sizeof(T) == 4, "one register");
    const unsigned u = __builtin_bit_cast(unsigned, x);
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
    return __builtin_bit_cast(T, r);
}

template <class T, class F>
__device__ __forceinline__ T over_lanes(T x, F op) {
    x = op(x, across<1>(x)), x = op(x, across<2>(x)), x = op(x, across<4>(x)), x = op(x, across<8>(x));
    return op(x, across<16>(x));
}
struct Add {
    template <class T>
    __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};
// Waits for the block's other waves and for what they wrote to the LDS. __syncthreads() would also throw away the first-level
// cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ---- The adapter's numbers ----

__device__ __forceinline__ uint4 load16(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ float half_at(uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); }

template <int N>
constexpr size_t SIZE = N == F32 ? 4 : 2;  // bytes

template <int N>
__device__ __forceinline__ float number(const uint8_t* p) {
    if (N == F32) return *reinterpret_cast<const float*>(p);
    const uint32_t v = *reinterpret_cast<const uint16_t*>(p);
    return N == F16 ? half_at(v) : __uint_as_float(v << 16);
}
// Two float16 or bfloat16 of a word.
template <int N>
__device__ __forceinline__ float2 pair(uint32_t v) {
    if (N == BF16) return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
    const Half2 h = __builtin_bit_cast(Half2, v);
    return make_float2(float(h[0]), float(h[1]));
}
// Eight of them, as loaded from a multiple of 16 bytes.
template <int N>
struct Eight {
    uint4 v[N == F32 ? 2 : 1];
};
template <int N>
__device__ __forceinline__ void load8(Eight<N>& to, const uint8_t* p) {
    to.v[0] = load16(p);
    if constexpr (N == F32) {
        to.v[1] = load16(p + 16);
    }
}
template <int N>
__device__ __forceinline__ float dot8(const Eight<N>& a, float4 v, float4 w, float s) {
    float2 p[4];
    if constexpr (N == F32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) p[2 * i] = make_float2(__uint_as_float(a.v[i].x), __uint_as_float(a.v[i].y)), p[2 * i + 1] = make_float2(__uint_as_float(a.v[i].z), __uint_as_float(a.v[i].w));
    } else {
        p[0] = pair<N>(a.v[0].x), p[1] = pair<N>(a.v[0].y), p[2] = pair<N>(a.v[0].z), p[3] = pair<N>(a.v[0].w);
    }
    s = fmaf(p[0].x, v.x, s), s = fmaf(p[0].y, v.y, s), s = fmaf(p[1].x, v.z, s), s = fmaf(p[1].y, v.w, s);
    return s = fmaf(p[2].x, w.x, s), s = fmaf(p[2].y, w.y, s), s = fmaf(p[3].x, w.z, s), fmaf(p[3].y, w.w, s);
}
// Four of a row of B, from element j on; zero from r on. If r is a multiple of 4, in one load.
template <int N>
__device__ __forceinline__ float4 load4(const uint8_t* row, int j, int r) {
    const uint8_t* p = row + j * SIZE<N>;
    if (r % 4 == 0) {
        if constexpr (N == F32) {
            return *reinterpret_cast<const float4*>(p);
        } else {
            const uint2 v = *reinterpret_cast<const uint2*>(p);
            const float2 a = pair<N>(v.x), b = pair<N>(v.y);
            return make_float4(a.x, a.y, b.x, b.y);
        }
    }
    return make_float4(number<N>(p), j + 1 < r ? number<N>(p + SIZE<N>) : 0.f, j + 2 < r ? number<N>(p + 2 * SIZE<N>) : 0.f,
                       j + 3 < r ? number<N>(p + 3 * SIZE<N>) : 0.f);
}

__host__ __device__ constexpr int pitch_of(int r) { return (r + 3) & ~3; }  // of a t in memory, filled up with zeros

// ---- t = scale * (a x) ----

constexpr int F_ROWS = 4, F_WAVES = 8;
constexpr int A_BATCH = 2048;  // numbers of t from which `a_rows` takes 4 tokens a block

// Grid (r / 4, m / M), rounded up. A wave takes every 8th group of 256 columns.
template <int N, int M>
__global__ void __launch_bounds__(F_WAVES * 32) a_rows(const uint8_t* __restrict__ a, const float* __restrict__ scale, int r, int k,
                                                       const float* __restrict__ x, int m, float* __restrict__ t) {
    __shared__ float part[F_WAVES][M][F_ROWS];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, j = blockIdx.x * F_ROWS, s0 = blockIdx.y * M, tokens = min(M, m - s0);
    x += size_t(s0) * k;
    a += size_t(j) * k * SIZE<N>;
    float sum[M][F_ROWS] = {};
    for (int c = wave * 256 + lane * 8; c < k; c += F_WAVES * 256) {
        Eight<N> w[F_ROWS];
        float4 v[M][2];
#pragma unroll
        for (int i = 0; i < F_ROWS; ++i)
            if (j + i < r) load8<N>(w[i], a + (size_t(i) * k + c) * SIZE<N>);
#pragma unroll
        for (int q = 0; q < M; ++q)
            if (q < tokens) v[q][0] = *reinterpret_cast<const float4*>(x + size_t(q) * k + c), v[q][1] = *reinterpret_cast<const float4*>(x + size_t(q) * k + c + 4);
#pragma unroll
        for (int q = 0; q < M; ++q)
#pragma unroll
            for (int i = 0; i < F_ROWS; ++i)
                if (q < tokens && j + i < r) sum[q][i] = dot8<N>(w[i], v[q][0], v[q][1], sum[q][i]);
    }
#pragma unroll
    for (int i = 0; i < M * F_ROWS; ++i) {
        float& s = sum[i / F_ROWS][i % F_ROWS];
        s = over_lanes(s, Add());
        if (lane == 0) part[wave][i / F_ROWS][i % F_ROWS] = s;
    }
    barrier();
    const int q = threadIdx.x / F_ROWS, i = threadIdx.x % F_ROWS;
    if (q >= tokens) return;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < F_WAVES; ++w) s += part[w][q][i];
    t[size_t(s0 + q) * pitch_of(r) + j + i] = j + i < r ? scale[j + i] * s : 0.f;
}

// ---- y = y0 + b t ----

// Grid (n / 256, m / M), rounded up. While 32 numbers of a row of b are multiplied, the next are on their way.
template <int N, int M>
__global__ void __launch_bounds__(256) b_rows(const uint8_t* __restrict__ b, int r, int n, const float* __restrict__ t, int m, const float* y0, float* y) {
    constexpr int STEP = 32;
    __shared__ __align__(16) float4 ts[2][M][STEP / 4];
    const int me = threadIdx.x, row = blockIdx.x * 256 + me, s0 = blockIdx.y * M, tokens = min(M, m - s0), pitch = pitch_of(r);
    const bool there = row < n;
    float sum[M] = {};
    t += size_t(s0) * pitch;
    b += size_t(row) * r * SIZE<N>;
    float4 next[STEP / 4], v;
    const auto fetch = [&](int j) {
#pragma unroll
        for (int i = 0; i < STEP / 4; ++i)
            if (there && j + 4 * i < r) next[i] = load4<N>(b, j + 4 * i, r);
        if (me < tokens * (STEP / 4) && j + me % (STEP / 4) * 4 < r) v = reinterpret_cast<const float4*>(t + me / (STEP / 4) * pitch + j)[me % (STEP / 4)];
    };
    fetch(0);
    int now = 0;
    for (int j = 0; j < r; j += STEP, now ^= 1) {
        float4 w[STEP / 4];
#pragma unroll
        for (int i = 0; i < STEP / 4; ++i) w[i] = next[i];
        if (me < tokens * (STEP / 4)) ts[now][me / (STEP / 4)][me % (STEP / 4)] = v;
        if (j + STEP < r) fetch(j + STEP);
        barrier();
        if (!there) continue;
#pragma unroll
        for (int i = 0; i < STEP / 4; ++i) {
            if (j + 4 * i >= r) break;
#pragma unroll
            for (int q = 0; q < M; ++q) {
                if (q >= tokens) break;
                const float4 v = ts[now][q][i];
                sum[q] = fmaf(w[i].w, v.w, fmaf(w[i].z, v.z, fmaf(w[i].y, v.y, fmaf(w[i].x, v.x, sum[q]))));
            }
        }
    }
    if (!there) return;
#pragma unroll
    for (int q = 0; q < M; ++q)
        if (q < tokens) y[size_t(s0 + q) * n + row] = y0[size_t(s0 + q) * n + row] + sum[q];
}

// ---- Launching ----

template <int N>
void run(const uint8_t* a, const uint8_t* b, const float* scale, int r, int n, int k, const float* x, int m, const float* y0, float* y, float* t, hipStream_t s) {
    const auto low = [&](auto kernel, int tokens) { kernel<<<dim3(divide_up(r, F_ROWS), divide_up(m, tokens)), 256, 0, s>>>(a, scale, r, k, x, m, t); };
    const auto high = [&](auto kernel, int tokens) { kernel<<<dim3(divide_up(n, 256), divide_up(m, tokens)), 256, 0, s>>>(b, r, n, t, m, y0, y); };
    if (m < 4 || size_t(m) * r < A_BATCH) low(a_rows<N, 1>, 1);
    else low(a_rows<N, 4>, 4);
    if (m == 1) high(b_rows<N, 1>, 1);
    else high(b_rows<N, 8>, 8);
}

}  // namespace

extern "C" {
const char* lora_add_rocm_error() { return g_err.c_str(); }

size_t lora_add_rocm_scratch_bytes(int m, int r) { return size_t(m) * pitch_of(r) * 4; }

int lora_add_rocm(int type, const void* a, const void* b, const float* scale, int r, int n, int k, const float* x, int m, const float* y0, float* y,
                  void* scratch, hipStream_t stream) {
    try {
        if (type != F32 && type != F16 && type != BF16) throw std::runtime_error("type 0 (float32), 1 (float16) or 30 (bfloat16)");
        if (m < 1 || r < 1 || n < 1 || k < 1 || k % 8) throw std::runtime_error("k must be a multiple of 8, and nothing may be empty");
        if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15)
            throw std::runtime_error("a, b, x and scratch must be aligned to 16 bytes");
        const auto go = type == F32 ? run<F32> : type == F16 ? run<F16> : run<BF16>;
        go(static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), scale, r, n, k, x, m, y0, y, static_cast<float*>(scratch), stream);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
}
