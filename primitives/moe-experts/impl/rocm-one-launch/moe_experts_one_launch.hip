// See moe_experts_one_launch.h.
//
// One launch does it all. Every workgroup is one wave, and the groups' numbers say what they do, in this order:
// 1. split x: each 32 numbers become integers of 23 bits times a power of two, in three signed digits of 8 bits;
// 2. gate and up, pick after pick, 2 rows of each to a wave. The wave that finishes a pick last splits silu(g) * u * weight;
// 3. down, 4 rows to a wave. Its lanes walk the blocks of all picks as one string: none is idle, and the picks need no sum of their own.
// A wave reads its weights first and only then waits for the activations, so weights are on their way before what they are
// multiplied by exists, and the memory is not idle between the steps. It also reads each 32 blocks while it works on the 32 before.
//
// Waiting inside a launch is safe because the GPU starts workgroups in the order of their numbers, and none waits for a later one.
// That is how the hardware works; HIP does not promise it.
//
// Products are integers: 32 codes with one digit add up exactly (dot4), and float32 begins at the scales. The three digits
// hold an activation to 2^-23 of the largest of its 32. No code of IQ4_NL is zero, so a huge activation is never multiplied
// away and the others' lost digits do not show.
//
// IQ4_NL's 16 values are ggml's (MIT, see LICENSE).
#include "moe_experts_one_launch.h"

#include <string>

namespace {

constexpr int R = 2, S = 4, D = 3;  // rows of gate and of up, rows of down, digits

thread_local std::string g_err;

using Uint4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr size_t aligned(size_t n) { return (n + 127) & ~size_t(127); }

template <int O> __device__ __forceinline__ float across(float x) {
    const unsigned u = __builtin_bit_cast(unsigned, x); unsigned r;
    if constexpr (O == 1) { r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true); }
    else if constexpr (O == 2) { r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true); }
    else if constexpr (O == 4) { r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true); }
    else if constexpr (O == 8) { r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true); }
    else { r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true); }
    return __builtin_bit_cast(float, r);
}
__device__ __forceinline__ float total(float x) { x += across<1>(x); x += across<2>(x); x += across<4>(x); x += across<8>(x); return x + across<16>(x); }
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }
struct Words { uint32_t w[4]; } __attribute__((packed, aligned(2)));
struct Block { uint32_t q[4]; uint32_t d; };
__device__ __forceinline__ void load(const uint8_t* p, Block& b) {
    b.d = *reinterpret_cast<const uint16_t*>(p);
    const Words v = *reinterpret_cast<const Words*>(p + 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) b.q[i] = v.w[i];
}
// Keeps the compiler from sinking a load to its use.
__device__ __forceinline__ void loaded(Block& b) {
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+v"(b.q[i]));
    asm volatile("" : "+v"(b.d));
}
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }

struct Digits {  // of 32 activations, the lowest digit first
    uint32_t w[D][8];
};
struct Input {
    Digits digits;
    float scale;
};

// A lane splits 32 numbers.
__device__ __forceinline__ void split(const float (&v)[32], Digits* out, float* scale) {
    float most = 0.f;
#pragma unroll
    for (float x : v) most = fmaxf(most, fabsf(x));
    const int e = most > 0.f ? 22 - __builtin_amdgcn_frexp_expf(most) : 0;
    bool finite = true;
    Digits o = {};
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        finite &= v[i] - v[i] == 0.f;
        int q = int(__builtin_rintf(__builtin_amdgcn_ldexpf(v[i], e)));
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int low = d == D - 1 ? q : int(int8_t(q));
            o.w[d][i / 4] |= uint32_t(low & 255) << (i % 4 * 8);
            q = (q - low) >> 8;
        }
    }
    *out = o;
    *scale = __builtin_amdgcn_ldexpf(finite ? 1.f : NAN, -e);
}
__device__ __forceinline__ void fetch(const Digits* p, const float* s, Input& to) {
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
            const Uint4 v = *reinterpret_cast<const Uint4*>(&p->w[d][i]);
            to.digits.w[d][i] = v.x, to.digits.w[d][i + 1] = v.y, to.digits.w[d][i + 2] = v.z, to.digits.w[d][i + 3] = v.w;
        }
    to.scale = *s;
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
        for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(to.digits.w[d][i]));
    asm volatile("" : "+v"(to.scale));
}

// A block times its 32 activations
__device__ __forceinline__ float dot(const Block& b, const Input& v) {
    int sum[D] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            // four codes as their values: -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113
            const uint32_t q = h ? b.q[i] >> 4 : b.q[i], at = q & 0x07070707u, half = (q >> 1 & 0x04040404u) | 0x03020100u;
            const uint32_t w = __builtin_amdgcn_perm(__builtin_amdgcn_perm(0x71594535u, 0x26190d01u, at),
                                                     __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, at), half);
#pragma unroll
            for (int d = 0; d < D; ++d) sum[d] = __builtin_amdgcn_sudot4(true, w, true, v.digits.w[d][4 * h + i], sum[d], false);
        }
    const float t = fmaf(float(sum[2]), 65536.f, float(sum[1] * 256 + sum[0]));
    return t * float(__builtin_bit_cast(_Float16, uint16_t(b.d))) * v.scale;
}

// ---- Counters, by which waves of one launch wait for each other ----

__device__ __forceinline__ int add(int* p) { return __hip_atomic_fetch_add(p, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ void await(const int* p, int want) {
    while (__hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < want) __builtin_amdgcn_s_sleep(1);
}

// Where things lie in the scratch memory, in bytes
struct Layout {
    size_t x_scale, f_scale, f, x_digits, f_digits, end;
    __host__ __device__ Layout(int k, int h, int ffn)
        : x_scale(aligned(size_t(2 * k + 2) * 4)),  // before it the counters: waves done of each pick [k], lanes done splitting it [k], x, y
          f_scale(x_scale + aligned(size_t(h) / 32 * 4)),
          f(f_scale + aligned(size_t(k) * (ffn / 32) * 4)),
          x_digits(f + aligned(size_t(k) * ffn * 4)),
          f_digits(x_digits + aligned(size_t(h) / 32 * sizeof(Digits))),
          end(f_digits + aligned(size_t(k) * (ffn / 32) * sizeof(Digits))) {}
};

// Grid: waves(...), a wave each.
__global__ void __launch_bounds__(32) experts(const uint8_t* g0, const uint8_t* u0, const uint8_t* d0, int n, int h, int ffn, const int* idx, const float* weight, int k, const float* x, char* scratch, float* __restrict__ y) {
    const int lane = threadIdx.x, nx = h / 32, nf = ffn / 32, before = (nx + 31) / 32, parts = (ffn + R - 1) / R;
    const Layout l(k, h, ffn);
    int *const done = reinterpret_cast<int*>(scratch), *const ready = done + k, *const x_done = ready + k, *const y_done = x_done + 1;
    float *const xs = reinterpret_cast<float*>(scratch + l.x_scale), *const fs = reinterpret_cast<float*>(scratch + l.f_scale), *const f = reinterpret_cast<float*>(scratch + l.f);
    Digits *const xd = reinterpret_cast<Digits*>(scratch + l.x_digits), *const fd = reinterpret_cast<Digits*>(scratch + l.f_digits);
    const auto numbers = [](const float* from, float (&v)[32]) {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = from[i];
#pragma unroll
        for (float& e : v) asm volatile("" : "+v"(e));
    };
    int group = blockIdx.x;
    if (group < before) {
        const int c = group * 32 + lane;
        if (c < nx) {
            float v[32];
            numbers(x + c * 32, v);
            split(v, xd + c, xs + c);
        }
        add(x_done);
        return;
    }
    group -= before;
    if (group < parts * k) {
        const int pick = group / parts, e = idx[pick], nb = nx, r0 = (group - pick * parts) * R;
        const bool real = e >= 0 && e < n;
        if (real) {
            const size_t stride = size_t(nb) * 18, from = (size_t(e) * ffn + r0) * stride;
            const uint8_t *g = g0 + from, *u = u0 + from;
            float a[R] = {}, b[R] = {};
            Block now[2][R], next[2][R];
            const auto get = [&](Block (&s)[2][R], int c0) {
                const int c = c0 + lane < nb ? c0 + lane : 0;
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int r = 0; r < R; ++r) load((m ? u : g) + (r0 + r < ffn ? r : 0) * stride + size_t(c) * 18, s[m][r]);
#pragma unroll
                for (int r = 0; r < R; ++r) loaded(s[0][r]), loaded(s[1][r]);
            };
            get(now, 0);
            await(x_done, 32 * before);
            Input v, v1;
            fetch(xd + lane % nb, xs + lane % nb, v);
            for (int c = 0; c < nb; c += 32) {
                if (c + 32 < nb) { get(next, c + 32); const int c1 = c + 32 + lane < nb ? c + 32 + lane : 0; fetch(xd + c1, xs + c1, v1); }
                const bool there = c + lane < nb;
#pragma unroll
                for (int r = 0; r < R; ++r) { const float p = dot(now[0][r], v), q = dot(now[1][r], v); if (there) a[r] += p, b[r] += q; now[0][r] = next[0][r], now[1][r] = next[1][r]; }
                v = v1;
            }
            const float w = weight[pick];
#pragma unroll
            for (int r = 0; r < R; ++r) { const float p = total(a[r]), q = total(b[r]); if (lane == 0 && r0 + r < ffn) f[size_t(pick) * ffn + r0 + r] = silu(p) * q * w; }
        }
        int last = 0;
        if (lane == 0) last = add(done + pick) == parts - 1;
        if (uniform(last)) {
            for (int c = lane; real && c < nf; c += 32) {
                float v[32];
                numbers(f + size_t(pick) * ffn + c * 32, v);
                split(v, fd + pick * nf + c, fs + pick * nf + c);
            }
            add(ready + pick);  // every lane: its stores come first
        }
        return;
    }
    const int nb = nf, r0 = (group - parts * k) * S, all = k * nb, waves = (h + S - 1) / S;
    const size_t stride = size_t(nb) * 18;
    float sum[S] = {};
    Block now[S], next[S];
    const auto get = [&](Block (&s)[S], int p0) {
        const int p = p0 + lane < all ? p0 + lane : 0, pick = p / nb, c = p - pick * nb, e = idx[pick];
        const uint8_t* d = d0 + (size_t(e >= 0 && e < n ? e : 0) * h + r0) * stride + size_t(c) * 18;
#pragma unroll
        for (int r = 0; r < S; ++r) load(d + (r0 + r < h ? r : 0) * stride, s[r]);
#pragma unroll
        for (int r = 0; r < S; ++r) loaded(s[r]);
    };
    get(now, 0);
    int seen = 0;
    for (int p0 = 0; p0 < all; p0 += 32) {
        if (p0 + 32 < all) get(next, p0 + 32);
        for (const int need = min(p0 + 31, all - 1) / nb; seen <= need; ++seen) await(ready + seen, 32);
        const bool in = p0 + lane < all; const int p = in ? p0 + lane : 0, e = idx[p / nb]; const bool there = in && e >= 0 && e < n;
        Input v;
        fetch(fd + p, fs + p, v);
#pragma unroll
        for (int r = 0; r < S; ++r) { const float q = dot(now[r], v); if (there) sum[r] += q; now[r] = next[r]; }
    }
#pragma unroll
    for (int r = 0; r < S; ++r) { const float s = total(sum[r]); if (lane == 0 && r0 + r < h) y[r0 + r] = s; }
    if (lane == 0 && add(y_done) == waves - 1)
        for (int i = 0; i < 2 * k + 2; ++i) __hip_atomic_store(done + i, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);  // for the next call
}

}  // namespace

const char* moe_experts_one_launch_error() { return g_err.c_str(); }

size_t moe_experts_one_launch_scratch_bytes(int k, int h, int ffn) { return Layout(k, h, ffn).end; }

int moe_experts_one_launch_init(void* scratch, int k, hipStream_t stream) {
    const hipError_t e = hipMemsetAsync(scratch, 0, size_t(2 * k + 2) * 4, stream);
    if (e != hipSuccess) g_err = hipGetErrorString(e);
    return e != hipSuccess;
}

int moe_experts_one_launch(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                           const float* weight, int k, const float* x, float* y, void* scratch, hipStream_t stream) {
    if (n < 1 || k < 1 || h < 32 || ffn < 32 || h % 32 || ffn % 32) {
        g_err = "n and k must be positive, h and ffn multiples of 32";
        return 1;
    }
    const size_t waves = size_t(divide_up(h, 1024)) + size_t(divide_up(ffn, R)) * k + divide_up(h, S);
    if (waves >= size_t(1) << 26) {
        g_err = "too many workgroups for one launch";
        return 1;
    }
    (void)hipGetLastError();
    experts<<<unsigned(waves), 32, 0, stream>>>(gate, up, down, n, h, ffn, idx, weight, k, x, static_cast<char*>(scratch), y);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) g_err = hipGetErrorString(e);
    return e != hipSuccess;
}
