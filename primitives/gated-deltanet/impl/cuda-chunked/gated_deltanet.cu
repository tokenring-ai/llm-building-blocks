// The Gated DeltaNet recurrence on CUDA. Formulas and shapes: ../../SPEC.md; interface: gated_deltanet.h.
//
// serial: a block owns 32 value columns of a head and holds that part of the state in registers, two
// warps of 64 keys each, across all tokens.
//
// chunked: 16 tokens at a time as matrix products on the tensor cores. With D(i, j) = exp(g[j + 1] +
// .. + g[i]) and D(i) = exp(g[0] + .. + g[i]), a chunk that starts from the state S is
//
//   (I + A) U = beta (V - D(i) K S)     A(i, j) = beta[i] D(i, j) k[i] . k[j]     j < i
//   Y = D(i) Q S + P U                  P(i, j) = D(i, j) q[i] . k[j]             j <= i
//   S = D(15) S + K^T (D(15, i) U)
//
// A block owns 32 value columns of a head, with that part of the state in the products' accumulators.
// Each operand is a pair of float16 numbers, about 23 bits: high high + high low + low high, summed in
// float32. float16 has the significand for that but not the range, so every operand is brought near 1
// first: rows of q and k by their norm or a power of two, the state and U by a power of two. The decays are multiplied
// up: as differences of running sums of g they would lose the small ones that follow a large one.
#include "gated_deltanet.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits
// for that one's writes and then lets the next one in. On older cards both compile to a plain launch.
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

constexpr int D = 128;  // keys and values of a head
constexpr int V = 32;   // value columns of a block

__device__ __forceinline__ int key_head(const GatedDeltaNetArgs& a, int head) {
    return a.periodic ? head % a.nk : head / (a.nv / a.nk);
}

// exp(g), exact where g is near 0. expf's rounding errors lean to one side there, and over many tokens
// that forget next to nothing they add up.
__device__ __forceinline__ float decay_of(float g) { return g > -0.5f ? 1.f + expm1f(g) : expf(g); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Grid (nv, 4), 64 threads.
__global__ void __launch_bounds__(64) k_serial(GatedDeltaNetArgs a) {
    PDL_WAIT();
    constexpr int ROWS = D / 2;
    __shared__ float q[D], k[D], part[2][V];
    const int head = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = blockIdx.y * V + lane, key = key_head(a, head), row0 = warp * ROWS;
    float* state = a.state + (size_t(head) * D + row0) * D + col;
    float s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) s[r] = state[size_t(r) * D];
    for (int t = 0; t < a.m; ++t) {
        {  // warp 0 takes q, warp 1 takes k
            const float4 x = reinterpret_cast<const float4*>((warp ? a.k : a.q) + (size_t(t) * a.nk + key) * D)[lane];
            float f = 1.f;
            if (a.l2norm) f = 1.f / sqrtf(warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) + a.eps);
            reinterpret_cast<float4*>(warp ? k : q)[lane] = make_float4(x.x * f, x.y * f, x.z * f, x.w * f);
        }
        const size_t gate = size_t(t) * a.nv + head;
        const float decay = decay_of(a.g[gate]), beta = a.beta[gate], v = a.v[gate * D + col];
        __syncthreads();
        float read = 0.f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            s[r] *= decay;
            read = fmaf(s[r], k[row0 + r], read);
        }
        part[warp][lane] = read;
        __syncthreads();
        const float delta = (v - (part[0][lane] + part[1][lane])) * beta;
        __syncthreads();
        float out = 0.f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            s[r] = fmaf(k[row0 + r], delta, s[r]);
            out = fmaf(s[r], q[row0 + r], out);
        }
        part[warp][lane] = out;
        __syncthreads();
        if (warp == 0) a.y[gate * D + col] = (part[0][lane] + part[1][lane]) * rsqrtf(float(D));
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) state[size_t(r) * D] = s[r];
}

constexpr int C = 16;       // tokens of a chunk
constexpr int WARPS = 8;
constexpr int LD = D + 8;   // values a row of a [..][key] matrix; the padding keeps loads free of conflicts
constexpr int LC = C + 8;   // of a [..][token] matrix

// Two float16 matrices: x and what rounding left of it, times 2^12.
template <int R, int L>
struct alignas(8) Pair {
    half hi[R][L], lo[R][L];
    // N neighbours of a row, N = 2 or 4, c a multiple of N: one store each instead of N.
    template <int N>
    __device__ __forceinline__ void set_row(int r, int c, const float (&x)[N]) {
        alignas(8) half2 h[N / 2], l[N / 2];
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float2 v = make_float2(x[2 * i], x[2 * i + 1]);
            h[i] = __float22half2_rn(v);
            const float2 r2 = __half22float2(h[i]);
            l[i] = __float22half2_rn(make_float2((v.x - r2.x) * 4096.f, (v.y - r2.y) * 4096.f));
        }
        if constexpr (N == 4) {
            *reinterpret_cast<uint2*>(&hi[r][c]) = *reinterpret_cast<const uint2*>(h);
            *reinterpret_cast<uint2*>(&lo[r][c]) = *reinterpret_cast<const uint2*>(l);
        } else {
            *reinterpret_cast<half2*>(&hi[r][c]) = h[0];
            *reinterpret_cast<half2*>(&lo[r][c]) = l[0];
        }
    }
    // Two values in column c of the rows r and r + 1.
    __device__ __forceinline__ void set_column(int r, int c, float x0, float x1) {
        const half2 h = __float22half2_rn(make_float2(x0, x1));
        const float2 f = __half22float2(h);
        const half2 l = __float22half2_rn(make_float2((x0 - f.x) * 4096.f, (x1 - f.y) * 4096.f));
        hi[r][c] = __low2half(h);
        hi[r + 1][c] = __high2half(h);
        lo[r][c] = __low2half(l);
        lo[r + 1][c] = __high2half(l);
    }
};

struct alignas(16) Shared {
    Pair<C, LD> q, k;   // [token][key], over q_size and k_size
    Pair<D, LC> kt;     // [key][token]
    Pair<V, LD> state;  // [column][key], over state_scale
    Pair<C, LC> p;      // [i][j], over q_size[i] k_size[j]
    Pair<V, LC> z, w;   // [column][token]: k_size U and k_size D(15, i) U, over z_scale
    float a[C][C + 1];
    float rhs[C][V + 1];
    float decay[C + 1][C];  // [j + 1][i] = D(i, j), [0][i] = D(i)
    float beta[C], q_size[C], k_size[C], largest[WARPS], z_scale;
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t two(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }

// Rows r0 .. r0 + 15 of A times columns n0 .. n0 + 7 of B over K inner values; B is given transposed. A
// thread holds rows g and g + 8, columns 2 n and 2 n + 1 of the result (g = lane / 4, n = lane % 4).
template <int K, int RA, int LA, int RB, int LB>
__device__ __forceinline__ void product(float* out, const Pair<RA, LA>& a, int r0, const Pair<RB, LB>& b, int n0) {
    const int lane = threadIdx.x & 31, g = lane >> 2, n = lane & 3;
    float c[4] = {0.f, 0.f, 0.f, 0.f}, low[4] = {0.f, 0.f, 0.f, 0.f}, low2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < K; i += 16) {
        const half *ah = &a.hi[r0 + g][i + 2 * n], *al = &a.lo[r0 + g][i + 2 * n];
        const half *bh = &b.hi[n0 + g][i + 2 * n], *bl = &b.lo[n0 + g][i + 2 * n];
        const uint32_t hi[4] = {two(ah), two(ah + 8 * LA), two(ah + 8), two(ah + 8 * LA + 8)};
        const uint32_t lo[4] = {two(al), two(al + 8 * LA), two(al + 8), two(al + 8 * LA + 8)};
        const uint32_t b0 = two(bh), b1 = two(bh + 8);
        mma(low, lo, b0, b1);
        mma(c, hi, b0, b1);
        mma(low2, hi, two(bl), two(bl + 8));
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) out[e] = fmaf(low[e] + low2[e], 1.f / 4096.f, c[e]);
}
#else
template <int K, int RA, int LA, int RB, int LB>
__device__ __forceinline__ void product(float*, const Pair<RA, LA>&, int, const Pair<RB, LB>&, int) {}  // refused at launch
#endif

// A power of two s with x / s in [1, 2), or 1 for a zero.
__device__ __forceinline__ float power_of_two(float x) {
    const int e = __float_as_int(x) & 0x7f800000;
    return e ? __int_as_float(e) : 1.f;
}

// The same for the square root of x: s with sqrt(x) / s in [1, 2).
__device__ __forceinline__ float root_power(float x) {
    const int e = __float_as_int(x) >> 23;
    return e ? __int_as_float((((e - 127) >> 1) + 127) << 23) : 1.f;
}

// Grid (nv * 4), 256 threads, sizeof(Shared) bytes of shared memory.
__global__ void __launch_bounds__(256) k_chunked(GatedDeltaNetArgs a) {
    PDL_WAIT();
    extern __shared__ __align__(16) unsigned char raw[];
    Shared& s = *reinterpret_cast<Shared*>(raw);
    const int head = blockIdx.x / (D / V), col0 = (blockIdx.x % (D / V)) * V, key = key_head(a, head);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, n = lane & 3;
    const float q_scale = rsqrtf(float(D));
    // Element e of a thread's part of a 16 x 8 tile: row g + 8 (e / 2), column 2 n + e % 2.
    const auto row = [&](int e) { return g + 8 * (e >> 1); };
    const auto column = [&](int e) { return 2 * n + (e & 1); };
    // warp w holds the state of the keys 16 w .. 16 w + 15, all 32 columns
    float* state = a.state + (size_t(head) * D + 16 * warp) * D + col0;
    float st[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) st[j][e] = state[size_t(row(e)) * D + 8 * j + column(e)];
    const auto largest = [&] {
        float x = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) x = fmaxf(x, fabsf(st[j][e]));
        x = warp_max(x);
        if (lane == 0) s.largest[warp] = x;
    };

    // The next chunk's inputs, read ahead: warp w has rows 4 w .. 4 w + 3 of the 16 of q and 16 of k,
    // warps 0 to 3 the values, warp 0 the gates. Tokens past the end are zero, with g and
    // beta zero.
    float4 next[4];
    float next_v[4] = {0.f, 0.f, 0.f, 0.f}, next_g = 0.f, next_beta = 0.f;
    const auto fetch = [&](int t0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * warp + i, t = t0 + (r & 15);
            next[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < a.m) next[i] = reinterpret_cast<const float4*>((r < 16 ? a.q : a.k) + (size_t(t) * a.nk + key) * D)[lane];
        }
        if (warp < 4)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = t0 + row(e);
                next_v[e] = t < a.m ? a.v[(size_t(t) * a.nv + head) * D + col0 + 8 * warp + column(e)] : 0.f;
            }
        if (warp == 0) {
            const int t = t0 + lane;
            const bool in = lane < C && t < a.m;
            next_g = in ? a.g[size_t(t) * a.nv + head] : 0.f;
            next_beta = in ? a.beta[size_t(t) * a.nv + head] : 0.f;
        }
    };
    fetch(0);
    largest();
    __syncthreads();
    for (int t0 = 0; t0 < a.m; t0 += C) {
        const int valid = min(C, a.m - t0);
        // q and k, brought near 1
        float ss[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 x = next[i];
            ss[i] = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int i = 0; i < 4; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
        float columns[4][4];  // [key][token] of this thread's 4 x 4 values
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * warp + i, t = r & 15;
            // with the norm, |x| <= 1 and the size is 1; without, |x| is in [1, 2) and the size a power of two
            const float size = a.l2norm ? 1.f : root_power(ss[i]);
            const float f = a.l2norm ? rsqrtf(ss[i] + a.eps) : 1.f / size;
            const float x[4] = {next[i].x * f, next[i].y * f, next[i].z * f, next[i].w * f};
            (r < 16 ? s.q : s.k).set_row(t, 4 * lane, x);
#pragma unroll
            for (int e = 0; e < 4; ++e) columns[e][i] = x[e];
            if (lane == 0) (r < 16 ? s.q_size : s.k_size)[t] = size;
        }
        if (warp >= 4)
#pragma unroll
            for (int e = 0; e < 4; ++e) s.kt.set_row(4 * lane + e, 4 * (warp - 4), columns[e]);
        // the decays: lane j has D(i, j - 1) for i = 0 .. 15
        if (warp == 0) {
            const float d = decay_of(next_g);
            float x = 1.f;
#pragma unroll
            for (int i = 0; i < C; ++i) {
                const float di = __shfl_sync(0xffffffffu, d, i);
                if (lane <= i) x *= di;
                if (lane <= C) s.decay[lane][i] = lane <= i + 1 ? x : 0.f;
            }
            if (lane < C) s.beta[lane] = next_beta;
        }
        // the state, transposed
        float top = s.largest[0];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) top = fmaxf(top, s.largest[w]);
        const float state_scale = power_of_two(top), state_inv = 1.f / state_scale;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                s.state.set_column(8 * j + 2 * n, 16 * warp + g + 8 * h, st[j][2 * h] * state_inv, st[j][2 * h + 1] * state_inv);
        const float v[4] = {next_v[0], next_v[1], next_v[2], next_v[3]};
        __syncthreads();
        if (t0 + C < a.m) fetch(t0 + C);
        // warps 0 to 3: beta (V - D(i) K S), then a tile of A or P; warps 4 to 7: D(i) Q S
        const int j8 = 8 * (warp & 3);
        float out[4] = {0.f, 0.f, 0.f, 0.f};
        if (warp < 4) {
            float x[4];
            product<D>(x, s.k, 0, s.state, j8);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = row(e);
                s.rhs[i][j8 + column(e)] = s.beta[i] * (v[e] - s.decay[0][i] * s.k_size[i] * state_scale * x[e]);
            }
            const bool gram = warp < 2;
            const int n0 = 8 * (warp & 1);
            product<D>(x, gram ? s.k : s.q, 0, s.k, n0);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = g + 8 * h, j = n0 + 2 * n;
                const float f[2] = {s.decay[j + 1][i] * x[2 * h], s.decay[j + 2][i] * x[2 * h + 1]};  // 0 for j > i
                if (gram) {
                    const float b = s.beta[i] * s.k_size[i];
                    s.a[i][j] = b * s.k_size[j] * f[0];
                    s.a[i][j + 1] = b * s.k_size[j + 1] * f[1];
                } else {
                    s.p.set_row(i, j, f);
                }
            }
        } else {
            product<D>(out, s.q, 0, s.state, j8);
#pragma unroll
            for (int e = 0; e < 4; ++e) out[e] *= s.decay[0][row(e)] * state_scale;
        }
        __syncthreads();
        // U by forward substitution, a lane a column
        if (warp == 0) {
            float u[C], x = 0.f;
#pragma unroll
            for (int i = 0; i < C; ++i) {
                float r = s.rhs[i][lane];
#pragma unroll
                for (int j = 0; j < i; ++j) r = fmaf(-s.a[i][j], u[j], r);
                u[i] = r;
            }
#pragma unroll
            for (int i = 0; i < C; ++i) {
                u[i] *= s.k_size[i];
                x = fmaxf(x, fabsf(u[i]));
            }
            const float scale = power_of_two(warp_max(x)), inv = 1.f / scale;
            if (lane == 0) s.z_scale = scale;
#pragma unroll
            for (int i = 0; i < C; i += 4) {
                float z[4], w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    z[e] = u[i + e] * inv;
                    w[e] = z[e] * s.decay[i + e + 1][C - 1];
                }
                s.z.set_row(lane, i, z);
                s.w.set_row(lane, i, w);
            }
        }
        __syncthreads();
        const float z_scale = s.z_scale;
        if (warp >= 4) {  // Y = D(i) Q S + P U
            float x[4];
            product<C>(x, s.p, 0, s.z, j8);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = g + 8 * h;
                const float f = q_scale * s.q_size[i];
                if (i < valid)
                    *reinterpret_cast<float2*>(a.y + (size_t(t0 + i) * a.nv + head) * D + col0 + j8 + 2 * n) =
                        make_float2(f * fmaf(z_scale, x[2 * h], out[2 * h]), f * fmaf(z_scale, x[2 * h + 1], out[2 * h + 1]));
            }
        }
        // S = D(15) S + K^T W
        const float decay = s.decay[0][C - 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x[4];
            product<C>(x, s.kt, 16 * warp, s.w, 8 * j);
#pragma unroll
            for (int e = 0; e < 4; ++e) st[j][e] = fmaf(z_scale, x[e], st[j][e] * decay);
        }
        largest();
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) state[size_t(row(e)) * D + 8 * j + column(e)] = st[j][e];
}

thread_local std::string g_error;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int capability() {
    int device = 0, major = 0, minor = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability");
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "compute capability");
    return major * 10 + minor;
}

void launch(void (*kernel)(GatedDeltaNetArgs), dim3 grid, dim3 block, size_t smem, const GatedDeltaNetArgs& a, bool dependent,
            cudaStream_t stream) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = dependent ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, GatedDeltaNetArgs(a)), "launch");
}

int run(const GatedDeltaNetArgs& a, bool chunked, cudaStream_t stream) {
    try {
        if (a.m < 0 || a.nk < 1 || a.nv < a.nk || a.nv % a.nk) throw std::runtime_error("nv must be a multiple of nk");
        if (a.m == 0) return 0;
        const int cc = capability();
        if (chunked) {
            if (cc < 80) throw std::runtime_error("the chunked kernel needs compute capability 8.0");
            check(cudaFuncSetAttribute(k_chunked, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Shared))), "shared memory");
            launch(k_chunked, unsigned(a.nv) * (D / V), 256, sizeof(Shared), a, cc >= 90, stream);
        } else {
            launch(k_serial, dim3(unsigned(a.nv), D / V), 64, 0, a, cc >= 90, stream);
        }
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("gated deltanet: ") + e.what();
        return -1;
    }
}

}  // namespace

extern "C" const char* gated_deltanet_error() { return g_error.c_str(); }
extern "C" int gated_deltanet_serial(const GatedDeltaNetArgs* a, cudaStream_t stream) { return run(*a, false, stream); }
extern "C" int gated_deltanet_chunked(const GatedDeltaNetArgs* a, cudaStream_t stream) { return run(*a, true, stream); }
extern "C" int gated_deltanet(const GatedDeltaNetArgs* a, cudaStream_t stream) {
    return run(*a, a->m >= GATED_DELTANET_CHUNKED_FROM, stream);
}
