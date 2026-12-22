// Kimi Delta Attention's recurrence on CUDA. Formulas and shapes: ../../SPEC.md; interface: kda_cuda.h.
//
// Tokens depend on each other, so the parallelism is over heads and value columns. A block takes 32
// columns of one head, a thread one column of 32 key channels, which stays in its registers from the
// first token to the last. Global memory sees the state twice a call, however many tokens there are.
#include "kda_cuda.h"

#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of the kernel, waits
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

thread_local std::string g_err;

constexpr int MAX_DK = 256;
constexpr int ROWS = 32;  // key channels a thread holds: 16 and 64 were slower
constexpr int BLOCK = 4;  // tokens computed together: 1 and 2 were slower
constexpr int MAX_WARPS = MAX_DK / ROWS;

// N sums over the lanes of a warp at once: lane n returns the sum of x[n]. Each round halves the number
// of sums a lane still works on, so this takes about N shuffles, not 5 N.
template <int N, int ROUND = 0>
__device__ __forceinline__ float warp_sums(const float (&x)[N]) {
    static_assert(N <= 32, "a lane returns one sum");
    if constexpr (ROUND == 5) {
        return x[0];
    } else {
        constexpr int HALF = (N + 1) / 2;
        const bool odd = threadIdx.x >> ROUND & 1;
        float half[HALF];
#pragma unroll
        for (int i = 0; i < HALF; ++i) {
            const float a = x[2 * i], b = 2 * i + 1 < N ? x[2 * i + 1] : 0.f;
            half[i] = (odd ? b : a) + __shfl_xor_sync(0xffffffffu, odd ? a : b, 1 << ROUND);
        }
        return warp_sums<HALF, ROUND + 1>(half);
    }
}

// 1 / sqrt(x): the hardware's estimate and one Newton step. Dividing by sqrtf costs a tenth of the kernel.
__device__ __forceinline__ float inv_sqrt(float x) {
    const float r = rsqrtf(x);
    return fmaf(0.5f * r, fmaf(-x * r, r, 1.f), r);
}

struct Args {
    float* state;
    const float *q, *k, *v, *g, *beta;
    float* y;
    int m, heads, dk, dv;
    float eps;
};

// A thread's share of B tokens' inputs: the key channel of its number (a warp for every 32 of them, so
// there is one each), and the value of its column.
template <int B>
struct Inputs {
    float q[B], k[B], g[B], v[B], beta[B];
};

template <int B>
__device__ __forceinline__ void load(const Args& a, int t, Inputs<B>& in) {
    const int key = int(threadIdx.x), col = int(blockIdx.y) * 32 + (key & 31);
#pragma unroll
    for (int j = 0; j < B; ++j) {
        const size_t at = size_t(t + j) * a.heads + blockIdx.x;
        in.q[j] = key < a.dk ? a.q[at * a.dk + key] : 0.f;
        in.k[j] = key < a.dk ? a.k[at * a.dk + key] : 0.f;
        in.g[j] = key < a.dk ? a.g[at * a.dk + key] : 0.f;
        in.v[j] = col < a.dv ? a.v[at * a.dv + col] : 0.f;
        in.beta[j] = a.beta[at];
    }
}

// Where the pair of tokens l <= j is among all of them; B tokens have B (B + 1) / 2.
__device__ constexpr int pair(int l, int j) { return j * (j + 1) / 2 + l; }

// What the warps of a block tell each other about up to B tokens.
template <int B>
struct Shared {
    alignas(16) float key[B][MAX_DK], query[B][MAX_DK], write[B][MAX_DK], decay[MAX_DK];
    float dot_k[B][MAX_WARPS][32], dot_q[B][MAX_WARPS][32], sums[MAX_WARPS][32];
};

// B tokens at once, from the state before them. With D(a, b) the product of the decays of tokens a..b:
//
//   S^T k as token j sees it = S^T (D(0, j) k_j) + sum over l < j of delta_l (k_l . D(l+1, j) k_j)
//   y_j                      = S^T (D(0, j) q_j) + sum over l <= j of delta_l (k_l . D(l+1, j) q_j)
//   the state after them     = D(0, B-1) S       + sum over l of (D(l+1, B-1) k_l) delta_l^T
//
// Only products of decays appear, never quotients, so nothing can overflow. The norms of q and k are
// only factors: all sums run over the raw q and k and are scaled afterwards, so that one exchange
// between the warps is enough for everything.
template <int B, int MAX_B>
__device__ __forceinline__ void tokens(const Args& a, int t, const Inputs<B>& in, Shared<MAX_B>& sh, float (&s)[ROWS]) {
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5, warps = int(blockDim.x) >> 5;
    const int row0 = warp * ROWS, col = int(blockIdx.y) * 32 + lane;
    constexpr int PAIRS = B * (B + 1) / 2, KK = B, KQ = KK + PAIRS, SUMS = KQ + PAIRS;
    float sum[SUMS];  // this key channel's part of each
    const int key = int(threadIdx.x);
    float all = 1.f, w[B];
#pragma unroll
    for (int j = 0; j < B; ++j) {
        const float q = in.q[j], k = in.k[j];
        const float d = 1.f + expm1f(in.g[j]);  // near 1, where errors add up over many tokens, better than expf
        all *= d;
#pragma unroll
        for (int l = 0; l < j; ++l) w[l] *= d;
        w[j] = k;
#pragma unroll
        for (int l = 0; l <= j; ++l) {
            sum[KK + pair(l, j)] = w[l] * k;
            sum[KQ + pair(l, j)] = w[l] * q;
        }
        sum[j] = q * q;
        sh.key[j][key] = all * k;
        sh.query[j][key] = all * q;
    }
    sh.decay[key] = all;
#pragma unroll
    for (int l = 0; l < B; ++l) sh.write[l][key] = w[l];
    sh.sums[warp][lane] = warp_sums(sum);
    __syncthreads();

    float dot_k[B] = {}, dot_q[B] = {};
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < B; ++j) {
            dot_k[j] = fmaf(s[r], sh.key[j][row0 + r], dot_k[j]);
            dot_q[j] = fmaf(s[r], sh.query[j][row0 + r], dot_q[j]);
        }
#pragma unroll
    for (int j = 0; j < B; ++j) {
        sh.dot_k[j][warp][lane] = dot_k[j];
        sh.dot_q[j][warp][lane] = dot_q[j];
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < B; ++j) dot_k[j] = dot_q[j] = 0.f;
#pragma unroll
    for (int n = 0; n < SUMS; ++n) sum[n] = 0.f;
    for (int w = 0; w < warps; ++w) {
#pragma unroll
        for (int j = 0; j < B; ++j) {
            dot_k[j] += sh.dot_k[j][w][lane];
            dot_q[j] += sh.dot_q[j][w][lane];
        }
#pragma unroll
        for (int n = 0; n < SUMS; ++n) sum[n] += sh.sums[w][n];
    }
    const float scale = inv_sqrt(float(a.dk));
    float write[B];  // delta_l / |k_l|
#pragma unroll
    for (int j = 0; j < B; ++j) {
        const float ki = inv_sqrt(sum[KK + pair(j, j)] + a.eps), qi = scale * inv_sqrt(sum[j] + a.eps);
        float seen = dot_k[j], out = dot_q[j];
#pragma unroll
        for (int l = 0; l < j; ++l) {
            seen = fmaf(write[l], sum[KK + pair(l, j)], seen);
            out = fmaf(write[l], sum[KQ + pair(l, j)], out);
        }
        write[j] = ki * (in.beta[j] * (in.v[j] - ki * seen));
        out = fmaf(write[j], sum[KQ + pair(j, j)], out);
        if (warp == 0 && col < a.dv) a.y[(size_t(t + j) * a.heads + blockIdx.x) * a.dv + col] = qi * out;
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s[r] *= sh.decay[row0 + r];
#pragma unroll
        for (int l = 0; l < B; ++l) s[r] = fmaf(sh.write[l][row0 + r], write[l], s[r]);
    }
}

template <int B>
__global__ void __launch_bounds__(MAX_WARPS * 32) k_scan(const Args a) {
    PDL_WAIT();
    __shared__ Shared<B> sh;
    const int row0 = (int(threadIdx.x) >> 5) * ROWS, col = int(blockIdx.y) * 32 + (int(threadIdx.x) & 31);
    float* base = a.state + (size_t(blockIdx.x) * a.dk + row0) * a.dv + col;
    float s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) s[r] = col < a.dv && row0 + r < a.dk ? base[size_t(r) * a.dv] : 0.f;
    int t = 0;
    // Keep the braces: nvcc 13.5 drops a `#pragma unroll` loop that follows an unbraced `if constexpr`
    // whose condition is false, and the loop that stores the state was one.
    if constexpr (B > 1) {
        Inputs<B> next;
        if (B <= a.m) load(a, 0, next);
        for (; t + B <= a.m; t += B) {
            const Inputs<B> in = next;
            if (t + 2 * B <= a.m) load(a, t + B, next);  // on its way while these tokens are computed
            tokens(a, t, in, sh, s);
            if (t + B < a.m) __syncthreads();  // before the shared memory is written again
        }
    }
    for (; t < a.m; ++t) {
        Inputs<1> in;
        load(a, t, in);
        tokens(a, t, in, sh, s);
        if (t + 1 < a.m) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
        if (col < a.dv && row0 + r < a.dk) base[size_t(r) * a.dv] = s[r];
}

int fail(const std::string& why) {
    g_err = why;
    return -1;
}

}  // namespace

extern "C" const char* kda_cuda_error() { return g_err.c_str(); }

extern "C" int kda_cuda_scan(float* state, const float* q, const float* k, const float* v, const float* g,
                             const float* beta, float* y, int m, int heads, int dk, int dv, float qk_eps,
                             cudaStream_t stream) {
    if (dk < 1 || dk > MAX_DK) return fail("kda: 1 to 256 key channels");
    if (m < 1 || heads < 1 || dv < 1) return fail("kda: m, heads and dv start at 1");
    const int columns = (dv - 1) / 32 + 1, warps = (dk + ROWS - 1) / ROWS;
    if (heads > 65535 || columns > 65535) return fail("kda: at most 65,535 heads and blocks of columns");
    int dev = 0, major = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (e != cudaSuccess) return fail(std::string("kda: ") + cudaGetErrorString(e));
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(unsigned(heads), unsigned(columns));
    cfg.blockDim = dim3(unsigned(warps) * 32);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = major >= 9 ? 1 : 0;
    const Args args = {state, q, k, v, g, beta, y, m, heads, dk, dv, qk_eps};
    e = m >= BLOCK ? cudaLaunchKernelEx(&cfg, k_scan<BLOCK>, args) : cudaLaunchKernelEx(&cfg, k_scan<1>, args);
    return e == cudaSuccess ? 0 : fail(std::string("kda: ") + cudaGetErrorString(e));
}
