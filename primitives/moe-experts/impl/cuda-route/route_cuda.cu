// See route_cuda.h.
//
// `route` has two forms.
//
// - n <= 512 and k <= 16: a block a token, a warp for 64 experts. Each warp sorts its own, two in a lane, in registers (a bitonic network); then the first
//   warp sorts the best sixteen of every warp. Only the picks' logits are looked up again, for the weights.
// - Otherwise a warp a token, up to eight in a block. A lane keeps every 32nd expert in registers: nothing goes through shared
//   memory. The picks come one after another: each lane's best of what is left, then the best of the warp and the lowest expert that
//   has it, both with the warp's reduction instruction. Lane j % 32 keeps pick j.
//
// Both compare floats turned into integers of the same order.
// `route_table`: a warp a token too; lane j % 32 looks up pick j and reads only that expert's logit.
// The scores are added up in float64, but for the softmax of the first form.
#include "route_cuda.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the stream runs
// its last blocks. PDL_WAIT, the first statement of every kernel, waits for that one's writes and then lets the next one in.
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

// SOFTMAX_OF_PICKS is the softmax ranked by its logits, which needs no sum over all experts. It is right where the weights are
// normalised, there is no bias, and `eps` is too small to be seen beside that sum; it leaves `eps` out.
enum Score { SOFTMAX, SIGMOID, SQRT_SOFTPLUS, SIGMOID_LOGIT_BIAS, SOFTMAX_OF_PICKS };
template <int S>
constexpr bool BY_LOGIT = S == SIGMOID_LOGIT_BIAS || S == SOFTMAX_OF_PICKS;
constexpr unsigned ALL = 0xffffffffu;
constexpr int WARPS = 8, N_MAX = 1024;

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

// sqrt(ln(1 + exp(v))). With h = exp(-|v| / 2) and t = h * h it is sqrt(v + ln(1 + t)) above 0 and h * sqrt(ln(1 + t) / t) below,
// where neither 1 + exp(v) can lose exp(v) nor exp(v) vanish before the score does.
// ln(1 + t) = 2 atanh(z), z = t / (2 + t) <= 1 / 3; atanh(z) / z is a polynomial in z^2 here, good to 6e-9.
__device__ __forceinline__ float sqrt_softplus(float v) {
    const float h = expf(-0.5f * fabsf(v)), t = h * h, d = 1.f / (2.f + t), z = t * d, w = z * z;
    float p = fmaf(0.14005996f, w, 0.14000902f);
    p = fmaf(p, w, 0.20010763f);
    p = fmaf(p, w, 0.3333321f);
    const float ratio = 2.f * d * fmaf(p, w, 1.f);  // ln(1 + t) / t
    return v > 0.f ? sqrtf(fmaf(t, ratio, v)) : h * sqrtf(ratio);
}

template <int S>
__device__ __forceinline__ float score_of(float v) {
    if constexpr (S == SQRT_SOFTPLUS) return sqrt_softplus(v);
    else return sigmoid(v);
}

// Integers in the order of the floats, and one for both zeros; and those of the warp's lanes together.
__device__ __forceinline__ int ordered(float v) {
    const int b = __float_as_int(v + 0.f);
    return b ^ (b >> 31 & 0x7fffffff);
}
__device__ __forceinline__ int warp_max(int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(ALL, v);
#else
#pragma unroll
    for (int o = 16; o; o /= 2) v = max(v, __shfl_xor_sync(ALL, v, o));
    return v;
#endif
}
// Of the first LANES lanes, for those lanes.
template <int LANES = 32, class T>
__device__ __forceinline__ T warp_sum(T v) {
#pragma unroll
    for (int o = LANES / 2; o; o /= 2) v += __shfl_xor_sync(ALL, v, o);
    return v;
}

// ---- Sorting ----

constexpr int SORT_N = 512, SORT_K = 16, PER_WARP = 64;

// (key, expert) in the order of the picks: the larger key first, of equal ones the lower expert.
__device__ __forceinline__ bool before(uint32_t a, int i, uint32_t b, int j) { return a > b || (a == b && i < j); }

// A bitonic sort of the warp's 32 P pairs: pair lane * P + r is in k[r], e[r].
template <int P>
__device__ __forceinline__ void warp_sort(uint32_t (&k)[P], int (&e)[P], int lane) {
#pragma unroll
    for (int size = 2; size <= 32 * P; size *= 2) {
#pragma unroll
        for (int stride = size / 2; stride; stride /= 2) {
#pragma unroll
            for (int r = 0; r < P; ++r) {
                const int at = lane * P + r;
                if (stride >= P) {
                    const uint32_t other = __shfl_xor_sync(ALL, k[r], stride / P);
                    const int whose = __shfl_xor_sync(ALL, e[r], stride / P);
                    const bool lower = !(at & stride), falling = !(at & size);
                    if (before(k[r], e[r], other, whose) != (lower == falling)) k[r] = other, e[r] = whose;
                } else if (!(r & stride)) {
                    const int q = r | stride;
                    if (before(k[r], e[r], k[q], e[q]) != !(at & size)) {
                        const uint32_t other = k[r];
                        const int whose = e[r];
                        k[r] = k[q], e[r] = e[q];
                        k[q] = other, e[q] = whose;
                    }
                }
            }
        }
    }
}

template <int S>
__global__ void __launch_bounds__(SORT_N / 2) route_sort(const float* __restrict__ logits0, const float* __restrict__ bias, int m, int n, int k,
                                                         bool norm, float eps, float scale, int* __restrict__ idx0, float* __restrict__ weight0) {
    PDL_WAIT();
    __shared__ uint32_t keys[SORT_N / PER_WARP * SORT_K];
    __shared__ int experts[SORT_N / PER_WARP * SORT_K];
    __shared__ float kept[SORT_N];  // the logits
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.x;
    const float* logits = logits0 + size_t(t) * n;
    uint32_t key[2];
    int e[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        key[r] = 0, e[r] = INT_MAX;  // behind every expert
        const int own = warp * PER_WARP + lane * 2 + r;
        if (own < n) {
            const float v = logits[own];
            kept[own] = v;
            const float s = BY_LOGIT<S> ? v : score_of<S>(v);
            key[r] = uint32_t(ordered(S != SOFTMAX_OF_PICKS && bias ? s + bias[own] : s)) ^ 0x80000000u;
            if (!BY_LOGIT<S> && v == -INFINITY) key[r] = 1;  // ruled out, whatever its score; the logit itself is lower than any other
            e[r] = own;
        }
    }
    warp_sort<2>(key, e, lane);
    if (lane < SORT_K / 2) {
#pragma unroll
        for (int r = 0; r < 2; ++r) keys[warp * SORT_K + lane * 2 + r] = key[r], experts[warp * SORT_K + lane * 2 + r] = e[r];
    }
    __syncthreads();
    if (warp) return;
    uint32_t top[4];
    int whose[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const bool there = lane * 4 + r < int(blockDim.x) / 32 * SORT_K;
        top[r] = there ? keys[lane * 4 + r] : 0u;
        whose[r] = there ? experts[lane * 4 + r] : INT_MAX;
    }
    warp_sort<4>(top, whose, lane);
    int pick = 0;  // lane j takes pick j, which is in lane j / 4
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int from = __shfl_sync(ALL, whose[r], lane >> 2);
        if ((lane & 3) == r) pick = from;
    }
    const bool in = lane < k;
    float s = 0.f;
    if constexpr (S == SOFTMAX_OF_PICKS) {
        const float most = kept[__shfl_sync(ALL, pick, 0)];
        if (in) s = expf(kept[pick] - most);
    } else {
        if (in) s = score_of<S>(kept[pick]);
    }
    // The softmax's in float32, which is a tenth of its time faster, and only four sums deep.
    const float over = S == SOFTMAX_OF_PICKS ? warp_sum<SORT_K>(s) : norm ? float(warp_sum<SORT_K>(double(s)) + eps) : 1.f;
    if (in) idx0[size_t(t) * k + lane] = pick, weight0[size_t(t) * k + lane] = s / over * scale;
}

// ---- One pick after another ----

// EACH: experts a lane has, at least n / 32.
template <int S, int EACH>
__global__ void __launch_bounds__(WARPS * 32) route(const float* __restrict__ logits0, const float* __restrict__ bias, int m, int n, int k,
                                                    bool norm, float eps, float scale, int* __restrict__ idx0, float* __restrict__ weight0) {
    PDL_WAIT();
    const int lane = threadIdx.x & 31, t = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (t >= m) return;
    const float* logits = logits0 + size_t(t) * n;
    int* idx = idx0 + size_t(t) * k;
    float* weight = weight0 + size_t(t) * k;
    constexpr int GONE = INT_MIN;  // below -infinity: ruled out or taken
    float score[EACH];             // BY_LOGIT: the logit, because only the picks need their scores
    int choice[EACH];
#pragma unroll
    for (int i = 0; i < EACH; ++i) score[i] = lane + 32 * i < n ? logits[lane + 32 * i] : -INFINITY;
#pragma unroll
    for (int i = 0; i < EACH; ++i) choice[i] = score[i] == -INFINITY ? GONE : 0;
    if constexpr (S == SOFTMAX) {
        float most = score[0];
        double sum = 0;
#pragma unroll
        for (int i = 1; i < EACH; ++i) most = fmaxf(most, score[i]);
#pragma unroll
        for (int o = 16; o; o /= 2) most = fmaxf(most, __shfl_xor_sync(ALL, most, o));
#pragma unroll
        for (int i = 0; i < EACH; ++i) sum += score[i] = expf(score[i] - most);
        const float all = float(warp_sum(sum));
#pragma unroll
        for (int i = 0; i < EACH; ++i) score[i] /= all;
    } else if constexpr (!BY_LOGIT<S>) {
#pragma unroll
        for (int i = 0; i < EACH; ++i) score[i] = score_of<S>(score[i]);
    }
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int e = lane + 32 * i;
        if (choice[i] != GONE) choice[i] = ordered(score[i] + (bias ? bias[e] : 0.f));
    }
    float mine[EACH] = {};  // the scores of the picks lane, lane + 32, ...
    double total = 0;
    float first = 0.f;
    for (int j = 0; j < k; ++j) {
        int best = choice[0], at = 0;
#pragma unroll
        for (int i = 1; i < EACH; ++i)
            if (choice[i] > best) best = choice[i], at = i;
        const int top = warp_max(best);
        // the lowest expert that has it, as the highest of its complement
        const int e = ~warp_max(best == top ? ~(lane + 32 * at) : INT_MIN);
        float its = score[0];
#pragma unroll
        for (int i = 1; i < EACH; ++i)
            if (at == i) its = score[i];
        its = __shfl_sync(ALL, its, e & 31);
        if (j == 0) first = its;
        if (lane == (e & 31)) {
#pragma unroll
            for (int i = 0; i < EACH; ++i)
                if (at == i) choice[i] = GONE;
        }
        if (lane == (j & 31)) {
            if constexpr (S == SIGMOID_LOGIT_BIAS) its = sigmoid(its);
            if constexpr (S == SOFTMAX_OF_PICKS) its = expf(its - first);
            idx[j] = e;
            total += its;
#pragma unroll
            for (int i = 0; i < EACH; ++i)
                if (j >> 5 == i) mine[i] = its;
        }
    }
    const float over = norm ? float(warp_sum(total) + eps) : 1.f;
#pragma unroll
    for (int i = 0; i < EACH; ++i)
        if (lane + 32 * i < k) weight[lane + 32 * i] = mine[i] / over * scale;
}

template <int S>
__global__ void __launch_bounds__(WARPS * 32) table_picks(const float* __restrict__ logits0, const int* __restrict__ table, int rows,
                                                          const int* __restrict__ tokens, int m, int n, int k, bool norm, float eps,
                                                          float scale, int* __restrict__ idx0, float* __restrict__ weight0) {
    PDL_WAIT();
    const int lane = threadIdx.x & 31, t = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (t >= m) return;
    const float* logits = logits0 + size_t(t) * n;
    int* idx = idx0 + size_t(t) * k;
    float* weight = weight0 + size_t(t) * k;
    const int token = tokens[t];
    if (token < 0 || token >= rows) {
        for (int j = lane; j < k; j += 32) idx[j] = -1, weight[j] = 0.f;
        return;
    }
    const int* row = table + size_t(token) * k;
    double total = 0;
    float first = 0.f;
    for (int j = lane; j < k; j += 32) {
        const int e = row[j];
        const float s = score_of<S>(logits[e]);
        idx[j] = e;
        total += s;
        if (j < 32) first = s;
        else weight[j] = s;
    }
    const float over = norm ? float(warp_sum(total) + eps) : 1.f;
    if (lane < k) weight[lane] = first / over * scale;
    for (int j = lane + 32; j < k; j += 32) weight[j] = weight[j] / over * scale;
}

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), int grid, int threads, cudaStream_t stream, Args&&... args) {
    int dev = 0, major = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cudaDeviceGetAttribute");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = major >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

template <class F>
int guarded(F&& body) {
    try {
        body();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

const char* moe_route_cuda_error() { return g_err.c_str(); }

int moe_route_cuda(const float* logits, const float* bias, int m, int n, int k, int score, bool norm, float eps, float scale, int* idx,
                   float* weight, cudaStream_t stream) {
    return guarded([&] {
        if (score < 0 || score > 3) throw std::runtime_error("score 0 to 3");
        if (m < 1 || k < 1 || k > n || n > N_MAX) throw std::runtime_error("k from 1 to n, and n at most 1024");
        const bool of_picks = score == SOFTMAX && norm && !bias && eps * float(n) < 1e-9f;
        const bool sort = n <= SORT_N && k <= SORT_K && (score != SOFTMAX || of_picks);
        const auto run = [&](auto kernel) {
            launch(kernel, sort ? m : (m + WARPS - 1) / WARPS, sort ? (n + PER_WARP - 1) / PER_WARP * 32 : m < WARPS ? m * 32 : WARPS * 32, stream, logits, bias, m, n, k, norm, eps, scale, idx, weight);
        };
        const auto sized = [&](auto s) {
            constexpr int S = decltype(s)::value;
            if constexpr (S != SOFTMAX) {
                if (sort) return run(route_sort<S>);
            }
            if (n <= 128) run(route<S, 4>);
            else if (n <= 256) run(route<S, 8>);
            else if (n <= 384) run(route<S, 12>);
            else if (n <= 512) run(route<S, 16>);
            else run(route<S, 32>);
        };
        if (of_picks) sized(std::integral_constant<int, SOFTMAX_OF_PICKS>());
        else if (score == SOFTMAX) sized(std::integral_constant<int, SOFTMAX>());
        else if (score == SIGMOID) sized(std::integral_constant<int, SIGMOID>());
        else if (score == SQRT_SOFTPLUS) sized(std::integral_constant<int, SQRT_SOFTPLUS>());
        else sized(std::integral_constant<int, SIGMOID_LOGIT_BIAS>());
    });
}

int moe_route_cuda_table(const float* logits, const int* table, int rows, const int* tokens, int m, int n, int k, int score, bool norm,
                         float eps, float scale, int* idx, float* weight, cudaStream_t stream) {
    return guarded([&] {
        if (score != SIGMOID && score != SQRT_SOFTPLUS) throw std::runtime_error("score 1 (sigmoid) or 2 (square root of the softplus)");
        if (m < 1 || n < 1 || k < 1 || rows < 1) throw std::runtime_error("bad shape");
        launch(score == SIGMOID ? table_picks<SIGMOID> : table_picks<SQRT_SOFTPLUS>, (m + WARPS - 1) / WARPS,
               m < WARPS ? m * 32 : WARPS * 32, stream, logits, table, rows, tokens, m, n, k, norm,
               eps, scale, idx, weight);
    });
}
