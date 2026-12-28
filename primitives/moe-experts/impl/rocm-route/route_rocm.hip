// See route_rocm.h.
//
// `route` has two forms.
//
// - n from 129 to 512, k <= 16 and at most 64 tokens (32 if n <= 256): a group a token, a wave for 64 experts. Each wave sorts its own, two in a lane, in registers (a bitonic network); then the first
//   wave sorts the best sixteen of every wave. Only the picks' logits are looked up again, for the weights.
// - Otherwise a wave a token, up to eight in a group. A lane keeps every 32nd expert in registers. The picks come one after another:
//   each lane's best of what is left, then the best of the wave, the lower expert on a tie.
//
// The first compares floats turned into integers of the same order.
// `route_table`: a wave a token; lane j % 32 looks up pick j and reads only that expert's logit.
// The scores are added up in float64.
#include "route_rocm.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

// SOFTMAX_OF_PICKS is the softmax ranked by its logits, which needs no sum over all experts. It is right where the weights are
// normalised, there is no bias, and `eps` is too small to be seen beside that sum; it leaves `eps` out.
enum Score { SOFTMAX, SIGMOID, SQRT_SOFTPLUS, SIGMOID_LOGIT_BIAS, SOFTMAX_OF_PICKS };
template <int S>
constexpr bool BY_LOGIT = S == SIGMOID_LOGIT_BIAS || S == SOFTMAX_OF_PICKS;
constexpr int WAVES = 8, N_MAX = 1024;

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O>
__device__ __forceinline__ unsigned across_bits(unsigned u) {
    if constexpr (O == 1) return __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    else if constexpr (O == 2) return __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    else if constexpr (O == 4) return __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    else if constexpr (O == 8) return __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    else return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
}
template <int O, class T>
__device__ __forceinline__ T across(T x) {
    static_assert(O == 1 || O == 2 || O == 4 || O == 8 || O == 16, "a wave has 32 lanes");
    if constexpr (sizeof(T) == 8) {
        const uint64_t u = __builtin_bit_cast(uint64_t, x);
        return __builtin_bit_cast(T, uint64_t(across_bits<O>(unsigned(u >> 32))) << 32 | across_bits<O>(unsigned(u)));
    } else {
        return __builtin_bit_cast(T, across_bits<O>(__builtin_bit_cast(unsigned, x)));
    }
}
template <class T, class F>
__device__ __forceinline__ T over_lanes(T x, F op) {
    x = op(x, across<1>(x)), x = op(x, across<2>(x)), x = op(x, across<4>(x)), x = op(x, across<8>(x));
    return op(x, across<16>(x));
}
template <class T>
__device__ __forceinline__ T sum_lanes(T x) {
    return over_lanes(x, [](T a, T b) { return a + b; });
}
__device__ __forceinline__ float max_lanes(float x) {
    return over_lanes(x, [](float a, float b) { return fmaxf(a, b); });
}

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }
// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
__device__ __forceinline__ void loaded(float& x) { asm volatile("" : "+v"(x)); }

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

// ---- Sorting ----

constexpr int SORT_N = 512, SORT_K = 16, PER_WAVE = 64;

// (key, expert) in the order of the picks: the larger key first, of equal ones the lower expert.
__device__ __forceinline__ bool before(uint32_t a, int i, uint32_t b, int j) { return a > b || (a == b && i < j); }

// One step of the bitonic sort of the wave's 32 P pairs, pair lane * P + r in k[r], e[r]; and all of them.
template <int SIZE, int STRIDE, int P>
__device__ __forceinline__ void sort_step(uint32_t (&k)[P], int (&e)[P], int lane) {
#pragma unroll
    for (int r = 0; r < P; ++r) {
        const int at = lane * P + r;
        if constexpr (STRIDE >= P) {
            const uint32_t other = across<STRIDE / P>(k[r]);
            const int whose = across<STRIDE / P>(e[r]);
            const bool take = before(k[r], e[r], other, whose) != (!(at & STRIDE) == !(at & SIZE));
            k[r] = take ? other : k[r], e[r] = take ? whose : e[r];
        } else if (!(r & STRIDE)) {
            const int q = r | STRIDE, i = e[r], j = e[q];
            const uint32_t a = k[r], b = k[q];
            const bool swap = before(a, i, b, j) != !(at & SIZE);
            k[r] = swap ? b : a, e[r] = swap ? j : i;
            k[q] = swap ? a : b, e[q] = swap ? i : j;
        }
    }
    if constexpr (STRIDE > 1) sort_step<SIZE, STRIDE / 2>(k, e, lane);
    else if constexpr (SIZE < 32 * P) sort_step<SIZE * 2, SIZE>(k, e, lane);
}

template <int S>
__global__ void __launch_bounds__(SORT_N / 2) route_sort(const float* __restrict__ logits0, const float* __restrict__ bias, int m, int n, int k,
                                                         bool norm, float eps, float scale, int* __restrict__ idx0, float* __restrict__ weight0) {
    __shared__ uint32_t keys[SORT_N / PER_WAVE * SORT_K];
    __shared__ int experts[SORT_N / PER_WAVE * SORT_K];
    __shared__ float kept[SORT_N];  // the logits
    const int wave = uniform(threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.x;
    const float* logits = logits0 + size_t(t) * n;
    uint32_t key[2];
    int e[2];
    float v[2], b[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int own = wave * PER_WAVE + lane * 2 + r;
        v[r] = own < n ? logits[own] : -INFINITY;
        b[r] = bias && own < n ? bias[own] : 0.f;
    }
    loaded(v[0]), loaded(v[1]);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int own = wave * PER_WAVE + lane * 2 + r;
        kept[own] = v[r];
        const float s = BY_LOGIT<S> ? v[r] : score_of<S>(v[r]);
        const int bits = __builtin_bit_cast(int, s + b[r] + 0.f);  // one for both zeros
        // the order of the floats; behind it what is ruled out, and then what is not there
        key[r] = own >= n ? 0u : v[r] == -INFINITY ? 1u : uint32_t(bits ^ (bits >> 31 & 0x7fffffff)) ^ 0x80000000u;
        e[r] = own < n ? own : INT_MAX;
    }
    sort_step<2, 1>(key, e, lane);
    if (lane < SORT_K / 2) {
#pragma unroll
        for (int r = 0; r < 2; ++r) keys[wave * SORT_K + lane * 2 + r] = key[r], experts[wave * SORT_K + lane * 2 + r] = e[r];
    }
    __syncthreads();
    if (wave) return;
    uint32_t top[4];
    int whose[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const bool there = lane * 4 + r < int(blockDim.x) / 32 * SORT_K;
        top[r] = there ? keys[lane * 4 + r] : 0u;
        whose[r] = there ? experts[lane * 4 + r] : INT_MAX;
    }
    sort_step<2, 1>(top, whose, lane);
    // picks 4 lane .. 4 lane + 3
    const float most = S == SOFTMAX_OF_PICKS ? __builtin_bit_cast(float, uniform(__builtin_bit_cast(int, lane == 0 ? kept[whose[0]] : 0.f))) : 0.f;
    float s[4];
    double total = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        s[r] = 0.f;
        if (lane * 4 + r < k) s[r] = S == SOFTMAX_OF_PICKS ? expf(kept[whose[r]] - most) : score_of<S>(kept[whose[r]]);
        total += s[r];
    }
    const float over = norm ? float(sum_lanes(total) + eps) : 1.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j = lane * 4 + r;
        if (j < k) idx0[size_t(t) * k + j] = whose[r], weight0[size_t(t) * k + j] = s[r] / over * scale;
    }
}

// ---- One pick after another ----

// EACH: experts a lane has, at least n / 32.
template <int S, int EACH>
__global__ void __launch_bounds__(WAVES * 32) route(const float* __restrict__ logits0, const float* __restrict__ bias, int m, int n, int k,
                                                    bool norm, float eps, float scale, int* __restrict__ idx0, float* __restrict__ weight0) {
    __shared__ float picked[WAVES][EACH * 32];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), t = blockIdx.x * WAVES + wave;
    if (t >= m) return;
    const float* logits = logits0 + size_t(t) * n;
    int* idx = idx0 + size_t(t) * k;
    float* weight = weight0 + size_t(t) * k;
    float score[EACH], choice[EACH];  // BY_LOGIT: the logit, because only the picks need their scores
#pragma unroll
    for (int i = 0; i < EACH; ++i) choice[i] = lane + 32 * i < n ? logits[lane + 32 * i] : -INFINITY;
#pragma unroll
    for (float& c : choice) loaded(c);
    if constexpr (S == SOFTMAX) {
        float most = -INFINITY;
        double sum = 0;
#pragma unroll
        for (float c : choice) most = fmaxf(most, c);
        most = max_lanes(most);
#pragma unroll
        for (int i = 0; i < EACH; ++i) sum += score[i] = expf(choice[i] - most);
        const float all = float(sum_lanes(sum));
#pragma unroll
        for (float& s : score) s /= all;
    } else {
#pragma unroll
        for (int i = 0; i < EACH; ++i) score[i] = BY_LOGIT<S> ? choice[i] : score_of<S>(choice[i]);
    }
#pragma unroll
    for (int i = 0; i < EACH; ++i)
        if (choice[i] != -INFINITY) choice[i] = score[i] + (bias ? bias[lane + 32 * i] : 0.f);
    double total = 0;
    float first = 0.f;
    for (int j = 0; j < k; ++j) {
        float best = -INFINITY, its = 0.f;
        int at = N_MAX;
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const bool more = choice[i] > best;
            best = more ? choice[i] : best, its = more ? score[i] : its, at = more ? lane + 32 * i : at;
        }
        const auto meet = [&](float v, float s, int e) {  // the lower expert on a tie
            const bool other = v > best || (v == best && e < at);
            best = other ? v : best, its = other ? s : its, at = other ? e : at;
        };
        meet(across<1>(best), across<1>(its), across<1>(at));
        meet(across<2>(best), across<2>(its), across<2>(at));
        meet(across<4>(best), across<4>(its), across<4>(at));
        meet(across<8>(best), across<8>(its), across<8>(at));
        meet(across<16>(best), across<16>(its), across<16>(at));
#pragma unroll
        for (int i = 0; i < EACH; ++i) choice[i] = at == lane + 32 * i ? -INFINITY : choice[i];
        if (j == 0) first = its;
        if constexpr (S == SIGMOID_LOGIT_BIAS) its = sigmoid(its);
        if constexpr (S == SOFTMAX_OF_PICKS) its = expf(its - first);
        if (lane == 0) {
            idx[j] = at;
            picked[wave][j] = its;
        }
        total += its;
    }
    const float over = norm ? float(total + eps) : 1.f;
    for (int j = lane; j < k; j += 32) weight[j] = picked[wave][j] / over * scale;
}

template <int S>
__global__ void __launch_bounds__(WAVES * 32) table_picks(const float* __restrict__ logits0, const int* __restrict__ table, int rows,
                                                          const int* __restrict__ tokens, int m, int n, int k, bool norm, float eps,
                                                          float scale, int* __restrict__ idx0, float* __restrict__ weight0) {
    const int lane = threadIdx.x & 31, t = blockIdx.x * WAVES + uniform(threadIdx.x >> 5);
    if (t >= m) return;
    const float* logits = logits0 + size_t(t) * n;
    int* idx = idx0 + size_t(t) * k;
    float* weight = weight0 + size_t(t) * k;
    const int token = uniform(tokens[t]);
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
    const float over = norm ? float(sum_lanes(total) + eps) : 1.f;
    if (lane < k) weight[lane] = first / over * scale;
    for (int j = lane + 32; j < k; j += 32) weight[j] = weight[j] / over * scale;
}

thread_local std::string g_err;

template <class F>
int guarded(F&& body) {
    try {
        body();
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(std::string("launch: ") + hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

const char* moe_route_rocm_error() { return g_err.c_str(); }

int moe_route_rocm(const float* logits, const float* bias, int m, int n, int k, int score, bool norm, float eps, float scale, int* idx,
                   float* weight, hipStream_t stream) {
    return guarded([&] {
        if (score < 0 || score > 3) throw std::runtime_error("score 0 to 3");
        if (m < 1 || k < 1 || k > n || n > N_MAX) throw std::runtime_error("k from 1 to n, and n at most 1024");
        const bool of_picks = score == SOFTMAX && norm && !bias && eps * float(n) < 1e-9f;
        // While its groups all fit on the 40 compute units of the GPU it was measured on; with more tokens the other form is faster.
        const bool sort = n > 128 && n <= SORT_N && m <= (n > 256 ? 64 : 32) && k <= SORT_K && (score != SOFTMAX || of_picks);
        const auto run = [&](auto kernel) {
            kernel<<<sort ? m : (m + WAVES - 1) / WAVES, sort ? (n + PER_WAVE - 1) / PER_WAVE * 32 : WAVES * 32, 0, stream>>>(logits, bias, m, n, k, norm, eps, scale,
                                                                                                      idx, weight);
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

int moe_route_rocm_table(const float* logits, const int* table, int rows, const int* tokens, int m, int n, int k, int score, bool norm,
                         float eps, float scale, int* idx, float* weight, hipStream_t stream) {
    return guarded([&] {
        if (score != SIGMOID && score != SQRT_SOFTPLUS) throw std::runtime_error("score 1 (sigmoid) or 2 (square root of the softplus)");
        if (m < 1 || n < 1 || k < 1 || rows < 1) throw std::runtime_error("bad shape");
        const auto run = [&](auto kernel) {
            kernel<<<(m + WAVES - 1) / WAVES, WAVES * 32, 0, stream>>>(logits, table, rows, tokens, m, n, k, norm, eps, scale, idx, weight);
        };
        if (score == SIGMOID) run(table_picks<SIGMOID>);
        else run(table_picks<SQRT_SOFTPLUS>);
    });
}
