// See attention_residuals.h.
//
// One kernel does a read and what follows it: the normalisation, or the merge's inputs to the gate. A block has a token
// and a read; few tokens with many channels are divided over the blocks of a cluster, which add up their sums in each other's
// shared memory. The merge has two more kernels: the product with `down`, a block for an output, or tiles.cu for many tokens;
// and the gate, with both other products and the mix.
#include "attention_residuals.h"
#include "kernels.cuh"

#include <atomic>
#include <cooperative_groups.h>
#include <map>
#include <mutex>
#include <utility>

namespace attention_residuals {

int attribute(cudaDeviceAttr a) {
    static std::atomic<int> known[16][2];  // value + 1
    const int slot = a == cudaDevAttrComputeCapabilityMajor ? 0 : 1;  // or cudaDevAttrMultiProcessorCount
    int device, value;
    check(cudaGetDevice(&device), "cudaGetDevice");
    if (device < 16 && (value = known[device][slot])) return value - 1;
    check(cudaDeviceGetAttribute(&value, a, device), "cudaDeviceGetAttribute");
    if (device < 16) known[device][slot] = value + 1;
    return value;
}

void allow_shared(const void* kernel, int bytes) {
    static std::mutex mutex;
    static std::map<std::pair<const void*, int>, int> known;
    int device;
    check(cudaGetDevice(&device), "cudaGetDevice");
    const std::lock_guard<std::mutex> lock(mutex);
    int& have = known[{kernel, device}];
    if (have >= bytes) return;
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), "shared memory");
    have = bytes;
}

namespace {

constexpr int CLUSTER = 8;       // blocks
// Tokens times reads up to here, of at least so many channels, are divided over clusters.
constexpr int CLUSTER_ROWS = 24, CLUSTER_WIDTH = 3072;
constexpr int GATE_WARPS = 8;
constexpr int DOWN_TOKENS = 8;   // that a block of `down` takes

struct Read {
    const float* slots;
    int m, n_slots, h, n_src;
    float scale, eps;
    int normalize_values;
    int src[AR_MAX_SOURCES];
    const float* q[AR_MAX_READS];
    float* out[AR_MAX_READS];
    const float* also[AR_MAX_READS];  // the norm's weights, or dest
    uint16_t* pair;                   // [reads][m][2 h, to a multiple of 8]
};

// Sums of v[0..K) over a warp. Each step gives half of the values away, so that in the end a lane has the sum of one,
// v[0], for i = lane / (32 / K).
template <int K, int OTHER = 16, int N>
__device__ __forceinline__ void fold(float (&v)[N]) {
    if constexpr (K > 1) {
        const bool upper = threadIdx.x & OTHER;
        UNROLL for (int i = 0; i < K / 2; ++i) {
            const float got = __shfl_xor_sync(0xffffffffu, upper ? v[i] : v[K / 2 + i], OTHER);
            v[i] = (upper ? v[K / 2 + i] : v[i]) + got;
        }
        fold<K / 2, OTHER / 2>(v);
    } else if constexpr (OTHER > 0) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], OTHER);
        fold<1, OTHER / 2>(v);
    }
}

template <int THREADS, int N>
struct Shared {
    float part[THREADS / 32][N], mine[N], total[N];
};

// The sums of v[0..N) over all threads of the block or cluster, for every thread. In a cluster `s` must stay as it is until the others
// have read it: until a cluster_sync().
template <int THREADS, int BLOCKS, int N>
__device__ __forceinline__ void sum_up(float (&v)[N], Shared<THREADS, N>& s) {
    fold<N>(v);
    const int lane = threadIdx.x & 31, i = threadIdx.x;
    if (lane % (32 / N) == 0) s.part[threadIdx.x >> 5][lane / (32 / N)] = v[0];
    __syncthreads();
    if (i < N) {
        float t = 0.f;
        UNROLL for (int w = 0; w < THREADS / 32; ++w) t += s.part[w][i];
        (BLOCKS == 1 ? s.total : s.mine)[i] = t;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (BLOCKS > 1) {
        const auto cluster = cooperative_groups::this_cluster();
        cluster.sync();
        if (i < N) {
            float t = 0.f;
            UNROLL for (int b = 0; b < BLOCKS; ++b) t += cluster.map_shared_rank(s.mine, b)[i];
            s.total[i] = t;
        }
    }
#endif
    __syncthreads();
    UNROLL for (int j = 0; j < N; ++j) v[j] = s.total[j];
}

template <int BLOCKS>
__device__ __forceinline__ void cluster_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (BLOCKS > 1) cooperative_groups::this_cluster().sync();
#endif
}

__device__ __forceinline__ uint16_t rounded(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// What each source counts in the read's sum, from the channels `from`, `from` + THREADS, ... below `to` of each thread.
template <int THREADS, int BLOCKS, int N>
__device__ __forceinline__ void weigh(const Read& a, const float* const (&v)[N], const float* __restrict__ q, int from, int to, Shared<THREADS, 2 * N>& shared,
                                      float (&weight)[N]) {
    const int n = a.n_src;
    float sum[2 * N] = {};  // of squares, and of products with q
    _Pragma("unroll 4") for (int c = from; c < to; c += THREADS) {
        const float qc = __ldg(q + c);
        UNROLL for (int i = 0; i < N; ++i)
            if (i < n) {
                const float x = __ldg(v[i] + c);
                sum[i] = fmaf(x, x, sum[i]);
                sum[N + i] = fmaf(x, qc, sum[N + i]);
            }
    }
    sum_up<THREADS, BLOCKS>(sum, shared);
    float most = -INFINITY, all = 0.f;
    UNROLL for (int i = 0; i < N; ++i)
        if (i < n) {
            sum[i] = 1.f / sqrtf(sum[i] / a.h + a.eps);
            weight[i] = sum[N + i] * sum[i] * a.scale;
            most = fmaxf(most, weight[i]);
        }
    UNROLL for (int i = 0; i < N; ++i)
        if (i < n) all += weight[i] = expf(weight[i] - most);
    UNROLL for (int i = 0; i < N; ++i)
        if (i < n) weight[i] = weight[i] / all * (a.normalize_values ? sum[i] : 1.f);
}

enum { ONLY, NORM, PAIR };

// THEN: what follows the read. N: most sources. Grid (m BLOCKS, reads).
template <int THEN, int N, int THREADS, int BLOCKS>
__global__ void __launch_bounds__(THREADS) read(const __grid_constant__ Read a) {
    PDL_WAIT();
    __shared__ Shared<THREADS, 2 * N> first;
    __shared__ Shared<THREADS, 2> second;
    const int token = blockIdx.x / BLOCKS, r = blockIdx.y, h = a.h, n = a.n_src;
    const int share = (h + BLOCKS - 1) / BLOCKS, from = blockIdx.x % BLOCKS * share + threadIdx.x, to = min(h, from - int(threadIdx.x) + share);
    const float* __restrict__ slots = a.slots + size_t(token) * a.n_slots * h;
    const float* v[N];
    UNROLL for (int i = 0; i < N; ++i) v[i] = slots + size_t(a.src[i]) * h;
    float weight[N];
    weigh<THREADS, BLOCKS>(a, v, a.q[r], from, to, first, weight);
    float* __restrict__ out = a.out[r] + size_t(token) * h;
    const float* also = a.also[r] + (THEN == PAIR ? size_t(token) * h : 0);
    float square[2] = {};
    _Pragma("unroll 4") for (int c = from; c < to; c += THREADS) {
        float u = 0.f;
        UNROLL for (int i = 0; i < N; ++i)
            if (i < n) u = fmaf(weight[i], __ldg(v[i] + c), u);
        out[c] = u;
        if constexpr (THEN != ONLY) square[0] = fmaf(u, u, square[0]);
        if constexpr (THEN == PAIR) square[1] = fmaf(also[c], also[c], square[1]);
    }
    if constexpr (THEN != ONLY) {
        sum_up<THREADS, BLOCKS>(square, second);
        const float by = 1.f / sqrtf(square[0] / h + a.eps);
        if constexpr (THEN == NORM) {
            for (int c = from; c < to; c += THREADS) out[c] = out[c] * by * also[c];
        } else {
            const float by_dest = 1.f / sqrtf(square[1] / h + a.eps);
            const int stride = (2 * h + 7) / 8 * 8;
            uint16_t* pair = a.pair + (size_t(r) * a.m + token) * stride;
            for (int c = from; c < to; c += THREADS) {
                pair[c] = rounded(also[c] * by_dest);
                pair[h + c] = rounded(out[c] * by);
            }
            if (to == h && from - blockIdx.x % BLOCKS * share == 0)
                for (int c = 2 * h; c < stride; ++c) pair[c] = 0;
        }
    }
    cluster_sync<BLOCKS>();
}

struct Matrices {
    const uint16_t* p[AR_MAX_READS];
};

__device__ __forceinline__ void widen(uint4 v, float (&to)[8]) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    UNROLL for (int i = 0; i < 4; ++i) to[2 * i] = __uint_as_float(w[i] << 16), to[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}
// Eight numbers of a row that may end earlier.
template <bool WHOLE>
__device__ __forceinline__ void load8(const uint16_t* row, int c, int k, float (&to)[8]) {
    if constexpr (WHOLE) {
        widen(__ldg((const uint4*)(row + c)), to);
    } else {
        UNROLL for (int e = 0; e < 8; ++e) to[e] = c + e < k ? __uint_as_float(uint32_t(row[c + e]) << 16) : 0.f;
    }
}

// z [reads][m][rank] = down pair, an output and DOWN_TOKENS tokens a block. Grid (outputs, tokens, reads). WHOLE: h is a multiple of 4.
template <bool WHOLE>
__global__ void __launch_bounds__(256) down(Matrices W, const uint16_t* __restrict__ pair, int m, int h, int rank, float* __restrict__ z) {
    PDL_WAIT();
    __shared__ Shared<256, DOWN_TOKENS> shared;
    const int t0 = blockIdx.y * DOWN_TOKENS, k = 2 * h, stride = (k + 7) / 8 * 8, now = m - t0, i = threadIdx.x;
    const uint16_t* w = W.p[blockIdx.z] + size_t(blockIdx.x) * k;
    pair += (size_t(blockIdx.z) * m + t0) * stride;
    float sum[DOWN_TOKENS] = {};
    _Pragma("unroll 4") for (int c = i * 8; c < k; c += 2048) {
        float a[8], b[8];
        load8<WHOLE>(w, c, k, a);
        UNROLL for (int t = 0; t < DOWN_TOKENS; ++t)
            if (t < now) {
                widen(__ldg((const uint4*)(pair + size_t(t) * stride + c)), b);
                UNROLL for (int e = 0; e < 8; ++e) sum[t] = fmaf(a[e], b[e], sum[t]);
            }
    }
    sum_up<256, 1>(sum, shared);
    if (i < DOWN_TOKENS && i < now) z[(size_t(blockIdx.z) * m + t0 + i) * rank + blockIdx.x] = shared.total[i];
}

struct Gates {
    const uint16_t *forget[AR_MAX_READS], *gain[AR_MAX_READS];
    const float* dest[AR_MAX_READS];
    float* out[AR_MAX_READS];
};

// The gate's two other products, on the tensor cores, and the mix: a warp has 8 channels and GROUPS times 16 tokens, a block GATE_WARPS
// such groups of channels. Grid (channels, tokens, reads). WHOLE: rank is a multiple of 16.
template <int GROUPS, bool WHOLE>
__global__ void __launch_bounds__(GATE_WARPS * 32)
gate(const __grid_constant__ Gates a, const float* __restrict__ z, const float* __restrict__ msg, int m, int h, int rank) {
    PDL_WAIT();
    const int r = blockIdx.z, lane = threadIdx.x & 31, two = (lane & 3) * 2, c0 = (blockIdx.x * GATE_WARPS + (threadIdx.x >> 5)) * 8;
    if (c0 >= h) return;
    // of the instruction's matrices a thread holds two rows of tokens, one row of weights, and the results for two tokens and two channels
    const int t0 = blockIdx.y * GROUPS * 16 + (lane >> 2), c = min(c0 + (lane >> 2), h - 1);  // no such channel: any other
    z += size_t(r) * m * rank;
    const uint16_t *forget = a.forget[r] + size_t(c) * rank, *gain = a.gain[r] + size_t(c) * rank;
    const auto activations = [&](int t, int j) -> uint32_t {
        if (t >= m || (!WHOLE && j >= rank)) return 0;
        const float* row = z + size_t(t) * rank;
        return rounded(row[j]) | (WHOLE || j + 1 < rank ? uint32_t(rounded(row[j + 1])) << 16 : 0u);
    };
    const auto weights = [&](const uint16_t* row, int j) -> uint32_t {
        if constexpr (WHOLE) return __ldg((const uint32_t*)(row + j));
        return (j < rank ? row[j] : 0u) | (j + 1 < rank ? uint32_t(row[j + 1]) << 16 : 0u);
    };
    float f[GROUPS][4] = {}, g[GROUPS][4] = {};
    for (int j0 = 0; j0 < rank; j0 += 64) {  // a new sum every 64 columns, as the tensor cores do not round but cut off
        uint32_t wf[4][2] = {}, wg[4][2] = {};
        UNROLL for (int s = 0; s < 4; ++s) {
            const int j = j0 + s * 16;
            if (j < rank) UNROLL for (int e = 0; e < 2; ++e) wf[s][e] = weights(forget, j + e * 8 + two), wg[s][e] = weights(gain, j + e * 8 + two);
        }
        UNROLL for (int k = 0; k < GROUPS; ++k) {
            const int t = t0 + k * 16;
            float fp[4] = {}, gp[4] = {};
            UNROLL for (int s = 0; s < 4; ++s) {
                const int j = j0 + s * 16;
                if (j >= rank) break;
                const uint32_t x[4] = {activations(t, j + two), activations(t + 8, j + two), activations(t, j + 8 + two), activations(t + 8, j + 8 + two)};
                mma(fp, x, wf[s][0], wf[s][1]);
                mma(gp, x, wg[s][0], wg[s][1]);
            }
            UNROLL for (int e = 0; e < 4; ++e) f[k][e] += fp[e], g[k][e] += gp[e];
        }
    }
    const float *dest = a.dest[r], *message = msg + size_t(r) * m * h;
    float* out = a.out[r];
    UNROLL for (int k = 0; k < GROUPS; ++k)
        UNROLL for (int e = 0; e < 4; ++e) {
            const int token = t0 + k * 16 + (e >> 1) * 8, channel = c0 + two + (e & 1);
            const size_t at = size_t(token) * h + channel;
            if (token < m && channel < h) out[at] = (1.f - tanhf(f[k][e])) * dest[at] + tanhf(g[k][e]) * message[at];
        }
}

// ---- Launches ----

template <int THEN, int N>
void launch_read(const Read& a, int reads, cudaStream_t s) {
    if (attribute(cudaDevAttrComputeCapabilityMajor) >= 9 && a.m * reads <= CLUSTER_ROWS && a.h >= CLUSTER_WIDTH)
        launch(read<THEN, N, 128, CLUSTER>, dim3(a.m * CLUSTER, reads), 128, 0, CLUSTER, s, a);
    else launch(read<THEN, N, 512, 1>, dim3(a.m, reads), 512, 0, 1, s, a);
}

Read describe(const ar_read& r, const float* const* also, float* const* out, uint16_t* pair, bool normalize) {
    if (r.n_src < 1 || r.n_src > AR_MAX_SOURCES || r.reads < 1 || r.reads > AR_MAX_READS || r.m < 1 || r.h < 1)
        throw std::runtime_error("1 to 16 sources, 1 to 4 reads, and at least one token and channel");
    if (attribute(cudaDevAttrComputeCapabilityMajor) < 8) throw std::runtime_error("needs compute capability 8.0 or later");
    Read a = {r.slots, r.m, r.n_slots, r.h, r.n_src, r.scale, r.eps, normalize, {}, {}, {}, {}, pair};
    for (int i = 0; i < r.n_src; ++i) {
        if (r.src[i] < 0 || r.src[i] >= r.n_slots) throw std::runtime_error("no such slot");
        a.src[i] = r.src[i];
    }
    for (int i = 0; i < r.reads; ++i) a.q[i] = r.q[i], a.out[i] = out[i], a.also[i] = also ? also[i] : nullptr;
    return a;
}

template <int THEN>
void run_read(const ar_read& r, const float* const* also, float* const* out, uint16_t* pair, cudaStream_t s) {
    const Read a = describe(r, also, out, pair, THEN == PAIR || r.normalize_values);
    if (r.n_src <= 4) launch_read<THEN, 4>(a, r.reads, s);
    else if (r.n_src <= 8) launch_read<THEN, 8>(a, r.reads, s);
    else launch_read<THEN, 16>(a, r.reads, s);
}

// Whether the product with `down` is faster on the tensor cores: from more than 16 tokens on, or from fewer if they are wide.
bool on_tensor_cores(int m, int h, int reads) { return m > 16 || size_t(m) * reads * h >= 50000; }

size_t whole(size_t bytes) { return (bytes + 255) / 256 * 256; }

template <int GROUPS>
void launch_gate(const Gates& g, const float* z, const float* msg, int m, int h, int rank, int reads, cudaStream_t s) {
    launch(rank % 16 ? gate<GROUPS, false> : gate<GROUPS, true>, dim3(up(h, 8 * GATE_WARPS), up(m, 16 * GROUPS), reads), 32 * GATE_WARPS, 0, 1, s, g, z,
           msg, m, h, rank);
}

void merge(const ar_read& r, const ar_gate* gates, int rank, float* const* out, void* scratch, cudaStream_t s) {
    if (rank < 1 || rank > AR_MAX_RANK) throw std::runtime_error("a rank of 1 to 1024");
    const int m = r.m, h = r.h, reads = r.reads, stride = up(2 * h, 8) * 8;
    auto* at = static_cast<uint8_t*>(scratch);
    float* msg = reinterpret_cast<float*>(at);
    at += whole(sizeof(float) * reads * m * h);
    uint16_t* pair = reinterpret_cast<uint16_t*>(at);
    at += whole(sizeof(uint16_t) * reads * m * stride);
    float* z = reinterpret_cast<float*>(at);
    at += whole(sizeof(float) * reads * m * rank);
    float* messages[AR_MAX_READS];
    const float* dest[AR_MAX_READS];
    Matrices d = {};
    Gates g = {};
    if (reads < 1 || reads > AR_MAX_READS) throw std::runtime_error("1 to 4 reads");
    for (int i = 0; i < reads; ++i) {
        messages[i] = msg + size_t(i) * m * h;
        dest[i] = g.dest[i] = gates[i].dest;
        d.p[i] = gates[i].down, g.forget[i] = gates[i].forget, g.gain[i] = gates[i].gain, g.out[i] = out[i];
    }
    run_read<PAIR>(r, dest, messages, pair, s);
    if (!on_tensor_cores(m, h, reads)) launch(h % 4 ? down<false> : down<true>, dim3(rank, up(m, DOWN_TOKENS), reads), 256, 0, 1, s, d, pair, m, h, rank, z);
    else tiles(d.p, rank, 2 * h, pair, m, reads, z, at, s);
    if (m * reads <= 256) launch_gate<1>(g, z, msg, m, h, rank, reads, s);
    else launch_gate<4>(g, z, msg, m, h, rank, reads, s);
}

thread_local std::string g_error;

template <class F>
int guard(F f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return 1;
    }
}

}  // namespace
}  // namespace attention_residuals

using namespace attention_residuals;

extern "C" {
const char* attention_residuals_error() { return g_error.c_str(); }

int attention_residuals_read(const ar_read* r, float* const* out, cudaStream_t s) {
    return guard([&] { run_read<ONLY>(*r, nullptr, out, nullptr, s); });
}
int attention_residuals_read_norm(const ar_read* r, const float* const* norm, float* const* out, cudaStream_t s) {
    return guard([&] { run_read<NORM>(*r, norm, out, nullptr, s); });
}
size_t attention_residuals_merge_scratch_bytes(int m, int h, int rank, int reads) {
    return whole(sizeof(float) * reads * m * h) + whole(sizeof(uint16_t) * reads * m * (up(2 * h, 8) * 8)) + whole(sizeof(float) * reads * m * rank) +
           (on_tensor_cores(m, h, reads) ? tiles_scratch_bytes(m, rank, reads) : 0);
}
int attention_residuals_merge_bf16(const ar_read* r, const ar_gate* gate, int rank, float* const* out, void* scratch, cudaStream_t s) {
    return guard([&] { merge(*r, gate, rank, out, scratch, s); });
}
}
