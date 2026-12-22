// The sparse attention index on CUDA. Formulas and shapes: ../../SPEC.md; interface: sparse_index_cuda.h.
//
// Scores: a block holds one token's queries and a tile of keys in shared memory. A thread multiplies 8
// heads by 8 keys at a time, so that each value it loads is used 8 times; with fewer uses, shared memory
// rather than arithmetic is the limit.
//
// Choice: one block a token sorts its scores into bins of equal width, finds the k-th best in its bin by
// its bits, 11 at a time from the top, and writes the positions in order. If the scores are too uneven for
// such bins, or tied, the bits alone do it.
#include "sparse_index_cuda.h"

#include <climits>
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

thread_local std::string g_err;

bool pdl_available() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9;
}

// kernel<<<grid, block, smem, stream>>>(args...) as a dependent launch. Errors stay for cudaGetLastError.
template <typename... KArgs, typename... Args>
void pdl_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl_available() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

constexpr int LANE_HEADS = 8;     // lanes side by side over the heads; the 4 rows of them take different keys
constexpr int LANE_KEYS = 8;      // keys of one lane
constexpr int WARP_KEYS = 32;     // keys of a warp
constexpr int SLICE = 4;          // of a key, the float4s in shared memory at a time
constexpr int EVERY = INT_MIN;    // `skip` of k_score: score every token, and fill what it does not see

// Block (t, b) scores token t against the tiles b, b + gridDim.y, ... of blockDim.x keys each. HI: heads
// of one lane, heads / 8 rounded up. Tokens that see at most `skip` positions are left out.
template <int HI>
__global__ void k_score(const float* __restrict__ q, const float* __restrict__ w, const float* __restrict__ keys,
                        const int* __restrict__ visible, int n, int heads, int dim, float scale, int skip,
                        float* __restrict__ scores) {
    PDL_WAIT();
    // All queries, [dim / 4][head], and a slice of the tile's keys, [SLICE][key]. The odd strides spread
    // the rows over the banks when they are written; a warp reads 8 or 4 neighbours of one row.
    extern __shared__ __align__(16) float4 shared[];
    const int t = int(blockIdx.x), tid = int(threadIdx.x), tile = int(blockDim.x), lane = tid & 31;
    const int seen = visible[t], d4 = dim / 4, qs = HI * LANE_HEADS + 1, ks = tile + 1;
    const bool fill = skip == EVERY;
    if (seen <= skip) return;
    float* out = scores + size_t(t) * n;
    const int end = fill ? n : seen;
    float4* sq = shared;
    float4* sk = shared + size_t(d4) * qs;
    if ((long long)blockIdx.y * tile < seen) {
        const float4* from = reinterpret_cast<const float4*>(q + size_t(t) * heads * dim);
        for (int i = tid; i < HI * LANE_HEADS * d4; i += tile)
            sq[(i % d4) * qs + i / d4] = i < heads * d4 ? from[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int head = lane & (LANE_HEADS - 1);
    const int key = lane / LANE_HEADS + (tid >> 5) * (WARP_KEYS / LANE_KEYS), key_step = tile / LANE_KEYS;
    float weight[HI];
#pragma unroll
    for (int i = 0; i < HI; ++i) {
        const int h = head + i * LANE_HEADS;
        weight[i] = h < heads ? w[size_t(t) * heads + h] : 0.f;
    }
    for (long long at = (long long)blockIdx.y * tile; at < end; at += (long long)gridDim.y * tile) {
        const int first = int(at);
        if (first >= seen) {  // only when filling
            if (tid < n - first) out[first + tid] = -INFINITY;
            continue;
        }
        const float4* from = reinterpret_cast<const float4*>(keys + size_t(first) * dim);
        const int have = min(tile, seen - first);
        float dot[HI][LANE_KEYS] = {};
        for (int d0 = 0; d0 < d4; d0 += SLICE) {
            __syncthreads();
            for (int i = tid; i < tile * SLICE; i += tile) {
                const int j = i / SLICE, d = d0 + i % SLICE;
                if (j < have && d < d4) sk[(i % SLICE) * ks + j] = from[size_t(j) * d4 + d];
            }
            __syncthreads();
            for (int d = 0; d < SLICE && d0 + d < d4; ++d) {
                float4 kv[LANE_KEYS];
#pragma unroll
                for (int j = 0; j < LANE_KEYS; ++j) kv[j] = sk[d * ks + key + j * key_step];
#pragma unroll
                for (int i = 0; i < HI; ++i) {
                    const float4 v = sq[(d0 + d) * qs + head + i * LANE_HEADS];
#pragma unroll
                    for (int j = 0; j < LANE_KEYS; ++j)
                        dot[i][j] = fmaf(v.w, kv[j].w, fmaf(v.z, kv[j].z, fmaf(v.y, kv[j].y, fmaf(v.x, kv[j].x, dot[i][j]))));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < LANE_KEYS; ++j) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < HI; ++i) s = fmaf(fmaxf(dot[i][j], 0.f), weight[i], s);
#pragma unroll
            for (int o = LANE_HEADS / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const int p = key + j * key_step;  // of the tile
            if (head == 0 && p < n - first) {
                if (p < have) out[first + p] = s * scale;
                else if (fill) out[first + p] = -INFINITY;
            }
        }
    }
}

// Larger score, larger key. 0 for a score that may not be chosen (-infinity, NaN), and for no other.
__device__ __forceinline__ uint32_t order(float v) {
    if (!(v > -INFINITY)) return 0u;
    const uint32_t u = __float_as_uint(v + 0.f);  // -0 becomes 0: they are equal
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

constexpr int DIGIT = 11, BINS = 1 << DIGIT;

// Sum of v over the warps before this one. sum: shared, one a warp. Every lane passes the same v.
__device__ __forceinline__ int warps_before(int v, int* sum) {
    const int warp = int(threadIdx.x) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sum[warp] = v;
    __syncthreads();
    int r = 0;
    for (int i = 0; i < warp; ++i) r += sum[i];
    return r;
}

// What a choice needs of its shared memory.
struct Select {
    uint32_t bins[BINS];
    uint32_t near[BINS];  // keys close to the k-th best
    int sum[32];
    uint32_t prefix;
    int want, count, bin;
};

// The bin, from the highest down, that holds the want-th key, and that key's rank inside it, into
// S.bin and S.want. Returns how many keys the bins hold; if fewer than `want`, neither is set.
__device__ __forceinline__ int find_bin(Select& S, int want) {
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5, warps = int(blockDim.x) >> 5;
    // Warps take runs of rows of 32 bins, best first. The one whose run holds the key finds it.
    const int rows = BINS / 32 / warps;
    int mine = 0;
    for (int r = 0; r < rows; ++r) mine += int(S.bins[BINS - 1 - (warp * rows + r) * 32 - lane]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, o);
    int before = warps_before(mine, S.sum), total = 0;
    for (int i = 0; i < warps; ++i) total += S.sum[i];
    __syncthreads();
    if (before < want && want <= before + mine) {
        for (int r = 0; before < want; ++r) {
            const int bin = BINS - 1 - (warp * rows + r) * 32 - lane;
            const int c = int(S.bins[bin]);
            int upto = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, upto, o);
                if (lane >= o) upto += u;
            }
            upto += before;
            if (upto - c < want && want <= upto) {
                S.bin = bin;
                S.want = want - (upto - c);
            }
            before = __shfl_sync(0xffffffffu, upto, 31);
        }
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ void clear_bins(Select& S) {
    __syncthreads();
    for (int i = int(threadIdx.x); i < BINS; i += int(blockDim.x)) S.bins[i] = 0;
    __syncthreads();
}

constexpr int AHEAD = 8;  // loads a thread has under way at once: one at a time, a pass is mostly waiting

// f(score) for the scores this thread takes of s[0, n).
template <class F>
__device__ __forceinline__ void each_score(const float* __restrict__ s, int n, F f) {
    const int threads = int(blockDim.x);
    for (long long i = int(threadIdx.x); i < n; i += AHEAD * threads) {
        float v[AHEAD];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) v[j] = i + j * threads < n ? s[i + j * threads] : -INFINITY;
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) f(v[j]);
    }
}

// The want-th largest of the nonzero keys that each_key(f) passes to f, by 11 bits at a time from the top. `want`
// becomes how many of the keys equal to it are among the want largest. 0 if there are fewer than `want`.
template <class F>
__device__ __forceinline__ uint32_t kth_key(Select& S, F each_key, int& want) {
    uint32_t prefix = 0;
    for (int shift = 32 - DIGIT, above = 32;; above = shift, shift = max(0, shift - DIGIT)) {
        // Bits from `above` up are known. The last digit takes one of them in again.
        clear_bins(S);
        each_key([&](uint32_t key) {
            if (key && (above == 32 || (key >> above) == (prefix >> above)))
                atomicAdd(&S.bins[(key >> shift) & (BINS - 1)], 1u);
        });
        __syncthreads();
        const int total = find_bin(S, want);
        if (above == 32 && total < want) return want = 0;
        prefix |= uint32_t(S.bin) << shift;
        want = S.want;
        if (shift == 0) return prefix;
    }
}

// Block t chooses for token t. `all_if_few`: the scores of a token that sees at most k positions were
// not computed, and it takes them all.
__global__ void k_select(const float* __restrict__ scores, const int* __restrict__ visible, int n, int k, int all_if_few,
                         int* __restrict__ idx) {
    PDL_WAIT();
    __shared__ Select S;
    int* const sum = S.sum;
    const int t = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    const int lane = tid & 31, warp = tid >> 5, warps = threads >> 5;
    const int seen = visible[t];
    const float* s = scores + size_t(t) * n;
    int* out = idx + size_t(t) * k;
    if (all_if_few && seen <= k) {
        for (int i = tid; i < k; i += threads) out[i] = i < seen ? i : -1;
        return;
    }

    // Find the k-th best key: every larger one is chosen, and the first `want` positions that have it.
    // Key 0 if there is no k-th: then every key is chosen.
    //
    // Bins of equal width between the smallest and the largest score usually leave few keys in the bin of
    // the k-th; those go to shared memory. Rounding cannot reorder two scores' bins.
    float lo = INFINITY, hi = -INFINITY;
    each_score(s, seen, [&](float v) {
        if (v > -INFINITY) lo = fminf(lo, v), hi = fmaxf(hi, v);
    });
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if (lane == 0) S.near[warp] = __float_as_uint(lo), S.near[32 + warp] = __float_as_uint(hi);
    __syncthreads();
    for (int i = 0; i < warps; ++i)
        lo = fminf(lo, __uint_as_float(S.near[i])), hi = fmaxf(hi, __uint_as_float(S.near[32 + i]));
    const float per = float(BINS - 1) / (hi - lo);
    const auto bin_of = [=](float v) { return min(BINS - 1, int((v - lo) * per)); };
    uint32_t kth = 0;
    int want = k;
    bool found = false;
    if (hi > lo && hi - lo < INFINITY && per < INFINITY) {
        clear_bins(S);
        each_score(s, seen, [&](float v) {
            if (v > -INFINITY) atomicAdd(&S.bins[bin_of(v)], 1u);
        });
        __syncthreads();
        if (find_bin(S, want) < want) {
            want = 0;
            found = true;
        } else {
            const int bin = S.bin, inside = int(S.bins[bin]);
            if (inside <= BINS) {
                want = S.want;
                __syncthreads();
                if (tid == 0) S.count = 0;
                __syncthreads();
                each_score(s, seen, [&](float v) {
                    if (v > -INFINITY && bin_of(v) == bin) S.near[atomicAdd(&S.count, 1)] = order(v);
                });
                __syncthreads();
                const auto each_near = [&](auto f) {
                    for (int i = tid; i < inside; i += threads) f(S.near[i]);
                };
                kth = kth_key(S, each_near, want);
                found = true;
            }
        }
    }
    if (!found) {
        const auto each = [&](auto f) { each_score(s, seen, [&](float v) { f(order(v)); }); };
        kth = kth_key(S, each, want);
    }

    // Warps take runs of 32 positions, in order.
    const int rows = (seen + 31) / 32, each = (rows + warps - 1) / warps;
    const int r0 = min(rows, warp * each), r1 = min(rows, r0 + each);
    const auto load = [&](int r, uint32_t (&key)[AHEAD]) {
        float v[AHEAD];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
            const long long i = (long long)(r + j) * 32 + lane;
            v[j] = r + j < r1 && i < seen ? s[i] : -INFINITY;
        }
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) key[j] = order(v[j]);
    };
    // Positions that do not exist have key 0. They count as equal only when kth is 0, and then `want` is 0.
    int larger = 0, equal = 0;
    for (int r = r0; r < r1; r += AHEAD) {
        uint32_t key[AHEAD];
        load(r, key);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) larger += key[j] > kth, equal += key[j] == kth;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        larger += __shfl_xor_sync(0xffffffffu, larger, o);
        equal += __shfl_xor_sync(0xffffffffu, equal, o);
    }
    int gt = warps_before(larger, sum), eq = warps_before(equal, sum);
    const uint32_t lower = (1u << lane) - 1u;
    for (int r = r0; r < r1; r += AHEAD) {
        uint32_t key[AHEAD];
        load(r, key);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
            const uint32_t gm = __ballot_sync(0xffffffffu, key[j] > kth), em = __ballot_sync(0xffffffffu, key[j] == kth);
            const int e = eq + __popc(em & lower);  // equal keys before this position
            if (key[j] > kth || (key[j] == kth && e < want)) out[gt + __popc(gm & lower) + min(e, want)] = (r + j) * 32 + lane;
            gt += __popc(gm);
            eq += __popc(em);
        }
    }
    if (!kth) {
        __syncthreads();
        if (tid == threads - 1) S.count = gt;  // the last warp's count is the total
        __syncthreads();
        for (int i = S.count + tid; i < k; i += threads) out[i] = -1;
    }
}

template <class F>
int guard(F&& f) {
    try {
        f();
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

void check_shape(int m, int n, int heads, int dim) {
    if (m < 1 || m > 65535 || n < 1) throw std::runtime_error("1 to 65,535 tokens and at least one position");
    if (heads < 1 || heads > 64) throw std::runtime_error("1 to 64 heads");
    if (dim < 4 || dim > 256 || dim % 4) throw std::runtime_error("dim must be a multiple of 4 up to 256");
}

void launch_score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads, int dim,
                  float scale, int skip, float* scores, cudaStream_t stream) {
    // Larger tiles reuse the queries more; smaller ones make enough blocks to fill a card when there is little to do.
    int threads = 256;
    while (threads > 64 && (long long)m * n < 192ll * threads) threads /= 2;
    const int tiles = (n - 1) / threads + 1;
    const int most = m >= 1024 ? 8 : 8192 / m;  // enough blocks to fill a card, few enough to reuse the queries
    const int hi = heads <= 8 ? 1 : heads <= 16 ? 2 : heads <= 32 ? 4 : 8;
    const auto kernel = hi == 1 ? k_score<1> : hi == 2 ? k_score<2> : hi == 4 ? k_score<4> : k_score<8>;
    const size_t smem = (size_t(dim / 4) * (hi * LANE_HEADS + 1) + size_t(SLICE) * (threads + 1)) * sizeof(float4);
    // A block gets more than 48 KB only if the kernel's attribute allows it.
    if (smem > 48 * 1024 && cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) != cudaSuccess)
        throw std::runtime_error("this card has too little shared memory for " + std::to_string(heads) + " heads of " +
                                 std::to_string(dim));
    pdl_launch(kernel, dim3(m, tiles < most ? tiles : most), threads, smem, stream, q, w, keys, visible, n, heads, dim, scale,
               skip, scores);
}

}  // namespace

extern "C" {

const char* sparse_index_cuda_error() { return g_err.c_str(); }

int sparse_index_cuda_score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads,
                            int dim, float scale, float* scores, cudaStream_t stream) {
    return guard([&] {
        check_shape(m, n, heads, dim);
        launch_score(q, w, keys, visible, m, n, heads, dim, scale, EVERY, scores, stream);
    });
}

int sparse_index_cuda_select(const float* scores, const int* visible, int m, int n, int k, int* idx, cudaStream_t stream) {
    return guard([&] {
        check_shape(m, n, 1, 4);
        if (k < 1) throw std::runtime_error("k must be at least 1");
        pdl_launch(k_select, m, 512, 0, stream, scores, visible, n, k, 0, idx);
    });
}

int sparse_index_cuda_index(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads,
                            int dim, int k, float scale, float* scratch, int* idx, cudaStream_t stream) {
    return guard([&] {
        check_shape(m, n, heads, dim);
        if (k < 1) throw std::runtime_error("k must be at least 1");
        if (n > k) launch_score(q, w, keys, visible, m, n, heads, dim, scale, k, scratch, stream);
        pdl_launch(k_select, m, 512, 0, stream, scratch, visible, n, k, 1, idx);
    });
}
}
