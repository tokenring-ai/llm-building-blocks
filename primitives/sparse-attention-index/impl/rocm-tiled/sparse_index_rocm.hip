// The sparse attention index on ROCm. Formulas and shapes: ../../SPEC.md; interface: sparse_index_rocm.h.
//
// Scores: a group holds one token's queries and a tile of keys in its shared memory (LDS). A thread
// multiplies 8 heads by 8 keys at a time, so that each value it loads is used 8 times; with fewer uses,
// the LDS rather than arithmetic is the limit.
//
// Choice: one group a token sorts its scores into bins of equal width, finds the k-th best in its bin by
// its bits, 11 at a time from the top, and writes the positions in order. If the scores are too uneven for
// such bins, or tied, the bits alone do it.
#include "sparse_index_rocm.h"

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string g_err;

// A value that is the same in all lanes, in a scalar register: the compiler cannot know that it is.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
__device__ __forceinline__ void loaded(float& x) { asm volatile("" : "+v"(x)); }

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
// `op` of x over groups of COUNT neighbouring lanes.
template <int COUNT = 32, class T, class F>
__device__ __forceinline__ T over_lanes(T x, F op) {
    if constexpr (COUNT == 1) {
        return x;
    } else {
        return over_lanes<COUNT / 2>(op(x, across<COUNT / 2>(x)), op);
    }
}

constexpr int LANE_HEADS = 8;     // lanes side by side over the heads; the 4 rows of them take different keys
constexpr int LANE_KEYS = 8;      // keys of one lane
constexpr int WAVE_KEYS = 32;     // keys of a wave
constexpr int TILE = 128;         // keys, and threads, of a group
constexpr int SLICE = 8;          // of a key, the float4s in shared memory at a time: a cache line
constexpr int MAX_D4 = 64;        // a query's float4s
constexpr int EVERY = INT_MIN;    // `skip` of k_score: score every token, and fill what it does not see

// p[0 .. 3], of which only `left` exist; the others are 0.
template <bool ODD>
__device__ __forceinline__ float4 load4(const float* p, int left) {
    struct F4 {
        float v[4];
    };
    if (!ODD || left >= 4) {
        const F4 f = *reinterpret_cast<const F4*>(p);
        return make_float4(f.v[0], f.v[1], f.v[2], f.v[3]);
    }
    return make_float4(left > 0 ? p[0] : 0.f, left > 1 ? p[1] : 0.f, left > 2 ? p[2] : 0.f, 0.f);
}

// Group (t, b) scores token t against the tiles b, b + gridDim.y, ... HI: heads of one lane, heads / 8
// rounded up; at most 4 of them if dim is over 128, or the queries do not fit. Tokens that see at most
// `skip` positions are left out. `more`: add to the scores that are there, which are of other heads.
template <int HI, bool ODD>
__global__ void __launch_bounds__(TILE) k_score(const float* __restrict__ q, const float* __restrict__ w,
                                                const float* __restrict__ keys, const int* __restrict__ visible, int n,
                                                int all_heads, int heads, int dim, float scale, int skip, bool more,
                                                float* __restrict__ scores) {
    // All queries, [dim / 4][head], and a slice of the tile's keys, [SLICE][key]. The odd strides spread
    // the rows over the banks when they are written; a wave reads 8 or 4 neighbours of one row.
    constexpr int QS = HI * LANE_HEADS + 1, KS = TILE + 1;
    __shared__ __align__(16) float4 sq[(HI > 4 ? MAX_D4 / 2 : MAX_D4) * QS];
    __shared__ __align__(16) float4 sk[SLICE * KS];
    const int t = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, wave = uniform(tid >> 5);
    const int seen = visible[t], d4 = (dim + 3) / 4;
    const bool fill = skip == EVERY;
    if (seen <= skip) return;
    float* out = scores + size_t(t) * n;
    const int end = fill && !more ? n : seen;
    if ((long long)blockIdx.y * TILE < seen) {
        const float* from = q + size_t(t) * all_heads * dim;
        for (int i = tid; i < HI * LANE_HEADS * d4; i += TILE) {
            const int h = i / d4, d = i % d4;
            sq[d * QS + h] = h < heads ? load4<ODD>(from + size_t(h) * dim + d * 4, dim - d * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    const int head = lane & (LANE_HEADS - 1);
    const int key = lane / LANE_HEADS + wave * (WAVE_KEYS / LANE_KEYS), key_step = TILE / LANE_KEYS;
    float weight[HI];
#pragma unroll
    for (int i = 0; i < HI; ++i) {
        const int h = head + i * LANE_HEADS;
        weight[i] = h < heads ? w[size_t(t) * all_heads + h] : 0.f;
    }
    for (long long at = (long long)blockIdx.y * TILE; at < end; at += (long long)gridDim.y * TILE) {
        const int first = int(at);
        if (first >= seen) {  // only when filling
            if (tid < n - first) out[first + tid] = -INFINITY;
            continue;
        }
        const float* from = keys + size_t(first) * dim;
        const int have = min(TILE, seen - first);
        float dot[HI][LANE_KEYS] = {};
        for (int d0 = 0; d0 < d4; d0 += SLICE) {
            __syncthreads();
            float4 part[SLICE];
#pragma unroll
            for (int i = 0; i < SLICE; ++i) {
                const int j = (tid + i * TILE) / SLICE, d = d0 + tid % SLICE;
                part[i] = load4<ODD>(from + (j < have && d < d4 ? size_t(j) * dim + d * 4 : 0), d < d4 ? dim - d * 4 : 4);
            }
#pragma unroll
            for (int i = 0; i < SLICE; ++i) {
                loaded(part[i].x), loaded(part[i].y), loaded(part[i].z), loaded(part[i].w);
                sk[tid % SLICE * KS + (tid + i * TILE) / SLICE] = part[i];
            }
            __syncthreads();
            for (int d = 0; d < SLICE && d0 + d < d4; ++d) {
                float4 kv[LANE_KEYS];
#pragma unroll
                for (int j = 0; j < LANE_KEYS; ++j) kv[j] = sk[d * KS + key + j * key_step];
#pragma unroll
                for (int i = 0; i < HI; ++i) {
                    const float4 v = sq[(d0 + d) * QS + head + i * LANE_HEADS];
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
            s = over_lanes<LANE_HEADS>(s, [](float a, float b) { return a + b; });
            const int p = key + j * key_step;  // of the tile
            if (head == 0 && p < n - first) {
                if (p < have) out[first + p] = more ? fmaf(s, scale, out[first + p]) : s * scale;
                else if (fill && !more) out[first + p] = -INFINITY;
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

// Sum of v over the waves before this one. sum: shared, one a wave. Every lane passes the same v.
__device__ __forceinline__ int waves_before(int v, int* sum) {
    const int wave = uniform(int(threadIdx.x) >> 5);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sum[wave] = v;
    __syncthreads();
    int r = 0;
    for (int i = 0; i < wave; ++i) r += sum[i];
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
    const int lane = int(threadIdx.x) & 31, wave = uniform(int(threadIdx.x) >> 5), waves = int(blockDim.x) >> 5;
    // Waves take runs of rows of 32 bins, best first. The one whose run holds the key finds it.
    const int rows = BINS / 32 / waves;
    int mine = 0;
    for (int r = 0; r < rows; ++r) mine += int(S.bins[BINS - 1 - (wave * rows + r) * 32 - lane]);
    mine = over_lanes(mine, [](int a, int b) { return a + b; });
    int before = waves_before(mine, S.sum), total = 0;
    for (int i = 0; i < waves; ++i) total += S.sum[i];
    __syncthreads();
    if (before < want && want <= before + mine) {
        for (int r = 0; before < want; ++r) {
            const int bin = BINS - 1 - (wave * rows + r) * 32 - lane;
            const int c = int(S.bins[bin]);
            int upto = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up(upto, o);
                if (lane >= o) upto += u;
            }
            upto += before;
            if (upto - c < want && want <= upto) {
                S.bin = bin;
                S.want = want - (upto - c);
            }
            before = __builtin_amdgcn_readlane(upto, 31);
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
        for (int j = 0; j < AHEAD; ++j) v[j] = s[i + j * threads < n ? i + j * threads : 0];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) loaded(v[j]);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j)
            if (i + j * threads >= n) v[j] = -INFINITY;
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
    __shared__ Select S;
    int* const sum = S.sum;
    const int t = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    const int lane = tid & 31, wave = uniform(tid >> 5), waves = threads >> 5;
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
    lo = over_lanes(lo, [](float a, float b) { return fminf(a, b); });
    hi = over_lanes(hi, [](float a, float b) { return fmaxf(a, b); });
    if (lane == 0) S.near[wave] = __float_as_uint(lo), S.near[32 + wave] = __float_as_uint(hi);
    __syncthreads();
    for (int i = 0; i < waves; ++i)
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

    // Waves take runs of 32 positions, in order.
    const int rows = (seen + 31) / 32, each = (rows + waves - 1) / waves;
    const int r0 = min(rows, wave * each), r1 = min(rows, r0 + each);
    const auto load = [&](int r, uint32_t (&key)[AHEAD]) {
        float v[AHEAD];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
            const long long i = (long long)(r + j) * 32 + lane;
            v[j] = s[r + j < r1 && i < seen ? i : 0];
        }
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) loaded(v[j]);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j)
            if (r + j >= r1 || (long long)(r + j) * 32 + lane >= seen) v[j] = -INFINITY;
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
    larger = over_lanes(larger, [](int a, int b) { return a + b; });
    equal = over_lanes(equal, [](int a, int b) { return a + b; });
    int gt = waves_before(larger, sum), eq = waves_before(equal, sum);
    const uint32_t lower = (1u << lane) - 1u;
    for (int r = r0; r < r1; r += AHEAD) {
        uint32_t key[AHEAD];
        load(r, key);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
            const uint32_t gm = __builtin_amdgcn_ballot_w32(key[j] > kth), em = __builtin_amdgcn_ballot_w32(key[j] == kth);
            const int e = eq + __builtin_popcount(em & lower);  // equal keys before this position
            if (key[j] > kth || (key[j] == kth && e < want)) out[gt + __builtin_popcount(gm & lower) + min(e, want)] = (r + j) * 32 + lane;
            gt += __builtin_popcount(gm);
            eq += __builtin_popcount(em);
        }
    }
    if (!kth) {
        __syncthreads();
        if (tid == threads - 1) S.count = gt;  // the last wave's count is the total
        __syncthreads();
        for (int i = S.count + tid; i < k; i += threads) out[i] = -1;
    }
}

template <class F>
int guard(F&& f) {
    try {
        f();
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

void check_shape(int m, int n, int heads, int dim) {
    if (m < 1 || n < 1 || heads < 1) throw std::runtime_error("at least one token, position and head");
    if (dim < 1 || dim > 4 * MAX_D4) throw std::runtime_error("dim must be 1 to 256");
}

void launch_score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int all_heads,
                  int dim, float scale, int skip, float* scores, hipStream_t stream) {
    const int tiles = (n - 1) / TILE + 1, most = m >= 256 ? 2 : 512 / m;  // enough groups to fill a GPU, few enough
    const dim3 grid(m, tiles < most ? tiles : most);                      // to reuse the queries
    const int pass = dim > 2 * MAX_D4 ? 32 : 64;
    for (int h = 0; h < all_heads; h += pass) {
        const int heads = min(pass, all_heads - h);
        const auto launch = [&](auto kernel) {
            kernel<<<grid, TILE, 0, stream>>>(q + size_t(h) * dim, w + h, keys, visible, n, all_heads, heads, dim, scale, skip,
                                              h > 0, scores);
        };
        const bool odd = dim % 4;
        if (heads <= 8) launch(odd ? k_score<1, true> : k_score<1, false>);
        else if (heads <= 16) launch(odd ? k_score<2, true> : k_score<2, false>);
        else if (heads <= 32) launch(odd ? k_score<4, true> : k_score<4, false>);
        else launch(odd ? k_score<8, true> : k_score<8, false>);
    }
}

constexpr int SELECT_THREADS = 512;

}  // namespace

extern "C" {

const char* sparse_index_rocm_error() { return g_err.c_str(); }

int sparse_index_rocm_score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads,
                            int dim, float scale, float* scores, hipStream_t stream) {
    return guard([&] {
        check_shape(m, n, heads, dim);
        launch_score(q, w, keys, visible, m, n, heads, dim, scale, EVERY, scores, stream);
    });
}

int sparse_index_rocm_select(const float* scores, const int* visible, int m, int n, int k, int* idx, hipStream_t stream) {
    return guard([&] {
        check_shape(m, n, 1, 1);
        if (k < 1) throw std::runtime_error("k must be at least 1");
        k_select<<<m, SELECT_THREADS, 0, stream>>>(scores, visible, n, k, 0, idx);
    });
}

int sparse_index_rocm_index(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads,
                            int dim, int k, float scale, float* scratch, int* idx, hipStream_t stream) {
    return guard([&] {
        check_shape(m, n, heads, dim);
        if (k < 1) throw std::runtime_error("k must be at least 1");
        if (n > k) launch_score(q, w, keys, visible, m, n, heads, dim, scale, k, scratch, stream);
        k_select<<<m, SELECT_THREADS, 0, stream>>>(scratch, visible, n, k, 1, idx);
    });
}
}
