// See qwen_sparse_attention_rocm.h.
//
// score:      a block holds the queries of some tokens in its shared memory (LDS) and walks over the keys. Each value a thread
//             loads is used 8 times; with fewer uses the LDS rather than arithmetic is the limit.
// score_bf16: the same walk on the matrix instruction for bfloat16 (WMMA), 64 queries by 64 keys to a wave.
// select:     a block a token: bins of equal width find the neighbourhood of the last block that is chosen, its bits, 11 at a
//             time, the block itself.
// attend:     a block takes a token, up to 16 of the query heads that share a head of the cache, and a piece of the token's list.
//             It walks over the piece once, 16 positions at a time: logits, exponentials and the weighted sums. Both products run
//             on the matrix instruction for float16 with float32 sums. A query or a weight is the sum of two float16 numbers,
//             x = high + low, and so is a float32 or Q8_0 number of the cache; the others are one, after a power of two that
//             keeps them in range. (Of two low parts the product is left out; it is below 2^-22 of the whole.)
// attend_f16: the same walk with one float16 number for each, as the operation defines, and not in pieces.
#include "qwen_sparse_attention_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

enum { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };

thread_local std::string g_err;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Short16 = short __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- Lanes ----

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }
// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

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

// __syncthreads() would also throw away the first-level cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Two halves of an operand of the matrix instruction
template <class T>
__device__ __forceinline__ T operand(const uint16_t* p) {
    struct Two {
        uint4 a, b;
    } two = {reinterpret_cast<const uint4*>(p)[0], reinterpret_cast<const uint4*>(p)[1]};
    return __builtin_bit_cast(T, two);
}
// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ Float8 multiply(Short16 a, Short16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }

// ---- score ----

struct ScoreJob {
    const float *q, *keys;
    const int* visible;
    float* scores;
    int m, blocks, ratio, heads, dim;
};

__device__ __forceinline__ float4 load4(const float* p) {
    struct F4 {
        float v[4];
    };
    const F4 f = *reinterpret_cast<const F4*>(p);
    return make_float4(f.v[0], f.v[1], f.v[2], f.v[3]);
}

constexpr int SLICE = 8;  // float4s of a key in shared memory at a time

// For many tokens and 1, 2, 4 or 8 heads. Grid (tiles of tokens, parts of the keys). A thread takes 8 queries, which are all
// heads of 8 / HEADS tokens, and 8 keys.
template <int HEADS, int QUERIES>
__global__ void __launch_bounds__(QUERIES * 2) k_score(ScoreJob a) {
    constexpr int KEYS = 128, THREADS = QUERIES * 2, MINE = 8 / HEADS, MAX_D4 = 4096 / 2 / QUERIES;
    __shared__ __align__(16) float4 sq[MAX_D4][QUERIES + 1], sk[SLICE][KEYS + 1];
    const int tid = threadIdx.x, x = tid % 16, y = tid / 16, d4 = a.dim / 4;
    const int t0 = blockIdx.x * (QUERIES / HEADS), rows = min(QUERIES, (a.m - t0) * HEADS);
    for (int i = tid; i < QUERIES * d4; i += THREADS) {
        const int r = i / d4, d = i % d4;
        sq[d][r] = r < rows ? load4(a.q + (size_t(t0) * HEADS + r) * a.dim + d * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    int whole[MINE], most = 0;  // blocks that a token sees
    for (int t = t0; t < min(a.m, t0 + QUERIES / HEADS); ++t) most = max(most, a.visible[t] / a.ratio);
#pragma unroll
    for (int i = 0; i < MINE; ++i) whole[i] = t0 + y * MINE + i < a.m ? a.visible[t0 + y * MINE + i] / a.ratio : 0;
    most = min(most, a.blocks);
    for (long long at = (long long)blockIdx.y * KEYS; at < a.blocks; at += (long long)gridDim.y * KEYS) {
        const int b0 = int(at), have = min(KEYS, most - b0);
        const float* from = a.keys + size_t(b0) * a.dim;
        float dot[8][8] = {};
        if (have > 0) {
            for (int d0 = 0; d0 < d4; d0 += SLICE) {
                constexpr int EACH = SLICE * KEYS / THREADS;
                barrier();
                float4 part[EACH];
#pragma unroll
                for (int i = 0; i < EACH; ++i) {
                    const int j = (tid + i * THREADS) / SLICE, d = d0 + tid % SLICE;
                    part[i] = load4(from + (j < have && d < d4 ? size_t(j) * a.dim + d * 4 : 0));
                }
#pragma unroll
                for (int i = 0; i < EACH; ++i) {
                    loaded(part[i].x), loaded(part[i].y), loaded(part[i].z), loaded(part[i].w);
                    sk[tid % SLICE][(tid + i * THREADS) / SLICE] = part[i];
                }
                barrier();
                for (int d = 0; d < SLICE && d0 + d < d4; ++d) {
                    float4 key[8], q[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) key[j] = sk[d][x + 16 * j];
#pragma unroll
                    for (int i = 0; i < 8; ++i) q[i] = sq[d0 + d][y * 8 + i];
                    // A channel at a time, so that two instructions in a row do not depend on each other.
#pragma unroll
                    for (int c = 0; c < 4; ++c)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const auto of = [c](const float4& f) { return c == 0 ? f.x : c == 1 ? f.y : c == 2 ? f.z : f.w; };
                                dot[i][j] = fmaf(of(q[i]), of(key[j]), dot[i][j]);
                            }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MINE; ++i) {
            const int t = t0 + y * MINE + i;
            if (t >= a.m) continue;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int b = b0 + x + 16 * j;
                float s = 0.f;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) s += fmaxf(dot[i * HEADS + h][j], 0.f);
                if (b < a.blocks) a.scores[size_t(t) * a.blocks + b] = b < whole[i] ? s : -INFINITY;
            }
        }
    }
}

// For a few tokens, or any number of heads. Grid (tokens, parts of the keys). The lanes stand side by side over 8 heads, their 4
// rows take different keys. HI: heads of a lane, heads / 8 rounded up. All channels of more than 32 queries have no room in the
// shared memory: those come as the keys do.
template <int HI>
__global__ void __launch_bounds__(128) k_score_token(ScoreJob a) {
    constexpr int KEYS = 128, THREADS = 128, HEADS = 8, MINE = 8, MAX_D4 = 64, ROW = HI * HEADS + 1;
    constexpr bool WHOLE = HI <= 4;
    __shared__ __align__(16) float4 sq[(WHOLE ? MAX_D4 : SLICE) * ROW], sk[SLICE][KEYS + 1];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, d4 = a.dim / 4, head = lane & (HEADS - 1), key = lane / HEADS + (tid >> 5) * 4;
    const int seen = min(a.visible[t] / a.ratio, a.blocks);
    float* out = a.scores + size_t(t) * a.blocks;
    const auto stage = [&](int d0, int count) {
        for (int i = tid; i < HI * HEADS * count; i += THREADS) {
            const int h = i / count, d = d0 + i % count;
            sq[(d - d0) * ROW + h] = h < a.heads && d < d4 ? load4(a.q + (size_t(t) * a.heads + h) * a.dim + d * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    if (WHOLE) stage(0, d4);
    for (long long at = (long long)blockIdx.y * KEYS; at < a.blocks; at += (long long)gridDim.y * KEYS) {
        const int first = int(at), have = min(KEYS, seen - first);
        if (have <= 0) {
            if (tid < a.blocks - first) out[first + tid] = -INFINITY;
            continue;
        }
        const float* from = a.keys + size_t(first) * a.dim;
        float dot[HI][MINE] = {};
        for (int d0 = 0; d0 < d4; d0 += SLICE) {
            constexpr int EACH = SLICE * KEYS / THREADS;
            barrier();
            float4 part[EACH];
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
                const int j = (tid + i * THREADS) / SLICE, d = d0 + tid % SLICE;
                part[i] = load4(from + (j < have && d < d4 ? size_t(j) * a.dim + d * 4 : 0));
            }
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
                loaded(part[i].x), loaded(part[i].y), loaded(part[i].z), loaded(part[i].w);
                sk[tid % SLICE][(tid + i * THREADS) / SLICE] = part[i];
            }
            if (!WHOLE) stage(d0, SLICE);
            barrier();
            for (int d = 0; d < SLICE && d0 + d < d4; ++d) {
                float4 k[MINE];
#pragma unroll
                for (int j = 0; j < MINE; ++j) k[j] = sk[d][key + 16 * j];
#pragma unroll
                for (int i = 0; i < HI; ++i) {
                    const float4 v = sq[(WHOLE ? d0 + d : d) * ROW + head + i * HEADS];
#pragma unroll
                    for (int j = 0; j < MINE; ++j) dot[i][j] = fmaf(v.w, k[j].w, fmaf(v.z, k[j].z, fmaf(v.y, k[j].y, fmaf(v.x, k[j].x, dot[i][j]))));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MINE; ++j) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < HI; ++i) s += fmaxf(dot[i][j], 0.f);
            s = over_lanes<HEADS>(s, [](float x, float y) { return x + y; });
            const int p = key + 16 * j;
            if (head == 0 && first + p < a.blocks) out[first + p] = p < have ? s : -INFINITY;
        }
    }
}

// Two float32 numbers rounded to bfloat16, halves to even
__device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
    const auto round = [](float x) {
        const uint32_t u = __float_as_uint(x);
        return (u + 0x7fffu + (u >> 16 & 1)) >> 16;
    };
    return round(a) | round(b) << 16;
}

// Grid (tiles of tokens, parts of the keys). A wave takes ROWS queries, all heads of ROWS / heads tokens, and 64 keys. H: the heads,
// or 0 for any number. WQ: of ROWS queries in a block, for each of which there are 4 waves.
template <int H, int WQ, int ROWS>
__global__ void __launch_bounds__(WQ * 128) k_score_bf16(ScoreJob a) {
    constexpr int WK = 4, THREADS = WQ * WK * 32, KEYS = 64 * WK, WIDE = 32;  // WIDE: channels at a time
    __shared__ __align__(16) uint16_t sq[WQ * ROWS][WIDE + 8], sk[KEYS][WIDE + 8];
    const int tid = threadIdx.x, lane = tid & 31, r = lane & 15, odd = lane >> 4, wave = uniform(tid >> 5), wq = wave % WQ, wk = wave / WQ;
    const int heads = H ? H : a.heads, tokens = ROWS / heads, t0 = blockIdx.x * WQ * tokens, t1 = min(a.m, t0 + WQ * tokens);
    int most = 0;
    for (int t = t0; t < t1; ++t) most = max(most, a.visible[t] / a.ratio);
    most = min(most, a.blocks);
    const int first_token = t0 + wq * tokens;
    for (long long at = (long long)blockIdx.y * KEYS; at < a.blocks; at += (long long)gridDim.y * KEYS) {
        const int b0 = int(at), have = min(KEYS, most - b0), mine = b0 + wk * 64;
        const float* from = a.keys + size_t(b0) * a.dim;
        Float8 dot[ROWS / 16][4];  // [queries / 16][keys / 16]
#pragma unroll
        for (auto& row : dot)
#pragma unroll
            for (Float8& x : row) x = Float8(0.f);
        if (have > 0) {
            for (int d0 = 0; d0 < a.dim; d0 += WIDE) {
                constexpr int EACH = KEYS * WIDE / 4 / THREADS, EACH_Q = WQ * ROWS * WIDE / 4 / THREADS;
                barrier();
                float4 part[EACH], query[EACH_Q];
#pragma unroll
                for (int i = 0; i < EACH_Q; ++i) {  // read again for every 256 keys, from the L2 cache
                    const int row = (tid + THREADS * i) / (WIDE / 4), d = d0 + tid % (WIDE / 4) * 4, t = t0 + row / ROWS * tokens + row % ROWS / heads;
                    const bool real = row % ROWS < tokens * heads && t < a.m && d < a.dim;
                    query[i] = load4(a.q + (real ? (size_t(t) * heads + row % ROWS % heads) * a.dim + d : 0));
                    if (!real) query[i] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
                for (int i = 0; i < EACH; ++i) {
                    const int j = (tid + THREADS * i) / (WIDE / 4), d = d0 + tid % (WIDE / 4) * 4;
                    part[i] = load4(from + (j < have && d < a.dim ? size_t(j) * a.dim + d : 0));
                }
#pragma unroll
                for (int i = 0; i < EACH; ++i) {
                    loaded(part[i].x), loaded(part[i].y), loaded(part[i].z), loaded(part[i].w);
                    *reinterpret_cast<uint2*>(&sk[(tid + THREADS * i) / (WIDE / 4)][tid % (WIDE / 4) * 4]) = {bf16_pair(part[i].x, part[i].y), bf16_pair(part[i].z, part[i].w)};
                }
#pragma unroll
                for (int i = 0; i < EACH_Q; ++i)
                    *reinterpret_cast<uint2*>(&sq[(tid + THREADS * i) / (WIDE / 4)][tid % (WIDE / 4) * 4]) = {bf16_pair(query[i].x, query[i].y), bf16_pair(query[i].z, query[i].w)};
                barrier();
                if (first_token >= a.m || mine >= most) continue;
#pragma unroll
                for (int d = 0; d < WIDE; d += 16) {
                    if (d0 + d >= a.dim) break;
                    Short16 q[ROWS / 16], k[4];
#pragma unroll
                    for (int i = 0; i < ROWS / 16; ++i) q[i] = operand<Short16>(&sq[wq * ROWS + 16 * i + r][d]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) k[i] = operand<Short16>(&sk[wk * 64 + 16 * i + r][d]);
                    // The instruction rounds up to 16 times. So it does not add to the whole sum; and a single head, whose errors
                    // no other head evens out, has its channels in four parts.
#pragma unroll
                    for (int share = 0; share < (H == 1 ? 4 : 1); ++share) {
#pragma unroll
                        for (int i = 0; i < ROWS / 16; ++i) {
                            Short16 part = q[i];
                            if (H == 1)
#pragma unroll
                                for (int c = 0; c < 16; ++c)
                                    if (c % 4 != share) part[c] = 0;
#pragma unroll
                            for (int j = 0; j < 4; ++j) dot[i][j] += multiply(part, k[j], Float8(0.f));
                        }
                    }
                }
            }
        }
        // A lane has the queries 16 i + 2 e + odd against key 16 j + r.
        for (int i = 0; i < tokens; ++i) {
            const int t = first_token + i;
            if (t >= a.m) break;
            const int whole = a.visible[t] / a.ratio, e0 = (i * heads + 1 - odd) >> 1, e1 = ((i + 1) * heads + 1 - odd) >> 1;  // its heads
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = 0.f;
#pragma unroll
                for (int e = 0; e < ROWS / 2; ++e) {
                    const bool of = H ? (2 * e + odd) / heads == i : e >= e0 && e < e1;  // no division by a number unknown to the compiler
                    s += of ? fmaxf(dot[e / 8][j][e % 8], 0.f) : 0.f;
                }
                s += across<16>(s);
                const int b = mine + 16 * j + r;
                if (!odd && b < a.blocks) a.scores[size_t(t) * a.blocks + b] = b < whole ? s : -INFINITY;
            }
        }
    }
}

// ---- select ----

// Larger score, larger key, and never 0. Scores are not negative, but 0 may have a sign.
__device__ __forceinline__ uint32_t order(float v) { return v > 0.f ? __float_as_uint(v) + 1 : 1; }

constexpr int DIGIT = 11, BINS = 1 << DIGIT, SELECT_THREADS = 512;

// Sum of v over the waves before this one. sum: shared, one a wave. Every lane passes the same v.
__device__ __forceinline__ int waves_before(int v, int* sum) {
    const int wave = uniform(threadIdx.x >> 5);
    barrier();
    if ((threadIdx.x & 31) == 0) sum[wave] = v;
    barrier();
    int r = 0;
    for (int i = 0; i < wave; ++i) r += sum[i];
    return r;
}

struct Select {
    uint32_t bins[BINS];
    uint32_t near[BINS];  // keys close to the last one chosen
    int sum[SELECT_THREADS / 32];
    int want, count, bin;
};

// The bin, from the highest down, that holds the want-th key, and that key's rank inside it, into S.bin and S.want.
__device__ __forceinline__ void find_bin(Select& S, int want) {
    constexpr int WAVES = SELECT_THREADS / 32, ROWS = BINS / 32 / WAVES;
    // Waves take runs of rows of 32 bins, best first. The one whose run holds the key finds it.
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5);
    int mine = 0;
    for (int r = 0; r < ROWS; ++r) mine += int(S.bins[BINS - 1 - (wave * ROWS + r) * 32 - lane]);
    mine = over_lanes(mine, [](int a, int b) { return a + b; });
    int before = waves_before(mine, S.sum);
    barrier();
    if (before < want && want <= before + mine) {
        for (int r = 0; r < ROWS && before < want; ++r) {
            const int bin = BINS - 1 - (wave * ROWS + r) * 32 - lane;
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
    barrier();
}

__device__ __forceinline__ void clear_bins(Select& S) {
    barrier();
    for (int i = threadIdx.x; i < BINS; i += SELECT_THREADS) S.bins[i] = 0;
    barrier();
}

constexpr int AHEAD = 8;  // loads a thread has under way at once: one at a time, a pass is mostly waiting

// f(score) for the scores this thread takes of s[0, n).
template <class F>
__device__ __forceinline__ void each_score(const float* __restrict__ s, int n, F f) {
    for (long long i = threadIdx.x; i < n; i += AHEAD * SELECT_THREADS) {
        float v[AHEAD];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) v[j] = s[i + j * SELECT_THREADS < n ? i + j * SELECT_THREADS : 0];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) loaded(v[j]);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j)
            if (i + j * SELECT_THREADS < n) f(v[j]);
    }
}

// The want-th largest of the keys that each_key(f) passes to f, by 11 bits at a time from the top. `want` becomes how many of
// the keys equal to it are among the want largest.
template <class F>
__device__ __forceinline__ uint32_t kth_key(Select& S, F each_key, int& want) {
    uint32_t prefix = 0;
    for (int shift = 32 - DIGIT, above = 32;; above = shift, shift = max(0, shift - DIGIT)) {
        // Bits from `above` up are known. The last digit takes one of them in again.
        clear_bins(S);
        each_key([&](uint32_t key) {
            if (above == 32 || (key >> above) == (prefix >> above)) atomicAdd(&S.bins[key >> shift & (BINS - 1)], 1u);
        });
        barrier();
        find_bin(S, want);
        prefix |= uint32_t(S.bin) << shift;
        want = S.want;
        if (shift == 0) return prefix;
    }
}

__global__ void __launch_bounds__(SELECT_THREADS) k_select(const float* __restrict__ scores, const int* __restrict__ visible, int blocks,
                                                           int ratio, int k, int fill, int* __restrict__ idx) {
    __shared__ Select S;
    constexpr int WAVES = SELECT_THREADS / 32;
    const int tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5);
    const int n = visible[blockIdx.x], whole = n / ratio, tail = n % ratio, width = k + ratio - 1;
    const float* s = scores + size_t(blockIdx.x) * blocks;
    int* out = idx + size_t(blockIdx.x) * width;
    if (n <= width) {
        for (int i = tid; i < width; i += SELECT_THREADS) out[i] = i < n ? i : -1;
        return;
    }
    const int places = fill ? width - tail : k, part = places % ratio;
    const int listed = places / ratio + (part ? 1 : 0);  // blocks, the last in rank perhaps in part

    // Find the key of the last block in rank: every larger one is listed, and the first `want` blocks that have it.
    //
    // Bins of equal width between the smallest and the largest score usually leave few keys in the bin of the last; those go to
    // shared memory. Rounding cannot reorder two scores' bins. If the scores are too uneven for this, or tied, the bits alone do it.
    float lo = INFINITY, hi = 0.f;
    each_score(s, whole, [&](float v) { lo = fminf(lo, v), hi = fmaxf(hi, v); });
    lo = over_lanes(lo, [](float a, float b) { return fminf(a, b); });
    hi = over_lanes(hi, [](float a, float b) { return fmaxf(a, b); });
    barrier();
    if (lane == 0) S.near[wave] = __float_as_uint(lo), S.near[WAVES + wave] = __float_as_uint(hi);
    barrier();
#pragma unroll
    for (int i = 0; i < WAVES; ++i) lo = fminf(lo, __uint_as_float(S.near[i])), hi = fmaxf(hi, __uint_as_float(S.near[WAVES + i]));
    const float per = float(BINS - 1) / (hi - lo);
    const auto bin_of = [=](float v) { return min(BINS - 1, int((v - lo) * per)); };
    uint32_t last = 0;
    int want = listed;
    bool found = false;
    if (hi > lo && per < INFINITY && per > 0.f) {
        clear_bins(S);
        each_score(s, whole, [&](float v) { atomicAdd(&S.bins[bin_of(v)], 1u); });
        barrier();
        find_bin(S, want);
        const int bin = S.bin, inside = int(S.bins[bin]), rank = S.want;
        barrier();
        if (inside <= BINS) {
            want = rank;
            if (tid == 0) S.count = 0;
            barrier();
            each_score(s, whole, [&](float v) {
                if (bin_of(v) == bin) S.near[atomicAdd(&S.count, 1)] = order(v);
            });
            barrier();
            last = kth_key(S, [&](auto f) { for (int i = tid; i < inside; i += SELECT_THREADS) f(S.near[i]); }, want);
            found = true;
        }
    }
    if (!found) last = kth_key(S, [&](auto f) { each_score(s, whole, [&](float v) { f(order(v)); }); }, want);

    // Waves take runs of 32 blocks, in order.
    const int rows = divide_up(whole, 32), each = divide_up(rows, WAVES);
    const int r0 = min(rows, wave * each), r1 = min(rows, r0 + each);
    const auto load = [&](int r, uint32_t (&key)[AHEAD]) {  // key 0 where there is no block
        float v[AHEAD];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) v[j] = s[r + j < r1 && (r + j) * 32 + lane < whole ? (r + j) * 32 + lane : 0];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) loaded(v[j]);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) key[j] = r + j < r1 && (r + j) * 32 + lane < whole ? order(v[j]) : 0;
    };
    int larger = 0, equal = 0;
    for (int r = r0; r < r1; r += AHEAD) {
        uint32_t key[AHEAD];
        load(r, key);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) larger += key[j] > last, equal += key[j] == last;
    }
    larger = over_lanes(larger, [](int a, int b) { return a + b; });
    equal = over_lanes(equal, [](int a, int b) { return a + b; });
    int gt = waves_before(larger, S.sum), eq = waves_before(equal, S.sum);
    const uint32_t lower = (1u << lane) - 1u;
    for (int r = r0; r < r1; r += AHEAD) {
        uint32_t key[AHEAD];
        load(r, key);
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
            const uint32_t gm = __builtin_amdgcn_ballot_w32(key[j] > last), em = __builtin_amdgcn_ballot_w32(key[j] == last);
            const int e = eq + __builtin_popcount(em & lower);  // equal keys before this block
            if (key[j] > last || (key[j] == last && e < want)) {
                // Behind the last block in rank the list is shorter by what is missing of it.
                const int missing = part ? ratio - part : 0;
                const int start = (gt + __builtin_popcount(gm & lower) + min(e, want)) * ratio - (e >= want ? missing : 0);
                const int count = key[j] == last && e == want - 1 ? ratio - missing : ratio, block = (r + j) * 32 + lane;
                for (int i = 0; i < count; ++i) out[start + i] = block * ratio + i;
            }
            gt += __builtin_popcount(gm);
            eq += __builtin_popcount(em);
        }
    }
    // The tail follows every complete block.
    for (int i = places + tid; i < width; i += SELECT_THREADS) out[i] = i < places + tail ? whole * ratio + i - places : -1;
}

// ---- attend ----

struct Head {
    float exponent;  // the sums are to be multiplied by 2^exponent
    float sum;       // of the weights
};

struct Job {
    QsaRocmShape s;   // the scale times log2(e): the logits count in powers of two
    QsaRocmCache k, v;
    const float* q;
    const int* idx;
    float* y;
    int piece;    // places of a list in a piece
    int pieces;
    float* part;  // [pieces][m * heads][dim], the sums of a piece, if there are several
    Head* head;   // [pieces][m * heads]
};

constexpr float NOTHING = -1e30f;  // the exponent of a sum that has seen nothing yet

__device__ __forceinline__ uint32_t wave_max(uint32_t x) {
    return over_lanes(x, [](uint32_t a, uint32_t b) { return max(a, b); });
}
__device__ __forceinline__ uint32_t half_bits(float x) { return __builtin_bit_cast(uint16_t, _Float16(x)); }
__device__ __forceinline__ float half_at(uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); }
__device__ __forceinline__ void split(float x, uint32_t& high, uint32_t& low) {
    const _Float16 h = _Float16(x);
    high = __builtin_bit_cast(uint16_t, h);
    low = half_bits(x - float(h));
}
// The power of two that brings `peak` into [2^14, 2^15), as an exponent. For zero, infinity and NaN any will do.
__device__ __forceinline__ int lift(uint32_t peak) { return 14 - (int(peak >> 23 & 255) - 127); }

// How many float16 numbers a key or a value becomes
__host__ __device__ constexpr int key_parts(int type) { return type == F32 ? 2 : 1; }
__host__ __device__ constexpr int value_parts(int type) { return type == F32 || type == Q8_0 ? 2 : 1; }
// Whether the keys or the values of a step have to be scaled to fit
__host__ __device__ constexpr bool lifted(int type) { return type != F16; }
__host__ __device__ constexpr bool key_lifted(int type) { return type == F32 || type == BF16; }

// Eight channels of a row as they are stored.
template <int T>
struct Raw {
    static constexpr int WORDS = T == F32 ? 8 : T == Q8_0 ? 2 : 4;
    uint32_t w[WORDS];
    uint32_t scale;
};
template <int T>
__device__ __forceinline__ void fetch(const QsaRocmCache& c, size_t at, Raw<T>& r) {
    if constexpr (T == Q8_0) {
        const uint2 x = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(c.data) + at);
        r.w[0] = x.x, r.w[1] = x.y;
        r.scale = c.scales[at / 32];
    } else {
        const uint4* p = T == F32 ? reinterpret_cast<const uint4*>(static_cast<const float*>(c.data) + at)
                                  : reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(c.data) + at);
#pragma unroll
        for (int i = 0; i < Raw<T>::WORDS / 4; ++i) {
            const uint4 x = p[i];
            r.w[4 * i] = x.x, r.w[4 * i + 1] = x.y, r.w[4 * i + 2] = x.z, r.w[4 * i + 3] = x.w;
        }
    }
}
// A bound of their magnitudes, as the bits of a float32.
template <int T>
__device__ __forceinline__ uint32_t peak_of(const Raw<T>& r) {
    if (T == Q8_0) return __float_as_uint(half_at(r.scale & 0x7fff) * 128.f);
    uint32_t p = 0;
#pragma unroll
    for (uint32_t w : r.w) p = T == F32 ? max(p, w & 0x7fffffffu) : max(p, max(w & 0x7fff0000u, w << 16 & 0x7fff0000u));
    return p;
}
// Channel i of them times 2^up, as a float16 number or two. A float16 cache is copied.
template <int T>
__device__ __forceinline__ void convert(const Raw<T>& r, int i, int up, uint32_t& high, uint32_t& low) {
    if (T == F16) {
        high = r.w[i / 2] >> (i % 2 * 16) & 0xffff;
    } else if (T == BF16) {
        high = half_bits(__builtin_ldexpf(__uint_as_float(i % 2 ? r.w[i / 2] & 0xffff0000u : r.w[i / 2] << 16), up));
    } else if (T == Q8_0) {
        split(__builtin_ldexpf(half_at(r.scale), up) * float(int8_t(r.w[i / 4] >> (i % 4 * 8))), high, low);
    } else {
        split(__builtin_ldexpf(__uint_as_float(r.w[i]), up), high, low);
    }
}

constexpr int WIDE = 64;  // channels whose queries and sums a wave keeps
constexpr int STEP = 16;  // places of a list

// Grid (tokens, kv_heads * tiles of query heads, pieces): neighbouring blocks read lists that are much the same, at about the
// same time. A wave has 16 queries and WIDE of their channels; it computes its channels' part of the logits, then exponentials,
// and then its channels of the sums. In between the W waves swap what they have through the LDS. K, V: types of the cache.
// ROUNDED: attend_f16.
template <int K, int V, int W, bool ROUNDED>
__global__ void __launch_bounds__(W * 32) walk(Job job) {
    constexpr int WIDTH = WIDE * W, THREADS = W * 32, HALF = STEP / 2;
    constexpr int CHUNKS = HALF * WIDTH / 8, EACH = divide_up(CHUNKS, THREADS);  // of 2 places and 8 channels; a thread's
    // Of the exponentials in its lanes a wave computes a share, or all of them where that does not divide.
    constexpr bool SHARED = W == 2 || W == 4;
    constexpr int OWN = SHARED ? HALF / W : HALF;
    // The gaps are there because the LDS has 32 banks of 4 bytes, and takes a cycle for each lane that wants the same one.
    constexpr int GAP = 8, PK = key_parts(K), PV = value_parts(V), PQ = ROUNDED ? 1 : 2;
    __shared__ __align__(16) uint16_t ks[PK][STEP][WIDTH + GAP], vs[PV][WIDTH / 8][8 * (STEP + GAP) + GAP];
    const auto value_at = [&](int part, int channel, int key) { return &vs[part][channel / 8][channel % 8 * (STEP + GAP) + key]; };
    __shared__ __align__(16) float key_scales[K == Q8_0 ? WIDTH / 32 : 1][2][8];  // of places 2 i + {0, 1}
    __shared__ uint32_t peaks[2][W];
    __shared__ float swap_logits[W][HALF][32];
    __shared__ __align__(16) uint32_t swap_weights[PQ][16][HALF + GAP / 2];

    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4, share = uniform(me >> 5), dim = job.s.dim;
    const int group = job.s.heads / job.s.kv_heads, tiles = divide_up(group, 16), kv = blockIdx.y / tiles, head = blockIdx.y % tiles * 16 + r;
    const int *list = job.idx + size_t(blockIdx.x) * job.s.k, begin = blockIdx.z * job.piece, end = min(begin + job.piece, job.s.k);
    const bool live = head < group;  // the lane has a query
    const size_t query = size_t(blockIdx.x) * job.s.heads + kv * group + (live ? head : 0);
    const auto turn = [&](int i) { return SHARED ? (i + share * OWN) % HALF : i; };

    Half16 q[WIDE / 16][PQ];
    int query_lift = 0;
    {
        float4 x[WIDE / 4];
#pragma unroll
        for (int i = 0; i < WIDE / 4; ++i) {
            const int c = share * WIDE + 4 * i;
            x[i] = live && c < dim ? *reinterpret_cast<const float4*>(job.q + query * dim + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (!ROUNDED) {
            uint32_t peak = 0;
#pragma unroll
            for (const float4& f : x) peak = max(peak, __float_as_uint(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)))));
            query_lift = lift(peak);
        }
#pragma unroll
        for (int i = 0; i < WIDE; ++i) {
            const float4 f = x[i / 4];
            const float of = i % 4 == 0 ? f.x : i % 4 == 1 ? f.y : i % 4 == 2 ? f.z : f.w;
            float value = ROUNDED ? of * job.s.scale : __builtin_ldexpf(of, query_lift);
            if (ROUNDED) loaded(value);  // or one instruction multiplies and rounds to float16, without the rounding to float32 between
            const _Float16 high = _Float16(value);
            q[i / 16][0][i % 16] = high;
            if (!ROUNDED) q[i / 16][PQ - 1][i % 16] = _Float16(value - float(high));
        }
    }

    Float8 sums[WIDE / 16];
#pragma unroll
    for (Float8& s : sums) s = Float8(0.f);
    float exponent = NOTHING, sum = 0.f;

    Raw<K> raw_k[EACH][2] = {};  // zeros beyond `dim`
    Raw<V> raw_v[EACH][2] = {};
    int count = 0;  // places of the step that hold a position
    const auto fetch_step = [&](int j) {
        count = 0;
        if (j >= end) return;
        const auto at = [&](int i) { return i < end ? list[i] : -1; };
        int places[EACH][2], own = at(j + r), first = list[j];
#pragma unroll
        for (int i = 0; i < EACH; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) places[i][h] = at(j + (me + THREADS * i) / (WIDTH / 8) * 2 + h);
        count = __builtin_popcount(__builtin_amdgcn_ballot_w32(own >= 0)) / 2;
        if (!count) return;
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int channel = (me + THREADS * i) % (WIDTH / 8) * 8;
            if (channel >= dim) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                // Past the end the first row of the step once more: its weight will be zero, but it has to be finite.
                const size_t row = (size_t(places[i][h] < 0 ? first : places[i][h]) * job.s.kv_heads + kv) * dim + channel;
                fetch<K>(job.k, row, raw_k[i][h]);
                fetch<V>(job.v, row, raw_v[i][h]);
            }
        }
    };
    fetch_step(begin);

    for (int j = begin; count; j += STEP) {
        const int there = count;
        int up_k = 0, up_v = 0;
        if (key_lifted(K) || lifted(V)) {
            uint32_t pk = 0, pv = 0;
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
                if (key_lifted(K)) pk = max(pk, max(peak_of(raw_k[i][0]), peak_of(raw_k[i][1])));
                if (lifted(V)) pv = max(pv, max(peak_of(raw_v[i][0]), peak_of(raw_v[i][1])));
            }
            if (key_lifted(K)) pk = wave_max(pk);
            if (lifted(V)) pv = wave_max(pv);
            if (W > 1) {
                if (lane == 0) peaks[0][share] = pk, peaks[1][share] = pv;
                barrier();
#pragma unroll
                for (int w = 0; w < W; ++w) pk = max(pk, peaks[0][w]), pv = max(pv, peaks[1][w]);
            }
            if (key_lifted(K)) up_k = lift(pk);
            if (lifted(V)) up_v = lift(pv);
        }
        barrier();
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int chunk = me + THREADS * i, key = chunk / (WIDTH / 8) * 2, channel = chunk % (WIDTH / 8) * 8;
            uint32_t x[2][2][8];  // [place][high, low]
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (K == Q8_0) x[h][0][c] = half_bits(float(int8_t(raw_k[i][h].w[c / 4] >> (c % 4 * 8))));
                    else convert<K>(raw_k[i][h], c, up_k, x[h][0][c], x[h][1][c]);
                }
                if (K == Q8_0 && channel % 32 == 0) key_scales[channel / 32][h][key / 2] = half_at(raw_k[i][h].scale);
#pragma unroll
                for (int p = 0; p < PK; ++p) {
                    const uint32_t(&w)[8] = x[h][p];
                    *reinterpret_cast<uint4*>(&ks[p][key + h][channel]) = {w[0] | w[1] << 16, w[2] | w[3] << 16, w[4] | w[5] << 16, w[6] | w[7] << 16};
                }
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {  // the values transposed
#pragma unroll
                for (int h = 0; h < 2; ++h) convert<V>(raw_v[i][h], c, up_v, x[h][0][c], x[h][1][c]);
#pragma unroll
                for (int p = 0; p < PV; ++p) *reinterpret_cast<uint32_t*>(value_at(p, channel + c, key)) = x[0][p][c] | x[1][p][c] << 16;
            }
        }
        barrier();
        fetch_step(j + STEP);  // arrives while this step is computed

        // Logits: a lane's query against places 2 i + odd. After the swap, those whose exponentials it computes come first.
        float logit[HALF];
        {
            Float8 s = Float8(0.f), block;  // `block`: of 32 channels of codes
#pragma unroll
            for (int c = 0; c < WIDE / 16; ++c) {
                const int channel = share * WIDE + 16 * c;
                if (channel >= dim) break;
                Float8 sum = K != Q8_0 ? s : c % 2 ? block : Float8(0.f);
                if (PK == 2) sum = multiply(operand<Half16>(&ks[PK - 1][r][channel]), q[c][0], sum);
                const Half16 k = operand<Half16>(&ks[0][r][channel]);
                if (PQ == 2) sum = multiply(k, q[c][PQ - 1], sum);
                // The instruction rounds its sum up to 16 times. Where a logit decides how a weight rounds, that is too often for the whole of it.
                if (ROUNDED) sum += multiply(k, q[c][0], Float8(0.f));
                else sum = multiply(k, q[c][0], sum);
                if (K != Q8_0) s = sum;
                else if (c % 2 == 0) block = sum;
                else s = __builtin_elementwise_fma(sum, __builtin_bit_cast(Float8, *reinterpret_cast<const uint32_t(*)[8]>(key_scales[channel / 32][odd])), s);
            }
#pragma unroll
            for (int i = 0; i < HALF; ++i) logit[i] = ROUNDED ? s[i] : __builtin_ldexpf(s[i], -query_lift - up_k);
        }
        if (W > 1) {
#pragma unroll
            for (int i = 0; i < HALF; ++i) swap_logits[share][i][lane] = logit[i];
            barrier();
#pragma unroll
            for (int i = 0; i < HALF; ++i) {
                logit[i] = swap_logits[0][turn(i)][lane];  // all waves in the same order: they must agree to the bit
#pragma unroll
                for (int w = 1; w < W; ++w) logit[i] += swap_logits[w][turn(i)][lane];
            }
        }

        // Exponentials, relative to 2^exponent. The exact form takes a power of two for that, so that shrinking the sums does not
        // round, and has them as pairs of float16 times 2^15.
        float most = -INFINITY;
#pragma unroll
        for (int i = 0; i < HALF; ++i) {
            logit[i] = 2 * turn(i) + odd >= there ? -INFINITY : ROUNDED ? logit[i] : logit[i] * job.s.scale;
            most = fmaxf(most, logit[i]);
        }
        most = fmaxf(most, across<16>(most));
        most = fmaxf(exponent, ROUNDED ? most : ceilf(most));
        const float shrink = ROUNDED ? __builtin_amdgcn_exp2f(exponent - most) : __builtin_ldexpf(1.f, int(fmaxf(exponent - most, -1000.f)));
        exponent = most;
        uint32_t weight[PQ][HALF];
        float add = 0.f;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const float w = __builtin_amdgcn_exp2f(logit[i] - exponent);
            add += w;
            uint32_t high, low = 0;
            if (ROUNDED) high = half_bits(w);
            else split(w * 32768.f, high, low);
            const uint32_t both = high | low << 16, other = across<16>(both), a = odd ? other : both, b = odd ? both : other;
            weight[0][i] = (a & 0xffffu) | b << 16;
            if (PQ == 2) weight[PQ - 1][i] = a >> 16 | (b & 0xffff0000u);
            if (SHARED && !odd)
#pragma unroll
                for (int p = 0; p < PQ; ++p) swap_weights[p][r][turn(i)] = weight[p][i];
        }
        sum = fmaf(sum, shrink, add);
        if (SHARED) {
            barrier();
#pragma unroll
            for (int p = 0; p < PQ; ++p)
#pragma unroll
                for (int i = 0; i < HALF; ++i) weight[p][i] = swap_weights[p][r][i];
        }

        // Weights times values, a new sum for each step
        Half16 w[PQ];
#pragma unroll
        for (int p = 0; p < PQ; ++p) w[p] = __builtin_bit_cast(Half16, *reinterpret_cast<const uint32_t(*)[8]>(weight[p]));
#pragma unroll
        for (int c = 0; c < WIDE / 16; ++c) {
            const int channel = share * WIDE + 16 * c;
            if (channel >= dim) break;
            Float8 s = Float8(0.f);
            if (PV == 2) s = multiply(operand<Half16>(value_at(PV - 1, channel + r, 0)), w[0], s);
            const Half16 v = operand<Half16>(value_at(0, channel + r, 0));
            if (PQ == 2) s = multiply(v, w[PQ - 1], s);
            s = multiply(v, w[0], s);
#pragma unroll
            for (int e = 0; e < 8; ++e) sums[c][e] = fmaf(sums[c][e], shrink, ROUNDED ? s[e] : __builtin_ldexpf(s[e], -15 - up_v));
        }
        if (W > 1) barrier();  // the next step's peaks and rows go where this one's were
    }

    sum += across<16>(sum);
    if (SHARED) {
        barrier();
        if (!odd) swap_logits[share][0][r] = sum;
        barrier();
        sum = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) sum += swap_logits[w][0][r];
    }
    if (!live) return;
    const size_t piece = size_t(blockIdx.z) * job.s.m * job.s.heads + query;
    float* y = job.pieces == 1 ? job.y + query * dim : job.part + piece * dim;
    const float by = job.pieces > 1 ? 1.f : sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int c = 0; c < WIDE / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int channel = share * WIDE + 16 * c + 2 * e + odd;
            if (channel < dim) y[channel] = sums[c][e] * by;
        }
    if (job.pieces > 1 && share == 0 && !odd) job.head[piece] = {exponent, sum};
}

// Adds up the pieces. A thread takes a channel of an output row.
__global__ void merge(Job job) {
    const int dim = job.s.dim, channel = threadIdx.x;
    const size_t rows = size_t(job.s.m) * job.s.heads, row = blockIdx.x;
    if (channel >= dim) return;
    float exponent = NOTHING;
    for (int p = 0; p < job.pieces; ++p) exponent = fmaxf(exponent, job.head[p * rows + row].exponent);
    float sum = 0.f, total = 0.f;
    for (int p = 0; p < job.pieces; ++p) {
        const Head h = job.head[p * rows + row];
        const float f = __builtin_ldexpf(1.f, int(fmaxf(h.exponent - exponent, -1000.f)));
        total = fmaf(h.sum, f, total);
        sum = fmaf(job.part[(p * rows + row) * dim + channel], f, sum);
    }
    job.y[row * dim + channel] = total > 0.f ? sum / total : 0.f;
}

// ---- Launches ----

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
int guard(F&& f) {
    try {
        f();
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = std::string("qwen sparse attention: ") + e.what();
        return 1;
    }
}

int tiles_of(const QsaRocmShape& s) { return divide_up(s.heads / s.kv_heads, 16); }

// Pieces keep the memory busy when there are few tokens.
int pieces_of(const QsaRocmShape& s) {
    constexpr int WANTED = 80, LEAST = 64;  // blocks; places of a piece
    const long blocks = long(s.m) * s.kv_heads * tiles_of(s);
    return int(std::min<long>((WANTED + blocks - 1) / blocks, divide_up(s.k, LEAST)));
}

void check_shape(const QsaRocmShape& s, int k_type, int v_type) {
    require(s.m > 0 && s.k > 0 && s.kv_heads > 0 && s.heads > 0 && s.heads % s.kv_heads == 0, "heads must be a multiple of kv_heads, and the sizes positive");
    require(s.dim >= 8 && s.dim % 8 == 0 && s.dim <= 5 * WIDE, "dim must be a multiple of 8 up to 320");
    for (int t : {k_type, v_type}) {
        require(t == F32 || t == F16 || t == BF16 || t == Q8_0, "a cache is none of float32, float16, bfloat16 and Q8_0");
        require(t != Q8_0 || s.dim % 32 == 0, "Q8_0 needs whole blocks of 32 channels");
    }
}

template <int K, int V, bool ROUNDED>
void launch(const Job& job, hipStream_t stream) {
    const dim3 grid(job.s.m, job.s.kv_heads * tiles_of(job.s), job.pieces);
    const int w = divide_up(job.s.dim, WIDE);
    const auto kernel = w == 1 ? walk<K, V, 1, ROUNDED> : w == 2 ? walk<K, V, 2, ROUNDED> : w == 3 ? walk<K, V, 3, ROUNDED> : w == 4 ? walk<K, V, 4, ROUNDED> : walk<K, V, 5, ROUNDED>;
    kernel<<<grid, w * 32, 0, stream>>>(job);
}
template <class F>
void with_type(int type, F&& f) {  // f(a type known to the compiler)
    if (type == F32) f(std::integral_constant<int, F32>());
    else if (type == F16) f(std::integral_constant<int, F16>());
    else if (type == BF16) f(std::integral_constant<int, BF16>());
    else f(std::integral_constant<int, Q8_0>());
}

constexpr float LOG2_E = 1.4426950408889634f;

}  // namespace

extern "C" {

const char* qsa_rocm_error() { return g_err.c_str(); }

int qsa_rocm_score(const float* q, const float* keys, const int* visible, int m, int blocks, int ratio, int heads, int dim,
                   float* scores, hipStream_t stream) {
    return guard([&] {
        require(m > 0 && blocks > 0 && ratio > 0 && heads > 0 && heads <= 64, "the sizes must be positive, and heads at most 64");
        require(dim > 0 && dim % 4 == 0 && dim <= 256, "dim must be a multiple of 4 up to 256");
        const ScoreJob job = {q, keys, visible, scores, m, blocks, ratio, heads, dim};
        // Enough blocks to fill a GPU, few enough to use the queries in shared memory often.
        const auto grid = [&](int tiles) { return dim3(tiles, std::min(divide_up(blocks, 128), std::max(1, 160 / tiles))); };
        if (m * heads >= 64 && (heads == 1 || heads == 2 || heads == 4 || heads == 8)) {
            const int queries = dim > 128 ? 32 : 64;
            const auto launch = [&](auto h) {
                (dim > 128 ? k_score<h.value, 32> : k_score<h.value, 64>)<<<grid(divide_up(m * heads, queries)), queries * 2, 0, stream>>>(job);
            };
            if (heads == 1) launch(std::integral_constant<int, 1>());
            else if (heads == 2) launch(std::integral_constant<int, 2>());
            else if (heads == 4) launch(std::integral_constant<int, 4>());
            else launch(std::integral_constant<int, 8>());
            return;
        }
        (heads <= 8 ? k_score_token<1> : heads <= 16 ? k_score_token<2> : heads <= 32 ? k_score_token<4> : k_score_token<8>)<<<grid(m), 128, 0, stream>>>(job);
    });
}

int qsa_rocm_score_bf16(const float* q, const float* keys, const int* visible, int m, int blocks, int ratio, int heads, int dim,
                        float* scores, hipStream_t stream) {
    return guard([&] {
        require(m > 0 && blocks > 0 && ratio > 0 && heads > 0 && heads <= 64, "the sizes must be positive, and heads at most 64");
        require(dim > 0 && dim % 16 == 0 && dim <= 256, "dim must be a multiple of 16 up to 256");
        const ScoreJob job = {q, keys, visible, scores, m, blocks, ratio, heads, dim};
        const int rows = m * heads <= 16 ? 16 : 64, each = rows / heads, sets = m <= each ? 1 : 2, tiles = divide_up(m, each * sets);
        const dim3 grid(tiles, std::min(divide_up(blocks, 256), std::max(1, 320 / sets / tiles)));
        const auto launch = [&](auto h) {
            constexpr int H = decltype(h)::value;
            const auto kernel = rows == 16 ? k_score_bf16<H, 1, 16> : sets == 1 ? k_score_bf16<H, 1, 64> : k_score_bf16<H, 2, 64>;
            kernel<<<grid, sets * 128, 0, stream>>>(job);
        };
        if (heads == 1) launch(std::integral_constant<int, 1>());
        else if (heads == 4) launch(std::integral_constant<int, 4>());
        else launch(std::integral_constant<int, 0>());
    });
}

int qsa_rocm_select(const float* scores, const int* visible, int m, int blocks, int ratio, int k, int fill, int* idx,
                    hipStream_t stream) {
    return guard([&] {
        require(m > 0 && blocks > 0 && ratio > 0 && k >= ratio && k % ratio == 0, "k must be a multiple of ratio, and the sizes positive");
        k_select<<<m, SELECT_THREADS, 0, stream>>>(scores, visible, blocks, ratio, k, fill, idx);
    });
}

size_t qsa_rocm_attend_scratch_bytes(const QsaRocmShape& s) {
    const int pieces = pieces_of(s);
    return pieces == 1 ? 16 : size_t(pieces) * s.m * s.heads * (s.dim * sizeof(float) + sizeof(Head));
}

int qsa_rocm_attend(const QsaRocmShape& s, const float* q, const QsaRocmCache& keys, const QsaRocmCache& values, const int* idx,
                    float* y, void* scratch, hipStream_t stream) {
    return guard([&] {
        check_shape(s, keys.type, values.type);
        Job job = {s, keys, values, q, idx, y};
        job.s.scale = s.scale * LOG2_E;
        const int pieces = pieces_of(s);
        job.piece = divide_up(divide_up(s.k, pieces), STEP) * STEP;
        job.pieces = divide_up(s.k, job.piece);
        job.part = static_cast<float*>(scratch);
        job.head = reinterpret_cast<Head*>(job.part + size_t(job.pieces) * s.m * s.heads * s.dim);
        with_type(keys.type, [&](auto k) { with_type(values.type, [&](auto v) { launch<k.value, v.value, false>(job, stream); }); });
        if (job.pieces > 1) merge<<<s.m * s.heads, divide_up(s.dim, 32) * 32, 0, stream>>>(job);
    });
}

int qsa_rocm_attend_f16(const QsaRocmShape& s, const float* q, const uint16_t* keys, const uint16_t* values, const int* idx,
                        float* y, hipStream_t stream) {
    return guard([&] {
        check_shape(s, F16, F16);
        Job job = {s, {F16, keys, nullptr}, {F16, values, nullptr}, q, idx, y};
        job.s.scale = s.scale * LOG2_E;
        job.piece = s.k;
        job.pieces = 1;
        launch<F16, F16, true>(job, stream);
    });
}
}
