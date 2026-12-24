// See compressed_attention_rocm.h.
//
// attend:      a block takes 32 heads of a token and a piece of the token's rows, and walks over the piece once, 16 rows at a time:
//              logits, a running softmax, and the weighted sums. One row serves all heads as key and value, so a block stages it
//              once. `combine` adds the pieces up; with a single piece the walk writes the output. Both products run on the matrix
//              instruction (WMMA) for float16 with float32 sums. The operands are exact or good to about float32's precision
//              nevertheless: a query, a weight or a number of a float32 or Q8_0 row is the sum of two float16 numbers,
//              x = high + low, a float16 or bfloat16 number is one. (Of two low parts the product is left out; it is below 2^-22 of
//              the whole.) Before it is split, a query is scaled by a power of two that brings its largest channel near float16's
//              largest, and rows that float16 cannot hold likewise, a step at a time.
// attend_bf16: the same walk with one bfloat16 for each, as the operation defines.
// score_bf16:  a block holds the queries of some tokens in its shared memory (LDS) and walks over the keys, 64 by 64 to a wave.
// candidates:  the groups' best scores, then a block a token that finds the last group chosen, 11 bits at a time, then the mask.
// pool:        a block of threads a result, a thread one, two or four columns.
#include "compressed_attention_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

enum { F32 = COMPRESSED_ATTENTION_F32, F16 = COMPRESSED_ATTENTION_F16, Q8_0 = COMPRESSED_ATTENTION_Q8_0, BF16 = COMPRESSED_ATTENTION_BF16 };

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

constexpr float LOG2_E = 1.4426950408889634f;

__device__ __forceinline__ float4 load4(const float* p) {
    struct F4 {
        float v[4];
    };
    const F4 f = *reinterpret_cast<const F4*>(p);
    return make_float4(f.v[0], f.v[1], f.v[2], f.v[3]);
}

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

// A float32 number rounded to bfloat16, halves to even: its bits
__device__ __forceinline__ uint32_t bf16_bits(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u + 0x7fffu + (u >> 16 & 1)) >> 16;
}

// ---- pool ----

struct PoolJob {
    const float *v, *g, *norm, *turn;
    float* c;
    int blocks, ratio, dim, overlap, before, rot;
    float eps;
};

constexpr int POOL_THREADS = 256, ROWS_AT_ONCE = 8;

// Grid (blocks). A thread has COLUMNS columns, POOL_THREADS apart.
template <int COLUMNS>
__global__ void __launch_bounds__(POOL_THREADS) k_pool(PoolJob a) {
    __shared__ float x[COLUMNS * POOL_THREADS], squares[POOL_THREADS / 32];
    const int tid = threadIdx.x, b = blockIdx.x, width = a.dim * (1 + a.overlap);
    const int rows = a.ratio * (1 + a.overlap), first = a.overlap && !a.before && b == 0 ? a.ratio : 0;  // the first row that is there
    // Row r of the block: with overlap the first columns of the rows before its own, then the last of its own.
    const auto place = [&](int r) {
        const size_t row = size_t(a.before + b - a.overlap) * a.ratio + r;
        return row * width + (r >= a.ratio ? a.dim : 0);
    };
    // f(j, number of rows, their values of column j)
    const auto each = [&](bool values, auto f) {
        for (int r0 = first; r0 < rows; r0 += ROWS_AT_ONCE) {
            float g[COLUMNS][ROWS_AT_ONCE], v[COLUMNS][ROWS_AT_ONCE];
#pragma unroll
            for (int i = 0; i < ROWS_AT_ONCE; ++i) {
                const size_t at = place(min(r0 + i, rows - 1)) + tid;
#pragma unroll
                for (int j = 0; j < COLUMNS; ++j) {
                    const int c = tid + j * POOL_THREADS < a.dim ? j * POOL_THREADS : 0;
                    g[j][i] = tid < a.dim ? a.g[at + c] : 0.f;
                    v[j][i] = values && tid < a.dim ? a.v[at + c] : 0.f;
                }
            }
#pragma unroll
            for (int j = 0; j < COLUMNS; ++j)
#pragma unroll
                for (int i = 0; i < ROWS_AT_ONCE; ++i) loaded(g[j][i]);
            f(min(ROWS_AT_ONCE, rows - r0), g, v);
        }
    };
    float top[COLUMNS], sum[COLUMNS] = {}, total[COLUMNS] = {};
#pragma unroll
    for (float& t : top) t = -INFINITY;
    each(false, [&](int there, const auto& g, const auto&) {
#pragma unroll
        for (int j = 0; j < COLUMNS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS_AT_ONCE; ++i) top[j] = fmaxf(top[j], g[j][i]);  // rows past the end repeat the last
    });
    each(true, [&](int there, const auto& g, const auto& v) {
#pragma unroll
        for (int j = 0; j < COLUMNS; ++j) {
            float part = 0.f, weights = 0.f;  // one sum over many rows would round too much
#pragma unroll
            for (int i = 0; i < ROWS_AT_ONCE; ++i) {
                const float w = i < there ? __builtin_amdgcn_exp2f((g[j][i] - top[j]) * LOG2_E) : 0.f;
                part = fmaf(w, v[j][i], part);
                weights += w;
            }
            sum[j] += part;
            total[j] += weights;
        }
    });
    float square = 0.f;
#pragma unroll
    for (int j = 0; j < COLUMNS; ++j) {
        const int c = tid + j * POOL_THREADS;
        sum[j] = c < a.dim ? sum[j] / total[j] : 0.f;
        square += sum[j] * sum[j];
    }
    const auto add = [](float a, float b) { return a + b; };
    square = over_lanes(square, add);
    if ((tid & 31) == 0) squares[tid >> 5] = square;
    barrier();
    square = 0.f;
#pragma unroll
    for (float s : squares) square += s;
    const float inv = 1.f / sqrtf(square / float(a.dim) + a.eps);
#pragma unroll
    for (int j = 0; j < COLUMNS; ++j) {
        const int c = tid + j * POOL_THREADS;
        if (c < a.dim) x[c] = sum[j] * inv * a.norm[c];
    }
    barrier();
#pragma unroll
    for (int j = 0; j < COLUMNS; ++j) {
        const int c = tid + j * POOL_THREADS, turned = c - (a.dim - a.rot);
        if (c >= a.dim) continue;
        float y = x[c];
        if (turned >= 0) {
            const float2 t = *reinterpret_cast<const float2*>(a.turn + (size_t(b) * a.rot + (turned & ~1)));
            y = turned & 1 ? fmaf(x[c - 1], t.y, x[c] * t.x) : fmaf(x[c], t.x, -(x[c + 1] * t.y));
        }
        a.c[size_t(b) * a.dim + c] = y;
    }
}

// ---- candidates ----

// Larger score, larger key. 0 for a score that may not be chosen (-infinity, NaN), and for no other.
__device__ __forceinline__ uint32_t order(float v) {
    if (!(v > -INFINITY)) return 0u;
    const uint32_t u = __float_as_uint(v + 0.f);  // -0 becomes 0: they are equal
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

struct Cut {
    uint32_t key;  // chosen are the groups with a larger key, and of those with this one
    int last;      // the ones up to this
};

struct Groups {
    const float* scores;
    const int* visible;
    uint8_t* mask;
    uint32_t* keys;  // [m][groups]
    Cut* cuts;       // [m]
    int n, top, size, groups;
};

// Grid (groups / 256, m). The key of each group of rows: its best score's, and the largest of all for the last one.
__global__ void __launch_bounds__(256) k_best(Groups a) {
    const int t = blockIdx.y, b = blockIdx.x * 256 + threadIdx.x, visible = a.visible[t];
    if (b >= a.groups) return;
    const float* row = a.scores + size_t(t) * a.n;
    const long long first = (long long)b * a.size;
    uint32_t key = 0;
    if (first + a.size >= visible) {
        key = first < visible ? 0xffffffffu : 0;
    } else {
        for (int i0 = 0; i0 < a.size; i0 += 8) {
            float s[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = row[first + min(i0 + i, a.size - 1)];
#pragma unroll
            for (float& x : s) loaded(x);
#pragma unroll
            for (const float x : s) key = max(key, order(x));
        }
    }
    a.keys[size_t(t) * a.groups + b] = key;
}

constexpr int DIGIT = 11, BINS = 1 << DIGIT, CUT_THREADS = 256, CUT_WAVES = CUT_THREADS / 32;

// Sum of v over the waves before this one. sum: shared, one a wave. Every lane passes the same v.
__device__ __forceinline__ int waves_before(int v, int* sum) {
    const int wave = uniform(threadIdx.x >> 5);
    barrier();
    if ((threadIdx.x & 31) == 0) sum[wave] = v;
    barrier();
    int r = 0;
#pragma unroll
    for (int i = 0; i < CUT_WAVES; ++i) r += i < wave ? sum[i] : 0;
    return r;
}
// Over the lanes up to and with this one.
__device__ __forceinline__ int upto_lane(int x) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up(x, o);
        if (int(threadIdx.x & 31) >= o) x += u;
    }
    return x;
}

// Grid (m). Finds the key of the last group chosen, 11 bits at a time from the top, and which of the groups that have it is the last.
__global__ void __launch_bounds__(CUT_THREADS) k_cut(Groups a) {
    __shared__ uint32_t bins[BINS];
    __shared__ int sum[CUT_WAVES], s_bin, s_want;
    constexpr int AHEAD = 8, ROWS = BINS / CUT_THREADS;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5);
    const int groups = divide_up(a.visible[t], a.size);
    const uint32_t* keys = a.keys + size_t(t) * a.groups;
    if (groups <= a.top) {  // all that can be
        if (tid == 0) a.cuts[t] = {0, -1};
        return;
    }
    const auto add = [](int a, int b) { return a + b; };
    uint32_t prefix = 0;
    int want = a.top;
    for (int shift = 32 - DIGIT, above = 32;; above = shift, shift = max(0, shift - DIGIT)) {
        // Bits from `above` up are known. The last digit takes one of them in again.
        for (int i = tid; i < BINS; i += CUT_THREADS) bins[i] = 0;
        barrier();
        for (int i = tid; i < groups; i += AHEAD * CUT_THREADS) {
            uint32_t key[AHEAD];
#pragma unroll
            for (int j = 0; j < AHEAD; ++j) key[j] = i + j * CUT_THREADS < groups ? keys[i + j * CUT_THREADS] : 0;
#pragma unroll
            for (uint32_t& k : key) loaded(k);
#pragma unroll
            for (const uint32_t k : key)
                if (k && (above == 32 || (k >> above) == (prefix >> above))) atomicAdd(&bins[k >> shift & (BINS - 1)], 1u);
        }
        barrier();
        // Waves take runs of bins, best first. The one whose run holds the key finds it.
        int mine = 0;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) mine += int(bins[BINS - 1 - (wave * ROWS + r) * 32 - lane]);
        mine = over_lanes(mine, add);
        if (tid == 0) s_want = 0;
        int before = waves_before(mine, sum);
        if (before < want && want <= before + mine) {
            for (int r = 0; r < ROWS; ++r) {
                const int bin = BINS - 1 - (wave * ROWS + r) * 32 - lane, c = int(bins[bin]), upto = before + upto_lane(c);
                if (upto - c < want && want <= upto) s_bin = bin, s_want = want - (upto - c);
                before = __builtin_amdgcn_readlane(upto, 31);
            }
        }
        barrier();
        want = s_want;
        if (!want) {  // fewer than `top` groups can be chosen: only in the first round
            if (tid == 0) a.cuts[t] = {0, -1};
            return;
        }
        prefix |= uint32_t(s_bin) << shift;
        barrier();
        if (shift == 0) break;
    }
    // Waves take runs of 32 groups, in order.
    const int rows = divide_up(groups, 32), each = divide_up(rows, CUT_WAVES), r0 = wave * each, r1 = min(rows, r0 + each);
    const auto equal = [&](int r) { return r * 32 + lane < groups && keys[r * 32 + lane] == prefix; };
    int mine = 0;
    for (int r = r0; r < r1; ++r) mine += equal(r);
    mine = over_lanes(mine, add);
    int before = waves_before(mine, sum);
    if (before < want && want <= before + mine) {
        for (int r = r0; r < r1; ++r) {
            const uint32_t mask = __builtin_amdgcn_ballot_w32(equal(r));
            if ((mask >> lane & 1) && before + __builtin_popcount(mask & ((2u << lane) - 1)) == want) a.cuts[t] = {prefix, r * 32 + lane};
            before += __builtin_popcount(mask);
        }
    }
}

// Grid (rows / 1024, m). A thread writes 4 rows of the mask.
__global__ void __launch_bounds__(256) k_mask(Groups a) {
    const int t = blockIdx.y, first = (blockIdx.x * 256 + threadIdx.x) * 4, visible = a.visible[t];
    const Cut cut = a.cuts[t];
    const uint32_t* keys = a.keys + size_t(t) * a.groups;
    uint8_t* out = a.mask + size_t(t) * a.n;
    int known = -1;
    uint8_t bits[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = first + i, b = r / a.size;
        if (r >= a.n) continue;
        if (b == known) {
            bits[i] = bits[i ? i - 1 : 0];
        } else {
            const uint32_t key = keys[b];
            bits[i] = key > cut.key || (key == cut.key && b <= cut.last);
            known = b;
        }
        if (r >= visible) bits[i] = 0;
    }
    // One write for all, where the place allows it
    if (first + 4 <= a.n && reinterpret_cast<uintptr_t>(out) % 4 == 0)
        *reinterpret_cast<uint32_t*>(out + first) = bits[0] | bits[1] << 8 | bits[2] << 16 | uint32_t(bits[3]) << 24;
    else
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (first + i < a.n) out[first + i] = bits[i];
}

// ---- score_bf16 ----

struct ScoreJob {
    const float *q, *w, *keys;
    const int* visible;
    float* scores;
    int m, n, heads, dim;
    float scale;
};

// Grid (tiles of tokens, parts of the keys). A wave takes ROWS queries, all heads of ROWS / heads tokens, and 64 keys. SETS: of
// ROWS queries in a block, for each of which there are 4 waves. SHARES: the channels
// of a product go in so many parts, each with its own rounding. The matrix
// instruction has bfloat16 operands and float32 sums.
template <int SETS, int ROWS, int SHARES>
__global__ void __launch_bounds__(SETS * 128) k_score(ScoreJob a) {
    constexpr int WK = 4, THREADS = SETS * WK * 32, KEYS = 64 * WK, WIDE = 32;  // WIDE: channels in the LDS
    __shared__ __align__(16) uint16_t sq[SETS * ROWS][WIDE + 8], sk[KEYS][WIDE + 8];
    const int tid = threadIdx.x, lane = tid & 31, r = lane & 15, odd = lane >> 4, wave = uniform(tid >> 5), set = wave % SETS, wk = wave / SETS;
    const int heads = a.heads, tokens = ROWS / heads, t0 = blockIdx.x * SETS * tokens, t1 = min(a.m, t0 + SETS * tokens);
    const auto halves = [](const float4& f) { return make_uint2(bf16_bits(f.x) | bf16_bits(f.y) << 16, bf16_bits(f.z) | bf16_bits(f.w) << 16); };
    int most = 0;
    for (int t = t0; t < t1; ++t) most = max(most, a.visible[t]);
    most = min(most, a.n);
    const int first_token = t0 + set * tokens;
    float weight[ROWS / 2];  // of the queries 2 i + odd
#pragma unroll
    for (int i = 0; i < ROWS / 2; ++i) {
        const int row = 2 * i + odd, t = first_token + row / heads;
        weight[i] = row < tokens * heads && t < a.m ? a.w[size_t(t) * heads + row % heads] : 0.f;
    }
    for (long long at = (long long)blockIdx.y * KEYS; at < a.n; at += (long long)gridDim.y * KEYS) {
        const int b0 = int(at), have = min(KEYS, most - b0), mine = b0 + wk * 64;
        const float* from = a.keys + size_t(b0) * a.dim;
        Float8 dot[ROWS / 16][4], lost[ROWS / 16][4];  // [queries / 16][keys / 16]
#pragma unroll
        for (int i = 0; i < ROWS / 16; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) dot[i][j] = lost[i][j] = Float8(0.f);
        if (have > 0) {
            for (int d0 = 0; d0 < a.dim; d0 += WIDE) {
                constexpr int EACH = KEYS * WIDE / 4 / THREADS, EACH_Q = SETS * ROWS * WIDE / 4 / THREADS;
                barrier();
                float4 part[EACH], query[EACH_Q];
#pragma unroll
                for (int i = 0; i < EACH_Q; ++i) {  // read again for every 256 keys, from the L2: so many queries fit no other way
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
                    *reinterpret_cast<uint2*>(&sk[(tid + THREADS * i) / (WIDE / 4)][tid % (WIDE / 4) * 4]) = halves(part[i]);
                }
#pragma unroll
                for (int i = 0; i < EACH_Q; ++i) *reinterpret_cast<uint2*>(&sq[(tid + THREADS * i) / (WIDE / 4)][tid % (WIDE / 4) * 4]) = halves(query[i]);
                barrier();
                if (first_token >= a.m || mine >= most) continue;
#pragma unroll
                for (int d = 0; d < WIDE; d += 16) {
                    if (d0 + d >= a.dim) break;
                    Short16 q[ROWS / 16], k[4];
#pragma unroll
                    for (int i = 0; i < ROWS / 16; ++i) q[i] = operand<Short16>(&sq[set * ROWS + 16 * i + r][d]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) k[i] = operand<Short16>(&sk[wk * 64 + 16 * i + r][d]);
                    // The instruction rounds up to 16 times. So it does not add to the whole sum; and few heads, whose errors do not
                    // even out, have the channels in four parts and keep what their sum loses.
#pragma unroll
                    for (int share = 0; share < SHARES; ++share)
#pragma unroll
                        for (int i = 0; i < ROWS / 16; ++i) {
                            Short16 part = q[i];
                            if (SHARES > 1)
#pragma unroll
                                for (int c = 0; c < 16; ++c)
                                    if (c % SHARES != share) part[c] = 0;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const Float8 x = multiply(part, k[j], Float8(0.f)), before = dot[i][j], now = before + x;
                                dot[i][j] = now;
                                if (SHARES > 1) lost[i][j] += (before - (now - (now - before))) + (x - (now - before));
                            }
                        }
                }
            }
        }
        // A lane has the queries 2 e + odd against key 16 j + r.
        for (int i = 0; i < tokens; ++i) {
            const int t = first_token + i;
            if (t >= a.m) break;
            const int seen = a.visible[t];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                using Sum = std::conditional_t<(SHARES > 1), double, float>;  // few heads: a score rounds once
                Sum s = 0;
#pragma unroll
                for (int e = 0; e < ROWS / 2; ++e)
                    if ((2 * e + odd) / heads == i) {
                        if constexpr (SHARES > 1) s += double(weight[e]) * fmax(double(dot[e / 8][j][e % 8]) + double(lost[e / 8][j][e % 8]), 0.);
                        else s = fmaf(weight[e], fmaxf(dot[e / 8][j][e % 8], 0.f), s);
                    }
                const float high = float(s), low = float(s - Sum(high));
                s += Sum(across<16>(high));
                if (SHARES > 1) s += Sum(across<16>(low));
                const int b = mine + 16 * j + r;
                if (!odd && b < a.n) a.scores[size_t(t) * a.n + b] = b < seen ? float(s * Sum(a.scale)) : -INFINITY;
            }
        }
    }
}

// ---- attend ----

struct Head {
    float exponent;  // the sums are to be multiplied by 2^exponent
    float sum;       // of the weights
};

struct Job {
    CompressedAttentionInput in;
    float* y;
    int pieces;
    bool one;     // a single walk that writes y; otherwise pieces, even if there is one, that `combine` adds up
    float scale;  // of the logits: with log2(e) in it in the exact form, whose logits count in powers of two
    float* part;  // [pieces][m * heads][dim]
    Head* head;   // [pieces][m * heads]
};

constexpr float NOTHING = -1e30f;  // the exponent of a sum that has seen nothing yet

// Eight channels of a row as they are stored.
template <int T>
struct Raw {
    static constexpr int WORDS = T == F32 ? 8 : T == Q8_0 ? 2 : 4;
    uint32_t w[WORDS];
    uint32_t scale;
};
template <int T>
__device__ __forceinline__ void fetch(const CompressedAttentionRows& c, size_t at, Raw<T>& r) {
    if constexpr (T == Q8_0) {
        const uint2 x = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(c.values) + at);
        r.w[0] = x.x, r.w[1] = x.y;
        r.scale = c.scales[at / 32];
    } else {
        const uint4* p = T == F32 ? reinterpret_cast<const uint4*>(static_cast<const float*>(c.values) + at)
                                  : reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(c.values) + at);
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
// Channel i of them
template <int T>
__device__ __forceinline__ float number(const Raw<T>& r, int i) {
    if (T == F16) return half_at(r.w[i / 2] >> (i % 2 * 16));
    if (T == BF16) return __uint_as_float(i % 2 ? r.w[i / 2] & 0xffff0000u : r.w[i / 2] << 16);
    if (T == Q8_0) return half_at(r.scale) * float(int8_t(r.w[i / 4] >> (i % 4 * 8)));
    return __uint_as_float(r.w[i]);
}

// How the numbers of a step become operands
template <int T, bool ROUNDED>
struct Form {
    static constexpr int PARTS = !ROUNDED && (T == F32 || T == Q8_0) ? 2 : 1;  // float16 numbers for each
    static constexpr bool LIFTED = !ROUNDED && T != F16;                       // times a power of two to fit float16
    __device__ __forceinline__ static void convert(const Raw<T>& r, int i, int up, uint32_t& high, uint32_t& low) {
        if (T == (ROUNDED ? BF16 : F16)) high = r.w[i / 2] >> (i % 2 * 16) & 0xffff;
        else if (ROUNDED) high = bf16_bits(number<T>(r, i));
        else if (PARTS == 1) high = half_bits(__builtin_ldexpf(number<T>(r, i), up));
        else split(__builtin_ldexpf(number<T>(r, i), up), high, low);
    }
};

// The rows a token reads: of the window, then the compressed ones it picked.
struct Rows {
    const CompressedAttentionInput& in;
    const int* picks;
    int start, window, total;

    __device__ __forceinline__ Rows(const CompressedAttentionInput& in, int t) : in(in), picks(in.picks + size_t(t) * in.k) {
        const int first = in.span[2 * t], last = in.span[2 * t + 1];
        window = max(0, last - first + 1);
        start = window ? first % in.cap : 0;
        total = window + in.count[t];
    }
    // Eight channels of row r from `channel` on
    template <int T>
    __device__ __forceinline__ void get(int r, int channel, Raw<T>& to) const {
        const bool recent = r < window;
        int row = start + r;
        if (row >= in.cap) row -= in.cap;
        if (!recent) row = picks[r - window];
        const CompressedAttentionRows from = {recent ? in.kv.values : in.ckv.values, recent ? in.kv.scales : in.ckv.scales};
        fetch<T>(from, size_t(row) * in.dim + channel, to);
    }
};

// Over lanes 0 .. 15 and over 16 .. 31, apart from each other
__device__ __forceinline__ float half_wave_max(float x) {
    return over_lanes<16>(x, [](float a, float b) { return fmaxf(a, b); });
}
__device__ __forceinline__ float half_wave_sum(float x) {
    return over_lanes<16>(x, [](float a, float b) { return a + b; });
}

// The numbers p[0 .. 15], or if `flip` p[8 .. 15] and p[0 .. 7]
template <class T>
__device__ __forceinline__ T flipped(const uint16_t* p, int flip) {
    struct Two {
        uint4 a, b;
    } two = {*reinterpret_cast<const uint4*>(p + 8 * flip), *reinterpret_cast<const uint4*>(p + 8 * (1 - flip))};
    return __builtin_bit_cast(T, two);
}

// Channel `channel` of an output, `value`, turned back; `other` is the output's channel beside it, channel ^ 1 (dim and rot are even).
__device__ __forceinline__ float turn_back(const CompressedAttentionInput& in, int t, int channel, float value, float other) {
    const int turned = channel - (in.dim - in.rot);
    if (turned < 0) return value;
    const float2 cs = *reinterpret_cast<const float2*>(in.turn + (size_t(t) * in.rot + (turned & ~1)));
    return turned & 1 ? fmaf(value, cs.x, -(other * cs.y)) : fmaf(value, cs.x, other * cs.y);
}

constexpr int STEP = 16;     // rows
constexpr int SHARES = 8;    // waves that share the channels of 16 queries
constexpr int WIDE = 64;     // channels of a share
constexpr int DIM = WIDE * SHARES;
constexpr int SETS = 2, TILE = 16 * SETS, THREADS = SETS * SHARES * 32;  // sets of 16 queries, queries and threads of a block

// Grid (tiles of heads, pieces, tokens). A wave has 16 queries and a share of their channels. A step: it stages rows, computes its
// channels' part of the logits, then the exponentials of two whole queries, and then its channels of the sums. In between the waves
// swap what they have through the LDS. ROUNDED: attend_bf16, whose exponents are natural and not whole.
template <int T, bool ROUNDED>
__global__ void __launch_bounds__(THREADS) walk(Job job) {
    using F = Form<T, ROUNDED>;
    using Operand = std::conditional_t<ROUNDED, Short16, Half16>;
    constexpr int PARTS = F::PARTS, PQ = ROUNDED ? 1 : 2, UNITS = WIDE / 16;
    // Two float16 numbers for each leave no room for the rows and the transposed rows at a time.
    constexpr bool BOTH = PARTS == 1;
    // The LDS has 32 banks of 4 bytes and takes a cycle for each lane that wants the same one: hence the gaps, and `flip`.
    __shared__ __align__(16) uint16_t staged[PARTS][STEP][DIM + (BOTH ? 8 : 40)];  // the rows, and then (or `beside`) transposed
    __shared__ __align__(16) uint16_t beside[BOTH ? DIM / 8 : 1][8 * STEP + 8];
    static_assert(BOTH || sizeof(staged[0]) >= DIM / 8 * (8 * STEP + 8) * 2, "the transposed rows need less room");
    __shared__ __align__(16) float logits[SETS][16][STEP * SHARES + 4];
    __shared__ __align__(16) uint16_t weights[SETS][PQ][16][STEP + 8];  // [queries][high, low]
    __shared__ float shrinks[SETS][16];
    __shared__ uint32_t peaks[THREADS / 32];
    const auto flip = [](int channel) { return channel >> 2 & 1; };
    const auto transposed = [&](int part, int channel) {
        return (BOTH ? beside[0] : &staged[part][0][0]) + channel / 8 * (8 * STEP + 8) + channel % 8 * STEP;
    };

    const CompressedAttentionInput& in = job.in;
    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4, dim = in.dim;
    const int wave = uniform(me >> 5), set = wave / SHARES, share = wave % SHARES;
    const int token = blockIdx.z, first = int(blockIdx.x) * TILE + set * 16, mine = first + r;
    const bool live = mine < in.heads, busy = first < in.heads;  // the lane has a query; the wave has one
    const size_t query = size_t(token) * in.heads + (live ? mine : 0);
    const Rows rows(in, token);
    const int each = divide_up(divide_up(rows.total, STEP), job.pieces) * STEP, begin = int(blockIdx.y) * each, end = min(begin + each, rows.total);

    Operand q[UNITS][PQ];
    int query_lift = 0;
    {
        float4 x[WIDE / 4];
        uint32_t peak = 0;
#pragma unroll
        for (int i = 0; i < WIDE / 4; ++i) {
            const int channel = share * WIDE + 4 * i;
            x[i] = live && channel < dim ? *reinterpret_cast<const float4*>(in.q + query * dim + channel) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (!ROUNDED) {
#pragma unroll
            for (const float4& f : x) peak = max(peak, __float_as_uint(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)))));
            query_lift = lift(peak);
        }
#pragma unroll
        for (int i = 0; i < WIDE; ++i) {
            const float4 f = x[i / 4];
            const float of = i % 4 == 0 ? f.x : i % 4 == 1 ? f.y : i % 4 == 2 ? f.z : f.w;
            if constexpr (ROUNDED) {
                q[i / 16][0][i % 16] = short(bf16_bits(of * job.scale));
            } else {
                const float v = __builtin_ldexpf(of, query_lift);
                const _Float16 high = _Float16(v);
                q[i / 16][0][i % 16] = high;
                q[i / 16][1][i % 16] = _Float16(v - float(high));
            }
        }
    }

    Float8 sums[UNITS];
#pragma unroll
    for (Float8& s : sums) s = Float8(0.f);
    // Of head 2 * share + odd of the set, whose softmax this half of the wave computes
    const int own = 2 * share + odd;
    const float sink = first + own < in.heads ? in.sink[first + own] : -INFINITY;
    // The rounded walk starts from the sink, unless it is a piece. The exact one takes the sink last.
    float exponent = !ROUNDED ? NOTHING : job.one ? sink : -INFINITY, sum = ROUNDED && job.one && sink > -INFINITY ? 1.f : 0.f;

    // A thread stages 8 channels of two rows.
    static_assert(THREADS == DIM / 8 * STEP / 2);
    const int chunk = me % (DIM / 8), pair = me / (DIM / 8);
    Raw<T> raw[2] = {};  // zeros where there is no channel
    const auto fetch_step = [&](int j) {
        if (j >= end || chunk * 8 >= dim) return;
        // Past the end the last row once more: its weight will be zero.
#pragma unroll
        for (int i = 0; i < 2; ++i) rows.get<T>(min(j + 2 * pair + i, end - 1), chunk * 8, raw[i]);
    };
    const auto swap_peaks = [&] {
        if (!F::LIFTED) return;
        const uint32_t peak = wave_max(max(peak_of(raw[0]), peak_of(raw[1])));
        if (lane == 0) peaks[wave] = peak;
    };

    fetch_step(begin);
    swap_peaks();
    barrier();
    for (int j = begin; j < end; j += STEP) {
        int up = 0;
        if (F::LIFTED) {
            uint32_t peak = 0;
#pragma unroll
            for (uint32_t p : peaks) peak = max(peak, p);
            up = lift(peak);
        }
        uint32_t x[2][2][8];  // [row][high, low]
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int c = 0; c < 8; ++c) F::convert(raw[i], c, up, x[i][0][c], x[i][1][c]);
#pragma unroll
            for (int p = 0; p < PARTS; ++p) {
                const uint32_t(&w)[8] = x[i][p];
                *reinterpret_cast<uint4*>(&staged[p][2 * pair + i][chunk * 8]) = {w[0] | w[1] << 16, w[2] | w[3] << 16, w[4] | w[5] << 16, w[6] | w[7] << 16};
            }
        }
        const auto transpose = [&] {
#pragma unroll
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int p = 0; p < PARTS; ++p)
                    *reinterpret_cast<uint32_t*>(transposed(p, chunk * 8 + c) + (2 * pair ^ 8 * flip(c))) = x[0][p][c] | x[1][p][c] << 16;
        };
        if (BOTH) transpose();
        barrier();
        fetch_step(j + STEP);  // arrives while this step is computed

        // The share's part of the logits. A lane has those of its query with rows 2 e + odd.
        if (busy) {
            // An instruction rounds its sum up to 16 times. So the large products start a new one each time and the small ones,
            // those of a low part, have their own.
            Float8 large = Float8(0.f), small = Float8(0.f);
#pragma unroll
            for (int u = 0; u < UNITS; ++u) {
                const int channel = share * WIDE + 16 * u;
                if (channel >= dim) continue;
                if (PARTS == 2) small = multiply(operand<Operand>(&staged[PARTS - 1][r][channel]), q[u][0], small);
                const Operand row = operand<Operand>(&staged[0][r][channel]);
                if (PQ == 2) small = multiply(row, q[u][PQ - 1], small);
                large += multiply(row, q[u][0], Float8(0.f));
            }
#pragma unroll
            for (int e = 0; e < 8; ++e)
                logits[set][r][(2 * e + odd) * SHARES + share] = ROUNDED ? large[e] : __builtin_ldexpf(large[e] + small[e], -query_lift - up);
        }
        barrier();

        // The softmax of query `own`: a lane has row r. The exact form has exponentials relative to a power of two, so that shrinking
        // the sums does not round, and as pairs of float16 times 2^15.
        if (busy) {
            const float4* parts = reinterpret_cast<const float4*>(&logits[set][own][r * SHARES]);
            const float4 a = parts[0], b = parts[1];
            float logit = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
            logit = j + r >= end ? -INFINITY : ROUNDED ? logit : logit * job.scale;
            float most = half_wave_max(logit);
            most = fmaxf(exponent, ROUNDED ? most : ceilf(most));
            const float shrink = ROUNDED ? __builtin_amdgcn_exp2f((exponent - most) * LOG2_E) : __builtin_ldexpf(1.f, int(fmaxf(exponent - most, -1000.f)));
            exponent = most;
            const float w = __builtin_amdgcn_exp2f(ROUNDED ? (logit - exponent) * LOG2_E : logit - exponent);
            sum = fmaf(sum, shrink, half_wave_sum(w));
            uint32_t high, low;
            if (ROUNDED) high = bf16_bits(w);
            else split(w * 32768.f, high, low);
            weights[set][0][own][r] = high;
            if (PQ == 2) weights[set][PQ - 1][own][r] = low;
            if (r == 0) shrinks[set][own] = shrink;
        }
        if (!BOTH) transpose();
        barrier();

        // Weights times rows, a new sum for each step
        if (busy) {
            const Operand high = operand<Operand>(weights[set][0][r]), low = operand<Operand>(weights[set][PQ - 1][r]);
            const float shrink = shrinks[set][r];
#pragma unroll
            for (int u = 0; u < UNITS; ++u) {
                const int channel = share * WIDE + 16 * u;
                if (channel >= dim) break;
                Float8 s = Float8(0.f);
                if (PARTS == 2) s = multiply(flipped<Operand>(transposed(PARTS - 1, channel + r), flip(r)), high, s);
                const Operand row = flipped<Operand>(transposed(0, channel + r), flip(r));
                if (PQ == 2) s = multiply(row, low, s);
                s = multiply(row, high, s);
#pragma unroll
                for (int e = 0; e < 8; ++e) sums[u][e] = fmaf(sums[u][e], shrink, ROUNDED ? s[e] : __builtin_ldexpf(s[e], -15 - up));
            }
        }
        swap_peaks();
        barrier();
    }

    if (busy && r == 0) logits[set][own][0] = sum, logits[set][own][1] = exponent;
    barrier();
    if (!live) return;
    sum = logits[set][r][0], exponent = logits[set][r][1];
    float by = 1.f;
    if (job.one) {
        if (!ROUNDED && in.sink[mine] > -INFINITY) {
            const float s = in.sink[mine] * LOG2_E, most = fmaxf(exponent, ceilf(s));
            by = __builtin_ldexpf(1.f, int(fmaxf(exponent - most, -1000.f)));
            sum = fmaf(sum, by, __builtin_amdgcn_exp2f(s - most));
        }
        by = sum > 0.f && rows.total ? by / sum : 0.f;
    }
    const size_t piece = size_t(blockIdx.y) * in.m * in.heads + query;
    float* y = job.one ? job.y + query * dim : job.part + piece * dim;
#pragma unroll
    for (int u = 0; u < UNITS; ++u)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int channel = share * WIDE + 16 * u + 2 * e + odd;
            float v = sums[u][e] * by;
            if (channel >= dim) continue;
            y[channel] = job.one ? turn_back(in, token, channel, v, across<16>(v)) : v;
        }
    if (!job.one && share == 0 && !odd) job.head[piece] = {exponent, sum};
}

// Adds up the pieces and the sink. Grid (heads, m); a thread takes a channel.
template <bool ROUNDED>
__global__ void combine(Job job) {
    const CompressedAttentionInput& in = job.in;
    const int channel = threadIdx.x, dim = in.dim;
    const size_t rows = size_t(in.m) * in.heads, row = size_t(blockIdx.y) * in.heads + blockIdx.x;
    const auto factor = [](float d) { return ROUNDED ? __builtin_amdgcn_exp2f(d * LOG2_E) : __builtin_ldexpf(1.f, int(fmaxf(d, -1000.f))); };
    const float sink = in.sink[blockIdx.x] * (ROUNDED ? 1.f : LOG2_E);
    float exponent = ROUNDED ? sink : fmaxf(NOTHING, ceilf(sink));
#pragma unroll 4
    for (int p = 0; p < job.pieces; ++p) exponent = fmaxf(exponent, job.head[p * rows + row].exponent);
    float sum = 0.f, total = sink > -INFINITY ? __builtin_amdgcn_exp2f((sink - exponent) * (ROUNDED ? LOG2_E : 1.f)) : 0.f;
#pragma unroll 4
    for (int p = 0; p < job.pieces; ++p) {
        const Head h = job.head[p * rows + row];
        const float f = h.sum > 0.f ? factor(h.exponent - exponent) : 0.f, x = channel < dim ? job.part[(p * rows + row) * dim + channel] : 0.f;
        total = fmaf(h.sum, f, total);
        sum = fmaf(x, f, sum);
    }
    const float y = total > 0.f ? sum / total : 0.f, turned = turn_back(in, blockIdx.y, min(channel, dim - 1), y, across<1>(y));
    if (channel < dim) job.y[row * dim + channel] = turned;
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
        g_err = std::string("compressed attention: ") + e.what();
        return 1;
    }
}

// A multiprocessor of HIP's (two compute units) runs one block at a time. Pieces are chosen so that the last round of blocks
// is nearly full, if that gains a tenth.
int pieces_of(const CompressedAttentionInput& in) {
    int device = 0, units = 0;
    if (hipGetDevice(&device) != hipSuccess || hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess) units = 20;
    const int rows = in.window + in.k;
    const long blocks = long(divide_up(in.heads, TILE)) * in.m, at_a_time = std::max(1, units);
    constexpr int LEAST = 32, ADDING = 8;  // rows of a piece; what it costs to add up a piece, in rows
    int pieces = 1;
    double best = 1e30;
    for (int n = 1; n <= std::min(64, divide_up(rows, LEAST)); ++n) {
        const double time = double((blocks * n + at_a_time - 1) / at_a_time) * (double(rows) / n + (n > 1 ? ADDING : 0));
        if (time < .9 * best) best = time, pieces = n;
    }
    return pieces;
}

size_t scratch_of(const CompressedAttentionInput& in, int pieces) { return size_t(pieces) * in.m * in.heads * (in.dim * sizeof(float) + sizeof(Head)); }

template <bool ROUNDED>
void attend(const CompressedAttentionInput& in, int pieces, bool one, float* y, void* scratch, hipStream_t stream) {
    require(in.m > 0 && in.heads > 0 && in.cap > 0 && in.k >= 0, "the sizes must be positive");
    require(in.dim >= 16 && in.dim % 16 == 0 && in.dim <= DIM, "dim must be a multiple of 16 up to 512");
    require(in.rot >= 0 && in.rot % 2 == 0 && in.rot <= in.dim, "rot must be even and at most dim");
    Job job = {in, y, pieces, one, ROUNDED ? in.scale : in.scale * LOG2_E, static_cast<float*>(scratch)};
    job.head = reinterpret_cast<Head*>(job.part + size_t(pieces) * in.m * in.heads * in.dim);
    const dim3 grid(divide_up(in.heads, TILE), pieces, in.m);
    if (in.type == F32) walk<F32, ROUNDED><<<grid, THREADS, 0, stream>>>(job);
    else if (in.type == F16) walk<F16, ROUNDED><<<grid, THREADS, 0, stream>>>(job);
    else if (in.type == BF16) walk<BF16, ROUNDED><<<grid, THREADS, 0, stream>>>(job);
    else if (in.type == Q8_0 && in.dim % 32 == 0) walk<Q8_0, ROUNDED><<<grid, THREADS, 0, stream>>>(job);
    else throw std::runtime_error("a cache is float32, float16, bfloat16, or Q8_0 with whole blocks of 32 columns");
    if (!one) combine<ROUNDED><<<dim3(in.heads, in.m), divide_up(in.dim, 32) * 32, 0, stream>>>(job);
}

}  // namespace

const char* compressed_attention_rocm_error() { return g_err.c_str(); }

int compressed_attention_rocm_pool(const float* v, const float* g, const float* norm, const float* turn, int blocks, int ratio,
                                   int dim, int overlap, int before, int rot, float eps, float* c, hipStream_t stream) {
    return guard([&] {
        require(blocks > 0 && ratio > 0 && dim > 0 && dim <= 4 * POOL_THREADS, "the sizes must be positive, and dim at most 1024");
        require((overlap == 0 || overlap == 1) && (before == 0 || (before == 1 && overlap)), "before needs overlap, and both are 0 or 1");
        require(rot >= 0 && rot % 2 == 0 && rot <= dim, "rot must be even and at most dim");
        const PoolJob job = {v, g, norm, turn, c, blocks, ratio, dim, overlap, before, rot, eps};
        (dim <= POOL_THREADS ? k_pool<1> : dim <= 2 * POOL_THREADS ? k_pool<2> : k_pool<4>)<<<blocks, POOL_THREADS, 0, stream>>>(job);
    });
}

size_t compressed_attention_rocm_candidates_scratch(int m, int n, int size) { return size_t(m) * (divide_up(n, size) * sizeof(uint32_t) + sizeof(Cut)); }

int compressed_attention_rocm_candidates(const float* scores, const int* visible, int m, int n, int top, int size,
                                         uint8_t* mask, void* scratch, hipStream_t stream) {
    return guard([&] {
        require(m > 0 && n > 0 && top > 0 && size > 0, "the sizes must be positive");
        Groups job = {scores, visible, mask, static_cast<uint32_t*>(scratch), nullptr, n, top, size, divide_up(n, size)};
        job.cuts = reinterpret_cast<Cut*>(job.keys + size_t(m) * job.groups);
        k_best<<<dim3(divide_up(job.groups, 256), m), 256, 0, stream>>>(job);
        k_cut<<<m, CUT_THREADS, 0, stream>>>(job);
        k_mask<<<dim3(divide_up(n, 1024), m), 256, 0, stream>>>(job);
    });
}

int compressed_attention_rocm_score_bf16(const float* q, const float* w, const float* keys, const int* visible, int m, int n,
                                         int heads, int dim, float scale, float* scores, hipStream_t stream) {
    return guard([&] {
        require(m > 0 && n > 0 && heads > 0 && heads <= 64, "the sizes must be positive, and heads at most 64");
        require(dim > 0 && dim % 16 == 0 && dim <= 128, "dim must be a multiple of 16 up to 128");
        const ScoreJob job = {q, w, keys, visible, scores, m, n, heads, dim, scale};
        constexpr int FEW = 8;
        const int rows = m * heads <= 32 && heads > FEW ? 32 : 64, each = rows / heads, sets = heads <= FEW ? 4 : m <= each ? 1 : m <= 2 * each ? 2 : 4, tiles = divide_up(m, each * sets);
        const dim3 grid(tiles, std::min(divide_up(n, 256), std::max(1, 320 / sets / tiles)));
        const auto kernel = heads <= FEW ? k_score<4, 64, 4> : rows == 32 ? k_score<1, 32, 1> : sets == 1 ? k_score<1, 64, 1> : sets == 2 ? k_score<2, 64, 1> : k_score<4, 64, 1>;
        kernel<<<grid, sets * 128, 0, stream>>>(job);
    });
}

size_t compressed_attention_rocm_attend_scratch(const CompressedAttentionInput& in) {
    const int pieces = pieces_of(in);
    return pieces == 1 ? 16 : scratch_of(in, pieces);
}

int compressed_attention_rocm_attend(const CompressedAttentionInput& in, float* y, void* scratch, hipStream_t stream) {
    return guard([&] {
        const int pieces = pieces_of(in);
        attend<false>(in, pieces, pieces == 1, y, scratch, stream);
    });
}

size_t compressed_attention_rocm_attend_bf16_scratch(const CompressedAttentionInput& in, int parts) { return parts ? scratch_of(in, parts) : 16; }

int compressed_attention_rocm_attend_bf16(const CompressedAttentionInput& in, int parts, float* y, void* scratch, hipStream_t stream) {
    return guard([&] {
        require(parts >= 0, "parts must not be negative");
        attend<true>(in, std::max(1, parts), parts == 0, y, scratch, stream);
    });
}
