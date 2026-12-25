// SPDX-License-Identifier: MIT
// See pooled_latent_attention_rocm.h.
//
// select:     a block a token: bins of equal width find the neighbourhood of the last group that is chosen, its bits, 11 at a
//             time, the group itself.
// attend:     a block takes 32 heads of a token and a piece of the rows that the token reads, and walks over the piece once, 16
//             rows at a time: logits, a running softmax, and the weighted sums. One row serves all heads as key and value, so a
//             block stages it once. With several pieces `combine` adds them up. Both products run on the matrix instruction
//             (WMMA) for float16 with float32 sums. The operands are nevertheless exact or good to about float32's precision:
//             a query, a weight or a number of a float32 or Q8_0 row is the sum of two float16 numbers, x = high + low; a
//             float16 or bfloat16 number and an E4M3 code are one. (Of two low parts the product is left out; it is below 2^-22
//             of the whole.) Before it is split, a query is scaled by a power of two that brings its largest channel near
//             float16's largest, and rows that float16 cannot hold likewise, a step at a time.
// attend_fp8: the same walk, 32 rows at a time. E4M3 queries, weights and codes are each one float16 number.
#include "pooled_latent_attention_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

enum { F32 = POOLED_LATENT_F32, F16 = POOLED_LATENT_F16, Q8_0 = POOLED_LATENT_Q8_0, BF16 = POOLED_LATENT_BF16, FP8 = POOLED_LATENT_FP8 };

thread_local std::string g_err;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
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

// Has x computed before any load that comes after this. The compiler would start those of all rounds of a loop at once, and has
// not the registers.
template <class T>
__device__ __forceinline__ void in_turn(T& x) {
    asm volatile("" : "+v"(x) : : "memory");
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

// An operand of the matrix instruction
__device__ __forceinline__ Half16 operand(const uint16_t* p, int flip = 0) {  // p[0 .. 15], or if `flip` p[8 .. 15] and p[0 .. 7]
    struct Two {
        uint4 a, b;
    } two = {*reinterpret_cast<const uint4*>(p + 8 * flip), *reinterpret_cast<const uint4*>(p + 8 * (1 - flip))};
    return __builtin_bit_cast(Half16, two);
}
// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

// ---- select ----

// Larger score, larger key, and never 0. 0 and -0 have the same.
__device__ __forceinline__ uint32_t order(float v) {
    const uint32_t u = __float_as_uint(v);
    return v == 0.f ? 0x80000000u : u >> 31 ? ~u : u | 0x80000000u;
}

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

// Grid (m). The groups before the token's own are ranked.
__global__ void __launch_bounds__(SELECT_THREADS) k_select(const float* __restrict__ scores, const int* __restrict__ pos, int groups,
                                                           int ratio, int top, int* __restrict__ idx) {
    __shared__ Select S;
    constexpr int WAVES = SELECT_THREADS / 32;
    const int tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5);
    const int last_row = pos[blockIdx.x], whole = last_row / ratio, tail = last_row % ratio + 1, width = (top + 1) * ratio;
    const float* s = scores + size_t(blockIdx.x) * groups;
    int* out = idx + size_t(blockIdx.x) * width;
    if (whole <= top) {  // everything
        for (int i = tid; i < width; i += SELECT_THREADS) out[i] = i <= last_row ? i : -1;
        return;
    }

    // Find the key of the last group in rank: every larger one is listed, and the first `want` groups that have it.
    //
    // Bins of equal width between the smallest and the largest score usually leave few keys in the bin of the last; those go to
    // shared memory. Rounding cannot reorder two scores' bins. If the scores are too uneven for this, or tied, the bits alone do it.
    float lo = INFINITY, hi = -INFINITY;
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
    int want = top;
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

    // Waves take runs of 32 groups, in order.
    const int rows = divide_up(whole, 32), each = divide_up(rows, WAVES);
    const int r0 = min(rows, wave * each), r1 = min(rows, r0 + each);
    const auto load = [&](int r, uint32_t (&key)[AHEAD]) {  // key 0 where there is no group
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
            const int e = eq + __builtin_popcount(em & lower);  // equal keys before this group
            if (key[j] > last || (key[j] == last && e < want)) {
                const int start = (gt + __builtin_popcount(gm & lower) + min(e, want)) * ratio, group = (r + j) * 32 + lane;
                for (int i = 0; i < ratio; ++i) out[start + i] = group * ratio + i;
            }
            gt += __builtin_popcount(gm);
            eq += __builtin_popcount(em);
        }
    }
    // The token's own group follows, up to the token.
    for (int i = tid; i < ratio; i += SELECT_THREADS) out[top * ratio + i] = i < tail ? whole * ratio + i : -1;
}

// ---- attend ----

constexpr float LOG2_E = 1.4426950408889634f;
constexpr float NOTHING = -1e30f;  // the exponent of a sum that has seen nothing yet
constexpr float MOST = 448.f;      // the largest E4M3 number

__device__ __forceinline__ uint32_t wave_max(uint32_t x) {
    return over_lanes(x, [](uint32_t a, uint32_t b) { return max(a, b); });
}
// Over lanes 0 .. 15 and over 16 .. 31, apart from each other
__device__ __forceinline__ float half_wave_max(float x) {
    return over_lanes<16>(x, [](float a, float b) { return fmaxf(a, b); });
}
__device__ __forceinline__ float half_wave_sum(float x) {
    return over_lanes<16>(x, [](float a, float b) { return a + b; });
}
__device__ __forceinline__ uint32_t half_bits(float x) { return __builtin_bit_cast(uint16_t, _Float16(x)); }
__device__ __forceinline__ float half_at(uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); }
__device__ __forceinline__ void split(float x, uint32_t& high, uint32_t& low) {
    const _Float16 h = _Float16(x);
    high = __builtin_bit_cast(uint16_t, h);
    low = half_bits(x - float(h));
}
// The power of two that brings `peak`, the bits of a float32, into [2^14, 2^15), as an exponent. For zero, infinity and NaN any will do.
__device__ __forceinline__ int lift(uint32_t peak) { return 14 - (int(peak >> 23 & 255) - 127); }

// The nearest E4M3 number, halves to even, at most 448 in size. |x| is below 460.
__device__ __forceinline__ float to_e4m3(float x) {
    const uint32_t u = __float_as_uint(x);
    const float normal = __uint_as_float((u + 0x7ffffu + (u >> 20 & 1)) & 0xfff00000u);
    return fabsf(x) < 0x1p-6f ? rintf(x * 512.f) * (1.f / 512.f) : normal;
}

struct Head {
    float exponent;  // the sums are to be multiplied by 2^exponent, or in attend_fp8 by e^exponent
    float sum;       // of the weights
};

struct Job {
    PooledLatentAttentionInput in;
    float* y;
    int pieces;
    float scale;  // of the logits: with log2(e) in it in the exact form, whose logits count in powers of two
    float* part;  // [pieces][m * heads][latent]
    Head* head;   // [pieces][m * heads]
};

// Eight channels of a latent row as they are stored.
template <int T>
struct Raw {
    static constexpr int WORDS = T == F32 ? 8 : T == Q8_0 || T == FP8 ? 2 : 4;
    uint32_t w[WORDS];
    uint32_t scale;  // Q8_0
};
template <int T>
__device__ __forceinline__ void fetch(const void* c, const void* scales, size_t at, Raw<T>& r) {
    if constexpr (Raw<T>::WORDS == 2) {
        const uint2 x = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(c) + at);
        r.w[0] = x.x, r.w[1] = x.y;
        if (T == Q8_0) r.scale = static_cast<const uint16_t*>(scales)[at / 32];
    } else {
        const uint4* p = T == F32 ? reinterpret_cast<const uint4*>(static_cast<const float*>(c) + at)
                                  : reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(c) + at);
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
// How the numbers of a step become operands
template <int T>
struct Form {
    static constexpr int PARTS = T == F32 || T == Q8_0 ? 2 : 1;  // float16 numbers for each
    static constexpr bool LIFTED = T != F16 && T != FP8;         // times a power of two to fit float16
    // Channel i. FP8: the code's number / 256; its scale comes later.
    __device__ __forceinline__ static void convert(const Raw<T>& r, int i, int up, uint32_t& high, uint32_t& low) {
        if constexpr (T == F16) {
            high = r.w[i / 2] >> (i % 2 * 16) & 0xffff;
        } else if constexpr (T == FP8) {
            const uint32_t code = r.w[i / 4] >> (i % 4 * 8);
            high = (code & 0x80) << 8 | (code & 0x7f) << 7;
        } else if constexpr (T == BF16) {
            high = half_bits(__builtin_ldexpf(__uint_as_float(i % 2 ? r.w[i / 2] & 0xffff0000u : r.w[i / 2] << 16), up));
        } else {
            const float x = T == Q8_0 ? half_at(r.scale) * float(int8_t(r.w[i / 4] >> (i % 4 * 8))) : __uint_as_float(r.w[i]);
            split(__builtin_ldexpf(x, up), high, low);
        }
    }
};
// Eight channels as float16 numbers, two in a word
struct Halves {
    uint32_t w[2][4];  // [high, low]
};
template <int T>
__device__ __forceinline__ void convert(const Raw<T>& r, int up, Halves& to) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t x[2][2] = {};
#pragma unroll
        for (int c = 0; c < 2; ++c) Form<T>::convert(r, 2 * i + c, up, x[c][0], x[c][1]);
#pragma unroll
        for (int p = 0; p < Form<T>::PARTS; ++p) to.w[p][i] = x[0][p] | x[1][p] << 16;
    }
}
__device__ __forceinline__ void stage(uint16_t* to, const uint32_t (&w)[4]) { *reinterpret_cast<uint4*>(to) = {w[0], w[1], w[2], w[3]}; }

constexpr int SHARES = 8;    // waves that share the channels of 16 queries
constexpr int WIDE = 64;     // latent channels of a share
constexpr int LATENT = WIDE * SHARES, ROPE = 64;
constexpr int SETS = 2, TILE = 16 * SETS, THREADS = SETS * SHARES * 32;  // sets of 16 queries, queries and threads of a block

// Fewer than 512 latent channels are filled up with zeros. Grid (tiles of heads, pieces, tokens). A wave has 16 queries and a share of their channels. A step: it stages rows, computes its
// channels' part of the logits, then the exponentials of two whole queries, and then its channels of the sums. In between the waves
// swap what they have through the LDS. ROUNDED: attend_fp8, whose exponents are natural and not whole.
// LONG: many roundings that go one way add up. So some steps have a sum of their own, `sums`, before they go to `totals`.
template <int T, bool ROUNDED, bool LONG>
__global__ void __launch_bounds__(THREADS) walk(Job job) {
    using F = Form<T>;
    static_assert(!ROUNDED || T == FP8, "rows of codes");
    // A step has one or two HALVES of 16 rows.
    constexpr int HALVES = ROUNDED ? 2 : 1, STEP = 16 * HALVES, PARTS = F::PARTS, PQ = ROUNDED ? 1 : 2, UNITS = WIDE / 16;
    // Only where a step is one operand there is room for the rows and the transposed rows at a time.
    constexpr bool BOTH = PARTS == 1 && HALVES == 1;
    // The LDS has 32 banks of 4 bytes and takes a cycle for each lane that wants the same one: hence the gaps, and `flip`.
    __shared__ __align__(16) uint16_t staged[PARTS * HALVES][16][LATENT + (BOTH ? 8 : 40)];  // the rows, and then (or `beside`) transposed
    __shared__ __align__(16) uint16_t beside[BOTH ? LATENT / 8 : 1][8 * 16 + 8];
    static_assert(BOTH || sizeof(staged[0]) >= LATENT / 8 * (8 * 16 + 8) * 2, "the transposed rows need less room");
    __shared__ __align__(16) uint16_t turned[HALVES][2][16][ROPE + 8];  // the rotary keys [high, low]
    __shared__ __align__(16) float logits[SETS][16][16 * SHARES + 4];
    __shared__ __align__(16) uint16_t weights[SETS][HALVES * PQ][16][16 + 8];  // [queries][high, low]
    __shared__ __align__(16) float row_scales[T == FP8 ? HALVES : 1][2][8];    // of row 2 e + odd: [odd][e]
    __shared__ float shrinks[SETS][16], unit_of[T == FP8 ? SETS : 1][16];
    __shared__ uint32_t peaks[THREADS / 32], rope_peaks[THREADS / 32];
    const auto flip = [](int channel) { return channel >> 2 & 1; };
    const auto transposed = [&](int part, int channel) {
        return (BOTH ? beside[0] : &staged[part][0][0]) + channel / 8 * (8 * 16 + 8) + channel % 8 * 16;
    };

    const PooledLatentAttentionInput& in = job.in;
    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4, latent = in.latent, rope = in.rope;
    const int wave = uniform(me >> 5), set = wave / SHARES, share = wave % SHARES;
    const int token = blockIdx.z, first = int(blockIdx.x) * TILE + set * 16, mine = first + r;
    const bool live = mine < in.heads, busy = first < in.heads;  // the lane has a query; the wave has one
    const size_t query = size_t(token) * in.heads + (live ? mine : 0);

    // The rows that the token reads
    const int* list = in.idx + size_t(token) * in.k;
    int total, start = 0;
    if (in.k) {  // up to the first -1
        uint32_t least = in.k;
        for (int i = me; i < in.k; i += 4 * THREADS) {
            int x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] = list[min(i + j * THREADS, in.k - 1)];
#pragma unroll
            for (int& v : x) loaded(v);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (x[j] < 0) least = min(least, uint32_t(min(i + j * THREADS, in.k - 1)));
        }
        least = over_lanes(least, [](uint32_t a, uint32_t b) { return min(a, b); });
        if (lane == 0) peaks[wave] = least;
        barrier();
#pragma unroll
        for (uint32_t p : peaks) least = min(least, p);
        barrier();
        total = uniform(least);
    } else {
        const int from = in.span[2 * token], last = in.span[2 * token + 1];
        total = max(0, last - from + 1);
        start = total ? from % in.cap : 0;
    }
    const auto row_at = [&](int i) {
        if (in.k) return list[i];
        const int row = start + i;
        return row < in.cap ? row : row - in.cap;
    };
    const int piece = blockIdx.y, steps = divide_up(total, STEP);
    const int begin = int((long long)piece * steps / job.pieces) * STEP, end = min(int((long long)(piece + 1) * steps / job.pieces) * STEP, total);

    // The queries. The last unit is the rotary part, whose channels the first shares have.
    const bool rotary = share * 16 < rope;
    Half16 q[UNITS][PQ], qr[2];
    int q_up = 0, qr_up = 0;
    float q_scale = 1.f;
    {
        const auto at = [](const float4& f, int i) { return i == 0 ? f.x : i == 1 ? f.y : i == 2 ? f.z : f.w; };
        const auto size = [](const float4& f) { return fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))); };
        const float4 none = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 x[WIDE / 4], xr[4];
        float peak = 0.f, rope_peak = 0.f;
#pragma unroll
        for (int i = 0; i < WIDE / 4; ++i) {
            const int channel = share * WIDE + 4 * i;
            x[i] = live && channel < latent ? *reinterpret_cast<const float4*>(in.ql + query * latent + channel) : none;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) xr[i] = live && rotary ? *reinterpret_cast<const float4*>(in.qr + query * rope + share * 16 + 4 * i) : none;
#pragma unroll
        for (const float4& f : x) peak = fmaxf(peak, size(f));
#pragma unroll
        for (const float4& f : xr) rope_peak = fmaxf(rope_peak, size(f));
        q_up = lift(__float_as_uint(peak)), qr_up = lift(__float_as_uint(rope_peak));
        float inverse = 0.f;
        if (ROUNDED) {  // needs the largest of all shares
            logits[set][r][share] = live ? peak : 0.f;
            barrier();
#pragma unroll
            for (int i = 0; i < SHARES; ++i) peak = fmaxf(peak, logits[set][r][i]);
            barrier();
            q_scale = peak / MOST;
            inverse = q_scale > 0.f ? 1.f / q_scale : 0.f;
        }
#pragma unroll
        for (int i = 0; i < WIDE; ++i) {
            const float v = at(x[i / 4], i % 4);
            if constexpr (ROUNDED) {
                q[i / 16][0][i % 16] = _Float16(to_e4m3(v * inverse));
            } else {
                const float lifted = __builtin_ldexpf(v, q_up);
                const _Float16 high = _Float16(lifted);
                q[i / 16][0][i % 16] = high;
                q[i / 16][PQ - 1][i % 16] = _Float16(lifted - float(high));
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float lifted = __builtin_ldexpf(at(xr[i / 4], i % 4), qr_up);
            const _Float16 high = _Float16(lifted);
            qr[0][i] = high;
            qr[1][i] = _Float16(lifted - float(high));
        }
    }

    constexpr int STEPS_OF_A_SUM = 32;
    Float8 sums[UNITS], totals[LONG ? UNITS : 1];
#pragma unroll
    for (Float8& x : sums) x = Float8(0.f);
#pragma unroll
    for (Float8& x : totals) x = Float8(0.f);
    float fade = 1.f;  // what `totals` have yet to be multiplied by
    const auto add_up = [&] {
#pragma unroll
        for (int u = 0; u < (LONG ? UNITS : 0); ++u) totals[u] = totals[u] * fade + sums[u], sums[u] = Float8(0.f);
        fade = 1.f;
    };
    // Of head 2 * share + odd of the set, whose softmax this half of the wave computes
    const int own = 2 * share + odd;
    float exponent = NOTHING, sum = 0.f, sum_total = 0.f, sum_fade = 1.f;

    // A thread stages 8 channels of two rows of each half, and of up to one row of rotary keys. FP8: a wave stages the scales.
    static_assert(THREADS == LATENT / 8 * 16 / 2);
    const int chunk = me % (LATENT / 8), pair = me / (LATENT / 8), rope_chunk = me % (ROPE / 8), rope_row = me / (ROPE / 8);
    const bool rope_here = rope_row < STEP && rope_chunk * 8 < rope;
    Raw<T> raw[HALVES][2] = {};  // zeros where there is no channel
    Raw<F32> raw_rope = {};
    float raw_scale = 0.f;
    // The places of the rows come from the list one step earlier, or a step would wait for them.
    int place[2 * HALVES] = {}, rope_place = 0, scale_place = 0;
    const auto find_step = [&](int j) {
        if (j >= end) return;
        // Past the end the last row once more: its weight will be zero.
#pragma unroll
        for (int i = 0; i < 2 * HALVES; ++i) place[i] = row_at(min(j + i / 2 * 16 + 2 * pair + i % 2, end - 1));
        rope_place = row_at(min(j + rope_row % STEP, end - 1));
        if (T == FP8) scale_place = row_at(min(j + me % STEP, end - 1));
    };
    const auto fetch_step = [&](int j) {
        if (j >= end) return;
        if (chunk * 8 < latent)
#pragma unroll
            for (int i = 0; i < 2 * HALVES; ++i) fetch<T>(in.c, in.c_scales, size_t(place[i]) * latent + chunk * 8, raw[i / 2][i % 2]);
        if (rope_here) fetch<F32>(in.kr, nullptr, size_t(rope_place) * rope + rope_chunk * 8, raw_rope);
        if (T == FP8 && me < STEP) raw_scale = static_cast<const float*>(in.c_scales)[scale_place];
        find_step(j + STEP);
    };
    const auto swap_peaks = [&] {
        if constexpr (F::LIFTED) {
            const uint32_t peak = wave_max(max(peak_of(raw[0][0]), peak_of(raw[0][1])));
            if (lane == 0) peaks[wave] = peak;
        }
        const uint32_t peak = wave_max(rope_here ? peak_of(raw_rope) : 0);
        if (lane == 0) rope_peaks[wave] = peak;
    };

    find_step(begin);
    fetch_step(begin);
    swap_peaks();
    barrier();
    int since = 0;
    for (int j = begin; j < end; j += STEP) {
        int up = 0, rope_up = 0;
        {
            uint32_t peak = 0, rope_peak = 0;
#pragma unroll
            for (int i = 0; i < THREADS / 32; ++i) {
                if (F::LIFTED) peak = max(peak, peaks[i]);
                if (i < STEP * ROPE / 8 / 32) rope_peak = max(rope_peak, rope_peaks[i]);
            }
            if (F::LIFTED) up = lift(peak);
            rope_up = lift(rope_peak);
        }
        Halves x[HALVES][2];
#pragma unroll
        for (int i = 0; i < 2 * HALVES; ++i) {
            convert<T>(raw[i / 2][i % 2], up, x[i / 2][i % 2]);
#pragma unroll
            for (int p = 0; p < PARTS; ++p) stage(&staged[p + i / 2][2 * pair + i % 2][chunk * 8], x[i / 2][i % 2].w[p]);
        }
        if (rope_row < STEP) {
            Halves k;
            convert<F32>(raw_rope, rope_up, k);
#pragma unroll
            for (int p = 0; p < 2; ++p) stage(&turned[rope_row / 16][p][rope_row % 16][rope_chunk * 8], k.w[p]);
        }
        if (T == FP8 && me < STEP) row_scales[me / 16][me % 2][me % 16 / 2] = raw_scale * 256.f;
        const auto transpose = [&] {
#pragma unroll
            for (int i = 0; i < HALVES; ++i)
#pragma unroll
                for (int p = 0; p < PARTS; ++p)
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const uint32_t a = x[i][0].w[p][c / 2], b = x[i][1].w[p][c / 2];
                        *reinterpret_cast<uint32_t*>(transposed(p + i, chunk * 8 + c) + (2 * pair ^ 8 * flip(c))) =
                            c % 2 ? a >> 16 | (b & 0xffff0000u) : (a & 0xffffu) | b << 16;
                    }
        };
        if (BOTH) transpose();
        barrier();
        fetch_step(j + STEP);  // arrives while this step is computed

        float logit[HALVES];  // of query `own` with row 16 i + r
#pragma unroll
        for (int i = 0; i < HALVES; ++i) {
            // The share's part of the logits. A lane has those of its query with rows 2 e + odd.
            if (busy) {
                // An instruction rounds its sum up to 16 times. So the large products start a new one each time and the small ones,
                // those of a low part, have their own. Products of two E4M3 numbers have 8 bits, and their sums hardly round.
                Float8 large = Float8(0.f), small = Float8(0.f);
#pragma unroll
                for (int u = 0; u < UNITS; ++u) {
                    const int channel = share * WIDE + 16 * u;
                    if (PARTS == 2) small = multiply(operand(&staged[PARTS - 1][r][channel]), q[u][0], small);
                    const Half16 row = operand(&staged[i][r][channel]);
                    if (PQ == 2) small = multiply(row, q[u][PQ - 1], small);
                    if (ROUNDED) large = multiply(row, q[u][0], large);
                    else large += multiply(row, q[u][0], Float8(0.f)), in_turn(small);
                    in_turn(large);
                }
                Float8 turn = Float8(0.f);
                if (rotary) {
                    const Half16 row = operand(&turned[i][0][r][share * 16]);
                    turn = multiply(operand(&turned[i][1][r][share * 16]), qr[0], turn);
                    turn = multiply(row, qr[1], turn);
                    turn = multiply(row, qr[0], turn);
                }
                float scales[8];
                if (T == FP8) {
                    const float4* s = reinterpret_cast<const float4*>(row_scales[i][odd]);
                    const float4 a = s[0], b = s[1];
                    scales[0] = a.x, scales[1] = a.y, scales[2] = a.z, scales[3] = a.w, scales[4] = b.x, scales[5] = b.y, scales[6] = b.z, scales[7] = b.w;
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float v = ROUNDED ? large[e] * scales[e] * q_scale
                              : T == FP8 ? __builtin_ldexpf(large[e] + small[e], -q_up) * scales[e]
                                         : __builtin_ldexpf(large[e] + small[e], -q_up - up);
                    if (rotary) v += __builtin_ldexpf(turn[e], -qr_up - rope_up);
                    logits[set][r][(2 * e + odd) * SHARES + share] = v;
                }
            }
            barrier();
            if (busy) {
                const float4* parts = reinterpret_cast<const float4*>(&logits[set][own][r * SHARES]);
                const float4 a = parts[0], b = parts[1];
                const float all = (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w) * job.scale;
                logit[i] = j + 16 * i + r < end ? all : -INFINITY;
            }
            if (i + 1 < HALVES) barrier();
        }

        // The softmax of query `own`: a lane has row r of each half. The exact form has exponentials relative to a power of two, so
        // that shrinking the sums does not round, and weights as pairs of float16.
        if (busy) {
            float most = logit[0], w[HALVES], added = 0.f, large = 0.f;
#pragma unroll
            for (int i = 1; i < HALVES; ++i) most = fmaxf(most, logit[i]);
            most = half_wave_max(most);
            most = fmaxf(exponent, ROUNDED ? most : ceilf(most));
            const float shrink = ROUNDED ? __builtin_amdgcn_exp2f(fmaxf(exponent - most, -1000.f) * LOG2_E) : __builtin_ldexpf(1.f, int(fmaxf(exponent - most, -1000.f)));
            exponent = most;
#pragma unroll
            for (int i = 0; i < HALVES; ++i) {
                w[i] = __builtin_amdgcn_exp2f(ROUNDED ? (logit[i] - most) * LOG2_E : logit[i] - most);
                added += w[i];
                if (T == FP8) {
                    w[i] *= row_scales[i][r % 2][r / 2];  // with the 256 of the codes
                    large = fmaxf(large, w[i]);
                }
            }
            sum = fmaf(sum, shrink, half_wave_sum(added));
            sum_fade *= shrink;
            // Codes have weights that need a scale for each query: the unit that they are in.
            float by = 32768.f, unit = 1.f;
            if (T == FP8) {
                large = half_wave_max(large);
                if (ROUNDED) unit = large / MOST, by = 1.f;
                else by = __builtin_ldexpf(1.f, min(lift(__float_as_uint(large)), 126)), unit = 1.f / by;
            }
#pragma unroll
            for (int i = 0; i < HALVES; ++i) {
                uint32_t high, low = 0;
                if (ROUNDED) high = half_bits(unit > 0.f ? to_e4m3(w[i] / unit) : 0.f);
                else split(w[i] * by, high, low);
                weights[set][i][own][r] = high;
                if (PQ == 2) weights[set][PQ - 1][own][r] = low;
            }
            if (r == 0) {
                shrinks[set][own] = shrink;
                if (T == FP8) unit_of[set][own] = unit;
            }
        }
        if (!BOTH) transpose();
        barrier();

        // Weights times rows, a new sum for each step
        if (busy) {
            const float shrink = shrinks[set][r], unit = T == FP8 ? unit_of[set][r] : 1.f;
            Half16 w[HALVES * PQ];
#pragma unroll
            for (int i = 0; i < HALVES * PQ; ++i) w[i] = operand(weights[set][i][r]);
#pragma unroll
            for (int u = 0; u < UNITS; ++u) {
                const int channel = share * WIDE + 16 * u;
                Float8 s = Float8(0.f);
                if (PARTS == 2) s = multiply(operand(transposed(PARTS - 1, channel + r), flip(r)), w[0], s);
                const Half16 row = operand(transposed(0, channel + r), flip(r));
                if (PQ == 2) s = multiply(row, w[HALVES * PQ - 1], s);
                s = multiply(row, w[0], s);
                if (HALVES == 2) s = multiply(operand(transposed(HALVES - 1, channel + r), flip(r)), w[HALVES - 1], s);
#pragma unroll
                for (int e = 0; e < 8; ++e) sums[u][e] = fmaf(sums[u][e], shrink, T == FP8 ? s[e] * unit : __builtin_ldexpf(s[e], -15 - up));
                in_turn(sums[u]);
            }
            fade *= shrink;
            if (LONG && ++since == STEPS_OF_A_SUM) {
                add_up();
                sum_total = fmaf(sum_total, sum_fade, sum), sum = 0.f, sum_fade = 1.f;
                since = 0;
            }
        }
        swap_peaks();
        barrier();
    }

    add_up();
    sum = fmaf(sum_total, sum_fade, sum);
    if (busy && r == 0) logits[set][own][0] = sum, logits[set][own][1] = exponent;
    barrier();
    if (!live) return;
    sum = logits[set][r][0], exponent = logits[set][r][1];
    const bool one = job.pieces == 1;
    float by = 1.f;
    if (one) {  // the sink comes last
        const float s = in.sink[mine] * (ROUNDED ? 1.f : LOG2_E), most = fmaxf(exponent, ROUNDED ? s : ceilf(s)), down = fmaxf(exponent - most, -1000.f);
        by = ROUNDED ? __builtin_amdgcn_exp2f(down * LOG2_E) : __builtin_ldexpf(1.f, int(down));
        sum = fmaf(sum, by, s > -INFINITY ? __builtin_amdgcn_exp2f((s - most) * (ROUNDED ? LOG2_E : 1.f)) : 0.f);
        by = sum > 0.f ? by / sum : 0.f;
    }
    const size_t to = size_t(piece) * in.m * in.heads + query;
    float* y = one ? job.y + query * latent : job.part + to * latent;
#pragma unroll
    for (int u = 0; u < UNITS; ++u)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int channel = share * WIDE + 16 * u + 2 * e + odd;
            if (channel < latent) y[channel] = (LONG ? totals[u][e] : sums[u][e]) * by;
        }
    if (!one && share == 0 && !odd) job.head[to] = {exponent, sum};
}

// Adds up the pieces and the sink. Grid (heads, m); a thread takes a channel.
template <bool ROUNDED>
__global__ void combine(Job job) {
    const PooledLatentAttentionInput& in = job.in;
    const int channel = threadIdx.x, latent = in.latent;
    const size_t rows = size_t(in.m) * in.heads, row = size_t(blockIdx.y) * in.heads + blockIdx.x;
    const auto factor = [](float d) {
        d = fmaxf(d, -1000.f);
        return ROUNDED ? __builtin_amdgcn_exp2f(d * LOG2_E) : __builtin_ldexpf(1.f, int(d));
    };
    if (channel >= latent) return;
    const float sink = in.sink[blockIdx.x] * (ROUNDED ? 1.f : LOG2_E);
    float exponent = fmaxf(NOTHING, ROUNDED ? sink : ceilf(sink));
#pragma unroll 4
    for (int p = 0; p < job.pieces; ++p) exponent = fmaxf(exponent, job.head[p * rows + row].exponent);
    // What an addition loses is kept and added at the end.
    struct Sum {
        float value = 0.f, lost = 0.f;
        __device__ __forceinline__ void add(float x) {
            const float now = value + x, back = now - value;
            lost += (value - (now - back)) + (x - back);
            value = now;
        }
    } sum, total;
    if (sink > -INFINITY) total.add(__builtin_amdgcn_exp2f((sink - exponent) * (ROUNDED ? LOG2_E : 1.f)));
#pragma unroll 4
    for (int p = 0; p < job.pieces; ++p) {
        const Head h = job.head[p * rows + row];
        const float f = h.sum > 0.f ? factor(h.exponent - exponent) : 0.f;
        total.add(h.sum * f);
        sum.add(job.part[(p * rows + row) * latent + channel] * f);
    }
    const float all = total.value + total.lost;
    job.y[row * latent + channel] = all > 0.f ? (sum.value + sum.lost) / all : 0.f;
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
        g_err = std::string("pooled latent attention: ") + e.what();
        return 1;
    }
}

// A multiprocessor of HIP's (two compute units) runs one block at a time. Pieces are chosen so that the last round of blocks
// is nearly full, if that gains a tenth.
int pieces_of(const PooledLatentAttentionInput& in) {
    int device = 0, units = 0;
    if (hipGetDevice(&device) != hipSuccess || hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess) units = 20;
    const int rows = in.k ? in.k : in.window;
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

size_t scratch_of(const PooledLatentAttentionInput& in, int pieces) {
    return pieces == 1 ? 16 : size_t(pieces) * in.m * in.heads * (in.latent * sizeof(float) + sizeof(Head));
}

template <bool ROUNDED>
void attend(const PooledLatentAttentionInput& in, int pieces, float* y, void* scratch, hipStream_t stream) {
    require(in.m > 0 && in.heads > 0 && in.cap > 0 && in.k >= 0 && pieces > 0, "the sizes must be positive");
    require(in.latent >= 32 && in.latent % 32 == 0 && in.latent <= LATENT, "latent must be a multiple of 32 up to 512");
    require(in.rope >= 0 && in.rope % 16 == 0 && in.rope <= ROPE, "rope must be a multiple of 16 up to 64");
    Job job = {in, y, pieces, ROUNDED ? in.scale : in.scale * LOG2_E, static_cast<float*>(scratch)};
    job.head = reinterpret_cast<Head*>(job.part + size_t(pieces) * in.m * in.heads * in.latent);
    const dim3 grid(divide_up(in.heads, TILE), pieces, in.m);
    const auto launch = [&](auto kernel) { kernel<<<grid, THREADS, 0, stream>>>(job); };
    const bool is_long = divide_up(in.k ? in.k : in.window, 16 * pieces) > (ROUNDED ? 256 : 128);  // steps of a piece
    if constexpr (ROUNDED) {
        require(in.type == FP8, "attend_fp8 is for FP8 rows");
        launch(is_long ? walk<FP8, true, true> : walk<FP8, true, false>);
    } else if (in.type == F32) {
        launch(is_long ? walk<F32, false, true> : walk<F32, false, false>);
    } else if (in.type == F16) {
        launch(is_long ? walk<F16, false, true> : walk<F16, false, false>);
    } else if (in.type == BF16) {
        launch(is_long ? walk<BF16, false, true> : walk<BF16, false, false>);
    } else if (in.type == Q8_0) {
        launch(is_long ? walk<Q8_0, false, true> : walk<Q8_0, false, false>);
    } else {
        require(in.type == FP8, "unknown type of latent rows");
        launch(is_long ? walk<FP8, false, true> : walk<FP8, false, false>);
    }
    if (pieces > 1) combine<ROUNDED><<<dim3(in.heads, in.m), in.latent, 0, stream>>>(job);
}

}  // namespace

const char* pooled_latent_attention_rocm_error() { return g_err.c_str(); }

int pooled_latent_attention_rocm_select(const float* scores, const int* pos, int m, int n, int ratio, int top, int* idx, hipStream_t stream) {
    return guard([&] {
        require(m > 0 && n > 0 && ratio > 0 && top > 0, "the sizes must be positive");
        k_select<<<m, SELECT_THREADS, 0, stream>>>(scores, pos, n, ratio, top, idx);
    });
}

size_t pooled_latent_attention_rocm_attend_scratch(const PooledLatentAttentionInput& in) { return scratch_of(in, pieces_of(in)); }

int pooled_latent_attention_rocm_attend(const PooledLatentAttentionInput& in, float* y, void* scratch, hipStream_t stream) {
    return guard([&] { attend<false>(in, pieces_of(in), y, scratch, stream); });
}

size_t pooled_latent_attention_rocm_attend_fp8_scratch(const PooledLatentAttentionInput& in, int parts) { return scratch_of(in, parts); }

int pooled_latent_attention_rocm_attend_fp8(const PooledLatentAttentionInput& in, int parts, float* y, void* scratch, hipStream_t stream) {
    return guard([&] { attend<true>(in, parts, y, scratch, stream); });
}
