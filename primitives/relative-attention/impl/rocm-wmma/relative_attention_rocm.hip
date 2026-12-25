// See relative_attention_rocm.h.
//
// A block takes one head of the cache, some of the queries that use it and a piece of the positions, and walks over
// the piece once: logits, exponentials and the weighted sum of the values, 32 positions at a time, which its waves
// share in the LDS. `merge` adds the pieces up; with a single piece the walk writes the output.
//
// Both products run on the matrix instructions (WMMA) with float16 operands and float32 sums. All operands are exact
// or good to about float32's precision nevertheless: a query or a weight is the sum of two float16 numbers, x = high +
// low, and so is a float32 number of the cache and a Q8_0 value (exactly, it has 19 bits); a float16 or bfloat16 number
// is one, and so is the code of a Q8_0 key, whose scale comes after the product. The products of the parts add up in the
// same accumulators. (Of two low parts the product is left out; it is below 2^-22 of the whole.) Before it is split, a
// query is scaled by a power of two that brings its largest channel near float16's largest; keys and values of the types
// that float16 cannot hold likewise, a step of positions at a time.
//
// The sums of a query have a power of two in front, at least as large as the largest exponential so far. Growing it
// is exact. So neither the order in which logits rise nor the pieces cost any accuracy.
//
// The bias is a third product, of the table's columns and the relative inputs: a wave multiplies blocks of 16 distances, of
// which each step of positions needs new ones and one that the step before had, and each lane picks out its own positions.
#include "relative_attention_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

enum { F32 = RELATIVE_ATTENTION_F32, F16 = RELATIVE_ATTENTION_F16, Q8_0 = RELATIVE_ATTENTION_Q8_0, BF16 = RELATIVE_ATTENTION_BF16 };
constexpr float NOTHING = -1e30f;  // the exponent of a sum that has seen nothing yet
constexpr float LOG2_E = 1.44269504f;

thread_local std::string g_err;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- What every kernel gets ----

struct Head {
    float exponent;  // the sums are to be multiplied by 2^exponent
    float sum;       // of the weights
};

struct Job {
    RelativeAttentionShape s;
    RelativeAttentionScores a;
    RelativeAttentionCache k, v;
    const float* q;
    float* y;
    int first;    // the first position any query sees
    int lap;      // the first position after it that is in row 0
    int piece;    // positions in a piece
    int pieces;
    float* part;  // [pieces][m * heads][dim], the sums of a piece, if there are several
    Head* head;   // [pieces][m * heads]

    // Queries are numbered within a head of the cache: the heads of the first token that use it, those of the next ...
    __host__ __device__ int group() const { return s.heads / s.kv_heads; }
    __host__ __device__ int position(int r) const { return s.n - s.m + r / group(); }  // of its token
    __host__ __device__ int from(int r) const { return a.window && position(r) >= a.window ? position(r) - a.window + 1 : 0; }
    __host__ __device__ int row(int p) const { return p < lap ? p - lap + s.cap : p - lap; }  // of the cache, where position p >= first is
    __host__ __device__ size_t output(int kv, int r) const { return size_t(r / group()) * s.heads + kv * group() + r % group(); }
};

// What the sums of a query are to be multiplied by, once the sink is in.
__device__ __forceinline__ float last_factor(const Head& h, float sink) {
    const float s = sink * LOG2_E, most = fmaxf(h.exponent, ceilf(s));
    const float f = __builtin_ldexpf(1.f, int(fmaxf(h.exponent - most, -1000.f)));
    return f / fmaf(h.sum, f, __builtin_amdgcn_exp2f(s - most));
}

// ---- Lanes ----

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O>
__device__ __forceinline__ uint32_t across(uint32_t u) {
    if constexpr (O == 1) {
        return __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        return __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        return __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    } else if constexpr (O == 8) {
        return __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    } else {
        static_assert(O == 16, "a wave has 32 lanes");
        return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    }
}
__device__ __forceinline__ uint32_t wave_max(uint32_t x) {
    x = max(x, across<1>(x)), x = max(x, across<2>(x)), x = max(x, across<4>(x)), x = max(x, across<8>(x));
    return max(x, across<16>(x));
}
// The value of the lane with the same query and the other half of the positions.
__device__ __forceinline__ float partner(float x) { return __uint_as_float(across<16>(__float_as_uint(x))); }
// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }
// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

// __syncthreads() would also throw away the first-level cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ---- float16 numbers and pairs of them ----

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
__device__ __forceinline__ void fetch(const RelativeAttentionCache& c, size_t row, int dim, int channel, Raw<T>& r) {
    const size_t at = row * dim + channel;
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

// 16 numbers from the LDS, a row of an operand
__device__ __forceinline__ Half16 operand(const uint16_t* p) {
    struct Two {
        uint4 a, b;
    } two = {reinterpret_cast<const uint4*>(p)[0], reinterpret_cast<const uint4*>(p)[1]};
    return __builtin_bit_cast(Half16, two);
}
__device__ __forceinline__ void keep(Half16 x, uint16_t* p) {
    struct Two {
        uint4 a, b;
    } two = __builtin_bit_cast(Two, x);
    reinterpret_cast<uint4*>(p)[0] = two.a, reinterpret_cast<uint4*>(p)[1] = two.b;
}
__device__ __forceinline__ Float8 scales_at(const float (&p)[8]) {
    struct Two {
        uint4 a, b;
    } two = {reinterpret_cast<const uint4*>(p)[0], reinterpret_cast<const uint4*>(p)[1]};
    return __builtin_bit_cast(Float8, two);
}
// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

// ---- The bias ----

struct Pair {
    Half16 high, low;
};
// 16 numbers times 2^up
__device__ __forceinline__ Pair split(const float (&x)[16], int up) {
    Pair p;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = __builtin_ldexpf(x[i], up);
        const _Float16 h = _Float16(v);
        p.high[i] = h, p.low[i] = _Float16(v - float(h));
    }
    return p;
}

// Rows e0 to e0 + 15 of a query's relative input, in the logits' unit, times 2^up.
__device__ __forceinline__ Pair relative_input(const Job& job, const float* r, bool live, int e0, int& up) {
    float x[16];
    uint32_t peak = 0;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        x[e] = live && e0 + e < job.s.rel ? r[min(e0 + e, job.s.rel - 1)] * LOG2_E : 0.f;
        peak = max(peak, __float_as_uint(x[e]) & 0x7fffffffu);
    }
    up = lift(peak);
    return split(x, up);
}

// The bias at distances d0 + 2 i + (lane >= 16), of the query of the lane; 0 outside the table. r: rows 0 to 15 of its relative input.
__device__ __forceinline__ Float8 bias_block(const Job& job, int d0, const Pair& r, int up_r, const float* all_r, bool live) {
    const int lane = threadIdx.x & 31, d = d0 + (lane & 15), extent = job.a.extent, rel = job.s.rel;
    Float8 sum = Float8(0.f);
    if (d0 + 15 < 0 || d0 >= extent) return sum;
    const float* column = job.a.table + min(max(d, 0), extent - 1);
    for (int e0 = 0; e0 < rel; e0 += 16) {
        float mine[8], x[16];
        uint32_t peak = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = column[size_t(min(e0 + e + (lane & 16) / 2, rel - 1)) * extent];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            loaded(mine[e]);
            if (d < 0 || d >= extent || e0 + e + (lane & 16) / 2 >= rel) mine[e] = 0.f;
            peak = max(peak, __float_as_uint(mine[e]) & 0x7fffffffu);
            const float other = partner(mine[e]);
            x[e] = lane < 16 ? mine[e] : other, x[e + 8] = lane < 16 ? other : mine[e];
        }
        const int up = lift(wave_max(peak));
        const Pair t = split(x, up);
        int up_q = up_r;
        const Pair q = e0 == 0 ? r : relative_input(job, all_r, live, e0, up_q);
        Float8 s = multiply(t.low, q.high, Float8(0.f));
        s = multiply(t.high, q.low, s);
        s = multiply(t.high, q.high, s);
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += __builtin_ldexpf(s[i], -up - up_q);
    }
    return sum;
}

// ---- The walk ----

constexpr int WIDE = 64;  // channels whose queries and sums a wave keeps

// Grid (tiles of queries, kv_heads, pieces). A wave has 16 queries and WIDE of their channels; W waves have the same
// queries. Each computes its channels' part of the logits, then the exponentials of its share of the positions, and then
// its channels of the sums. In between they swap what they have through the LDS.
template <int K, int V, int W, int WAVES, int STEP>
__global__ void __launch_bounds__(WAVES * 32) tile(Job job) {
    constexpr int WIDTH = WIDE * W, GROUPS = WAVES / W, TILE = 16 * GROUPS, THREADS = WAVES * 32;
    constexpr int HALF = STEP / 2, OWN = HALF / W;  // positions of a step that a lane has; those whose exponentials it computes
    constexpr int CHUNKS = STEP / 2 * WIDTH / 8, EACH = divide_up(CHUNKS, THREADS);  // of 2 positions and 8 channels; a thread's
    // The gaps are there because the LDS has 32 banks of 4 bytes, and takes a cycle for each lane that wants the same one.
    constexpr int GAP = 8, PK = key_parts(K), PV = value_parts(V);
    __shared__ __align__(16) uint16_t ks[PK][STEP][WIDTH + GAP], vs[PV][WIDTH / 8][8 * (STEP + GAP) + GAP];
    const auto value_at = [&](int part, int channel, int key) { return &vs[part][channel / 8][channel % 8 * (STEP + GAP) + key]; };
    __shared__ __align__(16) float key_scales[K == Q8_0 ? WIDTH / 32 : 1][STEP / 16][2][8];  // of positions 2 i + {0, 1}
    __shared__ uint32_t peaks[2][WAVES];
    __shared__ float swap_logits[W > 1 ? GROUPS : 1][W][HALF][32];
    __shared__ __align__(16) uint32_t swap_weights[W > 1 ? GROUPS : 1][2][16][HALF + GAP / 2];

    __shared__ __align__(16) uint16_t rel16[GROUPS][2][16][16];
    __shared__ float carried[GROUPS][8][32], lone_bias[W > 1 ? 1 : GROUPS][HALF][32];
    // With several waves to a query, the bias waits where the weights will be.
    float(*biases)[HALF][32] = W > 1 ? reinterpret_cast<float(*)[HALF][32]>(swap_weights) : lone_bias;
    static_assert(W == 1 || sizeof swap_weights >= sizeof(float[GROUPS][HALF][32]), "room for the bias");

    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4;
    const int wave = uniform(me >> 5), group = wave / W, share = wave % W, kv = blockIdx.y, dim = job.s.dim;
    const int r0 = int(blockIdx.x) * TILE, all = job.s.m * job.group(), rows = min(TILE, all - r0);
    const int begin = max(job.first + int(blockIdx.z) * job.piece, job.from(r0));
    const int end = min(job.first + int(blockIdx.z + 1) * job.piece, job.position(r0 + rows - 1) + 1);
    const int mine = r0 + group * 16 + r;
    const bool live = mine < all, busy = r0 + group * 16 < all;  // the lane has a query; the wave has one
    const int from = live ? job.from(mine) : 0, to = live ? min(job.position(mine), end - 1) : -1;

    const auto turn = [&](int i) { return W == 1 ? i : (i + share * OWN) % HALF; };

    Half16 q[WIDE / 16][2];
    int query_lift = 0;
    {
        float4 x[WIDE / 4];
        const float* row = job.q + job.output(kv, live ? mine : 0) * dim;
#pragma unroll
        for (int i = 0; i < WIDE / 4; ++i) {
            const int c = share * WIDE + 4 * i;
            x[i] = live && c < dim ? *reinterpret_cast<const float4*>(row + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        uint32_t peak = 0;
#pragma unroll
        for (const float4& f : x)
            peak = max(peak, __float_as_uint(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)))));
        query_lift = lift(peak);
#pragma unroll
        for (int i = 0; i < WIDE; ++i) {
            const float4 f = x[i / 4];
            const float v = __builtin_ldexpf(i % 4 == 0 ? f.x : i % 4 == 1 ? f.y : i % 4 == 2 ? f.z : f.w, query_lift);
            const _Float16 high = _Float16(v);
            q[i / 16][0][i % 16] = high;
            q[i / 16][1][i % 16] = _Float16(v - float(high));
        }
    }

    // The first wave of those with the same queries adds the bias. Its blocks of distances begin at `near`, which is that of the
    // step's last position from the wave's first token.
    constexpr int BLOCKS = STEP / 16;  // new ones of a step
    const int token0 = job.position(r0 + group * 16), after = live ? job.position(mine) - token0 : 0;  // 0 to 15
    const bool several = job.position(min(r0 + group * 16 + 15, all - 1)) != token0;  // tokens in the wave
    const float* all_r = job.a.r + job.output(kv, live ? mine : 0) * job.s.rel;
    int rel_lift = 0;
    if (share == 0 && busy) {
        const Pair rel = relative_input(job, all_r, live, 0, rel_lift);
        if (!odd) keep(rel.high, rel16[group][0][r]), keep(rel.low, rel16[group][1][r]);
        const Float8 x = several && begin < end ? bias_block(job, token0 - begin + 1, rel, rel_lift, all_r, live) : Float8(0.f);
#pragma unroll
        for (int i = 0; i < 8; ++i) carried[group][i][lane] = x[i];
    }

    Float8 sums[WIDE / 16];
#pragma unroll
    for (Float8& s : sums) s = Float8(0.f);
    float exponent = NOTHING, sum = 0.f;

    Raw<K> raw_k[EACH][2];
    Raw<V> raw_v[EACH][2];
    const auto fetch_step = [&](int j) {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int chunk = me + THREADS * i, key = chunk / (WIDTH / 8) * 2, channel = chunk % (WIDTH / 8) * 8;
            if (chunk >= CHUNKS || channel >= dim) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                // Past the end the last row once more: its weight will be zero.
                const size_t row = size_t(job.row(min(j + key + h, end - 1))) * job.s.kv_heads + kv;
                fetch<K>(job.k, row, dim, channel, raw_k[i][h]);
                fetch<V>(job.v, row, dim, channel, raw_v[i][h]);
            }
        }
    };
#pragma unroll
    for (int i = 0; i < EACH; ++i) raw_k[i][0] = raw_k[i][1] = {}, raw_v[i][0] = raw_v[i][1] = {};  // zeros beyond `dim`
    if (begin < end) fetch_step(begin);

    for (int j = begin; j < end; j += STEP) {
        if (key_lifted(K) || lifted(V)) {
            uint32_t pk = 0, pv = 0;
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
                if (key_lifted(K)) pk = max(pk, max(peak_of(raw_k[i][0]), peak_of(raw_k[i][1])));
                if (lifted(V)) pv = max(pv, max(peak_of(raw_v[i][0]), peak_of(raw_v[i][1])));
            }
            if (key_lifted(K)) pk = wave_max(pk);
            if (lifted(V)) pv = wave_max(pv);
            if (lane == 0) peaks[0][wave] = pk, peaks[1][wave] = pv;
        }
        barrier();
        int up_k = 0, up_v = 0;
        if (key_lifted(K) || lifted(V)) {
            uint32_t pk = 0, pv = 0;
#pragma unroll
            for (int w = 0; w < WAVES; ++w) pk = max(pk, peaks[0][w]), pv = max(pv, peaks[1][w]);
            if (key_lifted(K)) up_k = lift(pk);
            if (lifted(V)) up_v = lift(pv);
        }
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int chunk = me + THREADS * i, key = chunk / (WIDTH / 8) * 2, channel = chunk % (WIDTH / 8) * 8;
            if (chunk >= CHUNKS) continue;
            uint32_t x[2][2][8];  // [position][high, low]
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (K == Q8_0) x[h][0][c] = half_bits(float(int8_t(raw_k[i][h].w[c / 4] >> (c % 4 * 8))));
                    else convert<K>(raw_k[i][h], c, up_k, x[h][0][c], x[h][1][c]);
                }
                if (K == Q8_0 && channel % 32 == 0) key_scales[channel / 32][key / 16][h][key % 16 / 2] = half_at(raw_k[i][h].scale);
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
        const int near = token0 - (j + STEP - 1);
        const bool biased = near < job.a.extent;
        if (share == 0 && busy && biased) {  // here, where the fewest registers are taken
            const Pair rel = {operand(rel16[group][0][r]), operand(rel16[group][1][r])};
            float bias[HALF + 8];  // [i]: at distance near + 2 i + odd
#pragma unroll
            for (int b = 0; b < BLOCKS; ++b) {
                const Float8 x = bias_block(job, near + 16 * b, rel, rel_lift, all_r, live);
#pragma unroll
                for (int i = 0; i < 8; ++i) bias[8 * b + i] = x[i];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) bias[HALF + i] = carried[group][i][lane], carried[group][i][lane] = bias[i];
            // Position j + 2 i + odd is at distance near + STEP - 1 + after - 2 i - odd.
#pragma unroll
            for (float& x : bias) {
                const float other = partner(x);
                x = after % 2 == 0 ? other : x;
            }
            if (several) {
                const int by = (after + 1 - odd) / 2;
#pragma unroll
                for (int o = 8; o; o /= 2)
#pragma unroll
                    for (int i = 0; i + o < HALF + 8; ++i) bias[i] = by & o ? bias[i + o] : bias[i];
            }
#pragma unroll
            for (int i = 0; i < HALF; ++i) biases[group][i][lane] = bias[HALF - 1 - i];
        }
        if (j + STEP < end) fetch_step(j + STEP);  // arrives while this step is computed

        // Logits: a lane's query against positions j + 2 i + odd. After the swap, those whose exponentials it computes come first.
        float logit[HALF];
        if (busy) {
            Float8 s[STEP / 16], block[STEP / 16];  // `block`: of 32 channels of codes
#pragma unroll
            for (Float8& x : s) x = Float8(0.f);
#pragma unroll
            for (int c = 0; c < WIDE / 16; ++c) {
                const int channel = share * WIDE + 16 * c;
                if (channel >= dim) break;
#pragma unroll
                for (int t = 0; t < STEP / 16; ++t) {
                    Float8 sum = K != Q8_0 ? s[t] : c % 2 ? block[t] : Float8(0.f);
                    if (PK == 2) sum = multiply(operand(&ks[PK - 1][16 * t + r][channel]), q[c][0], sum);
                    const Half16 k = operand(&ks[0][16 * t + r][channel]);
                    sum = multiply(k, q[c][1], sum);
                    sum = multiply(k, q[c][0], sum);
                    if (K != Q8_0) s[t] = sum;
                    else if (c % 2 == 0) block[t] = sum;
                    else s[t] = __builtin_elementwise_fma(sum, scales_at(key_scales[channel / 32][t][odd]), s[t]);
                }
            }
#pragma unroll
            for (int i = 0; i < HALF; ++i) logit[i] = __builtin_ldexpf(s[i / 8][i % 8], -query_lift - up_k) * job.a.scale;
            if (share == 0 && biased)
#pragma unroll
                for (int i = 0; i < HALF; ++i) logit[i] += biases[group][i][lane];
            if (W > 1)
#pragma unroll
                for (int i = 0; i < HALF; ++i) swap_logits[group][share][i][lane] = logit[i];
        }
        if (W > 1) {
            barrier();
            if (busy)
#pragma unroll
                for (int i = 0; i < HALF; ++i) {
                    logit[i] = swap_logits[group][0][turn(i)][lane];  // all waves in the same order: they must agree to the bit
#pragma unroll
                    for (int w = 1; w < W; ++w) logit[i] += swap_logits[group][w][turn(i)][lane];
                }
        }

        // Exponentials, relative to 2^exponent, and as pairs of float16 times 2^15
        uint32_t weight[2][HALF];
        float shrink = 1.f;
        if (busy) {
            float most = -INFINITY;
#pragma unroll
            for (int i = 0; i < HALF; ++i) {
                const int at = j + turn(i) / 8 * 16 + turn(i) % 8 * 2 + odd;
                logit[i] = at >= from && at <= to ? logit[i] : -INFINITY;
                most = fmaxf(most, logit[i]);
            }
            most = fmaxf(exponent, ceilf(fmaxf(most, partner(most))));
            shrink = __builtin_ldexpf(1.f, int(fmaxf(exponent - most, -1000.f)));
            exponent = most;
            float add = 0.f;
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                const float w = __builtin_amdgcn_exp2f(logit[i] - exponent);
                add += w;
                uint32_t high, low;
                split(w * 32768.f, high, low);
                const uint32_t me2 = high | low << 16, other = across<16>(me2), a = odd ? other : me2, b = odd ? me2 : other;
                weight[0][i] = (a & 0xffffu) | b << 16;
                weight[1][i] = a >> 16 | (b & 0xffff0000u);
                if (W > 1 && !odd) swap_weights[group][0][r][turn(i)] = weight[0][i], swap_weights[group][1][r][turn(i)] = weight[1][i];
            }
            sum = fmaf(sum, shrink, add);
        }
        if (W > 1) {
            barrier();
            if (busy)
#pragma unroll
                for (int p = 0; p < 2; ++p)
#pragma unroll
                    for (int i = 0; i < HALF; ++i) weight[p][i] = swap_weights[group][p][r][i];
        }

        // Weights times values, a new sum for each step
        if (busy) {
            Half16 w[2][STEP / 16];
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int t = 0; t < STEP / 16; ++t) w[p][t] = __builtin_bit_cast(Half16, *reinterpret_cast<const uint32_t(*)[8]>(&weight[p][8 * t]));
#pragma unroll
            for (int c = 0; c < WIDE / 16; ++c) {
                const int channel = share * WIDE + 16 * c;
                if (channel >= dim) break;
                Float8 s = Float8(0.f);
#pragma unroll
                for (int t = 0; t < STEP / 16; ++t) {
                    if (PV == 2) s = multiply(operand(value_at(PV - 1, channel + r, 16 * t)), w[0][t], s);
                    const Half16 v = operand(value_at(0, channel + r, 16 * t));
                    s = multiply(v, w[1][t], s);
                    s = multiply(v, w[0][t], s);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) sums[c][e] = fmaf(sums[c][e], shrink, __builtin_ldexpf(s[e], -15 - up_v));
            }
        }
    }

    sum += partner(sum);
    if (W > 1) {
        barrier();
        if (!odd) swap_logits[group][share][0][r] = sum;
        barrier();
        sum = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) sum += swap_logits[group][w][0][r];
    }
    if (!live) return;
    const size_t out = job.output(kv, mine), piece = size_t(blockIdx.z) * job.s.m * job.s.heads + out;
    float* y = job.pieces == 1 ? job.y + out * dim : job.part + piece * dim;
    const float* gate = job.a.gate + out * dim;
    const float by = job.pieces == 1 ? last_factor({exponent, sum}, job.a.sink[out]) : 1.f;
#pragma unroll
    for (int c = 0; c < WIDE / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int channel = share * WIDE + 16 * c + 2 * e + odd;
            if (channel < dim) y[channel] = job.pieces == 1 ? sums[c][e] * by * gate[channel] : sums[c][e];
        }
    if (job.pieces > 1 && share == 0 && !odd) job.head[piece] = {exponent, sum};
}

// ---- Adding up the pieces ----

// A thread takes a channel of an output row; as many rows as fit share a block.
__global__ void __launch_bounds__(256) merge(Job job) {
    const int dim = job.s.dim, fit = 256 / dim, channel = threadIdx.x % dim, slot = threadIdx.x / dim;
    const size_t rows = size_t(job.s.m) * job.s.heads, row = size_t(blockIdx.x) * fit + slot;
    if (slot >= fit || row >= rows) return;
    float exponent = NOTHING;
    for (int p = 0; p < job.pieces; ++p) exponent = fmaxf(exponent, job.head[p * rows + row].exponent);
    float sum = 0.f, total = 0.f;
    for (int p = 0; p < job.pieces; ++p) {
        const Head h = job.head[p * rows + row];
        const float f = __builtin_ldexpf(1.f, int(fmaxf(h.exponent - exponent, -1000.f)));
        total = fmaf(h.sum, f, total);
        sum = fmaf(job.part[(p * rows + row) * dim + channel], f, sum);
    }
    job.y[row * dim + channel] = sum * last_factor({exponent, total}, job.a.sink[row]) * job.a.gate[row * dim + channel];
}

// ---- Choosing ----

int waves_of(int dim) { return dim <= WIDE ? 1 : dim <= 2 * WIDE ? 2 : 4; }

struct Plan {
    int waves;  // of a block
    int tiles;  // of queries, for a head of the cache
    int piece, pieces;
};

// Measured on a Radeon 8060S. Few queries fill one group of waves only. Then small blocks, each with positions of its own, keep
// the memory busier; but not with float32 caches, whose steps take too many registers there.
Plan plan(const RelativeAttentionShape& s, int window, bool floats) {
    constexpr int LEAST = 64;  // positions of a piece
    const int first = window ? std::max(0, s.n - s.m - window + 1) : 0, span = s.n - first;
    Plan p;
    const int rows = s.m * (s.heads / s.kv_heads);
    const bool few = rows <= 16 && !floats;
    const int wanted = few ? 80 : 40;  // blocks
    p.waves = few ? waves_of(s.dim) : 8;
    p.tiles = divide_up(rows, 16 * p.waves / waves_of(s.dim));
    const long blocks = long(p.tiles) * s.kv_heads;
    const int pieces = int(std::min<long>((wanted + blocks - 1) / blocks, divide_up(span, LEAST)));
    p.piece = divide_up(divide_up(span, pieces), 32) * 32;
    p.pieces = divide_up(span, p.piece);
    return p;
}

template <int K, int V>
void launch(const Job& job, int waves, dim3 grid, hipStream_t stream) {
    constexpr int STEP = K != F32 && V != F32 ? 32 : 16;  // more positions of float32 take more registers than there are
    const int w = waves_of(job.s.dim), threads = 32 * waves;
    if (waves < 8) {
        if constexpr (K != F32 && V != F32) {
            if (w == 1) tile<K, V, 1, 1, 16><<<grid, threads, 0, stream>>>(job);
            else if (w == 2) tile<K, V, 2, 2, 16><<<grid, threads, 0, stream>>>(job);
            else tile<K, V, 4, 4, 16><<<grid, threads, 0, stream>>>(job);
        }
    } else {
        if (w == 1) tile<K, V, 1, 8, 16><<<grid, threads, 0, stream>>>(job);
        else if (w == 2) tile<K, V, 2, 8, STEP><<<grid, threads, 0, stream>>>(job);
        else tile<K, V, 4, 8, 16><<<grid, threads, 0, stream>>>(job);
    }
}
template <int K>
void launch(const Job& job, int waves, dim3 grid, hipStream_t stream) {
    if (job.v.type == F32) launch<K, F32>(job, waves, grid, stream);
    else if (job.v.type == F16) launch<K, F16>(job, waves, grid, stream);
    else if (job.v.type == BF16) launch<K, BF16>(job, waves, grid, stream);
    else launch<K, Q8_0>(job, waves, grid, stream);
}

// ---- prepare ----

// A lane has channels 32 i + lane of a vector.
#define EACH_CHANNEL(n) _Pragma("unroll") for (int i = 0; i < 8; ++i) if (32 * i + lane < n)

template <int O = 16>
__device__ __forceinline__ float wave_sum(float x) {
    x += __uint_as_float(across<O>(__float_as_uint(x)));
    if constexpr (O > 1) return wave_sum<O / 2>(x);
    return x;
}

struct Prepare {
    RelativeAttentionShape s;
    RelativeAttentionInputs in;
    float *q, *r, *gate;
    RelativeAttentionCache k, v;
};

// Scales a vector to a length of at most `most` (clip) or to a mean square of 1, and stores it.
__device__ __forceinline__ void put(const float* from, const RelativeAttentionCache& to, size_t row, int dim, bool clip, float most, float eps) {
    const int lane = threadIdx.x & 31;
    float x[8] = {}, sum = 0.f;
    EACH_CHANNEL(dim) x[i] = from[32 * i + lane];
    EACH_CHANNEL(dim) sum += x[i] * x[i];
    sum = wave_sum(sum);
    const float f = clip ? fminf(1.f, most / (sqrtf(sum) + 1e-6f)) : 1.f / sqrtf(sum / float(dim) + eps);
    EACH_CHANNEL(dim) {
        const float v = x[i] * f;
        const uint32_t b = __float_as_uint(v);
        const size_t at = row * dim + 32 * i + lane;
        if (to.type == F32) static_cast<float*>(to.data)[at] = v;
        else if (to.type == F16) static_cast<uint16_t*>(to.data)[at] = half_bits(v);
        else if (to.type == BF16) static_cast<uint16_t*>(to.data)[at] = (b + 0x7fff + (b >> 16 & 1)) >> 16;
        else {
            const float d = __uint_as_float(wave_max(b & 0x7fffffffu)) / 127.f;
            static_cast<int8_t*>(to.data)[at] = int8_t(roundf(d >= 0x1p-126f ? v / d : 0.f));  // halves away from zero
            if (lane == 0) to.scales[at / 32] = half_bits(d);
        }
    }
}

// Grid ((heads + kv_heads) m / 8). A wave for each query head, with its q, r and gate, and one for each head of the cache.
__global__ void __launch_bounds__(256) prepare(Prepare p) {
    const RelativeAttentionShape& s = p.s;
    const int lane = threadIdx.x & 31, dim = s.dim, rel = s.rel;
    const size_t item = blockIdx.x * size_t(8) + uniform(threadIdx.x >> 5);
    const int t = uniform(int(item / (s.heads + s.kv_heads))), head = uniform(int(item % (s.heads + s.kv_heads))), at = s.n - s.m + t;
    if (t >= s.m) return;
    if (head >= s.heads) {
        const int h = head - s.heads;
        const size_t from = (size_t(t) * s.kv_heads + h) * dim, row = size_t(at % s.cap) * s.kv_heads + h;
        put(p.in.k_new + from, p.k, row, dim, true, p.in.qk_max, 0.f);
        put(p.in.v_new + from, p.v, row, dim, false, 0.f, p.in.norm_eps);
        return;
    }
    const size_t out = size_t(t) * s.heads + head;
    float x[8], z = 0.f, g[8], xx = 0.f;
    EACH_CHANNEL(dim) x[i] = p.in.q[out * dim + 32 * i + lane], g[i] = p.in.gate[out * dim + 32 * i + lane];
    EACH_CHANNEL(dim) x[i] *= p.in.q_scale[size_t(head) * dim + 32 * i + lane];
    if (lane < rel) z = p.in.r[out * rel + lane] * p.in.r_scale[size_t(head) * rel + lane];
    EACH_CHANNEL(dim) xx += x[i] * x[i];
    const float tau = 1.f + p.in.log_alpha * logf(fmaxf(1.f, float(at + 1) / p.in.log_floor));
    const float fq = tau * fminf(1.f, p.in.qk_max / (sqrtf(wave_sum(xx)) + 1e-6f)), fr = tau * fminf(1.f, p.in.rel_max / (sqrtf(wave_sum(z * z)) + 1e-6f));
    EACH_CHANNEL(dim) {
        const float e = expf(-fabsf(g[i]));
        p.q[out * dim + 32 * i + lane] = x[i] * fq;
        p.gate[out * dim + 32 * i + lane] = (g[i] < 0.f ? e : 1.f) / (1.f + e);
    }
    if (lane < rel) p.r[out * rel + lane] = z * fr;
}

void refuse(const RelativeAttentionShape& s, const RelativeAttentionCache& c) {
    if (c.type != F32 && c.type != F16 && c.type != BF16 && c.type != Q8_0) throw std::runtime_error("unknown type of cache");
    if (s.dim < 1 || s.dim > 256) throw std::runtime_error("dim has to be at most 256");
    if (s.rel < 1 || s.rel > 32) throw std::runtime_error("rel has to be at most 32");
    if (c.type == Q8_0 && s.dim % 32) throw std::runtime_error("Q8_0 needs a dim that is a multiple of 32");
    if (s.m < 1 || s.n < s.m || s.cap < s.m || s.kv_heads < 1 || s.heads < 1 || s.heads % s.kv_heads) throw std::runtime_error("bad shape");
}

template <class F>
int guarded(F&& f) {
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

}  // namespace

const char* relative_attention_rocm_error() { return g_err.c_str(); }

size_t relative_attention_rocm_scratch_bytes(const RelativeAttentionShape& s, const RelativeAttentionScores& a, const RelativeAttentionCache& k,
                                             const RelativeAttentionCache& v) {
    const Plan p = plan(s, a.window, k.type == F32 || v.type == F32);
    return p.pieces == 1 ? 16 : size_t(p.pieces) * s.m * s.heads * (s.dim * sizeof(float) + sizeof(Head));
}

int relative_attention_rocm(const RelativeAttentionShape& s, const RelativeAttentionScores& a, const float* q, const RelativeAttentionCache& k,
                            const RelativeAttentionCache& v, float* y, void* scratch, hipStream_t stream) {
    return guarded([&] {
        refuse(s, k);
        refuse(s, v);
        if (s.dim % 8) throw std::runtime_error("dim has to be a multiple of 8");
        if (a.window < 0 || a.extent < 1) throw std::runtime_error("bad shape");
        const Plan p = plan(s, a.window, k.type == F32 || v.type == F32);
        Job job = {s, a, k, v, q, y};
        job.a.scale = a.scale * LOG2_E;  // the logits count in powers of two
        job.first = a.window ? std::max(0, s.n - s.m - a.window + 1) : 0;
        if (s.n - job.first > s.cap) throw std::runtime_error("the cache is too short for what the tokens see");
        job.lap = (job.first / s.cap + 1) * s.cap;
        job.piece = p.piece;
        job.pieces = p.pieces;
        job.part = static_cast<float*>(scratch);
        job.head = reinterpret_cast<Head*>(job.part + size_t(p.pieces) * s.m * s.heads * s.dim);
        const dim3 grid(p.tiles, s.kv_heads, p.pieces);
        if (k.type == F32) launch<F32>(job, p.waves, grid, stream);
        else if (k.type == F16) launch<F16>(job, p.waves, grid, stream);
        else if (k.type == BF16) launch<BF16>(job, p.waves, grid, stream);
        else launch<Q8_0>(job, p.waves, grid, stream);
        if (p.pieces > 1) merge<<<divide_up(s.m * s.heads, 256 / s.dim), 256, 0, stream>>>(job);
    });
}

int relative_attention_rocm_prepare(const RelativeAttentionShape& s, const RelativeAttentionInputs& in, float* q, float* r, float* gate,
                                    const RelativeAttentionCache& k, const RelativeAttentionCache& v, hipStream_t stream) {
    return guarded([&] {
        refuse(s, k);
        refuse(s, v);
        prepare<<<unsigned((size_t(s.m) * (s.heads + s.kv_heads) + 7) / 8), 256, 0, stream>>>({s, in, q, r, gate, k, v});
    });
}
