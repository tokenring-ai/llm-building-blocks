// See kv_attention_rocm.h.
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
#include "kv_attention_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

enum { F32 = KV_ATTENTION_F32, F16 = KV_ATTENTION_F16, Q8_0 = KV_ATTENTION_Q8_0, BF16 = KV_ATTENTION_BF16 };
constexpr float NOTHING = -1e30f;  // the exponent of a sum that has seen nothing yet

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
    KvAttentionShape s;
    KvAttentionCache k, v;
    const float* q;
    float* y;
    int first;    // the first position any query sees
    int piece;    // positions in a piece
    int pieces;
    float* part;  // [pieces][m * heads][dim], the sums of a piece, if there are several
    Head* head;   // [pieces][m * heads]

    // Queries are numbered within a head of the cache: the heads of the first token that use it, those of the next ...
    __host__ __device__ int group() const { return s.heads / s.kv_heads; }
    __host__ __device__ int position(int r) const { return s.n - s.m + r / group(); }  // of its token
    __host__ __device__ int from(int r) const { return s.window && position(r) >= s.window ? position(r) - s.window + 1 : 0; }
    __host__ __device__ size_t output(int kv, int r) const { return size_t(r / group()) * s.heads + kv * group() + r % group(); }
};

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
__device__ __forceinline__ void fetch(const KvAttentionCache& c, size_t row, int dim, int channel, Raw<T>& r) {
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
__device__ __forceinline__ Float8 scales_at(const float (&p)[8]) {
    struct Two {
        uint4 a, b;
    } two = {reinterpret_cast<const uint4*>(p)[0], reinterpret_cast<const uint4*>(p)[1]};
    return __builtin_bit_cast(Float8, two);
}
// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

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
                const size_t row = size_t(min(j + key + h, end - 1)) * job.s.kv_heads + kv;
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
            for (int i = 0; i < HALF; ++i) logit[i] = __builtin_ldexpf(s[i / 8][i % 8], -query_lift - up_k);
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
                logit[i] = at >= from && at <= to ? logit[i] * job.s.scale : -INFINITY;  // `scale` includes log2(e)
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
    const float by = job.pieces == 1 ? 1.f / sum : 1.f;
#pragma unroll
    for (int c = 0; c < WIDE / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int channel = share * WIDE + 16 * c + 2 * e + odd;
            if (channel < dim) y[channel] = sums[c][e] * by;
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
    job.y[row * dim + channel] = sum / total;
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
Plan plan(const KvAttentionShape& s, bool floats) {
    constexpr int LEAST = 64;  // positions of a piece
    const int first = s.window ? std::max(0, s.n - s.m - s.window + 1) : 0, span = s.n - first;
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
    constexpr int SHORT = key_parts(K) + value_parts(V) > 2 ? 16 : 32;  // of 256 channels the LDS does not hold 32 positions in two parts
    const int w = waves_of(job.s.dim), threads = 32 * waves;
    if (waves < 8) {
        if constexpr (K != F32 && V != F32) {
            if (w == 1) tile<K, V, 1, 1, 16><<<grid, threads, 0, stream>>>(job);
            else if (w == 2) tile<K, V, 2, 2, 16><<<grid, threads, 0, stream>>>(job);
            else tile<K, V, 4, 4, 16><<<grid, threads, 0, stream>>>(job);
        }
    } else {
        if (w == 1) tile<K, V, 1, 8, 32><<<grid, threads, 0, stream>>>(job);
        else if (w == 2) tile<K, V, 2, 8, 32><<<grid, threads, 0, stream>>>(job);
        else tile<K, V, 4, 8, SHORT><<<grid, threads, 0, stream>>>(job);
    }
}
template <int K>
void launch(const Job& job, int waves, dim3 grid, hipStream_t stream) {
    if (job.v.type == F32) launch<K, F32>(job, waves, grid, stream);
    else if (job.v.type == F16) launch<K, F16>(job, waves, grid, stream);
    else if (job.v.type == BF16) launch<K, BF16>(job, waves, grid, stream);
    else launch<K, Q8_0>(job, waves, grid, stream);
}

void refuse(const KvAttentionShape& s, const KvAttentionCache& c) {
    if (c.type != F32 && c.type != F16 && c.type != BF16 && c.type != Q8_0) throw std::runtime_error("unknown type of cache");
    if (s.dim < 8 || s.dim > 256 || s.dim % 8) throw std::runtime_error("dim has to be a multiple of 8, at most 256");
    if (c.type == Q8_0 && s.dim % 32) throw std::runtime_error("Q8_0 needs a dim that is a multiple of 32");
    if (s.m < 1 || s.n < s.m || s.kv_heads < 1 || s.heads < 1 || s.heads % s.kv_heads) throw std::runtime_error("bad shape");
}

}  // namespace

const char* kv_attention_rocm_error() { return g_err.c_str(); }

size_t kv_attention_rocm_scratch_bytes(const KvAttentionShape& s, const KvAttentionCache& k, const KvAttentionCache& v) {
    const Plan p = plan(s, k.type == F32 || v.type == F32);
    return p.pieces == 1 ? 16 : size_t(p.pieces) * s.m * s.heads * (s.dim * sizeof(float) + sizeof(Head));
}

int kv_attention_rocm(const KvAttentionShape& s, const float* q, const KvAttentionCache& k, const KvAttentionCache& v, float* y,
                      void* scratch, hipStream_t stream) {
    try {
        refuse(s, k);
        refuse(s, v);
        const Plan p = plan(s, k.type == F32 || v.type == F32);
        Job job = {s, k, v, q, y};
        job.s.scale = s.scale * 1.44269504f;  // the logits count in powers of two
        job.first = s.window ? std::max(0, s.n - s.m - s.window + 1) : 0;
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
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
