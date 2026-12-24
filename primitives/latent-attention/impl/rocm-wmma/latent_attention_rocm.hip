// See latent_attention_rocm.h.
//
// A block takes up to 32 queries (heads of a token; in `dense` also of the next tokens) and a piece of the rows they read, and
// walks over the piece once, 16 rows at a time: logits, a running softmax, and the weighted sums. One row serves all queries,
// so a block stages it once. `merge` adds the pieces up; with a single piece the walk writes the output.
//
// Both products run on the matrix instructions (WMMA) with float16 operands and float32 sums. The operands are exact or good to
// about float32's precision nevertheless: a query, a weight or a number of a float32 cache is the sum of two float16 numbers,
// x = high + low, and a float16 or bfloat16 number of the cache is one. The products of the parts add up in the same
// accumulators. (Of two low parts the product is left out; it is below 2^-22 of the whole.) Before it is split, a query is
// scaled by a power of two that brings its largest channel near float16's largest, and rows that float16 cannot hold
// likewise, a step at a time.
//
// The sums of a query have a power of two in front, at least as large as the largest exponential so far. Growing it is exact.
#include "latent_attention_rocm.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

enum { F32 = LATENT_ATTENTION_FLOAT32, F16 = LATENT_ATTENTION_FLOAT16, BF16 = LATENT_ATTENTION_BFLOAT16 };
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
    LatentAttentionShape s;
    const float *ql, *qr;
    const void *c, *kr;
    const int* idx;
    float* y;
    int piece;    // rows in a piece
    int pieces;
    float* part;  // [pieces][m * heads][latent], the sums of a piece, if there are several
    Head* head;   // [pieces][m * heads]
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
// Over lanes 0 .. 15 and over 16 .. 31, apart from each other
__device__ __forceinline__ float half_wave_max(float x) {
    const auto f = [](float a, uint32_t b) { return fmaxf(a, __uint_as_float(b)); };
    const auto u = [](float a) { return __float_as_uint(a); };
    x = f(x, across<1>(u(x))), x = f(x, across<2>(u(x))), x = f(x, across<4>(u(x)));
    return f(x, across<8>(u(x)));
}
__device__ __forceinline__ float half_wave_sum(float x) {
    x += __uint_as_float(across<1>(__float_as_uint(x))), x += __uint_as_float(across<2>(__float_as_uint(x)));
    x += __uint_as_float(across<4>(__float_as_uint(x)));
    return x + __uint_as_float(across<8>(__float_as_uint(x)));
}
// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }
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

// Eight numbers of a row as they are stored.
template <int T>
struct Raw {
    uint4 w[T == F32 ? 2 : 1];
};
template <int T>
__device__ __forceinline__ void fetch(const void* rows, size_t at, Raw<T>& r) {
    const uint4* p = T == F32 ? reinterpret_cast<const uint4*>(static_cast<const float*>(rows) + at)
                              : reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(rows) + at);
#pragma unroll
    for (uint4& w : r.w) w = *p++;
}
__device__ __forceinline__ uint32_t word(const uint4& w, int i) { return i == 0 ? w.x : i == 1 ? w.y : i == 2 ? w.z : w.w; }
// The largest magnitude, as the bits of a float32.
template <int T>
__device__ __forceinline__ uint32_t peak_of(const Raw<T>& r) {
    uint32_t p = 0;
#pragma unroll
    for (const uint4& w : r.w)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = word(w, i);
            p = T == F32 ? max(p, x & 0x7fffffffu) : max(p, max(x & 0x7fff0000u, x << 16 & 0x7fff0000u));
        }
    return p;
}
// Number i of them times 2^up, as a float16 number or two. A float16 cache is copied.
template <int T>
__device__ __forceinline__ void convert(const Raw<T>& r, int i, int up, uint32_t& high, uint32_t& low) {
    const uint32_t x = word(r.w[T == F32 ? i / 4 : 0], T == F32 ? i % 4 : i / 2);
    if (T == F16) high = x >> (i % 2 * 16) & 0xffff;
    else if (T == BF16) high = half_bits(__builtin_ldexpf(__uint_as_float(i % 2 ? x & 0xffff0000u : x << 16), up));
    else split(__builtin_ldexpf(__uint_as_float(x), up), high, low);
}

// 16 numbers from the LDS, a row of an operand: p[0 .. 15], or if `flip` p[8 .. 15] and p[0 .. 7]
__device__ __forceinline__ Half16 operand(const uint16_t* p, int flip = 0) {
    struct Two {
        uint4 a, b;
    } two = {*reinterpret_cast<const uint4*>(p + 8 * flip), *reinterpret_cast<const uint4*>(p + 8 * (1 - flip))};
    return __builtin_bit_cast(Half16, two);
}
// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

// ---- The walk ----

constexpr int STEP = 16;     // rows
constexpr int SHARES = 8;    // waves that share the channels of 16 queries
constexpr int WIDE = 64;     // latent channels of a share
constexpr int LATENT = WIDE * SHARES, ROPE = 64;
constexpr int SETS = 2, TILE = 16 * SETS, THREADS = SETS * SHARES * 32;  // sets of 16 queries, queries and threads of a block

// Grid (tiles of queries, pieces, tokens), the last for `indexed`. A wave has 16 queries and a share of their channels. A
// step: it stages rows, computes its channels' part of the logits, then the exponentials of two whole queries, and then its
// channels of the sums. In between the waves swap what they have through the LDS.
template <int T, bool LISTS>
__global__ void __launch_bounds__(THREADS) walk(Job job) {
    constexpr int PARTS = T == F32 ? 2 : 1;
    // The LDS has 32 banks of 4 bytes and takes a cycle for each lane that wants the same one: hence the gaps, and `flip`.
    __shared__ __align__(16) uint16_t staged[PARTS][STEP][LATENT + ROPE + 8];  // the rows, and then (or `beside`) the latent part transposed
    __shared__ __align__(16) float logits[SETS][16][STEP * SHARES + 4];
    __shared__ __align__(16) uint16_t weights[SETS][2][16][STEP + 8];  // [queries][high, low]
    __shared__ float shrinks[SETS][16];
    __shared__ uint32_t peaks[THREADS / 32];
    // Two float16 numbers for each of a float32 cache leave no room for both forms at a time.
    constexpr bool BOTH = PARTS == 1;
    __shared__ __align__(16) uint16_t beside[BOTH ? LATENT / 8 : 1][8 * STEP + 8];
    static_assert(sizeof(staged[0]) >= LATENT / 8 * (8 * STEP + 8) * 2, "the transposed rows need less room");
    const auto flip = [](int channel) { return channel >> 2 & 1; };
    const auto transposed = [&](int part, int channel) {
        return (BOTH ? beside[0] : &staged[part][0][0]) + channel / 8 * (8 * STEP + 8) + channel % 8 * STEP;
    };

    const int latent = job.s.latent, rope = job.s.rope, k = LISTS ? job.s.k : 0;
    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4;
    const int wave = uniform(me >> 5), set = wave / SHARES, share = wave % SHARES;
    const int token = blockIdx.z, all = LISTS ? job.s.heads : job.s.m * job.s.heads;  // queries that the tiles count
    const int r0 = int(blockIdx.x) * TILE, mine = r0 + set * 16 + r;
    const bool live = mine < all, busy = r0 + set * 16 < all;  // the lane has a query; the wave has one
    const size_t query = size_t(token) * (LISTS ? job.s.heads : 0) + (live ? mine : 0);
    const auto rows_of = [&](int q) { return LISTS ? k : job.s.n - job.s.m + q / job.s.heads + 1; };  // that query q reads
    const int begin = int(blockIdx.y) * job.piece, end = min(begin + job.piece, rows_of(min(r0 + TILE - 1, all - 1)));

    // A share of the rotary channels goes to the first four waves, 16 each.
    constexpr int UNITS = WIDE / 16;
    const bool rotary = share < ROPE / 16 && share * 16 < rope;
    Half16 q[UNITS + 1][2];
    int query_lift = 0;
    {
        float4 x[UNITS + 1][4];
        uint32_t peak = 0;
#pragma unroll
        for (int u = 0; u <= UNITS; ++u)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int channel = (u < UNITS ? share * WIDE + 16 * u : share * 16) + 4 * i, width = u < UNITS ? latent : rope;
                float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
                if (live && channel < width) f = *reinterpret_cast<const float4*>((u < UNITS ? job.ql : job.qr) + query * width + channel);
                x[u][i] = f;
            }
#pragma unroll
        for (auto& unit : x)
#pragma unroll
            for (const float4& f : unit)
                peak = max(peak, __float_as_uint(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)))));
        query_lift = lift(peak);
#pragma unroll
        for (int u = 0; u <= UNITS; ++u)
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 f = x[u][i / 4];
                const float v = __builtin_ldexpf(i % 4 == 0 ? f.x : i % 4 == 1 ? f.y : i % 4 == 2 ? f.z : f.w, query_lift);
                const _Float16 high = _Float16(v);
                q[u][0][i] = high;
                q[u][1][i] = _Float16(v - float(high));
            }
    }

    Float8 sums[UNITS];
#pragma unroll
    for (Float8& s : sums) s = Float8(0.f);
    // Of query 2 * share + odd of the set, whose softmax this half of the wave computes
    const int own = 2 * share + odd, own_rows = r0 + set * 16 + own < all ? rows_of(r0 + set * 16 + own) : 0;
    float exponent = NOTHING, sum = 0.f;

    // A thread stages 8 latent channels of two rows, and some threads also 8 rotary channels of a row.
    static_assert(THREADS == LATENT / 8 * STEP / 2);
    const int chunk = me % (LATENT / 8), pair = me / (LATENT / 8), rope_chunk = me % (ROPE / 8), rope_row = me / (ROPE / 8);
    Raw<T> raw[2] = {}, raw_rope = {};  // zeros where there is no channel
    int ids[2], id_rope = 0, id_own = 0;   // the rows, or -1. (id_own: of the softmax)
    bool more = false;                     // the step has rows
    const auto fetch_step = [&](int j) {
        more = j < end;
        if (LISTS) {
            const int* idx = job.idx + size_t(token) * k;
            const auto at = [&](int i) { return idx[min(i, end - 1)] | (i < end ? 0 : -1); };
            const int first = at(j);
#pragma unroll
            for (int i = 0; i < 2; ++i) ids[i] = at(j + 2 * pair + i);
            id_rope = at(j + rope_row % STEP);
            id_own = at(j + r);
            more = more && first >= 0;  // the lists have no gaps
            if (!more) return;
            // Past the end the weight will be zero, but what is read has to be finite.
#pragma unroll
            for (int& row : ids) row = row < 0 ? first : row;
            id_rope = id_rope < 0 ? first : id_rope;
        } else {
            if (!more) return;
#pragma unroll
            for (int i = 0; i < 2; ++i) ids[i] = min(j + 2 * pair + i, end - 1);
            id_rope = min(j + rope_row % STEP, end - 1);
        }
        if (chunk * 8 < latent)
#pragma unroll
            for (int i = 0; i < 2; ++i) fetch<T>(job.c, size_t(ids[i]) * latent + chunk * 8, raw[i]);
        if (rope_chunk * 8 < rope && rope_row < STEP) fetch<T>(job.kr, size_t(id_rope) * rope + rope_chunk * 8, raw_rope);
    };
    const auto swap_peaks = [&] {
        if (T == F16) return;
        uint32_t peak = peak_of(raw_rope);
#pragma unroll
        for (const auto& row : raw) peak = max(peak, peak_of(row));
        peak = wave_max(peak);
        if (lane == 0) peaks[wave] = peak;
    };

    fetch_step(begin);
    swap_peaks();
    barrier();
    for (int j = begin; uniform(more); j += STEP) {
        int up = 0;
        if (T != F16) {
            uint32_t peak = 0;
#pragma unroll
            for (uint32_t p : peaks) peak = max(peak, p);
            up = lift(peak);
        }
        const auto stage = [&](const Raw<T>& from, uint16_t(&to)[PARTS][STEP][LATENT + ROPE + 8], int row, int channel) {
            uint32_t x[2][8];
#pragma unroll
            for (int c = 0; c < 8; ++c) convert<T>(from, c, up, x[0][c], x[1][c]);
#pragma unroll
            for (int p = 0; p < PARTS; ++p) {
                const uint32_t(&w)[8] = x[p];
                *reinterpret_cast<uint4*>(&to[p][row][channel]) = {w[0] | w[1] << 16, w[2] | w[3] << 16, w[4] | w[5] << 16, w[6] | w[7] << 16};
            }
        };
#pragma unroll
        for (int i = 0; i < 2; ++i) stage(raw[i], staged, 2 * pair + i, chunk * 8);
        if (rope_row < STEP) stage(raw_rope, staged, rope_row, LATENT + rope_chunk * 8);
        const auto transpose = [&] {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t x[2][2];  // [row][high, low]
#pragma unroll
                for (int h = 0; h < 2; ++h) convert<T>(raw[h], c, up, x[h][0], x[h][1]);
#pragma unroll
                for (int p = 0; p < PARTS; ++p)
                    *reinterpret_cast<uint32_t*>(transposed(p, chunk * 8 + c) + (2 * pair ^ 8 * flip(c))) = x[0][p] | x[1][p] << 16;
            }
        };
        if (BOTH) transpose();
        barrier();
        const bool past = LISTS && id_own < 0;
        if (BOTH) fetch_step(j + STEP);  // arrives while this step is computed

        // The share's part of the logits. A lane has those of its query with rows 2 e + odd.
        if (busy) {
            // An instruction rounds its sum up to 16 times. So the large products start a new one each time and the small ones,
            // those of a low part, have their own.
            Float8 large = Float8(0.f), small = Float8(0.f);
#pragma unroll
            for (int u = 0; u <= UNITS; ++u) {
                const int channel = u < UNITS ? share * WIDE + 16 * u : LATENT + share * 16;
                if (u < UNITS ? channel >= latent : !rotary) continue;
                if (PARTS == 2) small = multiply(operand(&staged[PARTS - 1][r][channel]), q[u][0], small);
                const Half16 row = operand(&staged[0][r][channel]);
                small = multiply(row, q[u][1], small);
                large += multiply(row, q[u][0], Float8(0.f));
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) logits[set][r][(2 * e + odd) * SHARES + share] = __builtin_ldexpf(large[e] + small[e], -query_lift - up);
        }
        barrier();

        // The softmax of query `own`: a lane has row r. Exponentials relative to 2^exponent, as pairs of float16 times 2^15
        if (busy) {
            const float4* parts = reinterpret_cast<const float4*>(&logits[set][own][r * SHARES]);
            const float4 a = parts[0], b = parts[1];
            const bool seen = LISTS ? !past : j + r < own_rows;
            const float logit = seen ? (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w) * job.s.scale : -INFINITY;  // includes log2(e)
            const float most = fmaxf(exponent, ceilf(half_wave_max(logit)));
            const float shrink = __builtin_ldexpf(1.f, int(fmaxf(exponent - most, -1000.f)));
            exponent = most;
            const float w = __builtin_amdgcn_exp2f(logit - exponent);
            sum = fmaf(sum, shrink, half_wave_sum(w));
            uint32_t high, low;
            split(w * 32768.f, high, low);
            weights[set][0][own][r] = high;
            weights[set][1][own][r] = low;
            if (r == 0) shrinks[set][own] = shrink;
        }
        if (!BOTH) {
            transpose();
            fetch_step(j + STEP);  // arrives while the sums are computed
        }
        barrier();

        // Weights times rows, a new sum for each step
        if (busy) {
            const Half16 high = operand(weights[set][0][r]), low = operand(weights[set][1][r]);
            const float shrink = shrinks[set][r];
#pragma unroll
            for (int u = 0; u < UNITS; ++u) {
                const int channel = share * WIDE + 16 * u;
                if (channel >= latent) break;
                Float8 s = Float8(0.f);
                if (PARTS == 2) s = multiply(operand(transposed(PARTS - 1, channel + r), flip(r)), high, s);
                const Half16 row = operand(transposed(0, channel + r), flip(r));
                s = multiply(row, low, s);
                s = multiply(row, high, s);
#pragma unroll
                for (int e = 0; e < 8; ++e) sums[u][e] = fmaf(sums[u][e], shrink, __builtin_ldexpf(s[e], -15 - up));
            }
        }
        swap_peaks();
        barrier();
    }

    if (busy && r == 0) logits[set][own][0] = sum, logits[set][own][1] = exponent;
    barrier();
    if (!live) return;
    sum = logits[set][r][0], exponent = logits[set][r][1];
    const size_t piece = size_t(blockIdx.y) * job.s.m * job.s.heads + query;
    float* y = job.pieces == 1 ? job.y + query * latent : job.part + piece * latent;
    const float by = job.pieces > 1 ? 1.f : sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int u = 0; u < UNITS; ++u)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int channel = share * WIDE + 16 * u + 2 * e + odd;
            if (channel < latent) y[channel] = sums[u][e] * by;
        }
    if (job.pieces > 1 && share == 0 && !odd) job.head[piece] = {exponent, sum};
}

// ---- Adding up the pieces ----

// A thread takes a channel of an output row.
__global__ void __launch_bounds__(LATENT) merge(Job job) {
    const int latent = job.s.latent, channel = threadIdx.x;
    const size_t rows = size_t(job.s.m) * job.s.heads, row = blockIdx.x;
    float exponent = NOTHING;
    for (int p = 0; p < job.pieces; ++p) exponent = fmaxf(exponent, job.head[p * rows + row].exponent);
    float sum = 0.f, total = 0.f;
    for (int p = 0; p < job.pieces; ++p) {
        const Head h = job.head[p * rows + row];
        const float f = __builtin_ldexpf(1.f, int(fmaxf(h.exponent - exponent, -1000.f)));
        total = fmaf(h.sum, f, total);
        sum = fmaf(job.part[(p * rows + row) * latent + channel], f, sum);
    }
    job.y[row * latent + channel] = total > 0.f ? sum / total : 0.f;
}

// ---- Choosing ----

struct Plan {
    dim3 grid;
    int piece, pieces;
};

// A multiprocessor of HIP's (two compute units) runs one block at a time. Pieces are chosen so that the last round of blocks
// is nearly full, if that gains a tenth.
Plan plan(const LatentAttentionShape& s) {
    int device = 0, units = 0;
    if (hipGetDevice(&device) != hipSuccess || hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess)
        units = 20;
    const int rows = s.k ? std::min(s.k, s.n) : s.n, tokens = s.k ? s.m : 1;
    const int tiles = divide_up((s.k ? 1 : s.m) * s.heads, TILE);
    const long blocks = long(tiles) * tokens, at_a_time = std::max(1, units);
    constexpr int LEAST = 64, ADDING = 8;  // rows of a piece; what it costs to add up a piece, in rows
    int pieces = 1;
    double best = 1e30;
    for (int n = 1; n <= std::min(64, divide_up(rows, LEAST)); ++n) {
        const double time = double((blocks * n + at_a_time - 1) / at_a_time) * (double(rows) / n + (n > 1 ? ADDING : 0));
        if (time < .9 * best) best = time, pieces = n;
    }
    Plan p;
    p.piece = divide_up(divide_up(rows, pieces), STEP) * STEP;
    p.pieces = divide_up(rows, p.piece);
    p.grid = dim3(tiles, p.pieces, tokens);
    return p;
}

void refuse(const LatentAttentionShape& s) {
    if (s.cache < F32 || s.cache > BF16) throw std::runtime_error("unknown type of cache");
    if (s.latent < 8 || s.latent > LATENT || s.latent % 8) throw std::runtime_error("latent has to be a multiple of 8, at most 512");
    if (s.rope < 0 || s.rope > ROPE || s.rope % 8) throw std::runtime_error("rope has to be a multiple of 8, at most 64");
    if (s.m < 1 || s.n < 1 || (!s.k && s.n < s.m) || s.heads < 1 || s.k < 0) throw std::runtime_error("bad shape");
}

}  // namespace

const char* latent_attention_rocm_error() { return g_err.c_str(); }

size_t latent_attention_rocm_scratch_bytes(const LatentAttentionShape& s) {
    const Plan p = plan(s);
    return p.pieces == 1 ? 16 : size_t(p.pieces) * s.m * s.heads * (s.latent * sizeof(float) + sizeof(Head));
}

int latent_attention_rocm(const LatentAttentionShape& s, const float* ql, const float* qr, const void* c, const void* kr,
                          const int* idx, float* y, void* scratch, hipStream_t stream) {
    try {
        refuse(s);
        const Plan p = plan(s);
        Job job = {s, ql, qr, c, kr, idx, y, p.piece, p.pieces};
        job.s.scale = s.scale * 1.44269504f;  // the logits count in powers of two
        job.part = static_cast<float*>(scratch);
        job.head = reinterpret_cast<Head*>(job.part + size_t(p.pieces) * s.m * s.heads * s.latent);
        const auto launch = [&](auto lists) {
            if (s.cache == F32) walk<F32, lists.value><<<p.grid, THREADS, 0, stream>>>(job);
            else if (s.cache == F16) walk<F16, lists.value><<<p.grid, THREADS, 0, stream>>>(job);
            else walk<BF16, lists.value><<<p.grid, THREADS, 0, stream>>>(job);
        };
        if (s.k) launch(std::true_type());
        else launch(std::false_type());
        if (p.pieces > 1) merge<<<s.m * s.heads, s.latent, 0, stream>>>(job);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
