// See bnb4_matmul_rocm.h, and strips.h for how the weights lie.
//
// - mul for a few tokens: `rows`, float32 multiply-adds. A wave takes a strip of 16 rows.
// - Everything else: `tile`, on the matrix instructions (WMMA, float16 x float16 -> float32), a strip a wave. A block has in its shared
//   memory (LDS) the activations of up to 64 tokens, and a table of 256 entries that gives the two weights of a byte.
//     mul: an entry of the matrix's table and an activation are each the sum of two float16 numbers, high + low / 2^11, times a power
//          of two for the table and for each token and 64 columns. Three of the four products count. A scale is applied to the sum of
//          its columns. Activations so large that the others of the 64 would lose digits beside them are left out (it shows where they
//          meet only zeros), and their products are added in float32.
//     mul_f16: one float16 each, the scale already in the weight.
//   The instruction rounds its float32 sums, up to 16 times. So they begin anew after 64 columns at most.
#include "bnb4_matmul_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace bnb4_matmul {
namespace {

constexpr int SEG = 64;  // columns that the tiles take at a time: four steps of the instruction
constexpr int THREADS = 256, WAVES = THREADS / 32;

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- Waves ----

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

// Over the lanes 0 .. 15 and 16 .. 31 apart
template <class T, class F>
__device__ __forceinline__ T over_half(T x, F op) {
    x = op(x, across<1>(x)), x = op(x, across<2>(x)), x = op(x, across<4>(x));
    return op(x, across<8>(x));
}
template <class T, class F>
__device__ __forceinline__ T over_lanes(T x, F op) {
    x = over_half(x, op);
    return op(x, across<16>(x));
}
struct Add {
    template <class T>
    __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};
struct Larger {
    __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving loads behind this point, and from fusing the operation that made x with the next.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

// Waits for the block's other waves and for what they wrote to the LDS. __syncthreads() would also throw away the first-level
// cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ---- Strips ----

// One matrix, as the kernels take it
struct Matrix {
    const float *table, *scales;
    const uint8_t* codes;
    int n, k, block, strips, steps, blocks;
    // Of a lane's row (lane % 16) of a strip: the codes of 32 columns, and the scale of column c
    __device__ __forceinline__ uint4 code(int strip, int step) const {
        return reinterpret_cast<const uint4*>(codes)[(size_t(strip) * steps + step) * ROWS + (threadIdx.x & 15)];
    }
    __device__ __forceinline__ float scale(int strip, int c) const {
        return scales[(size_t(strip) * blocks + (c >> __builtin_ctz(block))) * ROWS + (threadIdx.x & 15)];
    }
};
__device__ __forceinline__ void arrived(uint4& v) { loaded(v.x), loaded(v.y), loaded(v.z), loaded(v.w); }

// ---- mul for a few tokens ----

// Grid (blocks of strips, m / M). `share` waves (1, 2, 4 or 8) take a part of the columns each of the same strip. Of every 64
// columns, lanes r and r + 16 have the first and the second 32 of row r.
template <int M>
__global__ void __launch_bounds__(THREADS) rows(Matrix w, const float* __restrict__ x, int m, int share, float* __restrict__ y) {
    constexpr int AHEAD = 4;  // times 32 columns of a lane are on their way together
    __shared__ float parts[WAVES][M][16];
    __shared__ float2 both[256];  // the entries of a byte's two codes
    both[threadIdx.x] = make_float2(w.table[threadIdx.x >> 4], w.table[threadIdx.x & 15]);
    const int lane = threadIdx.x & 31, row = lane & 15, odd = lane >> 4, wave = uniform(threadIdx.x >> 5), part = wave % share;
    const int strip = blockIdx.x * (WAVES / share) + wave / share, token0 = blockIdx.y * M, all = divide_up(w.k, SEG);
    const int first = int(size_t(all) * part / share), last = int(size_t(all) * (part + 1) / share);
    barrier();
    float sum[M] = {};
    if (strip < w.strips) {
        for (int s0 = first; s0 < last; s0 += AHEAD) {
            uint4 codes[AHEAD];
            float scale[AHEAD];
            float4 v[AHEAD][M][8];
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) {
                const int s = min(2 * (s0 + i) + odd, w.steps - 1);
                codes[i] = w.code(strip, s);
                scale[i] = w.scale(strip, 32 * s);
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    const float4* from = reinterpret_cast<const float4*>(x + size_t(min(token0 + t, m - 1)) * w.k + 32 * s);
#pragma unroll
                    for (int q = 0; q < 8; ++q) v[i][t][q] = from[q];
                }
            }
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) {
                if (s0 + i >= last || 2 * (s0 + i) + odd >= w.steps) break;
                arrived(codes[i]);
                loaded(scale[i]);
                float dot[M] = {};
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const float2 d = both[(&codes[i].x)[q / 4] >> q % 4 * 8 & 255u];
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const float* a = &v[i][t][q / 2].x + q % 2 * 2;
                        dot[t] = fmaf(d.y, a[1], fmaf(d.x, a[0], dot[t]));
                    }
                }
#pragma unroll
                for (int t = 0; t < M; ++t) sum[t] = fmaf(scale[i], dot[t], sum[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        sum[t] += across<16>(sum[t]);
        if (!odd) parts[wave][t][row] = sum[t];
    }
    if (share > 1) barrier();
    if (part || odd || strip * ROWS + row >= w.n) return;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float s = sum[t];
#pragma unroll
        for (int p = 1; p < WAVES; ++p)
            if (p < share) s += parts[wave + p][t][row];
        if (token0 + t < m) y[size_t(token0 + t) * w.n + strip * ROWS + row] = s;
    }
}

// ---- Activations for the tiles ----

__host__ __device__ constexpr int parts_of(Operation o) { return o == MUL ? 2 : 1; }  // float16 numbers an activation
// Lines of a number for each of 16 tokens, for a segment: the power of two of the activations, and which ones were left out, a bit
// each in two words: see `column_of`.
__host__ __device__ constexpr int lines_of(Operation o) { return o == MUL ? 3 : 0; }

// By 16 tokens and segment: the numbers [part][token][column], and the lines, in which the even tokens come first
struct Input {
    uint8_t* part;
    float* line;
    float* token;  // MUL_F16: 2^p and -p of each
};
__host__ __device__ constexpr size_t group_bytes(Operation o) { return 16 * size_t(parts_of(o) * SEG * 2); }
size_t input_groups(int k, int m) { return size_t(divide_up(m, 16)) * divide_up(k, SEG); }
size_t input_bytes(Operation o, int k, int m) { return input_groups(k, m) * (group_bytes(o) + lines_of(o) * 64) + (size_t(m) * 8 + 15) / 16 * 16; }
Input carve(void* scratch, Operation o, int k, int m) {
    uint8_t* p = static_cast<uint8_t*>(scratch);
    float* line = reinterpret_cast<float*>(p + input_groups(k, m) * group_bytes(o));
    return {p, line, line + input_groups(k, m) * lines_of(o) * 16};
}

// The column of a lane's number i, or of bit `lane` of word i
__device__ __forceinline__ int column_of(int lane, int i) { return 2 * lane + i; }

// The bits of the lanes for which `yes` holds
__device__ __forceinline__ uint32_t lanes(bool yes) { return __builtin_amdgcn_ballot_w32(yes); }

// Of a wave's 64 numbers: while more than half of those that are not 0 are smaller than 2^-20 of the largest, it is set to 0 with what is close to
// it. (Two float16 hold all digits of a number down to 2^-27 of the largest.) But no more than 8 may be at or above a 32nd of the largest: where the
// others are nearly nothing, that makes no outliers of many. `taken`: which ones.
__device__ __forceinline__ void take_large(float (&v)[2], float& peak, uint32_t (&taken)[2]) {
    const auto count = [](bool a, bool b) { return __builtin_popcount(lanes(a)) + __builtin_popcount(lanes(b)); };
    for (;;) {
        const float limit = peak * 0x1p-20f;
        const auto small = [&](float a) { return a != 0.f && fabsf(a) < limit; };
        const int less = count(small(v[0]), small(v[1]));
        if (!less || 2 * less <= count(v[0] != 0.f, v[1] != 0.f) || !(peak <= 3.4e38f)) return;
        if (count(fabsf(v[0]) >= peak * (1.f / 32), fabsf(v[1]) >= peak * (1.f / 32)) > 8) return;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const bool large = fabsf(v[i]) >= peak * 0.125f;
            taken[i] |= lanes(large);
            if (large) v[i] = 0.f;
        }
        peak = over_lanes(fmaxf(fabsf(v[0]), fabsf(v[1])), Larger());
    }
}

// v times 2^up as high + low / 2^11
__device__ __forceinline__ void split(float v, int up, _Float16& high, _Float16& low) {
    const float a = __builtin_ldexpf(v, up);
    high = _Float16(a), low = _Float16((a - float(high)) * 2048.f);
}
// The `up` that brings a number of this size into [2^14, 2^15), unless it is tiny
__device__ __forceinline__ int up_of(float peak) { return min(14 + 127 - int(__float_as_uint(peak) >> 23), 127); }

// Grid (segments / 8, m). A wave takes a segment of a token, a lane two columns.
template <Operation O>
__global__ void __launch_bounds__(THREADS) prepare(const float* __restrict__ x, int k, Input out) {
    const int lane = threadIdx.x & 31, seg = int(blockIdx.x) * WAVES + uniform(threadIdx.x >> 5), t = blockIdx.y, token = t % 16;
    const int segments = divide_up(k, SEG), c = seg * SEG + column_of(lane, 0);
    if (seg >= segments) return;
    x += size_t(t) * k;
    float v[2] = {c < k ? x[c] : 0.f, c < k ? x[c + 1] : 0.f};
    const size_t group = size_t(t / 16) * segments + seg;
    int up;
    if (O == MUL) {
        float peak = over_lanes(fmaxf(fabsf(v[0]), fabsf(v[1])), Larger());
        uint32_t taken[2] = {};
        take_large(v, peak, taken);
        up = up_of(peak);
        float* line = out.line + group * (lines_of(O) * 16) + token % 2 * 8 + token / 2;
        if (lane == 0) line[0] = __int_as_float(up), line[16] = __uint_as_float(taken[0]), line[32] = __uint_as_float(taken[1]);
    } else {
        up = __float_as_int(out.token[2 * t + 1]);
    }
    Half2 high, low;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        _Float16 h, l;
        split(v[i], up, h, l);
        high[i] = h, low[i] = l;
    }
    Half2* to = reinterpret_cast<Half2*>(out.part + group * group_bytes(O) + size_t(token) * SEG * 2);
    to[lane] = high;
    if (O == MUL) to[lane + 16 * SEG / 2] = low;
}

// MUL_F16: 2^p and -p (as an integer) of each token. Grid m
__global__ void __launch_bounds__(THREADS) token_scales(const float* __restrict__ x, int k, float* __restrict__ out) {
    __shared__ float ends[WAVES];
    const int t = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    float peak = 0.f;
    for (int j = threadIdx.x; j < k; j += THREADS) peak = fmaxf(peak, fabsf(x[size_t(t) * k + j]));
    peak = over_lanes(peak, Larger());
    if (lane == 0) ends[wave] = peak;
    barrier();
    if (threadIdx.x) return;
#pragma unroll
    for (const float v : ends) peak = fmaxf(peak, v);
    const int up = peak > 0.f ? 13 + 127 - int(__float_as_uint(peak) >> 23) : 0;
    out[2 * t] = __builtin_ldexpf(1.f, -up), out[2 * t + 1] = __int_as_float(up);
}

// ---- Tiles ----

constexpr int TILE_ROWS = WAVES * ROWS;

struct Eight {
    uint32_t w[8];
};

// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 accumulate(const Eight& a, const Eight& b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, b), c);
}

// Weight c of a lane's row (lane % 16) of a strip, in float32
__device__ __forceinline__ float weight_at(const Matrix& w, int strip, int c) {
    const uint4 q = w.code(strip, c / STEP);
    return w.table[(&q.x)[c % 32 / 8] >> (c % 8 ^ 1) * 4 & 15u] * w.scale(strip, c);
}

// MUL: adds to a lane's sums the products of what was left out of the segments first .. last - 1. `steps`: bit i % 32 is set if there may be some
// in segment first + i. x: the activations as they came. For a tile's threads.
template <int G>
__device__ __forceinline__ void add_large(const Matrix& w, int strip, const Input& in, const float* x, int m, uint32_t steps, int first, int last,
                                          int g0, Float8 (&sum)[G]) {
    __shared__ uint32_t of[WAVES];
    const int lane = threadIdx.x & 31, odd = lane >> 4, segments = divide_up(w.k, SEG), groups = divide_up(m, 16);
    const auto join = [](uint32_t v) { return over_lanes(v, [](uint32_t a, uint32_t b) { return a | b; }); };
    steps = join(steps);
    if (lane == 0) of[threadIdx.x >> 5] = steps;
    barrier();
#pragma unroll
    for (const uint32_t v : of) steps |= v;
    if (!steps) return;
#pragma nounroll
    for (int s = first; s < last; ++s) {
        if (!(steps >> (s - first) % 32 & 1)) continue;
        Eight bits[G][2];
        uint32_t left[2] = {};
#pragma unroll
        for (int i = 0; i < 2 * G; ++i) {
            struct Aligned {
                uint4 v[2];
            };
            const int g = g0 + i / 2;
            const size_t at = (size_t(min(g, groups - 1)) * segments + s) * lines_of(MUL) + 1 + i % 2;
            bits[i / 2][i % 2] = __builtin_bit_cast(Eight, *reinterpret_cast<const Aligned*>(in.line + at * 16 + odd * 8));
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                uint32_t& v = bits[i / 2][i % 2].w[e];
                if (g * 16 + 2 * e + odd >= m) v = 0;  // nobody wrote these
                left[i % 2] |= v;
            }
        }
#pragma nounroll
        for (int i = 0; i < 2; ++i)
            for (uint32_t all = uniform(join(left[i])); all; all &= all - 1) {
                const int bit = __builtin_ctz(all), c = s * SEG + column_of(bit, i);
                const float v = weight_at(w, strip, c);
#pragma unroll
                for (int g = 0; g < G; ++g)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (bits[g][i].w[e] >> bit & 1) sum[g][e] = fmaf(v, x[(size_t(g0 + g) * 16 + 2 * e + odd) * w.k + c], sum[g][e]);
            }
    }
}

// 128 rows by 16 G tokens and the columns of split blockIdx.x. A wave takes a strip; lanes r and r + 16 bring its row r, the first and
// the second 32 columns of a segment, which they exchange, and hold the outputs of that row for the even and the odd tokens. While a
// segment is multiplied, the next is on its way into registers. `values`: what x was made of.
template <Operation O, int G>
__global__ void __launch_bounds__(THREADS) tile(Matrix w, Input x, const float* __restrict__ values, int m, int splits, float* __restrict__ y) {
    constexpr int XP = parts_of(O), TOKENS = 16 * G, WIDE = 2 * SEG, LINES = lines_of(O);
    constexpr int STAGED = G * int(group_bytes(O)) / 16, EACH = divide_up(STAGED, THREADS);  // in 16 bytes
    constexpr int FACTS = G * LINES * 4;
    // The gaps keep the lanes off each other's banks.
    __shared__ __align__(16) uint8_t part[XP][TOKENS][WIDE + 16];
    __shared__ __align__(16) float4 fact[G][LINES ? LINES : 1][2][2];
    // Of a byte's two codes. MUL: the entries' high parts and their low parts, times 2^up; else the entries in float32.
    __shared__ uint2 both[256];
    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4;
    const int own = blockIdx.z * WAVES + uniform(me >> 5), strip = min(own, w.strips - 1), row = own * ROWS + r;
    const int segments = divide_up(w.k, SEG);
    const int first = int(size_t(segments) * blockIdx.x / splits), last = int(size_t(segments) * (blockIdx.x + 1) / splits);
    const int g0 = int(blockIdx.y) * G, groups = min(G, divide_up(m, 16) - g0);
    const bool one = w.block >= SEG;  // a scale serves the whole segment

    int up = 0;
    {
        const float v[2] = {w.table[me >> 4], w.table[me & 15]};
        if (O == MUL) {
            up = up_of(over_lanes(fmaxf(fabsf(v[0]), fabsf(w.table[lane & 15])), Larger()));
            Half2 high, low;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                _Float16 h, l;
                split(v[i], up, h, l);
                high[i] = h, low[i] = l;
            }
            both[me] = make_uint2(__builtin_bit_cast(uint32_t, high), __builtin_bit_cast(uint32_t, low));
        } else {
            both[me] = make_uint2(__float_as_uint(v[0]), __float_as_uint(v[1]));
        }
    }

    uint4 codes;
    float scale[2];
    uint4 next[EACH], next_fact;
    const auto fetch = [&](int s) {
        codes = w.code(strip, min(2 * s + odd, w.steps - 1));  // past the end x is zero
        scale[0] = w.scale(strip, s * SEG);
        scale[1] = one ? scale[0] : w.scale(strip, min(s * SEG + 32, w.k - 1));
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS, g = at / (STAGED / G);
            if (at < STAGED && g < groups)
                next[i] = reinterpret_cast<const uint4*>(x.part + (size_t(g0 + g) * segments + s) * group_bytes(O))[at % (STAGED / G)];
        }
        if (LINES && me < FACTS && me / (LINES * 4 + !LINES) < groups)
            next_fact = reinterpret_cast<const uint4*>(x.line + (size_t(g0 + me / (LINES * 4 + !LINES)) * segments + s) * (LINES * 16))[me % (LINES * 4 + !LINES)];
    };

    Float8 sum[G];
#pragma unroll
    for (Float8& v : sum) v = Float8(0.f);
    // Tiles that read the same columns would all wait for one memory channel.
    const int count = last - first, start = int(blockIdx.z * 5 + blockIdx.x) % count;
    fetch(first + start);
    uint32_t large = 0;  // MUL: the segments where this thread saw that activations were left out
    for (int i = 0; i < count; ++i) {
        barrier();
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS, g = at / (STAGED / G), in = at % (STAGED / G);
            arrived(next[i]);
            if (at < STAGED && g < groups) *reinterpret_cast<uint4*>(&part[in / (16 * WIDE / 16)][16 * g + in / (WIDE / 16) % 16][in % (WIDE / 16) * 16]) = next[i];
        }
        if (LINES && me < FACTS) reinterpret_cast<uint4*>(fact)[me] = next_fact;
        if (O == MUL && me < groups * LINES * 4 && me / 4 % (LINES ? LINES : 1) >= 1) {
            const uint32_t taken[4] = {next_fact.x, next_fact.y, next_fact.z, next_fact.w};
            const int token = (g0 + me / (LINES * 4 + !LINES)) * 16 + me % 2 * 8 + me / 2 % 2;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (token + 2 * e < m && taken[e]) large |= 1u << (start + i) % count % 32;
        }
        arrived(codes);
        const float now[2] = {scale[0], scale[1]};
        Eight mine[2][XP];  // of the lane's 32 columns, by 16
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 v = both[(&codes.x)[i / 4] >> i % 4 * 8 & 255u];
            if (O == MUL) {
                mine[i / 8][0].w[i % 8] = v.x, mine[i / 8][XP - 1].w[i % 8] = v.y;
            } else {
                Half2 h;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float a = __uint_as_float(j ? v.y : v.x) * now[odd];
                    loaded(a);  // rounded to float32 first
                    h[j] = _Float16(a);
                }
                mine[i / 8][0].w[i % 8] = __builtin_bit_cast(uint32_t, h);
            }
        }
        barrier();
        if (i + 1 < count) fetch(first + (start + i + 1) % count);

        Eight b[4][XP];  // the operands of the segment's four steps
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int p = 0; p < XP; ++p)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t own = mine[q % 2][p].w[i], other = across<16>(own);
                    b[q][p].w[i] = q / 2 == odd ? own : other;
                }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g >= groups) break;
            Float8 part_sum[2] = {Float8(0.f), Float8(0.f)};  // of the high parts, and of a high with a low one
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                Eight a[XP];
#pragma unroll
                for (int p = 0; p < XP; ++p) {
                    struct Aligned {
                        uint4 v[2];
                    };
                    a[p] = __builtin_bit_cast(Eight, *reinterpret_cast<const Aligned*>(&part[p][16 * g + r][q * (WIDE / 4)]));
                }
                part_sum[0] = accumulate(a[0], b[q][0], part_sum[0]);
                if constexpr (O == MUL) {
                    part_sum[1] = accumulate(a[1], b[q][0], part_sum[1]);
                    part_sum[1] = accumulate(a[0], b[q][1], part_sum[1]);
                    if (q == 3 || (q == 1 && !one)) {
                        const Float8 power = __builtin_bit_cast(Float8, fact[g][0][odd]);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float v = __builtin_ldexpf(fmaf(part_sum[1][e], 1.f / 2048.f, part_sum[0][e]), -__float_as_int(power[e]));
                            sum[g][e] = fmaf(v, now[q / 2], sum[g][e]);
                        }
                        part_sum[0] = part_sum[1] = Float8(0.f);
                    }
                }
            }
            if constexpr (O == MUL_F16) sum[g] += part_sum[0];
            loaded(sum[g]);  // one group after the other: the compiler would start them all and run out of registers
        }
    }
    if constexpr (O == MUL) {
#pragma unroll
        for (Float8& v : sum)
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = __builtin_ldexpf(v[e], -up);
        add_large<G>(w, strip, x, values, m, large, first, last, g0, sum);
    }
    if (row >= w.n) return;
    y += splits > 1 ? size_t(blockIdx.x) * m * w.n : 0;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = (g0 + g) * 16 + 2 * e + odd;
            if (t < m) y[size_t(t) * w.n + row] = O == MUL ? sum[g][e] : sum[g][e] * x.token[2 * t];
        }
}

// Adds the splits up.
__global__ void __launch_bounds__(THREADS) finish(int n, const float* __restrict__ part, int splits, int m, float* __restrict__ y) {
    const int r = blockIdx.x * THREADS + threadIdx.x, t = blockIdx.y;
    if (r >= n) return;
    float s = 0.f;
    for (int i = 0; i < splits; ++i) s += part[(size_t(i) * m + t) * n + r];
    y[size_t(t) * n + r] = s;
}

// ---- Launching ----

constexpr int TILES = 80;  // the columns are split until there are this many of 16 tokens, or a half as many of 32
constexpr int FEW = 4;     // tokens up to which `rows` is faster

bool by_rows(Operation op, int m) { return op == MUL && m <= FEW; }

struct Plan {
    int groups, splits;  // of 16 tokens a block; of the columns
};
Plan plan(const Layout& l, int m) {
    Plan p;
    p.groups = m <= 16 ? 1 : m <= 32 ? 2 : 4;
    const int tiles = divide_up(l.n, TILE_ROWS) * divide_up(m, 16 * p.groups);
    p.splits = std::max(1, std::min(divide_up(TILES / p.groups, tiles), l.k / (SEG * 8)));
    return p;
}

struct Call {
    Matrix w;
    const float* x;
    int m;
    float* y;
    void* scratch;
    hipStream_t s;
};

void run_rows(const Call& c) {
    int share = 1;
    while (share < WAVES && c.w.strips < share * 1024 && c.w.k >= share * 256) share *= 2;
    const auto launch = [&](auto kernel, int tokens) {
        kernel<<<dim3(divide_up(c.w.strips, WAVES / share), divide_up(c.m, tokens)), THREADS, 0, c.s>>>(c.w, c.x, c.m, share, c.y);
    };
    if (c.m == 1) launch(rows<1>, 1);
    else launch(rows<2>, 2);
}

template <Operation O>
void run_tiles(const Layout& l, const Call& c) {
    const int n = l.n, k = l.k, m = c.m;
    const Plan p = plan(l, m);
    const Input in = carve(c.scratch, O, k, m);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(c.scratch) + input_bytes(O, k, m));
    if (O == MUL_F16) token_scales<<<m, THREADS, 0, c.s>>>(c.x, k, in.token);
    prepare<O><<<dim3(divide_up(k, SEG * WAVES), m), THREADS, 0, c.s>>>(c.x, k, in);
    const auto launch = [&](auto kernel) {
        kernel<<<dim3(p.splits, divide_up(m, 16 * p.groups), divide_up(n, TILE_ROWS)), THREADS, 0, c.s>>>(c.w, in, c.x, m, p.splits, p.splits > 1 ? part : c.y);
    };
    if (p.groups == 1) launch(tile<O, 1>);
    else if (p.groups == 2) launch(tile<O, 2>);
    else launch(tile<O, 4>);
    if (p.splits > 1) finish<<<dim3(divide_up(n, THREADS), m), THREADS, 0, c.s>>>(n, part, p.splits, m, c.y);
}

}  // namespace

const char* bnb4_matmul_rocm_error() { return g_err.c_str(); }

size_t scratch_bytes(Operation op, const Layout& l, int m) {
    if (!supported(l) || m < 1) {
        g_err = "a layout that is not in strips.h";
        return 0;
    }
    if (by_rows(op, m)) return 16;
    const Plan p = plan(l, m);
    return input_bytes(op, l.k, m) + (p.splits > 1 ? size_t(p.splits) * m * l.n * 4 : 0);
}

int multiply(Operation op, const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, hipStream_t stream) {
    if (!scratch_bytes(op, l, m)) return 1;
    if ((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15) {
        g_err = "packed, x and scratch must be aligned to 16 bytes";
        return 1;
    }
    const Strips s(l);
    const Matrix w = {reinterpret_cast<const float*>(packed), reinterpret_cast<const float*>(packed + s.scales), packed + s.codes, l.n, l.k, l.block, s.strips, s.steps, s.blocks};
    const Call c = {w, x, m, y, scratch, stream};
    if (by_rows(op, m)) run_rows(c);
    else if (op == MUL) run_tiles<MUL>(l, c);
    else run_tiles<MUL_F16>(l, c);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) g_err = hipGetErrorString(e);
    return e != hipSuccess;
}

}  // namespace bnb4_matmul
