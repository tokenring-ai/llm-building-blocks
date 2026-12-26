// The best blocks of Qwen's sparse attention without the exact score of every block.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine), a fork of Strata: src/kernels/cuda/qsa_wht_indexer.cu and .cuh at 8beb8f65497b, written by Rafid Ahsan.
// What was changed for llm-building-blocks is listed in impl.json.
//
// A key is turned by a Walsh-Hadamard matrix and rounded to 8 bits; the plane also has the norm of what the rounding took away.
//   1. screen: the products of the rounded keys with queries of two 8-bit digits, and Cauchy-Schwarz for everything rounded away, give
//      a lower and an upper bound of each score. sum over h of max(d[h], 0) is the largest sum over a subset of the heads, so the key's
//      remainder needs the norm of the queries' sum over that subset only once, not one norm a head. Both bounds go to 16 bits, rounded
//      outwards, and into two histograms.
//   2. choose: 16 blocks of threads for a token. The histograms tell which blocks of text are surely chosen and which may be; for the
//      latter the exact float32 score is computed. The last of the 16 to arrive ranks them, and writes the list.
// If more than CANDIDATES blocks may be chosen (equal scores, scores outside 2^-5 .. 2^10), step 2 computes the score of all.
#include "qsa_index.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int DIM = 128, HEADS = 4;
constexpr int BINS = 1024;
constexpr int CANDIDATES = 3072;  // that may be chosen, of one token
constexpr int CHOSEN = 2048;      // blocks on a list; a power of two
constexpr int PARTS = 16;         // blocks of threads that share a token in `choose`
constexpr int THREADS = 256, WARPS = THREADS / 32;

constexpr double INV_SQRT128 = 0.0883883476483184429873706224604178051090240478515625;
constexpr float CODES_NORM = 1436.85f;     // above sqrt(128 * 127^2), the largest norm of 128 codes
constexpr double WHT_ERROR = 0x1.0p-48;    // relative, of the transform in float64: 7 steps and a product
constexpr float WHT_ERROR_F = 0x1.0p-20f;  // the same in float32
constexpr float DOT_ERROR = 0x1.0p-18f;    // relative to |q| |k|, of `exact_score`: at most 9 additions deep

// ---- one warp, 4 numbers a lane ----

__device__ __forceinline__ float sum_up(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_ru(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ double sum_up(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __dadd_ru(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
template <class T>
__device__ __forceinline__ T largest(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const T y = __shfl_xor_sync(0xffffffffu, v, o);
        if (y > v) v = y;
    }
    return v;
}
__device__ __forceinline__ float squares_up(float a, float b, float c, float d) {
    return __fadd_ru(__fadd_ru(__fmul_ru(a, a), __fmul_ru(b, b)), __fadd_ru(__fmul_ru(c, c), __fmul_ru(d, d)));
}
__device__ __forceinline__ double squares_up(double a, double b, double c, double d) {
    return __dadd_ru(__dadd_ru(__dmul_ru(a, a), __dmul_ru(b, b)), __dadd_ru(__dmul_ru(c, c), __dmul_ru(d, d)));
}

// The orthonormal Walsh-Hadamard transform of 128 numbers; lane l has the numbers 4 l .. 4 l + 3.
template <class T>
__device__ __forceinline__ void transform(T (&u)[4], int lane) {
    const T a0 = u[0] + u[1], a1 = u[0] - u[1], a2 = u[2] + u[3], a3 = u[2] - u[3];
    u[0] = a0 + a2, u[1] = a1 + a3, u[2] = a0 - a2, u[3] = a1 - a3;
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const T o = __shfl_xor_sync(0xffffffffu, u[i], bit);
            u[i] = (lane & bit) ? o - u[i] : u[i] + o;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] *= T(INV_SQRT128);
}

__device__ __forceinline__ int code(float x) { return min(max(__float2int_rn(x), -127), 127); }
__device__ __forceinline__ int code(double x) { return min(max(int(llrint(x)), -127), 127); }
__device__ __forceinline__ uint32_t pack4(const int (&q)[4]) {
    return uint32_t(uint8_t(q[0])) | uint32_t(uint8_t(q[1])) << 8 | uint32_t(uint8_t(q[2])) << 16 | uint32_t(uint8_t(q[3])) << 24;
}

// The score the choice is made by, in float32: keys at `key`, the queries of one token in shared memory.
__device__ __forceinline__ float exact_score(const float* key, const float* q, int lane) {
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * DIM + lane * 4);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

// ---- bounds in 16 bits, and their histograms ----

// The upper half of a float32 that is not negative, without the sign: 8 bits of exponent, 8 of mantissa. 0xffff is "no bound".
__device__ __forceinline__ uint32_t half_down(float s) { return __float_as_uint(s) >> 15; }
__device__ __forceinline__ uint32_t half_up(float s) { return (__float_as_uint(s) + 0x7fffu) >> 15; }

// Rises with its argument: 0 for 0, 1 below 2^-5, 64 bins for each power of two up to 2^10, a few above.
__device__ __forceinline__ int bin_of(uint32_t half) {
    if (half == 0u) return 0;
    if (half < 0x7a00u) return 1;
    if (half < 0x8900u) return 2 + int((half - 0x7a00u) >> 2);
    if (half == 0xffffu) return BINS - 1;
    return 962 + int((half - 0x8900u) >> 10);
}

struct Control {
    int32_t bad;      // a query has no usable bound: score everything
    int32_t certain;  // entries in the lists of the token
    int32_t maybe;
    int32_t arrived;
};

struct Scratch {
    uint32_t* bounds;   // [m][blocks], lower bound in the low half; exact scores when everything is scored
    int32_t* bins;      // [m][2][BINS], of the lower and of the upper bounds
    Control* control;   // [m]
    int32_t* certain;   // [m][CHOSEN]
    int32_t* maybe;     // [m][CANDIDATES]
    uint32_t* score;    // [m][CANDIDATES]
    size_t cleared, cleared_bytes, bytes;
};

Scratch layout(void* p, size_t m, size_t blocks) {
    size_t at = 0;
    const auto take = [&](size_t n) {
        const size_t here = at;
        at += (n + 255) & ~size_t(255);
        return static_cast<uint8_t*>(p) + here;
    };
    Scratch s;
    s.bounds = reinterpret_cast<uint32_t*>(take(m * blocks * 4));
    s.cleared = at;
    s.bins = reinterpret_cast<int32_t*>(take(m * 2 * BINS * 4));
    s.control = reinterpret_cast<Control*>(take(m * sizeof(Control)));
    s.cleared_bytes = at - s.cleared;
    s.certain = reinterpret_cast<int32_t*>(take(m * CHOSEN * 4));
    s.maybe = reinterpret_cast<int32_t*>(take(m * CANDIDATES * 4));
    s.score = reinterpret_cast<uint32_t*>(take(m * CANDIDATES * 4));
    s.bytes = at;
    return s;
}

// ---- the plane: codes [capacity][128], then the scale and the norm of the remainder [capacity][2] ----

size_t codes_bytes(size_t capacity) { return capacity * DIM; }

__global__ void __launch_bounds__(THREADS) pack_keys(const float* __restrict__ keys, int first, int count, int8_t* __restrict__ codes,
                                                     float2* __restrict__ norms) {
    const int i = int(blockIdx.x) * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= count) return;
    const int64_t b = int64_t(first) + i;
    const float4 v = *reinterpret_cast<const float4*>(keys + b * DIM + lane * 4);
    uint32_t* out = reinterpret_cast<uint32_t*>(codes + b * DIM) + lane;

    double u[4] = {v.x, v.y, v.z, v.w};
    const double norm = __dsqrt_ru(sum_up(squares_up(u[0], u[1], u[2], u[3])));
    if (!(norm <= double(FLT_MAX))) {  // no bound
        *out = 0;
        if (lane == 0) norms[b] = make_float2(0.0f, INFINITY);
        return;
    }
    transform(u, lane);
    const double top = largest(fmax(fmax(fabs(u[0]), fabs(u[1])), fmax(fabs(u[2]), fabs(u[3]))));
    const float scale = __double2float_rn(top / 127.0);
    if (!(scale > 0.0f)) {  // nothing, or almost: all of it is remainder
        *out = 0;
        if (lane == 0) norms[b] = make_float2(0.0f, __double2float_ru(norm));
        return;
    }
    const double d = scale, inv = 1.0 / d;
    int q[4];
    double r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j] = code(u[j] * inv);
        const double p = d * q[j];  // exact: 24 bits times 7
        r[j] = fmax(fabs(__dsub_ru(u[j], p)), fabs(__dsub_rd(u[j], p)));
    }
    *out = pack4(q);
    const double rest = __dadd_ru(__dsqrt_ru(sum_up(squares_up(r[0], r[1], r[2], r[3]))), __dmul_ru(norm, WHT_ERROR));
    if (lane == 0) norms[b] = make_float2(scale, __double2float_ru(rest));
}

// ---- 1. bounds for every block of text ----

__device__ __forceinline__ int sum8(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}
__device__ __forceinline__ float largest8(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1, 8));
    return v;
}
__device__ __forceinline__ int dot16(const uint4& a, const int4& b) {
    return __dp4a(int(a.w), b.w, __dp4a(int(a.z), b.z, __dp4a(int(a.y), b.y, __dp4a(int(a.x), b.x, 0))));
}

// NQ tokens in a block of threads: blockIdx.y counts such groups. 8 lanes do a block of text.
template <int NQ>
__global__ void __launch_bounds__(THREADS, 3)
    screen(const int8_t* __restrict__ codes, const float2* __restrict__ norms, const float* __restrict__ q, const int* __restrict__ visible, int first,
           int blocks, int ratio, int listed, uint32_t* __restrict__ bounds, int32_t* __restrict__ bins, Control* __restrict__ control) {
    __shared__ __align__(16) uint32_t digit1[NQ][HEADS][32], digit2[NQ][HEADS][32];
    __shared__ float scale1[NQ][HEADS], scale2[NQ][HEADS], slack[NQ][HEADS], sums[NQ][16];
    __shared__ int whole[NQ], bad[NQ];
    __shared__ __align__(16) union {
        float q[HEADS * DIM];
        int bins[NQ][2][BINS];
    } S;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t token = first + int64_t(blockIdx.y) * NQ;

    if (tid < NQ) {
        const int seen = visible[token + tid];
        whole[tid] = seen > listed ? min(seen / ratio, blocks) : 0;  // 0: it reads everything it sees
        bad[tid] = 0;
        sums[tid][0] = 0.0f;
    }
    __syncthreads();
    int end = 0;
#pragma unroll
    for (int i = 0; i < NQ; ++i) end = max(end, whole[i]);
    if (end == 0) return;

#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        if (whole[i] == 0) continue;
        const float* from = q + (token + i) * (HEADS * DIM);
        for (int j = tid; j < HEADS * DIM; j += THREADS) S.q[j] = from[j];
        __syncthreads();
        if (warp < HEADS) {
            const float4 q4 = *reinterpret_cast<const float4*>(S.q + warp * DIM + lane * 4);
            float v[4] = {q4.x, q4.y, q4.z, q4.w};
            const float norm = __fsqrt_ru(sum_up(squares_up(v[0], v[1], v[2], v[3])));
            if (!(norm <= 1e18f)) {
                if (lane == 0) atomicOr(&bad[i], 1);
            } else {
                transform(v, lane);
                int p1[4] = {0, 0, 0, 0}, p2[4] = {0, 0, 0, 0};
                float rest[4], s1 = largest(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))) * (1.0f / 127.0f);
                const float inv1 = s1 >= FLT_MIN ? 1.0f / s1 : 0.0f;
                if (!(s1 >= FLT_MIN)) s1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p1[j] = code(v[j] * inv1);
                    rest[j] = v[j] - s1 * float(p1[j]);
                }
                float s2 = largest(fmaxf(fmaxf(fabsf(rest[0]), fabsf(rest[1])), fmaxf(fabsf(rest[2]), fabsf(rest[3])))) * (1.0f / 127.0f);
                const float inv2 = s2 >= FLT_MIN ? 1.0f / s2 : 0.0f;
                if (!(s2 >= FLT_MIN)) s2 = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p2[j] = code(rest[j] * inv2);
                    const float f1 = float(p1[j]), f2 = float(p2[j]);  // what is left of v, from above and from below
                    const float up = __fsub_ru(__fsub_ru(v[j], __fmul_rd(s1, f1)), __fmul_rd(s2, f2));
                    const float down = __fsub_rd(__fsub_rd(v[j], __fmul_ru(s1, f1)), __fmul_ru(s2, f2));
                    rest[j] = fmaxf(fabsf(up), fabsf(down));
                }
                digit1[i][warp][lane] = pack4(p1);
                digit2[i][warp][lane] = pack4(p2);
                const float left = __fsqrt_ru(sum_up(squares_up(rest[0], rest[1], rest[2], rest[3])));
                if (lane == 0) {
                    scale1[i][warp] = s1;
                    scale2[i][warp] = s2;
                    slack[i][warp] = __fmaf_ru(norm, WHT_ERROR_F + DOT_ERROR, left);
                }
            }
        } else if (warp == HEADS) {  // the norm of the sum of each subset of the queries
            float4 h[HEADS];
#pragma unroll
            for (int j = 0; j < HEADS; ++j) h[j] = *reinterpret_cast<const float4*>(S.q + j * DIM + lane * 4);
#pragma unroll 1
            for (int subset = 1; subset < 16; ++subset) {
                float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f), hi = lo;
#pragma unroll
                for (int j = 0; j < HEADS; ++j) {
                    if (!(subset >> j & 1)) continue;
                    lo = make_float4(__fadd_rd(lo.x, h[j].x), __fadd_rd(lo.y, h[j].y), __fadd_rd(lo.z, h[j].z), __fadd_rd(lo.w, h[j].w));
                    hi = make_float4(__fadd_ru(hi.x, h[j].x), __fadd_ru(hi.y, h[j].y), __fadd_ru(hi.z, h[j].z), __fadd_ru(hi.w, h[j].w));
                }
                const float norm = __fsqrt_ru(sum_up(squares_up(fmaxf(fabsf(lo.x), fabsf(hi.x)), fmaxf(fabsf(lo.y), fabsf(hi.y)),
                                                                fmaxf(fabsf(lo.z), fabsf(hi.z)), fmaxf(fabsf(lo.w), fabsf(hi.w)))));
                if (lane == 0) {
                    sums[i][subset] = norm;
                    if (!(norm <= 1e18f)) atomicOr(&bad[i], 1);
                }
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < NQ * 2 * BINS; i += THREADS) (&S.bins[0][0][0])[i] = 0;
    if (blockIdx.x == 0 && tid < NQ && whole[tid] > 0 && bad[tid]) control[token + tid].bad = 1;
    __syncthreads();
    int good = 0;
#pragma unroll
    for (int i = 0; i < NQ; ++i) good |= whole[i] > 0 && !bad[i];
    if (!good) return;

    const int sub = lane & 7;
    int4 one[HEADS], two[HEADS];  // the digits of a single token stay in registers
    if constexpr (NQ == 1) {
#pragma unroll
        for (int h = 0; h < HEADS; ++h) {
            one[h] = reinterpret_cast<const int4*>(digit1[0][h])[sub];
            two[h] = reinterpret_cast<const int4*>(digit2[0][h])[sub];
        }
    }
    // All lanes stay together, past the last block too, so that the shuffles need no masks.
    for (int64_t at = (int64_t(blockIdx.x) * WARPS + warp) * 4; at < end; at += int64_t(gridDim.x) * WARPS * 4) {
        const int64_t b = at + (lane >> 3);
        const bool here = b < end;
        const uint4 k4 = here ? __ldcs(reinterpret_cast<const uint4*>(codes + b * DIM) + sub) : make_uint4(0u, 0u, 0u, 0u);
        const float2 norm = here ? __ldg(norms + b) : make_float2(0.0f, 0.0f);
        const float scale = norm.x, rest = norm.y;
        const float size = __fmaf_ru(scale, CODES_NORM, rest);  // at least |key|
        const bool bounded = size <= 1e18f;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            if (whole[i] == 0 || bad[i]) continue;
            float lo[HEADS], hi[HEADS];
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                int4 d1, d2;
                if constexpr (NQ == 1) {
                    d1 = one[h], d2 = two[h];
                } else {
                    d1 = reinterpret_cast<const int4*>(digit1[i][h])[sub], d2 = reinterpret_cast<const int4*>(digit2[i][h])[sub];
                }
                const float f1 = float(sum8(dot16(k4, d1))), f2 = float(sum8(dot16(k4, d2)));
                const float s1 = scale1[i][h], s2 = scale2[i][h];
                const float off = __fmaf_ru(slack[i][h], size, 0x1.0p-118f);
                lo[h] = __fsub_rd(__fmul_rd(scale, __fmaf_rd(s2, f2, __fmul_rd(s1, f1))), off);
                hi[h] = __fadd_ru(__fmul_ru(scale, __fmaf_ru(s2, f2, __fmul_ru(s1, f1))), off);
            }
            // Lane `sub` has the subsets sub and sub + 8.
            float up = 0.0f, down = 0.0f;
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                if (sub >> h & 1) up = __fadd_ru(up, hi[h]), down = __fadd_rd(down, lo[h]);
            }
            const float up8 = __fadd_ru(up, hi[3]), down8 = __fadd_rd(down, lo[3]);
            const float n0 = sums[i][sub], n8 = sums[i][sub + 8];
            const float above = largest8(fmaxf(__fmaf_ru(rest, n0, up), __fmaf_ru(rest, n8, up8)));
            const float below = largest8(fmaxf(__fmaf_rd(-rest, n0, down), __fmaf_rd(-rest, n8, down8)));
            if (sub == 0 && b < whole[i]) {
                const float s_hi = __fmaf_ru(above, 1.0f + 0x1.0p-21f, 0x1.0p-100f), s_lo = fmaxf(0.0f, __fmul_rd(below, 1.0f - 0x1.0p-21f));
                uint32_t half_lo = 0u, half_hi = 0xffffu;
                if (bounded && s_hi <= 1e30f && s_lo <= s_hi) half_lo = half_down(s_lo), half_hi = half_up(s_hi);
                bounds[(token + i) * blocks + b] = half_lo | half_hi << 16;
                const unsigned lanes = __activemask();
                const int bin_lo = bin_of(half_lo), bin_hi = bin_of(half_hi);
                const unsigned same_lo = __match_any_sync(lanes, bin_lo);
                if (lane == __ffs(same_lo) - 1) atomicAdd(&S.bins[i][0][bin_lo], __popc(same_lo));
                const unsigned same_hi = __match_any_sync(lanes, bin_hi);
                if (lane == __ffs(same_hi) - 1) atomicAdd(&S.bins[i][1][bin_hi], __popc(same_hi));
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        if (whole[i] == 0 || bad[i]) continue;
        for (int j = tid; j < 2 * BINS; j += THREADS) {
            const int n = (&S.bins[i][0][0])[j];
            if (n) atomicAdd(bins + (token + i) * (2 * BINS) + j, n);
        }
    }
}

// ---- 2. the choice ----

// One warp: the highest of the 32 * N bins with at least `need` entries in it and above. All bins together have as many.
template <int N>
__device__ __forceinline__ int cut(const int* bins, int need, int lane, int& above) {
    int count[N], mine = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) mine += count[j] = bins[32 * N - 1 - N * lane - j];
    int upto = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, upto, o);
        if (lane >= o) upto += y;
    }
    const int who = __ffs(__ballot_sync(0xffffffffu, upto >= need)) - 1;
    int before = upto - mine, j = 0;
    for (; j < N - 1 && before + count[j] < need; ++j) before += count[j];
    above = __shfl_sync(0xffffffffu, before, who);
    return __shfl_sync(0xffffffffu, 32 * N - 1 - N * lane - j, who);
}

// All threads: the `need`-th largest of n keys, and how many are larger.
struct Cut {
    uint32_t key;
    int above;
};
template <class Index>
__device__ __forceinline__ Cut nth_largest(const uint32_t* keys, Index n, int need, int* digits, Cut* shared) {
    Cut c = {0u, 0};
#pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        digits[threadIdx.x] = 0;
        __syncthreads();
        for (Index i = threadIdx.x; i < n; i += THREADS) {
            const uint32_t key = keys[i];
            if (((uint64_t(key) ^ c.key) >> (shift + 8)) == 0) atomicAdd(&digits[key >> shift & 255u], 1);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            int above;
            const int digit = cut<8>(digits, need - c.above, threadIdx.x, above);
            if (threadIdx.x == 0) *shared = {c.key | uint32_t(digit) << shift, c.above + above};
        }
        __syncthreads();
        c = *shared;
        __syncthreads();
    }
    return c;
}

// The sum over the threads before this one; `sums` has WARPS places.
__device__ __forceinline__ int sum_before(int v, int* sums) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sums[warp] = x;
    __syncthreads();
    x -= v;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        if (w < warp) x += sums[w];
    }
    __syncthreads();
    return x;
}

__global__ void __launch_bounds__(THREADS, 1)
    choose(const float* __restrict__ keys, const float* __restrict__ q, const int* __restrict__ visible, int blocks, int ratio, int k, int fill,
           uint32_t* __restrict__ bounds, int32_t* __restrict__ bins, Control* __restrict__ control, int32_t* __restrict__ certain_list,
           int32_t* __restrict__ maybe_list, uint32_t* __restrict__ maybe_score, int* __restrict__ idx) {
    __shared__ __align__(16) union {
        struct {
            float q[HEADS * DIM];
            int maybe[CANDIDATES], certain[CHOSEN];
        } a;
        struct {
            uint32_t chosen[CHOSEN], score[CANDIDATES], tied[CANDIDATES];
            int block[CANDIDATES], digits[256];
        } b;
    } S;
    __shared__ int s_cut_lo, s_cut_hi, s_reach, s_certain, s_maybe, s_from_certain, s_from_maybe, s_last, s_n, s_equal, s_part;
    __shared__ int s_sums[WARPS];
    __shared__ Cut s_cut;

    const int64_t token = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int listed = k + ratio - 1, seen = visible[token];
    int* out = idx + token * listed;
    if (seen <= listed) {  // everything it sees; `screen` left nothing for this token
        if (blockIdx.x == 0) {
            for (int j = tid; j < listed; j += THREADS) out[j] = j < seen ? j : -1;
        }
        return;
    }
    const int whole = min(seen / ratio, blocks), tail = seen % ratio;
    const int places = fill ? listed - tail : k, need = (places + ratio - 1) / ratio;  // the last in rank may give a part only
    const int part = places - (need - 1) * ratio;
    int32_t* my_bins = bins + token * (2 * BINS);
    uint32_t* my_bounds = bounds + token * blocks;

    // Which blocks may be chosen. All 16 blocks of threads find the same.
    if (warp < 2) {
        int above;
        const int bin = control[token].bad ? 0 : cut<32>(my_bins + warp * BINS, need, lane, above);
        if (lane == 0) (warp ? s_cut_hi : s_cut_lo) = bin;
    }
    if (tid == 0) s_reach = s_certain = s_maybe = 0;
    __syncthreads();
    const int cut_lo = s_cut_lo, cut_hi = s_cut_hi;
    const bool bad = control[token].bad;
    int reach = 0, sure = 0;
    for (int j = tid; j < BINS; j += THREADS) {
        if (j > cut_hi) sure += my_bins[j];
        if (j >= cut_lo) reach += my_bins[BINS + j];
    }
    if (reach - sure) atomicAdd(&s_reach, reach - sure);
    for (int j = tid; j < HEADS * DIM; j += THREADS) S.a.q[j] = q[token * (HEADS * DIM) + j];
    __syncthreads();
    const bool all = bad || s_reach > CANDIDATES;

    const int64_t each = (whole + int64_t(gridDim.x) - 1) / gridDim.x;
    const int64_t from = min(int64_t(blockIdx.x) * each, int64_t(whole)), to = min(from + each, int64_t(whole));
    if (all) {
        for (int64_t b = from + warp; b < to; b += WARPS) {
            const float score = exact_score(keys + b * DIM, S.a.q, lane);
            if (lane == 0) my_bounds[b] = __float_as_uint(score);
        }
    } else {
        for (int64_t b = from + tid; b < to; b += THREADS) {
            const uint32_t bound = my_bounds[b];
            if (bin_of(bound >> 16) < cut_lo) continue;
            if (bin_of(bound & 0xffffu) > cut_hi)
                S.a.certain[atomicAdd(&s_certain, 1)] = int(b);
            else
                S.a.maybe[atomicAdd(&s_maybe, 1)] = int(b);
        }
        __syncthreads();
        const int n_certain = s_certain, n_maybe = s_maybe;
        if (tid == 0) {
            s_from_certain = atomicAdd(&control[token].certain, n_certain);
            s_from_maybe = atomicAdd(&control[token].maybe, n_maybe);
        }
        __syncthreads();
        for (int i = tid; i < n_certain; i += THREADS) certain_list[token * CHOSEN + s_from_certain + i] = S.a.certain[i];
        for (int i = warp; i < n_maybe; i += WARPS) {
            const int b = S.a.maybe[i];
            const float score = exact_score(keys + int64_t(b) * DIM, S.a.q, lane);
            if (lane == 0) {
                const int64_t at = token * CANDIDATES + s_from_maybe + i;
                maybe_list[at] = b;
                maybe_score[at] = __float_as_uint(score);
            }
        }
    }

    // The last to arrive goes on alone, and leaves the scratch memory cleared.
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(&control[token].arrived, 1) == int(gridDim.x) - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid == 0) {
        s_certain = __ldcg(&control[token].certain);
        s_maybe = __ldcg(&control[token].maybe);
        control[token] = {0, 0, 0, 0};
        s_equal = s_n = 0;
        s_part = -1;
    }
    for (int j = tid; j < 2 * BINS; j += THREADS) my_bins[j] = 0;
    __syncthreads();

    // S.b.chosen: the `need` best blocks, ascending; s_part: the one of them that is last in rank.
    if (all) {
        const Cut c = nth_largest<int64_t>(my_bounds, whole, need, S.b.digits, &s_cut);
        const int64_t mine = (int64_t(whole) + THREADS - 1) / THREADS, lo = min(tid * mine, int64_t(whole)), hi = min(lo + mine, int64_t(whole));
        int more = 0, equal = 0;
        for (int64_t b = lo; b < hi; ++b) {
            const uint32_t s = my_bounds[b];
            more += s > c.key;
            equal += s == c.key;
        }
        const int take = need - c.above;
        int equals = sum_before(equal, s_sums), at = sum_before(more, s_sums) + min(equals, take);
        for (int64_t b = lo; b < hi; ++b) {
            const uint32_t s = my_bounds[b];
            if (s < c.key || (s == c.key && equals >= take)) continue;
            if (s == c.key && ++equals == take) s_part = int(b);
            S.b.chosen[at++] = uint32_t(b);
        }
    } else {
        const int n_certain = s_certain, n = s_maybe, wanted = need - n_certain;
        for (int i = tid; i < n; i += THREADS) {
            S.b.block[i] = __ldcg(maybe_list + token * CANDIDATES + i);
            S.b.score[i] = __ldcg(maybe_score + token * CANDIDATES + i);
        }
        for (int i = tid; i < n_certain; i += THREADS) S.b.chosen[i] = uint32_t(__ldcg(certain_list + token * CHOSEN + i));
        if (tid == 0) s_n = n_certain;
        __syncthreads();
        const Cut c = nth_largest<int>(S.b.score, n, wanted, S.b.digits, &s_cut);
        for (int i = tid; i < n; i += THREADS) {
            if (S.b.score[i] > c.key) S.b.chosen[atomicAdd(&s_n, 1)] = uint32_t(S.b.block[i]);
            if (S.b.score[i] == c.key) S.b.tied[atomicAdd(&s_equal, 1)] = ~uint32_t(S.b.block[i]);  // the lowest block is the largest key
        }
        __syncthreads();
        const int n_tied = s_equal;
        const Cut t = nth_largest<int>(S.b.tied, n_tied, wanted - c.above, S.b.digits, &s_cut);
        for (int i = tid; i < n_tied; i += THREADS) {
            if (S.b.tied[i] >= t.key) S.b.chosen[atomicAdd(&s_n, 1)] = ~S.b.tied[i];
        }
        if (tid == 0) s_part = int(~t.key);
        __syncthreads();

        int size = 512;
        while (size < need) size *= 2;
        for (int i = need + tid; i < size; i += THREADS) S.b.chosen[i] = 0xffffffffu;
        __syncthreads();
        for (int run = 2; run <= size; run *= 2) {  // a bitonic sort
            for (int j = run / 2; j > 0; j /= 2) {
                for (int p = tid; p < size / 2; p += THREADS) {
                    const int i0 = p / j * (2 * j) + (p & (j - 1)), i1 = i0 + j;
                    const uint32_t a = S.b.chosen[i0], b = S.b.chosen[i1];
                    if ((a > b) == ((i0 & run) == 0)) S.b.chosen[i0] = b, S.b.chosen[i1] = a;
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();

    const uint32_t last = uint32_t(s_part);
    for (int i = tid; i < need; i += THREADS) {
        const uint32_t b = S.b.chosen[i];
        const int64_t at = int64_t(i) * ratio - (b > last ? ratio - part : 0);
        for (int j = 0; j < (b == last ? part : ratio); ++j) out[at + j] = int(b) * ratio + j;
    }
    for (int j = tid; j < listed - places; j += THREADS) out[places + j] = j < tail ? seen - tail + j : -1;
}

// ---- calls ----

thread_local char message[256];

int fail(const char* what) {
    std::snprintf(message, sizeof message, "%s", what);
    return 1;
}
int queued(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return 0;
    std::snprintf(message, sizeof message, "%s: %s", what, cudaGetErrorString(e));
    return 1;
}
bool aligned(const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

}  // namespace

extern "C" {

const char* qsa_index_error() { return message; }

size_t qsa_index_plane_bytes(int capacity) { return codes_bytes(size_t(capacity)) + size_t(capacity) * sizeof(float2); }

int qsa_index_pack(const float* keys, int first, int count, int capacity, void* plane, cudaStream_t stream) {
    if (count == 0) return 0;
    if (first < 0 || count < 0 || int64_t(first) + count > capacity) return fail("the blocks are outside the plane");
    if (!aligned(keys) || !aligned(plane)) return fail("keys and plane must be aligned to 16 bytes");
    int8_t* codes = static_cast<int8_t*>(plane);
    pack_keys<<<(unsigned(count) + WARPS - 1) / WARPS, THREADS, 0, stream>>>(keys, first, count, codes,
                                                                             reinterpret_cast<float2*>(codes + codes_bytes(size_t(capacity))));
    return queued("pack_keys");
}

size_t qsa_index_scratch_bytes(int m, int blocks) { return layout(nullptr, size_t(m), size_t(blocks)).bytes; }

int qsa_index_clear(int m, int blocks, void* scratch, cudaStream_t stream) {
    const Scratch s = layout(scratch, size_t(m), size_t(blocks));
    cudaMemsetAsync(static_cast<uint8_t*>(scratch) + s.cleared, 0, s.cleared_bytes, stream);
    return queued("clear");
}

int qsa_index(const float* q, const float* keys, const void* plane, const int* visible, int m, int blocks, int capacity, int ratio, int k, int fill,
              int* idx, void* scratch, cudaStream_t stream) {
    if (m < 1 || m > 65535 || blocks < 1 || blocks > capacity) return fail("m must be 1 to 65,535 and blocks 1 to the plane's capacity");
    if (ratio < 1 || k < ratio || k % ratio || k > CHOSEN) return fail("k must be a multiple of ratio, up to 2,048");
    if ((int64_t(blocks) + 1) * ratio > INT32_MAX) return fail("positions must fit an int");
    if (!aligned(q) || !aligned(keys) || !aligned(plane) || !aligned(scratch)) return fail("q, keys, plane and scratch must be aligned to 16 bytes");
    const Scratch s = layout(scratch, size_t(m), size_t(blocks));
    const int8_t* codes = static_cast<const int8_t*>(plane);
    const float2* norms = reinterpret_cast<const float2*>(codes + codes_bytes(size_t(capacity)));
    int device = 0, processors = 0;
    cudaGetDevice(&device);
    if (cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return fail("the number of processors is unknown");
    const int share = WARPS * 4, wide = min((blocks - 1) / share + 1, 3 * processors), listed = k + ratio - 1;
    if (m / 2)
        screen<2><<<dim3(wide, m / 2), THREADS, 0, stream>>>(codes, norms, q, visible, 0, blocks, ratio, listed, s.bounds, s.bins, s.control);
    if (m % 2)
        screen<1><<<dim3(wide, 1), THREADS, 0, stream>>>(codes, norms, q, visible, m - 1, blocks, ratio, listed, s.bounds, s.bins, s.control);
    choose<<<dim3(PARTS, m), THREADS, 0, stream>>>(keys, q, visible, blocks, ratio, k, fill, s.bounds, s.bins, s.control, s.certain, s.maybe, s.score, idx);
    return queued("index");
}
}
