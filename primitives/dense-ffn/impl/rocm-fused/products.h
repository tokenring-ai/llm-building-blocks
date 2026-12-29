// Matrix products for kernels that do more than multiply: rows in float32 for a few tokens, tiles on the matrix instructions (WMMA) for
// more. Several matrices with the same columns go side by side in one launch. Weights are read as they lie in the checkpoint.
//
//   Q8_0, Q4_K   an activation is a 24-bit integer relative to the largest of its 32 columns, as two digits of 12 bits; the products of 32
//                columns with codes add up in float32 without rounding, then come the scales
//   NVFP4        an activation is the sum of two float16 relative to the largest of its 128 columns; a weight, scale included, is one
//   bfloat16     the same by 64 columns, and the weights by 64 columns of a row; or, for rounded activations, bfloat16 as they are
//
// An activation far larger than the others of its group would take their digits, which shows where it meets only zeros. Such numbers are taken
// out of the group, and the tiles add their products in float32.
//
// The tiles are those of quantized-matmul, float-quant-matmul and dense-matmul, rocm-wmma. The block layouts are ggml's (MIT, see LICENSE).
#pragma once
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#define UNROLL _Pragma("unroll")

namespace {

enum { Q8_0 = 8, Q4_K = 12, BF16 = 30, NVFP4 = 100 };

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Short16 = short __attribute__((__vector_size__(16 * sizeof(short))));
using UShort2 = unsigned short __attribute__((ext_vector_type(2)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }

constexpr int THREADS = 256, WAVES = THREADS / 32;  // of a block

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
template <class T, class F>
__device__ __forceinline__ T over_lanes(T x, F op) {
    x = op(x, across<1>(x)), x = op(x, across<2>(x)), x = op(x, across<4>(x)), x = op(x, across<8>(x));
    return op(x, across<16>(x));
}
__device__ __forceinline__ float wave_sum(float x) {
    return over_lanes(x, [](float a, float b) { return a + b; });
}
__device__ __forceinline__ float wave_max(float x) {
    return over_lanes(x, [](float a, float b) { return fmaxf(a, b); });
}

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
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

// The sum over a block, for all of its threads.
template <int W = WAVES>
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[W];
    v = wave_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    barrier();
    v = 0.f;
    UNROLL for (int i = 0; i < W; ++i) v += part[i];
    barrier();
    return v;
}

// ---- Numbers ----

template <int N, int ALIGNED>
struct Words {
    uint32_t w[N];
} __attribute__((packed, aligned(ALIGNED)));

// 4 N bytes at p, those from `valid` on as zero and not read. WHOLE: all are there.
template <int N, bool WHOLE, int ALIGNED>
__device__ __forceinline__ void load_words(const uint8_t* p, int valid, uint32_t* to) {
    if (WHOLE || valid >= 4 * N) {
        const Words<N, ALIGNED> v = *reinterpret_cast<const Words<N, ALIGNED>*>(p);
        UNROLL for (int i = 0; i < N; ++i) to[i] = v.w[i];
        return;
    }
    UNROLL for (int i = 0; i < N; ++i) to[i] = 0;
    UNROLL for (int i = 0; i < 4 * N; ++i)
        if (i < valid) to[i / 4] |= uint32_t(p[i]) << 8 * (i % 4);
}

__device__ __forceinline__ float half_at(uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); }
__device__ __forceinline__ uint32_t two(_Float16 a, _Float16 b) { return __builtin_bit_cast(uint32_t, Half2{a, b}); }

// v rounded to bfloat16, halves to even, as the upper half of a float32
__device__ __forceinline__ uint32_t bf16_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    return v == v ? (u + 0x7fffu + (u >> 16 & 1u)) & 0xffff0000u : 0x7fc00000u;
}
__device__ __forceinline__ float to_bf16(float v) { return __uint_as_float(bf16_bits(v)); }

// Scale and minimum of sub-block i of a Q4_K block, from its first 16 bytes.
__device__ __forceinline__ void q4k_scale(const uint32_t* head, int i, float& scale, float& minus) {
    const int sh = (i & 3) * 8;
    const uint32_t a = head[1] >> sh, b = head[2] >> sh, c = head[3] >> sh;
    const uint32_t s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint32_t m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    scale = half_at(head[0]) * float(s);
    minus = half_at(head[0] >> 16) * float(m);
}

// An FP8 scale, never negative: its bits moved to where a float16 has the same are the number divided by 256.
__device__ __forceinline__ _Float16 e4m3(uint32_t code) { return __builtin_bit_cast(_Float16, uint16_t((code & 0x7f) << 7)) * _Float16(256.f); }
// FP4: of the lower halves of four bytes the upper bytes of the numbers as float16; the lower ones are zero.
__device__ __forceinline__ uint32_t e2m1_upper(uint32_t v) {
    return __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, v & 0x07070707u) | (v & 0x08080808u) << 4;
}
__device__ __forceinline__ Half2 upper_even(uint32_t u) { return __builtin_bit_cast(Half2, (u & 0x00ff00ffu) << 8); }
__device__ __forceinline__ Half2 upper_odd(uint32_t u) { return __builtin_bit_cast(Half2, u & 0xff00ff00u); }

// ---- Matrices ----

struct Matrix {
    const uint8_t *W, *scale8;  // scale8: NVFP4
    int rows;
};
// Matrices of k columns each. A token's outputs lie one behind the other: those of matrix i from base[i] on, `all` of them.
struct Stack {
    Matrix of[3];
    int base[3], count, k, all;
};
inline Stack stack(int k, const Matrix* of, int count) {
    Stack s = {};
    s.count = count, s.k = k;
    for (int i = 0; i < count; ++i) s.of[i] = of[i], s.base[i] = s.all, s.all += of[i].rows;
    return s;
}

template <int F>
__host__ __device__ constexpr size_t row_bytes(int k) {
    return F == Q8_0 ? size_t(k) / 32 * 34 : F == Q4_K ? size_t(k) / 256 * 144 : F == NVFP4 ? size_t(k) / 2 : size_t(k) * 2;
}

struct Row {
    const uint8_t *w, *scale8;
};
template <int F>
__device__ __forceinline__ Row row_of(const Matrix& m, int k, int r) {
    return {m.W + size_t(r) * row_bytes<F>(k), F == NVFP4 ? m.scale8 + size_t(r) * (k / 16) : nullptr};
}

// ---- Rows, in float32 ----

// Q8_0, Q4_K, NVFP4, one token: the activations go through shared memory.
constexpr int STAGED = 8192;                                              // of them at a time
template <int F>
constexpr int BLOCK_COLUMNS = F == Q4_K ? 256 : 32;  // rows of a multiple need no care at their end

// `columns` activations of x [k] from column c0 on, times `weight`, to the LDS, zeros behind them. Adds their squares (without the weight) to
// `squares`. For a block of T threads.
template <int T = THREADS>
__device__ __forceinline__ void stage(const float* x, const float* weight, int k, int c0, int columns, float4* xs, float& squares) {
    const int fours = up(columns, 32) * 8;
    for (int i = threadIdx.x; i < fours; i += T) {
        float v[4], w[4];
        const int c = c0 + 4 * i;
        if (c + 4 <= k) {
            const Words<4, 4> a = *reinterpret_cast<const Words<4, 4>*>(x + c);
            UNROLL for (int e = 0; e < 4; ++e) v[e] = __uint_as_float(a.w[e]), w[e] = 1.f;
            if (weight) {
                const Words<4, 4> b = *reinterpret_cast<const Words<4, 4>*>(weight + c);
                UNROLL for (int e = 0; e < 4; ++e) w[e] = __uint_as_float(b.w[e]);
            }
        } else {
            UNROLL for (int e = 0; e < 4; ++e) v[e] = c + e < k ? x[c + e] : 0.f, w[e] = weight && c + e < k ? weight[c + e] : 1.f;
        }
        if (weight)
            UNROLL for (int e = 0; e < 4; ++e) squares = fmaf(v[e], v[e], squares), v[e] *= w[e];
        xs[i] = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// sum += the products of a wave's R rows with the `columns` staged from column c0 on, a part in each lane. WHOLE: k is a multiple of BLOCK_COLUMNS.
template <int F, int R, bool WHOLE>
__device__ __forceinline__ void multiply_rows(const Row (&row)[R], int k, int c0, int columns, int turn, const float4* xs, float (&sum)[R]) {
    constexpr int STEP = 1024;  // columns that a wave multiplies at a time
    const int lane = threadIdx.x & 31, piece = lane & 7, steps = up(columns, STEP);
    for (int i = 0; i < steps; ++i) {
        // Rows of NVFP4 are often a power of two apart: waves that read the same columns would all wait for one memory channel. The others'
        // rows are not, and are faster in order.
        const int j0 = (F == NVFP4 ? (i + turn) % steps : i) * STEP;
        // Which columns these are: 32 from `at` on, or in Q4_K 16 from `at` and 16 from at + 32.
        const int wanted = j0 + (F == Q4_K ? lane / 8 * 256 + piece / 2 * 64 + piece % 2 * 16 : 32 * lane);
        const bool there = wanted < columns;
        const int at = there ? wanted : 0, c = c0 + at;
        constexpr int CODES = F == Q8_0 ? 8 : 4;
        uint32_t q[R][CODES], head[R][4];
        UNROLL for (int r = 0; r < R; ++r) {
            if constexpr (F == Q8_0) {
                const uint8_t* block = row[r].w + size_t(c / 32) * 34;
                head[r][0] = *reinterpret_cast<const uint16_t*>(block);
                load_words<8, true, 2>(block + 2, 32, q[r]);
            } else if constexpr (F == Q4_K) {
                const uint8_t* block = row[r].w + size_t(c / 256) * 144;
                load_words<4, true, 2>(block, 16, head[r]);
                load_words<4, true, 2>(block + 16 + 16 * piece, 16, q[r]);
            } else {
                load_words<4, WHOLE, 4>(row[r].w + c / 2, (k - c) / 2, q[r]);
                const uint8_t* s = row[r].scale8 + c / 16;
                head[r][0] = s[0] | (WHOLE || k - c > 16 ? uint32_t(s[1]) << 8 : 0);
            }
        }
        float4 v[8];
        UNROLL for (int e = 0; e < 8; ++e) v[e] = xs[at / 4 + (F == Q4_K ? e % 4 + e / 4 * 8 : e)];
        UNROLL for (int r = 0; r < R; ++r) {
            UNROLL for (uint32_t& w : q[r]) loaded(w);
            UNROLL for (int e = 0; e < (F == Q4_K ? 4 : 1); ++e) loaded(head[r][e]);
            float part = 0.f;
            if constexpr (F == Q8_0) {
                UNROLL for (int e = 0; e < 8; ++e) {
                    const uint32_t w = q[r][e];
                    part = fmaf(float(int8_t(w)), v[e].x, part), part = fmaf(float(int8_t(w >> 8)), v[e].y, part);
                    part = fmaf(float(int8_t(w >> 16)), v[e].z, part), part = fmaf(float(int8_t(w >> 24)), v[e].w, part);
                }
                part *= half_at(head[r][0]);
            } else {
                UNROLL for (int h = 0; h < 2; ++h) {
                    float scale, minus = 0.f, w[4][4], group = 0.f, total = 0.f;
                    if constexpr (F == Q4_K) {
                        q4k_scale(head[r], (piece & 6) + h, scale, minus);
                        UNROLL for (int i = 0; i < 16; ++i) w[i / 4][i % 4] = float(q[r][i / 4] >> (i % 4 * 8 + 4 * h) & 15);
                    } else {
                        scale = float(e4m3(head[r][0] >> 8 * h & 255));  // columns that are not there have a zero scale
                        UNROLL for (int i = 0; i < 2; ++i) {
                            const uint32_t even = e2m1_upper(q[r][2 * h + i]), odd = e2m1_upper(q[r][2 * h + i] >> 4);
                            const Half2 c04 = upper_even(even), c26 = upper_odd(even), c15 = upper_even(odd), c37 = upper_odd(odd);
                            float *a = w[2 * i], *b = w[2 * i + 1];
                            a[0] = float(c04.x), a[1] = float(c15.x), a[2] = float(c26.x), a[3] = float(c37.x);
                            b[0] = float(c04.y), b[1] = float(c15.y), b[2] = float(c26.y), b[3] = float(c37.y);
                        }
                    }
                    UNROLL for (int e = 0; e < 4; ++e) {
                        const float4& u = v[4 * h + e];
                        group = fmaf(w[e][3], u.w, fmaf(w[e][2], u.z, fmaf(w[e][1], u.y, fmaf(w[e][0], u.x, group))));
                        if (F == Q4_K) total += u.x + u.y + (u.z + u.w);
                    }
                    if (F == Q4_K) part = fmaf(total, -minus, part);
                    part = fmaf(group, scale, part);
                }
            }
            if (there) sum[r] += part;
        }
    }
}

// Bfloat16 for a few tokens: the activations are read by every wave itself, without the LDS, so that no wave waits for another. A wave has R
// rows; `share` waves (1, 2, 4 or 8) have a part of the columns each of the same rows, so that a small matrix fills the GPU too. WHOLE: k is a
// multiple of 8.
template <bool WHOLE>
__device__ __forceinline__ void eight(const float* from, int c, int k, float (&v)[8]) {
    if (WHOLE || c + 8 <= k) {
        const Words<8, 4> all = *reinterpret_cast<const Words<8, 4>*>(from + c);
        UNROLL for (int i = 0; i < 8; ++i) v[i] = __uint_as_float(all.w[i]);
    } else {
        UNROLL for (int i = 0; i < 8; ++i) v[i] = c + i < k ? from[c + i] : 0.f;
    }
}
template <int R, int M, bool NORM, bool ROUNDED, bool WHOLE>
__device__ __forceinline__ void multiply_direct(const Row (&row)[R], int k, const float* x, const float* weight, int m, int t0, int part, int share, int turn,
                                                float (&sum)[R][M], float* squares) {
    const int lane = threadIdx.x & 31, steps = up(k, 256), first = steps * part / share, count = steps * (part + 1) / share - first;
    for (int i = 0; i < count; ++i) {
        // Rows are often a power of two apart: waves that read the same columns would all wait for one memory channel.
        const int c = (first + (turn + i) % count) * 256 + lane * 8;
        if (c >= k) continue;
        uint32_t w[R][4];
        float v[M][8], by[8];
        UNROLL for (int r = 0; r < R; ++r) load_words<4, WHOLE, 2>(row[r].w + size_t(c) * 2, (k - c) * 2, w[r]);
        UNROLL for (int t = 0; t < M; ++t) eight<WHOLE>(x + size_t(min(t0 + t, m - 1)) * k, c, k, v[t]);
        if (NORM) eight<WHOLE>(weight, c, k, by);
        UNROLL for (auto& r : w)
            UNROLL for (uint32_t& u : r) loaded(u);
        UNROLL for (int t = 0; t < M; ++t)
            UNROLL for (int i = 0; i < 8; ++i) {
                float a = v[t][i];
                loaded(a);
                if (NORM) squares[t] = fmaf(a, a, squares[t]), a *= by[i];
                if (ROUNDED) a = to_bf16(a);
                UNROLL for (int r = 0; r < R; ++r) sum[r][t] = fmaf(__uint_as_float(i % 2 ? w[r][i / 2] & 0xffff0000u : w[r][i / 2] << 16), a, sum[r][t]);
            }
    }
}
// Waves for a row
inline int waves_for(int rows, int k) { return k < 1024 ? 1 : k < 2048 ? 2 : k < 4096 || rows >= 2048 ? 4 : 8; }

// ---- Activations for the tiles ----

// Of 16 tokens and SEG columns. Q8_0, Q4_K: [digit][half][token][16 columns], float16, the middle two of each four columns swapped, as they
// come out of a word of W by masking; 16 scales, then 16 sums over the columns. NVFP4: [16 columns of][part][token][16 columns], float16, and 16
// scales. Bfloat16: [part][token][column], float16 or, rounded, bfloat16; and 16 powers of two (int). Scales and sums: the even tokens' first.
//
// What was taken out, not for rounded activations: `taken` [32 columns of][token], a bit for each column, and `large` [column][token], of which only
// what was taken out is written. Even tokens first here too. Of bfloat16 the even columns are the first 32. Where something was taken out the scale
// is negative, and the power of two TAKEN too large.
struct Input {
    uint8_t* number;
    float *scale, *total, *large;
    uint32_t* taken;
};
constexpr int TAKEN = 1 << 16;
template <int F>
constexpr int SEG = F == NVFP4 ? 128 : F == BF16 ? 64 : 32;
template <int F, bool ROUNDED>
constexpr int SEG_BYTES = 16 * SEG<F> * (ROUNDED ? 2 : 4);
template <int F>
constexpr int SEG_SCALES = F == Q8_0 || F == Q4_K ? 32 : 16;

template <int F, bool ROUNDED>
size_t input_bytes(int k, int m) {
    return size_t(up(m, 16)) * up(k, SEG<F>) * (SEG_BYTES<F, ROUNDED> + SEG_SCALES<F> * 4 + (ROUNDED ? 0 : 16 * SEG<F> * 4 + SEG<F> * 2));
}
template <int F, bool ROUNDED>
Input carve(uint8_t* p, int k, int m) {
    const size_t segments = size_t(up(m, 16)) * up(k, SEG<F>);
    float* scale = reinterpret_cast<float*>(p + segments * SEG_BYTES<F, ROUNDED>);
    float* large = scale + segments * SEG_SCALES<F>;
    return {p, scale, scale + segments * 16, large, reinterpret_cast<uint32_t*>(large + segments * 16 * SEG<F>)};
}

template <int F>
constexpr int EACH = F == BF16 ? 2 : 1;  // columns of a thread
template <int F>
constexpr int SPREAD = THREADS * EACH<F>;  // of a block

// The power of two that brings numbers up to `peak` (its bits, as a float32) below 2^15, and at least to 2^14 unless they are smaller than
// 2^-113.
__device__ __forceinline__ int lift(uint32_t peak) { return min(14 + 127 - int(peak >> 23), 127); }

// v = high + low / 2^11
struct Pair {
    _Float16 high, low;
};
__device__ __forceinline__ Pair halves(float v) {
    const _Float16 high = _Float16(v);
    return {high, _Float16((v - float(high)) * 2048.f)};
}

// The LDS has 32 banks of 4 bytes. With the halves of these tokens' 32 bytes swapped, the 16 rows of an operand are spread over all of them
// (NVFP4).
__device__ __forceinline__ int flip(int token) { return token >> 2 & 1; }

// The bits of the lanes for which `yes` holds
__device__ __forceinline__ uint32_t lanes(bool yes) { return __builtin_amdgcn_ballot_w32(yes); }

template <int N>
__device__ __forceinline__ float largest(const float (&v)[N]) {
    float most = fabsf(v[0]);
    UNROLL for (int i = 1; i < N; ++i) most = fmaxf(most, fabsf(v[i]));
    return wave_max(most);
}
// The huge ones of a wave's N * 32 numbers. While the largest is more than TIMES times as large as more than half of those that are not 0, it is
// taken out with what is close to it, and after that THEN times is enough. But not if there are many like it, for where most numbers are almost
// nothing, that makes no outliers of the others: for x no more than 4 of 32 numbers, 8 of 64, may be at or above a 32nd of the largest. DOWN: see
// take_together.
template <int TIMES, int THEN, int N, bool DOWN>
struct Huge {
    float (&v)[N];
    float& peak;
    size_t at;
    int place;
    bool there;  // the numbers are to be written
    const Input& out;
    int half = 0;
    uint32_t taken[N] = {};
    bool any = false;

    __device__ __forceinline__ Huge(float (&v)[N], float& peak, size_t at, int place, bool there, const Input& out) : v(v), peak(peak), at(at), place(place), there(there), out(out) {
        UNROLL for (int i = 0; i < N; ++i) half += __builtin_popcount(lanes(v[i] != 0.f));
        half /= 2;
    }
    __device__ __forceinline__ bool more() const {
        const float below = peak * (any ? 1.f / THEN : 1.f / TIMES);
        int small = 0, others = 0;
        UNROLL for (int i = 0; i < N; ++i) small += __builtin_popcount(lanes(v[i] != 0.f && fabsf(v[i]) < below)), others += __builtin_popcount(lanes(fabsf(v[i]) >= peak * (1.f / 32)));
        return small > half && (DOWN || others <= (N == 1 ? 4 : 8)) && peak <= 3.4e38f;
    }
    __device__ __forceinline__ void take() {
        const int lane = threadIdx.x & 31;
        UNROLL for (int i = 0; i < N; ++i) {
            const bool large = fabsf(v[i]) >= peak * 0.125f;
            taken[i] |= lanes(large);
            if (large && there) out.large[(at * (N * 32) + i * 32 + lane) * 16 + place] = v[i];
            if (large) v[i] = 0.f;
        }
        peak = largest(v);
        any = true;
    }
    // Returns whether there was any
    __device__ __forceinline__ bool done() const {
        const int lane = threadIdx.x & 31;
        if (there && lane < N)
            UNROLL for (int i = 0; i < N; ++i)
                if (lane == i) out.taken[(at * N + i) * 16 + place] = taken[i];
        return any;
    }
};

// Before `down` a number is taken out only if no more than 4 of the 8 times 32 columns around it have one at or above a 32nd of it: in a token whose gates
// are nearly all below zero 32 columns have one or two ordinary numbers beside almost nothing, but so have their neighbours. The block's waves go on
// together, as long as one of them took something out.
template <int TIMES, int THEN, int N>
__device__ __forceinline__ void take_together(Huge<TIMES, THEN, N, true>& huge) {
    constexpr int AROUND = 8 / N;  // waves
    __shared__ float tops[WAVES];
    __shared__ uint32_t beside[WAVES][AROUND], on[WAVES];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, first = wave / AROUND * AROUND;
    bool want = huge.more(), went = want;
    for (;;) {
        if (lane == 0) tops[wave] = want ? huge.peak : INFINITY, on[wave] = went;
        barrier();
        uint32_t any = 0;
        UNROLL for (uint32_t w : on) any |= w;
        if (!any) return;
        UNROLL for (int i = 0; i < AROUND; ++i) {
            uint32_t such = 0;
            UNROLL for (int n = 0; n < N; ++n) such |= lanes(fabsf(huge.v[n]) >= tops[first + i] * (1.f / 32));
            if (lane == 0) beside[first + i][wave - first] = N == 1 ? such != 0 : ((such & 0xffff) != 0) + (such >> 16 != 0);
        }
        barrier();
        uint32_t groups = 0;
        UNROLL for (uint32_t w : beside[wave]) groups += w;
        went = want && groups <= 4;
        if (went) huge.take(), want = huge.more();
    }
}

// Writes a block's SPREAD columns of token t: this thread has the EACH columns from j on, zeros from column k on.
// TIMES: of integers, see Huge; with 16 for x ordinary ones were taken out too, and a batch of Q4_K took up to 1.6 times as long. Two float16 hold all digits of a number down to 2^-27 of the largest.
template <int F, bool ROUNDED, int TIMES>
__device__ __forceinline__ void split(float (&v)[EACH<F>], int j, int t, int k, const Input& out) {
    const int lane = threadIdx.x & 31, token = t % 16, seg = j / SEG<F>, place = token % 2 * 8 + token / 2;
    const size_t at = size_t(t / 16) * up(k, SEG<F>) + seg;
    uint8_t* number = out.number + at * SEG_BYTES<F, ROUNDED>;
    float* scale = out.scale + at * 16;
    if constexpr (F == BF16 && ROUNDED) {
        if (j < up(k, SEG<F>) * SEG<F>) reinterpret_cast<uint32_t*>(number)[token * (SEG<F> / 2) + lane] = bf16_bits(v[0]) >> 16 | bf16_bits(v[1]);
    } else if constexpr (F == BF16) {
        const uint32_t mine = max(__float_as_uint(fabsf(v[0])), __float_as_uint(fabsf(v[1])));
        const uint32_t bits = over_lanes(mine, [](uint32_t a, uint32_t b) { return max(a, b); });  // of a NaN too
        const bool there = j < up(k, SEG<F>) * SEG<F>;  // whole waves
        float peak = __uint_as_float(bits);
        Huge<1 << 20, 1 << 20, 2, (TIMES > 32)> huge(v, peak, at, place, there, out);
        if constexpr (TIMES > 32) {
            take_together(huge);
        } else {
            while (huge.more()) huge.take();
        }
        if (!there) return;
        const bool large = huge.done();
        const int by = lift(__float_as_uint(peak));
        const Pair a = halves(__builtin_ldexpf(v[0], by)), b = halves(__builtin_ldexpf(v[1], by));
        uint32_t* to = reinterpret_cast<uint32_t*>(number) + token * (SEG<F> / 2) + lane;
        to[0] = two(a.high, b.high), to[16 * SEG<F> / 2] = two(a.low, b.low);
        if (lane == 0) reinterpret_cast<int*>(scale)[place] = large ? by + TAKEN : by;
    } else if constexpr (F == NVFP4) {
        __shared__ float most[WAVES];
        __shared__ uint32_t of[WAVES];
        const float* s = most + (threadIdx.x >> 7) * 4;
        // Over the four waves of a segment, for all their threads
        const auto four = [&](float mine, auto join) {
            if (lane == 0) most[threadIdx.x >> 5] = mine;
            barrier();
            mine = join(join(s[0], s[1]), join(s[2], s[3]));
            barrier();
            return mine;
        };
        const auto larger = [](float a, float b) { return fmaxf(a, b); };
        const auto plus = [](float a, float b) { return a + b; };
        const bool there = seg < up(k, SEG<F>);  // whole waves
        float top = four(wave_max(fabsf(v[0])), larger);
        // Huge for a segment
        const auto small = [&] { return float(__builtin_popcount(lanes(v[0] != 0.f && top <= 3.4e38f && fabsf(v[0]) < top * 0x1p-20f))); };
        uint32_t taken = 0;
        bool large = false;
        float count = four(small(), plus);
        // the block's two segments go on together
        const auto either = [&](bool yes) {
            if (lane == 0) of[threadIdx.x >> 5] = yes;
            barrier();
            uint32_t all = 0;
            UNROLL for (uint32_t w : of) all |= w;
            barrier();
            return all != 0;
        };
        if (either(count > 0.f)) {
            const float half = four(float(__builtin_popcount(lanes(v[0] != 0.f))), plus) / 2;
            // Are there no more like the largest than Huge and take_together allow?
            const auto few = [&] {
                if constexpr (TIMES > 32) {
                    if (lane == 0) most[threadIdx.x >> 5] = top;
                    barrier();
                    const uint32_t such = (lanes(fabsf(v[0]) >= most[0] * (1.f / 32)) != 0) | (lanes(fabsf(v[0]) >= most[4] * (1.f / 32)) != 0) << 1;
                    if (lane == 0) of[threadIdx.x >> 5] = such;
                    barrier();
                    uint32_t groups = 0;
                    UNROLL for (uint32_t w : of) groups += w >> (threadIdx.x >> 7) & 1;
                    barrier();
                    return groups <= 4;
                } else {
                    return four(float(__builtin_popcount(lanes(fabsf(v[0]) >= top * (1.f / 32)))), plus) <= 8.f;
                }
            };
            bool more = few() && count > half;  // `few` has barriers
            while (either(more)) {
                const bool mine = more && fabsf(v[0]) >= top * 0.125f;
                large |= more;
                taken |= lanes(mine);
                if (mine && there) out.large[(at * SEG<F> + j % SEG<F>) * 16 + place] = v[0];
                if (mine) v[0] = 0.f;
                top = four(wave_max(fabsf(v[0])), larger);
                count = four(small(), plus);
                more = few() && count > half;
            }
        }
        if (there && lane == 0) out.taken[(at * 4 + j % SEG<F> / 32) * 16 + place] = taken;
        // in two steps, for neither power of two need be a float32
        const int e = top > 0.f && top <= 3.4e38f ? 14 - ilogbf(top) : 0;
        const float whole = scalbnf(v[0], e);
        const float a = fabsf(whole) < 0x1p-14f ? 0.f : float(_Float16(whole)), b = (whole - a) * 2048.f;
        if (!there) return;
        // The columns of each eight in the order in which the codes come out of a word: 0 4 2 6 1 5 3 7
        const int c = j % SEG<F>, u = c % 16, to = ((u & 8) | (u & 1) << 2 | (u & 2) | (u >> 2 & 1)) ^ flip(token) * 8;
        _Float16* part = reinterpret_cast<_Float16*>(number) + (c / 16 * 32 + token) * 16 + to;
        part[0] = _Float16(a), part[256] = _Float16(b);
        if (c == 0) scale[place] = scalbnf(large ? -1.f : 1.f, -e);
    } else {
        // v = X * scale, X a 24-bit integer and scale a power of two, the largest |X| at least 2^22; X = d0 * 4096 + d1, both within
        // -2048 .. 2048
        const bool finite = !lanes(!isfinite(v[0]));
        float peak = wave_max(fabsf(v[0]));
        Huge<TIMES, 16, 1, (TIMES > 32)> huge(v, peak, at, place, j < k, out);
        if constexpr (TIMES > 32) {
            take_together(huge);
        } else {
            while (huge.more()) huge.take();
        }
        const bool large = huge.done();
        const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
        const int X = min((1 << 23) - 1, int(rintf(scalbnf(v[0], e)))), low = ((X + 2048) & 4095) - 2048;
        const float by = finite ? scalbnf(1.f, -e) : NAN;
        // Up to 29 bits: the float32 sum of the 32 may round, by less than the products' own scaling does.
        const float sum = wave_sum(float(X));
        if (j >= k) return;  // whole waves
        const int p = lane & 3, column = (lane & 12) + (p == 1 ? 2 : p == 2 ? 1 : p);
        _Float16* digit = reinterpret_cast<_Float16*>(number) + ((lane >> 4) * 16 + token) * 16 + column;
        digit[0] = _Float16(float((X - low) >> 12)), digit[512] = _Float16(float(low));
        if (lane == 0) scale[place] = large ? -by : by, out.total[at * 16 + place] = by * sum;
    }
}

// Sums over a token's activations, one for every SPREAD columns: [m][up(h, SPREAD)]. Or null.
struct RowSums {
    float *squares, *gate;
};
// The whole sum, for all lanes of a wave.
__device__ __forceinline__ float row_sum(const float* sums, int t, int parts) {
    float v = 0.f;
    for (int i = threadIdx.x & 31; i < parts; i += 32) v += sums[size_t(t) * parts + i];
    return wave_sum(v);
}

// x times `weight` (or null), split. Grid (up(h, SPREAD), m). The norm's division waits until after the products, which are linear: so nobody
// waits for the sum over a row.
template <int F, bool ROUNDED>
__global__ void __launch_bounds__(THREADS) split_x(const float* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ gate, int h,
                                                   Input out, RowSums sums) {
    const int t = blockIdx.y, j = (blockIdx.x * THREADS + threadIdx.x) * EACH<F>;
    float v[EACH<F>], squares = 0.f, dot = 0.f;
    UNROLL for (int i = 0; i < EACH<F>; ++i) {
        v[i] = j + i < h ? x[size_t(t) * h + j + i] : 0.f;
        if (weight && j + i < h) squares = fmaf(v[i], v[i], squares), v[i] *= weight[j + i];
        if (gate && j + i < h) dot = fmaf(v[i], gate[j + i], dot);
    }
    split<F, ROUNDED, 32>(v, j, t, h, out);
    const size_t at = size_t(t) * gridDim.x + blockIdx.x;
    if (sums.squares) {
        const float s = block_sum(squares);
        if (threadIdx.x == 0) sums.squares[at] = s;
    }
    if (gate) {
        const float s = block_sum(dot);
        if (threadIdx.x == 0) sums.gate[at] = s;
    }
}

// ---- Tiles ----

constexpr int TILE_WAVES = 8, TILE_THREADS = TILE_WAVES * 32, TILE_ROWS = TILE_WAVES * 16;  // a wave has 16

// The grid of a launch: tiles, blocks of tokens, splits of the columns. Which neighbours start together was measured.
template <int F>
constexpr bool ROWS_FIRST = F == Q8_0 || F == Q4_K;
template <int F>
dim3 tile_grid(int tiles, int tokens, int splits) { return ROWS_FIRST<F> ? dim3(tiles, tokens, splits) : dim3(tokens, tiles, splits); }
struct Place {
    int tile, tokens, split;
};
template <int F>
__device__ __forceinline__ Place place() {
    if (ROWS_FIRST<F>) return {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z)};
    return {int(blockIdx.y), int(blockIdx.x), int(blockIdx.z)};
}

// The tiles of all matrices one behind the other: number i -> its matrix and first row.
inline int stack_tiles(const Stack& s) {
    int tiles = 0;
    for (int i = 0; i < s.count; ++i) tiles += up(s.of[i].rows, TILE_ROWS);
    return tiles;
}
struct Tile {
    Matrix of;
    int base, r0;
};
// Chosen without an index into the stack: with one, the compiler keeps much of it in registers for the whole kernel.
__device__ __forceinline__ Tile tile_at(const Stack& s, int i) {
    Tile t = {s.of[0], s.base[0], i * TILE_ROWS};
    UNROLL for (int w = 1; w < 3; ++w) {
        i -= up(s.of[w - 1].rows, TILE_ROWS);
        if (w < s.count && i >= 0) t = {s.of[w], s.base[w], i * TILE_ROWS};
    }
    return t;
}

// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 wmma(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ Float8 wmma(Short16 a, Short16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }

// What a tile has to do, the same for all.
struct Work {
    int m, splits;
    float* sums;  // [splits][m][all]
};
// A lane's outputs: row r of a matrix, and every second of 16 G tokens.
template <int G>
__device__ __forceinline__ void put(int all, const Work& p, const Tile& tile, int row, int split, int g0, int odd, const Float8 (&sum)[G]) {
    if (row >= tile.of.rows) return;
    float* out = p.sums + size_t(split) * p.m * all + tile.base + row;
    UNROLL for (int g = 0; g < G; ++g)
        UNROLL for (int e = 0; e < 8; ++e) {
            const int t = (g0 + g) * 16 + 2 * e + odd;
            if (t < p.m) out[size_t(t) * all] = sum[g][e];
        }
}

// Weight c of a row, in float32
template <int F>
__device__ __forceinline__ float weight_at(const Row& row, int c) {
    if constexpr (F == Q8_0) {
        const uint8_t* block = row.w + size_t(c / 32) * 34;
        return half_at(*reinterpret_cast<const uint16_t*>(block)) * float(int8_t(block[2 + c % 32]));
    } else if constexpr (F == Q4_K) {
        const uint8_t* block = row.w + size_t(c / 256) * 144;
        uint32_t head[4];
        load_words<4, true, 2>(block, 16, head);
        float scale, minus;
        q4k_scale(head, c % 256 / 32, scale, minus);
        return fmaf(float(block[16 + c % 256 / 64 * 32 + c % 32] >> c % 64 / 32 * 4 & 15), scale, -minus);
    } else if constexpr (F == NVFP4) {
        const uint32_t v = e2m1_upper(row.w[c / 2] >> c % 2 * 4 & 15);
        return half_at(v << 8 & 0xffff) * float(e4m3(row.scale8[c / 16]));
    } else {
        return __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(row.w)[c]) << 16);
    }
}
// Adds to a lane's sums the products of what was taken out of the columns' segments first .. last - 1. `steps`: bit i % 32 is set if there may be
// some in the `each` segments from first + i * each on; they have at most 16 / G masks of a token. For a tile's threads.
template <int F, int G>
__device__ __forceinline__ void add_large(const Row& row, bool there, int k, const Input& x, uint32_t steps, int first, int last, int each, int g0, int m, Float8 (&sum)[G]) {
    __shared__ uint32_t of[TILE_WAVES];
    const int lane = threadIdx.x & 31, odd = lane >> 4, segments = up(k, SEG<F>), groups = up(m, 16);
    constexpr int WORDS = SEG<F> / 32;
    const auto join = [](uint32_t a, uint32_t b) { return a | b; };
    steps = over_lanes(steps, join);
    if (lane == 0) of[threadIdx.x >> 5] = steps;
    barrier();
    UNROLL for (uint32_t w : of) steps |= w;
    if (!steps) return;
    // The masks of one half of 16 tokens
    const auto masks = [&](int g, int s, int word, int half, uint32_t (&bits)[8]) {
        const uint32_t* from = x.taken + ((size_t(min(g, groups - 1)) * segments + s) * WORDS + word) * 16 + half * 8;
        load_words<8, true, 4>(reinterpret_cast<const uint8_t*>(from), 32, bits);
        UNROLL for (int e = 0; e < 8; ++e)
            if (g * 16 + 2 * e + half >= m) bits[e] = 0;  // nobody wrote these
    };
    _Pragma("nounroll") for (int s0 = first; s0 < last; s0 += each) {
        if (!(steps >> (s0 - first) / each % 32 & 1)) continue;
        // Which words have any: the lanes look at them all at once, for each is waited for.
        const int look = lane / (2 * G), here = min(each, last - s0) * WORDS;
        uint32_t some = 0;
        if (look < here) {
            uint32_t bits[8], left = 0;
            masks(g0 + lane / 2 % G, s0 + look / WORDS, look % WORDS, lane % 2, bits);
            UNROLL for (uint32_t v : bits) left |= v;
            some = left ? 1u << look : 0;
        }
        some = uniform(over_lanes(some, join));
        for (; some; some &= some - 1) {
            const int word = __builtin_ctz(some) % WORDS, s = s0 + __builtin_ctz(some) / WORDS;
            uint32_t bits[G][8], left = 0;
            UNROLL for (int g = 0; g < G; ++g) masks(g0 + g, s, word, odd, bits[g]);
            UNROLL for (auto& b : bits)
                UNROLL for (uint32_t v : b) left |= v;
            left = uniform(over_lanes(left, join));
            for (; left; left &= left - 1) {
                const int bit = __builtin_ctz(left), at = word * 32 + bit, c = s * SEG<F> + (F == BF16 ? bit * 2 + word : at);
                const float w = there ? weight_at<F>(row, c) : 0.f;
                UNROLL for (int g = 0; g < G; ++g) {
                    uint32_t v[8];
                    const float* from = x.large + ((size_t(min(g0 + g, groups - 1)) * segments + s) * SEG<F> + at) * 16 + odd * 8;
                    load_words<8, true, 4>(reinterpret_cast<const uint8_t*>(from), 32, v);
                    UNROLL for (int e = 0; e < 8; ++e) sum[g][e] = fmaf(w, bits[g][e] >> bit & 1 ? __uint_as_float(v[e]) : 0.f, sum[g][e]);
                }
            }
        }
    }
}
// A staged scale without its sign, which goes to `seen`
__device__ __forceinline__ float4 unsign(float4 v, bool& seen) {
    seen |= v.x < 0.f || v.y < 0.f || v.z < 0.f || v.w < 0.f;
    return make_float4(fabsf(v.x), fabsf(v.y), fabsf(v.z), fabsf(v.w));
}

// Grid (tiles of the stack, up(m, 16 G), splits of the columns). A wave takes 16 rows; lanes l and l + 16 hold row l, and the outputs of that
// row for the even and the odd tokens. The activations go through shared memory. While some columns are multiplied, the next are on their way.

// -- Q8_0, Q4_K

// 64 columns of a row as they come: two Q8_0 blocks, or two sub-blocks and their head.
struct RawCodes {
    uint32_t q[16], d[2];
};
template <int F>
__device__ __forceinline__ void load(const uint8_t* row, int b, int nb, RawCodes& raw) {
    if (F == Q8_0) {
        const uint8_t *p = row + size_t(b) * 34, *p1 = b + 1 < nb ? p + 34 : p;
        raw.d[0] = *reinterpret_cast<const uint16_t*>(p), raw.d[1] = *reinterpret_cast<const uint16_t*>(p1);
        
        load_words<8, true, 2>(p + 2, 32, raw.q), load_words<8, true, 2>(p1 + 2, 32, raw.q + 8);
    } else {
        const uint8_t* p = row + size_t(b / 8) * 144;
        load_words<4, true, 2>(p, 16, raw.q + 8);
        load_words<8, true, 2>(p + 16 + b % 8 * 16, 32, raw.q);
    }
}
// Bytes 0 and 2 of w, each 0 .. 255, less `bias`: as mantissa bits of 1024 + byte.
__device__ __forceinline__ Half2 bytes(uint32_t w, float bias) {
    return __builtin_bit_cast(Half2, (w & 0x00ff00ffu) | 0x64006400u) - Half2(_Float16(1024.f + bias));
}
// -> both blocks' codes, 16 columns each, and their scales.
template <int F>
__device__ __forceinline__ void decode(RawCodes& raw, int b, Half16 (&w)[2][2], float (&scale)[2], float (&minus)[2]) {
    UNROLL for (int i = 0; i < (F == Q8_0 ? 16 : 12); ++i) loaded(raw.q[i]);
    if (F == Q8_0) loaded(raw.d[0]), loaded(raw.d[1]);
    UNROLL for (int s = 0; s < 2; ++s) {
        UNROLL for (int h = 0; h < 2; ++h) {
            Half2 part[8];
            UNROLL for (int i = 0; i < 4; ++i) {
                const uint32_t v = F == Q8_0 ? raw.q[8 * s + 4 * h + i] ^ 0x80808080u : raw.q[4 * h + i] >> (4 * s) & 0x0f0f0f0fu;
                part[2 * i] = bytes(v, F == Q8_0 ? 128.f : 0.f), part[2 * i + 1] = bytes(v >> 8, F == Q8_0 ? 128.f : 0.f);
            }
            w[s][h] = __builtin_bit_cast(Half16, part);
        }
        if (F == Q8_0) scale[s] = half_at(raw.d[s]), minus[s] = 0.f;
        else q4k_scale(raw.q + 8, b % 8 + s, scale[s], minus[s]);
    }
}

template <int F, int G>
__global__ void __launch_bounds__(TILE_THREADS) tile_codes(Stack w, Input x, Work p) {
    const Place grid = place<F>();
    constexpr int BLOCK = 128, CHUNK = 16 / G, WORDS = G * CHUNK * BLOCK;  // of 32 columns: 16 bytes each; blocks staged at a time
    __shared__ __align__(16) uint4 digit[WORDS];
    __shared__ __align__(16) float4 scales[G * CHUNK * 4], totals[F == Q4_K ? G * CHUNK * 4 : 1];
    const int nb = w.k / 32, tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5);
    const int steps = up(nb, 32), first = steps * grid.split / p.splits * 32;
    const int last = min(nb, steps * (grid.split + 1) / p.splits * 32);
    const int g0 = grid.tokens * G, groups = up(p.m, 16);
    const Tile tile = tile_at(w, grid.tile);
    const int row = tile.r0 + wave * 16 + (lane & 15);
    const Row whole_row = row_of<F>(tile.of, w.k, row < tile.of.rows ? row : 0);
    const uint8_t* from_row = whole_row.w;

    Float8 sum[G];
    UNROLL for (int g = 0; g < G; ++g) sum[g] = Float8(0.f);
    RawCodes raw;
    load<F>(from_row, first, nb, raw);
    uint32_t large = 0;  // the steps where this thread saw that numbers were taken out
    for (int c0 = first; c0 < last; c0 += CHUNK) {
        barrier();
        {
            uint4 v[WORDS / TILE_THREADS];
            UNROLL for (int i = 0; i < WORDS / TILE_THREADS; ++i) {
                const int to = i * TILE_THREADS + tid, each = WORDS / G, g = g0 + to / each, at = to % each;
                const bool there = g < groups && c0 + at / BLOCK < last;
                const uint4* from = reinterpret_cast<const uint4*>(x.number) + (size_t(there ? g : 0) * nb + (there ? c0 : 0)) * BLOCK;
                v[i] = from[there ? at : 0];
            }
            UNROLL for (int i = 0; i < WORDS / TILE_THREADS; ++i) {
                loaded(v[i].x), loaded(v[i].y), loaded(v[i].z), loaded(v[i].w);
                digit[i * TILE_THREADS + tid] = v[i];
            }
            for (int to = tid; to < G * CHUNK * 4; to += TILE_THREADS) {
                const int g = g0 + to / (CHUNK * 4), at = to % (CHUNK * 4);
                if (g >= groups || c0 + at / 4 >= last) continue;
                const size_t from = (size_t(g) * nb + c0) * 4 + at;
                bool seen = false;
                scales[to] = unsign(reinterpret_cast<const float4*>(x.scale)[from], seen);
                if (seen) large |= 1u << (c0 - first) / CHUNK % 32;
                if (F == Q4_K) totals[to] = reinterpret_cast<const float4*>(x.total)[from];
            }
        }
        barrier();
        for (int b = c0; b < min(c0 + CHUNK, last); b += 2) {
            Half16 codes[2][2];
            float scale[2], minus[2];
            decode<F>(raw, b, codes, scale, minus);
            if (b + 2 < last) load<F>(from_row, b + 2, nb, raw);
            UNROLL for (int s = 0; s < 2; ++s) {
                if (b + s >= last) break;
                const int at = b - c0 + s;
                Float8 c[G][2];
                UNROLL for (int h = 0; h < 2; ++h) {
                    uint4 a[G][2][2];
                    UNROLL for (int g = 0; g < G; ++g)
                        UNROLL for (int d = 0; d < 2; ++d)
                            UNROLL for (int i = 0; i < 2; ++i)
                                a[g][d][i] = digit[(g * CHUNK + at) * BLOCK + ((d * 2 + h) * 16 + (lane & 15)) * 2 + i];
                    UNROLL for (int g = 0; g < G; ++g)
                        UNROLL for (int d = 0; d < 2; ++d)
                            UNROLL for (uint4& v : a[g][d]) loaded(v.x), loaded(v.y), loaded(v.z), loaded(v.w);
                    UNROLL for (int g = 0; g < G; ++g)
                        UNROLL for (int d = 0; d < 2; ++d) c[g][d] = wmma(__builtin_bit_cast(Half16, a[g][d]), codes[s][h], h ? c[g][d] : Float8(0.f));
                }
                UNROLL for (int g = 0; g < G; ++g) {
                    const int mine = ((g * CHUNK + at) * 2 + (lane >> 4)) * 2;
                    const float4 e[2] = {scales[mine], scales[mine + 1]};
                    sum[g] = __builtin_elementwise_fma(__builtin_elementwise_fma(c[g][0], Float8(4096.f), c[g][1]), __builtin_bit_cast(Float8, e) * scale[s], sum[g]);
                    if (F == Q4_K) {
                        const float4 total[2] = {totals[mine], totals[mine + 1]};
                        sum[g] = __builtin_elementwise_fma(__builtin_bit_cast(Float8, total), Float8(-minus[s]), sum[g]);
                    }
                }
            }
        }
    }
    add_large<F>(whole_row, row < tile.of.rows, w.k, x, large, first, last, CHUNK, g0, p.m, sum);
    put<G>(w.all, p, tile, row, grid.split, g0, lane >> 4, sum);
}

// -- NVFP4

struct RawFp4 {  // 32 columns
    uint32_t q[4], scale8;
};
template <bool WHOLE>
__device__ __forceinline__ void load(RawFp4& raw, const Row& row, int k, int c) {
    const int valid = k - c;
    load_words<4, WHOLE, 4>(row.w + c / 2, valid / 2, raw.q);
    raw.scale8 = 0;
    if (WHOLE || valid > 0) raw.scale8 = row.scale8[c / 16];
    if (WHOLE || valid > 16) raw.scale8 |= uint32_t(row.scale8[c / 16 + 1]) << 8;
}
__device__ __forceinline__ void decode(RawFp4& raw, Half2 (&codes)[2][8]) {
    UNROLL for (uint32_t& q : raw.q) loaded(q);
    loaded(raw.scale8);
    UNROLL for (int h = 0; h < 2; ++h) {
        const Half2 scale = Half2(e4m3(raw.scale8 >> 8 * h & 255));
        UNROLL for (int i = 0; i < 2; ++i) {
            const uint32_t even = e2m1_upper(raw.q[2 * h + i]), odd = e2m1_upper(raw.q[2 * h + i] >> 4);
            codes[h][4 * i] = upper_even(even) * scale, codes[h][4 * i + 1] = upper_odd(even) * scale;  // exact
            codes[h][4 * i + 2] = upper_even(odd) * scale, codes[h][4 * i + 3] = upper_odd(odd) * scale;
        }
    }
}

// Of 64 columns each of the lanes l and l + 16 decodes half, and they exchange them. WHOLE: k is a multiple of 64.
template <int G, bool WHOLE>
__global__ void __launch_bounds__(TILE_THREADS) tile_fp4(Stack w, Input x, Work p) {
    const Place grid = place<NVFP4>();
    constexpr int S = SEG<NVFP4>, CHUNK = G >= 2 ? 2 : 4, BYTES = SEG_BYTES<NVFP4, false>;
    __shared__ __align__(16) uint4 part[G][CHUNK][S / 16][2][16][2];  // [16 columns of][part][token]
    __shared__ __align__(16) float4 scales[G][CHUNK][2][2];           // [odd tokens]
    const int k = w.k, segments = up(k, S), tid = threadIdx.x, lane = tid & 31, r = lane & 15, odd = lane >> 4, wave = uniform(tid >> 5);
    const int first = int(size_t(segments) * grid.split / p.splits), last = int(size_t(segments) * (grid.split + 1) / p.splits);
    const int g0 = grid.tokens * G, groups = up(p.m, 16);
    const Tile tile = tile_at(w, grid.tile);
    const int row = tile.r0 + wave * 16 + r;
    const Row from_row = row_of<NVFP4>(tile.of, k, row < tile.of.rows ? row : 0);

    Float8 sum[G];
    UNROLL for (Float8& s : sum) s = Float8(0.f);
    // Rows are often a power of two apart: not all tiles read the same columns at a time.
    const int chunks = up(last - first, CHUNK), start = grid.tile % chunks;
    RawFp4 raw;
    load<WHOLE>(raw, from_row, k, (first + start * CHUNK) * S + 32 * odd);
    uint32_t large = 0;  // the steps where this thread saw that numbers were taken out
    for (int i = 0; i < chunks; ++i) {
        const int s0 = first + (start + i) % chunks * CHUNK, after = first + (start + i + 1) % chunks * CHUNK, here = min(CHUNK, last - s0);
        barrier();
        UNROLL for (int g = 0; g < G; ++g) {
            if (g0 + g >= groups) break;
            const size_t from = size_t(g0 + g) * segments + s0;
            const uint4* parts = reinterpret_cast<const uint4*>(x.number + from * BYTES);
            for (int i = tid; i < here * BYTES / 16; i += TILE_THREADS) reinterpret_cast<uint4*>(part[g])[i] = parts[i];
            if (tid < here * 4) {
                bool seen = false;
                reinterpret_cast<float4*>(scales[g])[tid] = unsign(reinterpret_cast<const float4*>(x.scale + from * 16)[tid], seen);
                if (seen) large |= 1u << (start + i) % chunks % 32;
            }
        }
        barrier();
        UNROLL for (int at = 0; at < CHUNK; ++at) {
            const int seg = s0 + at;
            if (seg >= last) break;
            Float8 c[G][2];
            UNROLL for (int i = 0; i < 2 * G; ++i) c[i / 2][i % 2] = Float8(0.f);
            UNROLL for (int q = 0; q < 2; ++q) {
                Half2 mine[2][8];
                decode(raw, mine);
                const bool turn = q == 1 && (at == CHUNK - 1 || seg + 1 == last);
                const int next = turn ? after * S : seg * S + 64 * (q + 1);
                // past the end the activations are zero, and the codes of before do no harm
                if (next < k && !(turn && i == chunks - 1)) load<WHOLE>(raw, from_row, k, next + 32 * odd);
                Half2 other[2][8];
                UNROLL for (int i = 0; i < 16; ++i) other[i / 8][i % 8] = across<16>(mine[i / 8][i % 8]);
                UNROLL for (int h = 0; h < 4; ++h) {
                    Half2 one[8];
                    UNROLL for (int i = 0; i < 8; ++i) one[i] = h / 2 == odd ? mine[h % 2][i] : other[h % 2][i];
                    const Half16 codes = __builtin_bit_cast(Half16, one);
                    UNROLL for (int g = 0; g < G; ++g) {
                        if (g0 + g >= groups) break;
                        UNROLL for (int e = 0; e < 2; ++e) {
                            const uint4* a = part[g][at][q * 4 + h][e][r];
                            const uint4 both[2] = {a[flip(r)], a[1 - flip(r)]};
                            c[g][e] = wmma(__builtin_bit_cast(Half16, both), codes, c[g][e]);
                        }
                    }
                }
            }
            UNROLL for (int g = 0; g < G; ++g) {
                if (g0 + g >= groups) break;
                const float4 by[2] = {scales[g][at][odd][0], scales[g][at][odd][1]};
                sum[g] = __builtin_elementwise_fma(__builtin_elementwise_fma(c[g][1], Float8(1.f / 2048.f), c[g][0]), __builtin_bit_cast(Float8, by), sum[g]);
            }
        }
    }
    add_large<NVFP4>(from_row, row < tile.of.rows, k, x, large, first, last, CHUNK, g0, p.m, sum);
    put<G>(w.all, p, tile, row, grid.split, g0, odd, sum);
}

// -- Bfloat16

// The 32 weights of a lane, half a segment of its row, as float16 numbers. -> the power of two they were multiplied by
__device__ __forceinline__ int operands(const uint32_t (&raw)[16], uint32_t (&out)[16]) {
    UShort2 most = UShort2(0);
    UNROLL for (uint32_t v : raw) most = __builtin_elementwise_max(most, __builtin_bit_cast(UShort2, v & 0x7fff7fffu));
    most = __builtin_elementwise_max(most, __builtin_bit_cast(UShort2, across<16>(__builtin_bit_cast(uint32_t, most))));
    const int by = lift(uint32_t(max(most.x, most.y)) << 16);
    const float factor = __uint_as_float(uint32_t(127 + by) << 23);
    UNROLL for (int i = 0; i < 16; ++i)
        out[i] = two(_Float16(__uint_as_float(raw[i] << 16) * factor), _Float16(__uint_as_float(raw[i] & 0xffff0000u) * factor));
    return by;
}

// Lanes l and l + 16 have a half of the segment each, which they exchange. WHOLE: k is a multiple of 64. The instruction rounds its float32
// sums, so a new one begins every 32 columns.
template <bool ROUNDED, int G, bool WHOLE>
__global__ void __launch_bounds__(TILE_THREADS) tile_bf16(Stack w, Input x, Work p) {
    const Place grid = place<BF16>();
    using Operand = std::conditional_t<ROUNDED, Short16, Half16>;
    constexpr int S = SEG<BF16>, PARTS = ROUNDED ? 1 : 2, TOKENS = 16 * G, BYTES = SEG_BYTES<BF16, ROUNDED>;
    constexpr int WORDS = PARTS * TOKENS * (S / 8), MINE = up(WORDS, TILE_THREADS);  // of 16 bytes
    // The gaps keep the lanes off each other's banks.
    __shared__ __align__(16) uint16_t part[PARTS][TOKENS][S + 8];
    __shared__ __align__(16) int ups[G][2][8];
    const int k = w.k, segments = up(k, S), tid = threadIdx.x, lane = tid & 31, r = lane & 15, odd = lane >> 4;
    const int first = int(size_t(segments) * grid.split / p.splits), last = int(size_t(segments) * (grid.split + 1) / p.splits);
    const int g0 = grid.tokens * G, groups = min(G, up(p.m, 16) - g0);
    const Tile tile = tile_at(w, grid.tile);
    const int row = tile.r0 + (tid >> 5) * 16 + r;
    const uint8_t* from_row = row_of<BF16>(tile.of, k, min(row, tile.of.rows - 1)).w;

    uint32_t raw[16];
    uint4 next[MINE], next_up;
    const auto fetch = [&](int s) {
        const int c = s * S + odd * (S / 2);
        load_words<16, WHOLE, 2>(from_row + size_t(c) * 2, (k - c) * 2, raw);
        UNROLL for (int i = 0; i < MINE; ++i) {
            const int at = tid + i * TILE_THREADS, g = at / (WORDS / G);
            if (at < WORDS && g < groups) next[i] = reinterpret_cast<const uint4*>(x.number + (size_t(g0 + g) * segments + s) * BYTES)[at % (WORDS / G)];
        }
        if (!ROUNDED && tid < 4 * groups) next_up = reinterpret_cast<const uint4*>(x.scale + (size_t(g0 + tid / 4) * segments + s) * 16)[tid % 4];
    };
    Float8 sum[G];
    UNROLL for (Float8& s : sum) s = Float8(0.f);
    // Rows are often a power of two apart: tiles that read the same columns would all wait for one memory channel.
    const int count = last - first, start = (grid.tile * 5 + grid.split) % count;
    fetch(first + start);
    uint32_t large = 0;  // the segments where this thread saw that numbers were taken out
    for (int i = 0; i < count; ++i) {
        barrier();
        UNROLL for (int i = 0; i < MINE; ++i) {
            const int at = tid + i * TILE_THREADS, g = at / (WORDS / G), in = at % (WORDS / G);
            loaded(next[i].x), loaded(next[i].y), loaded(next[i].z), loaded(next[i].w);
            if (at < WORDS && g < groups) *reinterpret_cast<uint4*>(&part[in / (2 * S)][16 * g + in / (S / 8) % 16][in % (S / 8) * 8]) = next[i];
        }
        if (!ROUNDED && tid < 4 * groups) {
            int4 v = make_int4(next_up.x, next_up.y, next_up.z, next_up.w);
            UNROLL for (int* e : {&v.x, &v.y, &v.z, &v.w})
                if (*e > TAKEN / 2) *e -= TAKEN, large |= 1u << (start + i) % count % 32;
            reinterpret_cast<int4*>(ups)[tid] = v;
        }
        UNROLL for (uint32_t& v : raw) loaded(v);
        uint32_t mine[16], other[16];
        int by = 0;
        if (ROUNDED) {
            UNROLL for (int i = 0; i < 16; ++i) mine[i] = raw[i];
        } else {
            by = operands(raw, mine);
        }
        barrier();
        if (i + 1 < count) fetch(first + (start + i + 1) % count);

        // The operands of the segment's four steps
        struct Bits {
            uint32_t w[8];
        } b[S / 16];
        UNROLL for (int i = 0; i < 16; ++i) other[i] = across<16>(mine[i]);
        UNROLL for (int i = 0; i < S / 2; ++i) b[i / 8].w[i % 8] = i / 16 == odd ? mine[i % 16] : other[i % 16];
        UNROLL for (int g = 0; g < G; ++g) {
            if (g >= groups) break;
            Float8 high = Float8(0.f), low = Float8(0.f), fresh = Float8(0.f);
            UNROLL for (int q = 0; q < S / 16; ++q) {
                Operand a[PARTS];
                UNROLL for (int e = 0; e < PARTS; ++e) {
                    const uint4* from = reinterpret_cast<const uint4*>(&part[e][16 * g + r][16 * q]);
                    const uint4 u = from[0], v = from[1];
                    uint32_t both[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
                    if (!ROUNDED && q == 0) loaded(both[0]);
                    a[e] = __builtin_bit_cast(Operand, both);
                }
                const Operand codes = __builtin_bit_cast(Operand, b[q]);
                fresh = wmma(a[0], codes, fresh);
                if (q % 2) high += fresh, fresh = Float8(0.f);
                if (!ROUNDED) low = wmma(a[PARTS - 1], codes, low);
            }
            if (ROUNDED) {
                sum[g] += high;
            } else {
                const int4 up0 = reinterpret_cast<const int4*>(ups[g][odd])[0], up1 = reinterpret_cast<const int4*>(ups[g][odd])[1];
                const int of[8] = {up0.x, up0.y, up0.z, up0.w, up1.x, up1.y, up1.z, up1.w};
                UNROLL for (int e = 0; e < 8; ++e) sum[g][e] += __builtin_ldexpf(fmaf(low[e], 1.f / 2048.f, high[e]), -by - of[e]);
                loaded(sum[g]);  // One group after the other: the compiler would start them all and run out of registers.
            }
        }
    }
    if (!ROUNDED) add_large<BF16>(Row{from_row, nullptr}, row < tile.of.rows, k, x, large, first, last, 1, g0, p.m, sum);
    put<G>(w.all, p, tile, row, grid.split, g0, odd, sum);
}

// ---- Launching the tiles ----

template <int F, bool ROUNDED>
int tile_groups(int m) {  // of 16 tokens
    if (F == NVFP4) return m <= 16 ? 1 : 2;
    if (F == BF16) return m <= 16 ? 1 : m <= (ROUNDED ? 64 : 128) ? 2 : 4;
    return m <= 16 ? 1 : m <= 32 ? 2 : 4;
}
// The columns are split until there are this many tiles.
template <int F, bool ROUNDED>
int tile_splits(const Stack& w, int m) {
    const int tiles = stack_tiles(w) * up(m, 16 * tile_groups<F, ROUNDED>(m)), wanted = up(F == BF16 ? 64 : F == NVFP4 ? 80 : 160, tiles);
    const int most = F == BF16 ? std::max(1, w.k / 512) : F == NVFP4 ? up(w.k, 512) : up(w.k, 1024);
    int splits = std::min(wanted, most);
    if (F == Q8_0 || F == Q4_K)
        while (most % splits) ++splits;  // equal shares
    return splits;
}

// The products of all matrices with the split activations x -> sums [splits][m][all]. Returns the splits.
template <int F, bool ROUNDED>
int multiply(const Stack& w, const Input& x, int m, float* sums, hipStream_t s) {
    const int groups = tile_groups<F, ROUNDED>(m), splits = tile_splits<F, ROUNDED>(w, m);
    const auto launch = [&](auto kernel) {
        kernel<<<tile_grid<F>(stack_tiles(w), up(m, 16 * groups), splits), TILE_THREADS, 0, s>>>(w, x, Work{m, splits, sums});
    };
    if constexpr (F == NVFP4) {
        if (w.k % 64) groups == 1 ? launch(tile_fp4<1, false>) : launch(tile_fp4<2, false>);
        else groups == 1 ? launch(tile_fp4<1, true>) : launch(tile_fp4<2, true>);
    } else if constexpr (F == BF16) {
        if (w.k % 64) groups == 1 ? launch(tile_bf16<ROUNDED, 1, false>) : groups == 2 ? launch(tile_bf16<ROUNDED, 2, false>) : launch(tile_bf16<ROUNDED, 4, false>);
        else groups == 1 ? launch(tile_bf16<ROUNDED, 1, true>) : groups == 2 ? launch(tile_bf16<ROUNDED, 2, true>) : launch(tile_bf16<ROUNDED, 4, true>);
    } else {
        groups == 1 ? launch(tile_codes<F, 1>) : groups == 2 ? launch(tile_codes<F, 2>) : launch(tile_codes<F, 4>);
    }
    return splits;
}

// Output j of token t: the sum over the splits.
__device__ __forceinline__ float add_up(const float* sums, int splits, int m, int all, int t, int j) {
    float v = 0.f;
    for (int s = 0; s < splits; ++s) v += sums[(size_t(s) * m + t) * all + j];
    return v;
}

}  // namespace
