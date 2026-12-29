// Products of rows of one matrix or several with the same activations on Metal: a few tokens in float32, and tiles for more on the
// tensor operations of the M5. How the weights lie: strips.h. Kernels and host include this file; the kernels define what they
// need of it by function constants 0 and 6.
#pragma once
#ifndef __METAL_VERSION__
#include <cstddef>
#include <cstdint>
#endif

enum { Q8_0 = 8, Q4_K = 12, BF16 = 30, NVFP4 = 100 };  // the types of weights

// Where a matrix has its sections, in bytes from its beginning, each at a multiple of 64, and `bytes` in all. bfloat16 has only its
// rows, one behind the other.
struct MatrixAt {
    uint64_t minima, larges, large_minima, codes, bytes;
    int32_t rows, columns;
};
inline MatrixAt matrix_at(int type, int rows, int columns) {
    MatrixAt at = {0, 0, 0, 0, 0, rows, columns};
    const uint64_t strips = (rows + 15) / 16, k = columns, all = ~uint64_t(63);
    if (type == BF16) {
        at.bytes = rows * k * 2;
    } else if (type == Q8_0) {
        at.minima = at.larges = at.large_minima = at.codes = (rows * (k / 32) * 2 + 63) & all;
        at.bytes = at.codes + rows * k;
    } else {
        const bool minima = type == Q4_K;
        at.minima = (strips * (minima ? k / 32 * 12 : k) + 63) & all;  // behind the scales, which begin at 0
        at.larges = at.minima + (minima ? (strips * (k / 32) * 12 + 63) & all : 0);
        at.large_minima = at.larges + (minima ? (strips * (k / 256) * 32 + 63) & all : 0);
        at.codes = at.large_minima + (minima ? (strips * (k / 256) * 32 + 63) & all : 0);
        at.bytes = at.codes + strips * k * 8;
    }
    return at;
}

#ifndef __METAL_VERSION__
// Bytes for the activations of `m` tokens, taken apart: see `Split`
inline size_t split_bytes(size_t m, size_t stride) { return m * (stride + stride / 32 + 1) * 4; }
// FOURS for `m` tokens, a few. By measurement; the number of registers decides.
inline bool strips_in_fours(int type, int m, const MatrixAt& at) { return m <= 2 || (type == 100 && at.bytes >= size_t(1) << 23); }
// Rows of a threadgroup for `m` tokens, a few: fewer make more threadgroups for the cores, more read the activations less often.
inline int few_rows_of(int type, int m, int rows) {
    if (type == 8) return m <= 2 ? 4 : 2;
    return type != 30 && rows <= 1280 ? 4 : 8;
}
#endif

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")
#define ROLLED _Pragma("clang loop unroll(disable)")  // over columns, whose number the compiler knows

constant int TYPE [[function_constant(0)]];
constant bool FOURS [[function_constant(6)]];  // see `few_strips`
constant bool ODD [[function_constant(7)]];    // an odd number of columns. Asked in the loop itself it takes up to 5 times as long

inline float4 load4(device const float* p) { return float4(*(device const packed_float4*)p); }
inline float power(int e) { return as_type<float>(uint(e + 127) << 23); }  // 2^e, for -126 .. 127

// ---- Scales ----

inline uint dense6(device const uchar* p, uint row) {
    const uint bit = row * 6;
    p += bit / 8;
    return (p[0] | uint(p[1]) << 8) >> bit % 8 & 63;
}
inline uint4 four6(device const uchar* p, uint four) {  // rows 4 * four .. + 3
    p += 3 * four;
    const uint v = p[0] | uint(p[1]) << 8 | uint(p[2]) << 16;
    return uint4(v, v >> 6, v >> 12, v >> 18) & 63;
}
inline half4 e4m3(uchar4 code) { return as_type<half4>(ushort4(code) << 7) * 256.0h; }  // of a scale, which is not negative

// ---- A few tokens ----
//
// Three ways to lay the lanes over the weights, by what was fastest for each layout. S simdgroups share the columns of R rows:
// - strips, FOURS: a lane takes four words of a register side by side, so 8 columns of four rows. It loads 16 bytes of codes at a
//   time, and the activations once for the four rows.
// - strips, not FOURS: a lane takes 16 columns of one row, which needs fewer registers a token.
// - Q8_0: a lane takes 8 columns of R rows.
// Of bfloat16 a simdgroup takes a row by itself, and a lane 32 columns at a time.

// The simdgroups' sums. The lanes of one of them add them up with `sum` and `square`, each for a token and four rows, so that the
// activation behind the products is spread over the lanes too: with 4 tokens that was worth up to a quarter of the time.
template <int COUNT, int M, int R, int S>
struct Shares {
    float4 sums[S][COUNT][M][R / 4];
    float squares[S][M];
    float4 sum(int w, int token, int four) const threadgroup {
        float4 s = sums[0][w][token][four];
        UNROLL
        for (int g = 1; g < S; ++g) s += sums[g][w][token][four];
        return s;
    }
    float square(int token) const threadgroup {
        float s = squares[0][token];
        UNROLL
        for (int g = 1; g < S; ++g) s += squares[g][token];
        return s;
    }
};

// Four rows by 8 columns: d[r][0] and d[r][1] are columns 0 .. 3 and 4 .. 7 of a row, without their scales.
struct FourRows {
    float4 d[4][2];
};
inline FourRows decode(uint4 q) {
    FourRows v;
    if (TYPE == Q4_K) {
        const uint4 low = q & 0x0f0f0f0f, high = q >> 4 & 0x0f0f0f0f;
        UNROLL
        for (int r = 0; r < 4; ++r) v.d[r][0] = float4(as_type<uchar4>(low[r])), v.d[r][1] = float4(as_type<uchar4>(high[r]));
    } else {  // the upper byte of a float16 that is the number / 2^14
        const uint4 low = (q & 0x07070707) << 1 | (q & 0x08080808) << 4, high = (q >> 4 & 0x07070707) << 1 | (q & 0x80808080);
        UNROLL
        for (int r = 0; r < 4; ++r) {
            v.d[r][0] = float4(as_type<half4>(ushort4(as_type<uchar4>(low[r])) << 8) * 16384.0h);
            v.d[r][1] = float4(as_type<half4>(ushort4(as_type<uchar4>(high[r])) << 8) * 16384.0h);
        }
    }
    return v;
}
// What a four's products with the 8 columns of unit u are multiplied with, and what the sum of those columns' activations is.
struct FourScales {
    float4 scale, bias;
};
inline FourScales four_scales(device const uchar* w, thread const MatrixAt& at, size_t strip, int four, int u) {
    FourScales s;
    s.bias = 0.0f;
    if (TYPE == NVFP4) {
        s.scale = float4(e4m3(((device const uchar4*)w)[(strip * (at.columns / 16) + u / 2) * 4 + four]));
    } else {
        const size_t group = (strip * (at.columns / 32) + u / 4) * 12, large = (strip * (at.columns / 256) + u / 32) * 4 + four;
        s.scale = float4(four6(w + group, four)) * float4(((device const half4*)(w + at.larges))[large]);
        s.bias = -float4(four6(w + at.minima + group, four)) * float4(((device const half4*)(w + at.large_minima))[large]);
    }
    return s;
}

// 16 columns of row `row` of a strip as float32 weights, from column j on
struct Sixteen {
    float4 v[4];
};
inline Sixteen decode_row(device const uchar* w, thread const MatrixAt& at, size_t strip, int row, int j) {
    Sixteen to;
    device const uint* word = (device const uint*)(w + at.codes + strip * at.columns * 8) + row;
    const uint a = word[j / 8 * 16], b = word[(j / 8 + 1) * 16];
    const uint4 q(a, a >> 4, b, b >> 4);
    if (TYPE == NVFP4) {
        const float s = e4m3(uchar4(w[(strip * (at.columns / 16) + j / 16) * 16 + row])).x * 16384.0f;
        const uint4 high = (q & 0x07070707) << 1 | (q & 0x08080808) << 4;
        UNROLL
        for (int c = 0; c < 4; ++c) to.v[c] = float4(as_type<half4>(ushort4(as_type<uchar4>(high[c])) << 8)) * s;
        return to;
    }
    const size_t group = (strip * (at.columns / 32) + j / 32) * 12, large = (strip * (at.columns / 256) + j / 256) * 16 + row;
    const float s = float(((device const half*)(w + at.larges))[large]) * dense6(w + group, row);
    const float minimum = float(((device const half*)(w + at.large_minima))[large]) * dense6(w + at.minima + group, row);
    UNROLL
    for (int c = 0; c < 4; ++c) to.v[c] = fma(float4(as_type<uchar4>(q[c] & 0x0f0f0f0f)), s, -minimum);
    return to;
}

// For each of COUNT groups of R rows its matrix, W, and its first row, r0, a multiple of R; x [M][columns]. NORMED: the activations are x * norm, and the
// sums of x^2 are wanted too. Leaves the sums in `shares`, without the factor of the matrix, and what the simdgroups wrote is there to be read.
template <int COUNT, int M, int R, int S, bool NORMED>
inline void few_strips(device const uchar* const thread* W, thread const MatrixAt& at, thread const int* r0, device const float* x, device const float* norm,
                       threadgroup Shares<COUNT, M, R, S>& shares, int sg, int lane) {
    const int WIDE = FOURS ? R / 4 : R, SIDE = 32 / WIDE;  // lanes side by side at the rows, and at the columns
    const int per = FOURS ? 8 : 16, end = at.columns / per, mine = lane % WIDE * (FOURS ? 4 : 1);
    float4 sum[COUNT][M];
    float one[COUNT][M], squares[M];
    UNROLL
    for (int i = 0; i < M; ++i) {
        squares[i] = 0.0f;
        UNROLL
        for (int w = 0; w < COUNT; ++w) sum[w][i] = 0.0f, one[w][i] = 0.0f;
    }
    ROLLED
    for (int u = SIDE * sg + lane / WIDE; u < end; u += SIDE * S) {
        const int j = u * per;
        if (FOURS) {
            const float4 n0 = NORMED ? load4(norm + j) : 1.0f, n1 = NORMED ? load4(norm + j + 4) : 1.0f;
            float4 v0[M], v1[M];
            UNROLL
            for (int i = 0; i < M; ++i) {
                device const float* from = x + size_t(i) * at.columns + j;
                v0[i] = load4(from), v1[i] = load4(from + 4);
                if (NORMED) {
                    squares[i] += dot(v0[i], v0[i]) + dot(v1[i], v1[i]);
                    v0[i] *= n0, v1[i] *= n1;
                }
            }
            UNROLL
            for (int w = 0; w < COUNT; ++w) {
                device const uint4* codes = (device const uint4*)(W[w] + at.codes);
                const size_t strip = r0[w] / 16;
                const int four = (r0[w] % 16 + mine) / 4;
                const FourRows q = decode(codes[(strip * end + u) * 4 + four]);
                const FourScales s = four_scales(W[w], at, strip, four, u);
                UNROLL
                for (int i = 0; i < M; ++i) {
                    float4 d;
                    UNROLL
                    for (int r = 0; r < 4; ++r) d[r] = dot(q.d[r][0], v0[i]) + dot(q.d[r][1], v1[i]);
                    sum[w][i] = fma(s.scale, d, sum[w][i]);
                    if (TYPE == Q4_K) sum[w][i] = fma(s.bias, dot(v0[i] + v1[i], 1.0f), sum[w][i]);
                }
            }
        } else {
            Sixteen q[COUNT];
            UNROLL
            for (int w = 0; w < COUNT; ++w) q[w] = decode_row(W[w], at, r0[w] / 16, r0[w] % 16 + mine, j);
            float4 n[4];
            UNROLL
            for (int c = 0; c < 4; ++c) n[c] = NORMED ? load4(norm + j + 4 * c) : 1.0f;
            UNROLL
            for (int i = 0; i < M; ++i)
                UNROLL
                for (int c = 0; c < 4; ++c) {
                    float4 v = load4(x + size_t(i) * at.columns + j + 4 * c);
                    if (NORMED) squares[i] += dot(v, v), v *= n[c];
                    UNROLL
                    for (int w = 0; w < COUNT; ++w) one[w][i] += dot(q[w].v[c], v);
                }
        }
    }
    UNROLL
    for (int i = 0; i < M; ++i) {
        UNROLL
        for (int w = 0; w < COUNT; ++w) {
            UNROLL
            for (int o = 1; o < 32; o *= 2) {
                if (o < WIDE) continue;
                if (FOURS) sum[w][i] += simd_shuffle_xor(sum[w][i], ushort(o));
                else one[w][i] += simd_shuffle_xor(one[w][i], ushort(o));
            }
            if (lane < WIDE) {
                if (FOURS) shares.sums[sg][w][i][lane] = sum[w][i];
                else ((threadgroup float*)shares.sums[sg][w][i])[lane] = one[w][i];
            }
        }
        if (NORMED) {
            const float s = simd_sum(squares[i]) / WIDE;
            if (lane == 0) shares.squares[sg][i] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The same of Q8_0; R is 1, 2 or 4. Behind the last row it is read again.
template <int COUNT, int M, int R, int S, bool NORMED>
inline void few_rows(device const uchar* const thread* W, thread const MatrixAt& at, thread const int* r0, device const float* x, device const float* norm,
                     threadgroup Shares<COUNT, M, 4, S>& shares, int sg, int lane) {
    float s[R][COUNT][M], squares[M];
    UNROLL
    for (int i = 0; i < M; ++i) {
        squares[i] = 0.0f;
        UNROLL
        for (int r = 0; r < R; ++r)
            UNROLL
            for (int w = 0; w < COUNT; ++w) s[r][w][i] = 0.0f;
    }
    const size_t k = at.columns;
    ROLLED
    for (int j = 256 * sg + 8 * lane; j < at.columns; j += 256 * S) {
        const float4 n0 = NORMED ? load4(norm + j) : 1.0f, n1 = NORMED ? load4(norm + j + 4) : 1.0f;
        // Up to 2 tokens the activations fit in the registers for all rows, and else the weights for all tokens
        float4 q0[R][COUNT], q1[R][COUNT], v0[M], v1[M];
        float scale[R][COUNT];
        const auto weights = [&](int r, int w) {
            const size_t row = min(r0[w] + r, at.rows - 1);
            const uint2 q = *(device const uint2*)(W[w] + at.codes + row * k + j);
            q0[r][w] = float4(as_type<char4>(q.x)), q1[r][w] = float4(as_type<char4>(q.y));
            scale[r][w] = ((device const half*)W[w])[row * (k / 32) + j / 32];
        };
        const auto activations = [&](int i) {
            device const float* from = x + size_t(i) * k + j;
            v0[i] = load4(from), v1[i] = load4(from + 4);
            if (NORMED) {
                squares[i] += dot(v0[i], v0[i]) + dot(v1[i], v1[i]);
                v0[i] *= n0, v1[i] *= n1;
            }
        };
        const auto add = [&](int r, int w, int i) { s[r][w][i] = fma(scale[r][w], dot(q0[r][w], v0[i]) + dot(q1[r][w], v1[i]), s[r][w][i]); };
        if (M <= 2) {
            UNROLL
            for (int i = 0; i < M; ++i) activations(i);
            UNROLL
            for (int r = 0; r < R; ++r)
                UNROLL
                for (int w = 0; w < COUNT; ++w) {
                    weights(r, w);
                    UNROLL
                    for (int i = 0; i < M; ++i) add(r, w, i);
                }
        } else {
            UNROLL
            for (int r = 0; r < R; ++r)
                UNROLL
                for (int w = 0; w < COUNT; ++w) weights(r, w);
            UNROLL
            for (int i = 0; i < M; ++i) {
                activations(i);
                UNROLL
                for (int r = 0; r < R; ++r)
                    UNROLL
                    for (int w = 0; w < COUNT; ++w) add(r, w, i);
            }
        }
    }
    UNROLL
    for (int i = 0; i < M; ++i) {
        UNROLL
        for (int w = 0; w < COUNT; ++w) {
            float4 all = 0.0f;
            UNROLL
            for (int r = 0; r < R; ++r) all[r] = simd_sum(s[r][w][i]);
            if (lane == 0) shares.sums[sg][w][i][0] = all;
        }
        const float all = NORMED ? simd_sum(squares[i]) : 0.0f;
        if (lane == 0) shares.squares[sg][i] = all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Of bfloat16 one row a group; every lane gets the sums.
template <int COUNT, int M, bool NORMED>
inline void few_bf16(device const uchar* const thread* W, thread const MatrixAt& at, thread const int* row, device const float* x, device const float* norm,
                     int lane, thread float (&sum)[COUNT][M], thread float (&squares)[M]) {
    const int k = at.columns, units = k / 32;
    UNROLL
    for (int i = 0; i < M; ++i) {
        squares[i] = 0.0f;
        UNROLL
        for (int w = 0; w < COUNT; ++w) sum[w][i] = 0.0f;
    }
    // All 32 columns in one iteration take up to 7 times as long with 6 tokens
    ROLLED
    for (int u = lane; u < units; u += 32)
        _Pragma("clang loop unroll_count(M == 1 ? 4 : 2)")
        for (int q = 0; q < 4; ++q) {
            const int j = u * 32 + q * 8;
            float4 w[COUNT][2];
            UNROLL
            for (int c = 0; c < COUNT; ++c) {
                device const uchar* from = W[c] + (size_t(row[c]) * k + j) * 2;
                // Rows of odd width begin at multiples of 2 bytes only
                const uint4 b = ODD ? uint4(as_type<uint2>(ushort4(*(device const packed_ushort4*)from)), as_type<uint2>(ushort4(*(device const packed_ushort4*)(from + 8))))
                                      : uint4(*(device const packed_uint4*)from);
                w[c][0] = as_type<float4>(b << 16), w[c][1] = as_type<float4>(b & 0xffff0000);  // the even columns, the odd ones
            }
            float4 n[2] = {1.0f, 1.0f};
            if (NORMED) n[0] = load4(norm + j), n[1] = load4(norm + j + 4);
            UNROLL
            for (int i = 0; i < M; ++i) {
                device const float* from = x + size_t(i) * k + j;
                float4 a = load4(from), b = load4(from + 4);
                if (NORMED) {
                    squares[i] += dot(a, a) + dot(b, b);
                    a *= n[0], b *= n[1];
                }
                const float4 even(a.xz, b.xz), odd(a.yw, b.yw);
                UNROLL
                for (int c = 0; c < COUNT; ++c) sum[c][i] += dot(w[c][0], even) + dot(w[c][1], odd);
            }
        }
    const int j = units * 32 + lane;  // what is left of the row, a column a lane
    if (j < k)
        UNROLL
        for (int i = 0; i < M; ++i) {
            float v = x[size_t(i) * k + j];
            if (NORMED) squares[i] += v * v, v *= norm[j];
            UNROLL
            for (int c = 0; c < COUNT; ++c) sum[c][i] += as_type<float>(uint(((device const ushort*)W[c])[size_t(row[c]) * k + j]) << 16) * v;
        }
    UNROLL
    for (int i = 0; i < M; ++i) {
        if (NORMED) squares[i] = simd_sum(squares[i]);
        UNROLL
        for (int c = 0; c < COUNT; ++c) sum[c][i] = simd_sum(sum[c][i]);
    }
}

// ---- Tiles ----
//
// G simdgroups decode 32 rows by C columns together into threadgroup memory, and each multiplies them with T tokens. A weight is a
// number that float16 holds exactly: a code, NVFP4's with its scale, Q4_K's less a whole number near its minimum and times its
// small scale; the other scales, and what is left of the minimum, come after the product. bfloat16 is copied as it is, or with
// G = 1 read where it lies. An activation is the sum of two float16, which hold float32's digits: see `split4`.

typedef dextents<int, 2> Size;
typedef array<int, 2> Stride;

template <typename E, int G, int T, int C>
struct TileMemory {
    vec<E, 4> weights[32][C / 4];
    float of_row[C / 32][32];     // the scale of a product, 32 columns with Q8_0 and else C
    float rests[C / 32][32];      // Q4_K: what the sum of 32 columns' activations is multiplied with
    float of_token[G][C / 32][T];  // that sum
};

// Activations taken apart, `stride` numbers a token: 2^-e times an activation is the sum of two halves. Where that is not accurate
// enough, `again` of the token is 2^-e, and else 0; then the products are made with `whole` times `norm`, if there is one.
struct Split {
    device half* halves;  // [2][m][stride]
    device float* sums;   // [m][stride / 32], Q4_K only: of 32 activations times 2^-e
    device float* again;  // [m]
    size_t plane;
    int stride;
    device const float* whole;  // [m][columns]
    device const float* norm;   // [columns]
    Split(device half* at, int m, int stride_, device const float* whole_ = nullptr, device const float* norm_ = nullptr)
        : halves(at), plane(size_t(m) * stride_), stride(stride_), whole(whole_), norm(norm_) {
        sums = (device float*)(at + 2 * plane);
        again = sums + size_t(m) * (stride / 32);
    }
};

// The exponent e for a token whose largest activation is `peak`: 2^13 <= 2^-e * peak < 2^14. Then two float16 are as close to an
// activation as a float32 is, down to 2^-16 of the largest, and closer than 2^-38 of the largest below that.
inline int exponent_of(float peak) { return peak > 0.0f ? max(int(as_type<uint>(peak) >> 23) - 127 - 13, -126) : 0; }

// 4 activations of a token, already times 2^-e, a lane each four in order. Returns how many are not 0, and how many of these are
// so small that they lose digits.
inline float2 split4(float4 v, thread const Split& to, size_t token, int j) {
    const half4 first = half4(v);
    const size_t at = token * to.stride + j;
    *(device packed_half4*)(to.halves + at) = first;
    *(device packed_half4*)(to.halves + to.plane + at) = half4(v - float4(first));  // the difference is exact
    if (TYPE == Q4_K) {
        float s = quad_sum(dot(v, 1.0f));
        s += simd_shuffle_xor(s, ushort(4));
        if (j % 32 == 0) to.sums[token * (to.stride / 32) + j / 32] = s;
    }
    return float2(dot(float4(v != 0.0f), 1.0f), dot(float4(v != 0.0f && abs(v) < 0x1p-4f), 1.0f));
}
// `count`: the sums of these over a simdgroup's columns. If most are that small, the few large ones may meet nothing but zeros.
// `again` must be 0 before.
inline void check(float2 count, thread const Split& to, size_t token, int e, int lane) {
    count = simd_sum(count);
    if (lane == 0 && count.y * 4 > count.x * 3) atomic_store_explicit((device atomic_float*)(to.again + token), power(-e), memory_order_relaxed);
}

// 16 columns of row r, from column j on, of which `at` has some
template <typename E>
inline void decode16(device const uchar* w, thread const MatrixAt& at, int r, int j, threadgroup vec<E, 4>* to, threadgroup float* scale,
                     threadgroup float* rest) {
    if constexpr (is_same_v<E, bfloat>) {
        device const ushort* from = (device const ushort*)w + size_t(r) * at.columns + j;
        if (j + 16 <= at.columns) {
            UNROLL
            for (int c = 0; c < 4; ++c) to[c] = as_type<bfloat4>(ushort4(((device const packed_ushort4*)from)[c]));
        } else {
            for (int c = 0; j + c < at.columns; ++c) to[c / 4][c % 4] = as_type<bfloat>(from[c]);
        }
    } else {
        if (TYPE == Q8_0) {
            const uint4 q = *(device const uint4*)(w + at.codes + size_t(r) * at.columns + j);
            UNROLL
            for (int c = 0; c < 4; ++c) to[c] = half4(as_type<char4>(q[c]));
            if (j % 32 == 0) *scale = ((device const half*)w)[size_t(r) * (at.columns / 32) + j / 32];
            return;
        }
        const size_t strip = r / 16;
        const int row = r % 16;
        device const uint* word = (device const uint*)(w + at.codes + strip * at.columns * 8) + row;
        const uint a = word[j / 8 * 16], b = word[(j / 8 + 1) * 16];
        const uint4 q(a, a >> 4, b, b >> 4);
        if (TYPE == NVFP4) {
            const half s = as_type<half>(ushort(w[(strip * (at.columns / 16) + j / 16) * 16 + row] << 7)) * 256.0h;
            const uint4 high = (q & 0x07070707) << 1 | (q & 0x08080808) << 4;
            UNROLL
            for (int c = 0; c < 4; ++c) to[c] = as_type<half4>(ushort4(as_type<uchar4>(high[c])) << 8) * 16384.0h * s;
            return;
        }
        const size_t group = (strip * (at.columns / 32) + j / 32) * 12, large = (strip * (at.columns / 256) + j / 256) * 16 + row;
        const float of_all = ((device const half*)(w + at.larges))[large], small = dense6(w + group, row), s = small * of_all;
        const float minimum = float(((device const half*)(w + at.large_minima))[large]) * dense6(w + at.minima + group, row);
        // Without this the products with codes and with minima would nearly cancel for activations of one sign
        const float zero = s != 0.0f ? clamp(rint(minimum / s), 0.0f, 15.0f) : 0.0f;
        UNROLL
        for (int c = 0; c < 4; ++c) to[c] = half(small) * (half4(as_type<uchar4>(q[c] & 0x0f0f0f0f)) - half(zero));
        *scale = of_all;
        if (j % 32 == 0) *rest = fma(s, zero, -minimum);
    }
}

// The products of rows r0 .. r0 + 31 with one token's whole activations, columns begin .. end - 1: a row a lane, not fast
template <typename E, typename Done>
inline void whole_rows(device const uchar* W, thread const MatrixAt& at, int r0, int begin, int end, int token, thread const Split& split, int lane, Done done) {
    device const float* const x = split.whole + size_t(token) * at.columns;
    const int r = r0 + lane;
    if (r >= at.rows) return;
    float4 sum = 0.0f;
    int j = begin;
    for (; j + 16 <= end; j += 16) {
        Sixteen w;
        float scale = 1.0f;
        if constexpr (is_same_v<E, bfloat>) {
            device const packed_ushort4* from = (device const packed_ushort4*)((device const ushort*)W + size_t(r) * at.columns + j);
            UNROLL
            for (int c = 0; c < 4; ++c) w.v[c] = as_type<float4>(uint4(ushort4(from[c])) << 16);
        } else if (TYPE == Q8_0) {
            const uint4 q = *(device const uint4*)(W + at.codes + size_t(r) * at.columns + j);
            UNROLL
            for (int c = 0; c < 4; ++c) w.v[c] = float4(as_type<char4>(q[c]));
            scale = ((device const half*)W)[size_t(r) * (at.columns / 32) + j / 32];
        } else {
            w = decode_row(W, at, r / 16, r % 16, j);
        }
        UNROLL
        for (int c = 0; c < 4; ++c) sum += w.v[c] * scale * load4(x + j + 4 * c) * (split.norm ? load4(split.norm + j + 4 * c) : 1.0f);
    }
    if (is_same_v<E, bfloat>)
        for (; j < end; ++j) sum.x += as_type<float>(uint(((device const ushort*)W)[size_t(r) * at.columns + j]) << 16) * x[j] * (split.norm ? split.norm[j] : 1.0f);
    done(token, r, dot(sum, 1.0f) * split.again[token]);
}

// Rows r0 .. r0 + 31 by columns begin .. end - 1, for `tokens` tokens from t0 on; `begin` is a multiple of C. X: half for the two
// halves of `split`, or bfloat for an array of that in its place. done(token, row, sum) is called once for each result, by the lane
// that has it; the sum is without the factor of the matrix and times the token's 2^-e.
template <typename E, typename X, int G, int T, int C, typename Done>
inline void tile(threadgroup TileMemory<E, G, T, C>& memory, device const uchar* W, thread const MatrixAt& at, int r0, int begin, int end, int t0,
                 int tokens, thread const Split& split, int sg, int lane, Done done) {
    constexpr bool TWO = is_same_v<X, half>, PLACE = is_same_v<E, bfloat> && G == 1;
    typedef tensor<device X, Size, tensor_inline> Left;
    typedef conditional_t<PLACE, device E*, threadgroup E*> Weights;
    typedef conditional_t<PLACE, tensor<device E, Size, tensor_inline>, tensor<threadgroup E, Size, tensor_inline>> Right;
    constexpr auto shape = matmul2d_descriptor(T, 32, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    auto sums = product.template get_destination_cooperative_tensor<Left, Right, float>();
    const int rows = min(32, at.rows - r0), step = PLACE ? 2 * C : C, width = TYPE == Q8_0 ? 32 : step;
    device X* const x = (device X*)split.halves + size_t(t0) * split.stride;
    // A bit for each token to be done again. Read in the last loop instead, this took up to a fifth of the time of small matrices
    const uint again = TWO ? simd_or(lane < tokens && split.again[t0 + lane] != 0.0f ? 1u << lane : 0u) : 0;
    float total[T];
    UNROLL
    for (int i = 0; i < T; ++i) total[i] = 0.0f;
#define BARRIER                                                 \
    if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup); \
    else if (!PLACE) simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j0 = begin; j0 < end; j0 += step) {
        const int columns = min(step, end - j0);
        if (!PLACE && lane < rows)
            UNROLL
            for (int u = sg; u < C / 16; u += G)
                if (16 * u < columns)
                    decode16<E>(W, at, r0 + lane, j0 + 16 * u, memory.weights[lane] + 4 * u, &memory.of_row[TYPE == Q8_0 ? u / 2 : 0][lane], &memory.rests[u / 2][lane]);
        if (TYPE == Q4_K && lane < tokens) {
            UNROLL
            for (int i = 0; i < C / 32; ++i)
                if (32 * i < columns) memory.of_token[sg][i][lane] = split.sums[(t0 + lane) * size_t(split.stride / 32) + j0 / 32 + i];
        }
        BARRIER
        if (tokens > 0) {
            for (int c = 0; c < columns; c += width) {
                const Size size(min(width, columns - c), tokens);
                Weights w;
                if constexpr (PLACE) w = (device E*)W + size_t(r0) * at.columns + j0 + c;
                else w = (threadgroup E*)memory.weights + c;
                Right right(w, Size(size.extent(0), rows), Stride({1, PLACE ? at.columns : C}));
                UNROLL
                for (ushort i = 0; i < T; ++i) sums[i] = 0.0f;
                Left first(x + j0 + c, size, Stride({1, split.stride}));
                product.run(first, right, sums);
                if (TWO) {
                    Left second(x + split.plane + j0 + c, size, Stride({1, split.stride}));
                    product.run(second, right, sums);
                }
                UNROLL
                for (ushort i = 0; i < T; ++i) {
                    if (TYPE == Q8_0 || TYPE == Q4_K) total[i] = fma(memory.of_row[c / 32][sums.get_multidimensional_index(i)[0]], sums[i], total[i]);
                    else total[i] += sums[i];
                }
            }
            if (TYPE == Q4_K)
                UNROLL
                for (int g = 0; g < C / 32; ++g) {
                    if (32 * g >= columns) break;
                    UNROLL
                    for (ushort i = 0; i < T; ++i) {
                        const auto place = sums.get_multidimensional_index(i);
                        total[i] = fma(memory.rests[g][place[0]], memory.of_token[sg][g][place[1]], total[i]);
                    }
                }
        }
        BARRIER
    }
#undef BARRIER
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        const int token = place[1];
        // Only one of the two may be done: the result may replace what `done` adds to it
        if (int(place[0]) < rows && token < tokens && !(again >> token & 1)) done(t0 + token, r0 + int(place[0]), total[i]);
    }
    if (again == 0) return;
    for (int i = 0; i < tokens; ++i)
        if (again >> i & 1) whole_rows<E>(W, at, r0, begin, end, t0 + i, split, lane, done);
}
#endif
