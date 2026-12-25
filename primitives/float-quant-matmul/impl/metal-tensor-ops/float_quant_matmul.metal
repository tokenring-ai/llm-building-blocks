// A matrix of NVFP4, FP8, MXFP4 or MXFP8 numbers times float32 activations on Metal. Formulas: ../../SPEC.md. How to dispatch:
// float_quant_matmul_metal.h.
//
// - A few tokens, fqm_rows: float32 multiply-adds, a lane 32 columns at a time.
// - More, fqm_tile: 32 rows by up to 32 tokens with the tensor operations of the M5, 128 columns a product.
//
// float16 holds every FP8 number exactly, and every product of an FP4 number and an FP8 scale too: six bits
// between 2^-10 and 2688. So the codes are unpacked to float16, an NVFP4 group's scale included, and the scales in
// float32 are applied to the sums: no weight is rounded. The activations of mul stay float32. The rounded ones of
// mul_quant are such numbers themselves and are multiplied as float16, their scales apart.
// The MX formats have kernels of their own, for their scales can be anything: see there.
//
// Compile with -fmetal-math-mode=safe: mul_quant defines the rounding of every step, and the NaN have to arrive.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "float_quant_matmul_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int FORMAT [[function_constant(0)]];
constant bool SIXTEENS [[function_constant(1)]];  // k is a multiple of 16
enum { NVFP4 = 0, FP8_TENSOR = 1, FP8_ROW = 2, FP8_BLOCK = 3, MXFP4 = 4, MXFP8 = 5 };
constant bool FOUR_BITS = FORMAT == NVFP4 || FORMAT == MXFP4, MX = FORMAT == MXFP4 || FORMAT == MXFP8;
constant bool MX_CODES [[function_constant(2)]];  // mul_mxfp8
constant int TOKENS [[function_constant(3)]];     // of fqm_rows_mx
constant int PIECE = 128;  // columns that share all float32 scales

// ---- Weights ----

// The bits of an FP8 number in the places of float16's: the exponent's bias differs by 8, for subnormal ones as well.
inline half4 e4m3(uchar4 code) {
    const ushort4 c = ushort4(code), size = c & 127;
    const half4 v = as_type<half4>(size << 7 | (c & 128) << 8) * 256.0h;
    return select(v, half4(NAN), size == 127);
}
inline half4 e2m1(ushort4 code) { return as_type<half4>((code & 7) << 9 | (code & 8) << 12) * 16384.0h; }

// Columns j .. j + 15 of a row; zeros from column k on. The MX formats get `factor` for a scale.
inline void unpack(device const uchar* row, device const uchar* scales, int j, int k, thread half4* w, half factor = 1.0h) {
    if (FOUR_BITS) {
        const uint2 q = uint2(*(device const packed_uint2*)(row + j / 2));
        const half s = MX ? factor : e4m3(uchar4(scales[j / 16])).x;
        UNROLL
        for (int i = 0; i < 4; ++i) w[i] = s * e2m1(ushort4(q[i / 2] >> 16 * (i % 2)) >> ushort4(0, 4, 8, 12) & 15);
    } else if (SIXTEENS) {
        const uint4 q = uint4(*(device const packed_uint4*)(row + j));
        UNROLL
        for (int i = 0; i < 4; ++i) w[i] = MX ? factor * e4m3(as_type<uchar4>(q[i])) : e4m3(as_type<uchar4>(q[i]));
    } else {
        UNROLL
        for (int i = 0; i < 4; ++i) {
            uchar4 q = 0;
            if (j + 4 * i + 4 <= k) {
                q = uchar4(*(device const packed_uchar4*)(row + j + 4 * i));
            } else {
                UNROLL
                for (int e = 0; e < 4; ++e)
                    if (j + 4 * i + e < k) q[e] = row[j + 4 * i + e];
            }
            w[i] = e4m3(q);
        }
    }
}
inline size_t row_bytes(constant FqmArgs& a) { return FOUR_BITS ? a.k / 2 : a.k; }
// What the sum of a piece of a row is multiplied with.
inline float scale_of(constant FqmArgs& a, device const uchar* scales, int row, int piece) {
    device const float* s = (device const float*)scales;
    if (FORMAT == NVFP4) return 1.0f / a.global_scale;
    if (FORMAT == FP8_TENSOR) return s[0];
    if (FORMAT == FP8_ROW) return s[row];
    return s[size_t(row / 128) * ((a.k + PIECE - 1) / PIECE) + piece];
}

// ---- Activations for mul_quant ----

// The nearest number with so many bits of mantissa, halves to the even one; 2^lowest is the smallest normal number.
inline float nearest(float v, int mantissa, int lowest, float largest) {
    v = clamp(v, -largest, largest);
    const int e = max(int(as_type<uint>(v) >> 23 & 255) - 127, lowest) - mantissa;
    return rint(v * as_type<float>(uint(127 - e) << 23)) * as_type<float>(uint(127 + e) << 23);
}

// format 2: the largest activation of a token, into its first scale.
kernel void fqm_peak(constant FqmArgs& a [[buffer(0)]], device const float* x [[buffer(3)]], device float* scales [[buffer(6)]],
                     uint token [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[32];
    float peak = 0.0f;
    for (uint j = t; j < a.k; j += 1024) peak = max(peak, abs(x[size_t(token) * a.k + j]));
    peak = simd_max(peak);
    if (lane == 0) peaks[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    peak = simd_max(peaks[lane]);
    if (lane == 0) scales[size_t(token) * ((a.k + PIECE - 1) / PIECE)] = peak;
}

// 128 activations of a token, a lane four: p is what float16 holds, and the result the scale for all of them.
inline float round_piece(constant FqmArgs& a, device const float* x, float token_peak, int j, thread float4& p) {
    float4 v = 0.0f;
    if (j + 4 <= int(a.k)) {
        v = float4(*(device const packed_float4*)(x + j));
    } else {
        UNROLL
        for (int e = 0; e < 4; ++e)
            if (j + e < int(a.k)) v[e] = x[j + e];
    }
    const float own = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    float s, inner = 1.0f, outer;
    if (FORMAT == NVFP4) {  // 16 columns are four lanes
        inner = nearest(quad_max(own) / 6.0f * a.x_scale, 3, -6, 448.0f);
        s = inner / a.x_scale;
        outer = 1.0f / a.x_scale;
    } else {
        s = FORMAT == FP8_TENSOR ? a.x_scale : (FORMAT == FP8_ROW ? token_peak : simd_max(own)) / 448.0f;
        outer = s;
    }
    UNROLL
    for (int e = 0; e < 4; ++e) p[e] = s > 0.0f ? (FORMAT == NVFP4 ? inner * nearest(v[e] / s, 1, 0, 6.0f) : nearest(v[e] / s, 3, -6, 448.0f)) : 0.0f;
    return outer;
}
template <typename E, bool WHOLE>
kernel void fqm_prepare(constant FqmArgs& a [[buffer(0)]], device const float* x [[buffer(3)]], device E* out [[buffer(5)]],
                        device float* scales [[buffer(6)]], uint2 at [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const size_t row = size_t(at.y) * a.k, of_token = size_t(at.y) * ((a.k + PIECE - 1) / PIECE);
    const int j = at.x * PIECE + lane * 4;
    // The peaks of format 2 lie where the scales go: they stay, and fqm_tile makes the scales of them.
    float4 p;
    const float s = round_piece(a, x + row, FORMAT == FP8_ROW ? scales[of_token] : 0.0f, j, p);
    UNROLL
    for (int e = 0; e < 4; ++e)
        if (j + e < int(a.k)) out[row + j + e] = E(WHOLE ? p[e] * s : p[e]);
    if (!WHOLE && FORMAT != FP8_ROW && lane == 0) scales[of_token + at.x] = s;
}

// ---- A few tokens ----

kernel void fqm_rows(constant FqmArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                     device const float* x_all [[buffer(3)]], device float* y [[buffer(4)]], uint2 at [[threadgroup_position_in_grid]],
                     uint lane_ [[thread_index_in_simdgroup]]) {
    const int lane = lane_, k = a.k, r0 = at.x * FQM_ROWS, rows = min(FQM_ROWS, int(a.n) - r0);
    const size_t stride = row_bytes(a);
    device const float* x = x_all + size_t(at.y) * k;
    float sum[FQM_ROWS];
    UNROLL
    for (int r = 0; r < FQM_ROWS; ++r) sum[r] = 0.0f;
    for (int j = lane * 32; j < k; j += 1024) {
        float4 v[8];
        UNROLL
        for (int i = 0; i < 8; ++i) {
            const int at4 = j + 4 * i;
            v[i] = 0.0f;
            if (at4 + 4 <= k) {
                v[i] = float4(*(device const packed_float4*)(x + at4));
            } else if (!SIXTEENS) {
                UNROLL
                for (int e = 0; e < 4; ++e)
                    if (at4 + e < k) v[i][e] = x[at4 + e];
            }
        }
        UNROLL
        for (int r = 0; r < FQM_ROWS; ++r) {
            if (r >= rows) continue;
            device const uchar* row = W + (r0 + r) * stride;
            float d = 0.0f;
            UNROLL
            for (int h = 0; h < 2; ++h) {
                if (j + 16 * h >= k) continue;
                half4 w[4];
                unpack(row, scales + size_t(r0 + r) * (k / 16), j + 16 * h, k, w);
                UNROLL
                for (int i = 0; i < 4; ++i) d += dot(float4(w[i]), v[4 * h + i]);
            }
            sum[r] = fma(scale_of(a, scales, r0 + r, j / PIECE), d, sum[r]);
        }
    }
    UNROLL
    for (int r = 0; r < FQM_ROWS; ++r) {
        const float s = simd_sum(sum[r]);
        if (lane == r && r < rows) y[size_t(at.y) * a.n + r0 + r] = s;
    }
}

// ---- More tokens ----

// A simdgroup computes 32 rows by T tokens. X: float, or for mul_quant half.
template <int T, typename X>
kernel void fqm_tile(constant FqmArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                     device float* x_float [[buffer(3)]], device float* y [[buffer(4)]], device half* x_codes [[buffer(5)]],
                     device const float* x_scales [[buffer(6)]], uint3 at [[threadgroup_position_in_grid]],
                     uint3 grid [[threadgroups_per_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int R = 32;
    constexpr bool ROUNDED = is_same_v<X, half>;
    threadgroup half4 codes[R][PIECE / 4];
    threadgroup float of_row[R], of_token[T];

    const int lane = lane_, k = a.k, r0 = at.x * R, t0 = at.y * T, pieces = (k + PIECE - 1) / PIECE;
    const int rows = min(R, int(a.n) - r0), tokens = min(T, int(a.m) - t0);
    device const uchar* row = W + size_t(r0 + lane) * row_bytes(a);
    device const uchar* row_scales = scales + size_t(r0 + lane) * (k / 16);
    device X* x = (ROUNDED ? (device X*)x_codes : (device X*)x_float) + size_t(t0) * k;

    // Not relaxed_precision (the last false): it takes float32 activations at about float16's precision.
    constexpr auto shape = matmul2d_descriptor(T, R, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device X, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<threadgroup half, dextents<int, 2>, tensor_inline> Right;
    auto dots = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[T];
    UNROLL
    for (int i = 0; i < T; ++i) total[i] = 0.0f;

    const int first = int(at.z) * pieces / int(grid.z), end = int(at.z + 1) * pieces / int(grid.z);
    for (int b = first; b < end; ++b) {
        const int j0 = b * PIECE, columns = min(PIECE, k - j0);
        if (lane < rows) {
            of_row[lane] = scale_of(a, scales, r0 + lane, b);
            for (int i = 0; i < PIECE / 16; ++i) {
                if (i * 16 >= columns) break;
                half4 w[4];
                unpack(row, row_scales, j0 + 16 * i, k, w);
                UNROLL
                for (int e = 0; e < 4; ++e) codes[lane][4 * i + e] = w[e];
            }
        }
        if (ROUNDED && lane < tokens) {
            device const float* s = x_scales + size_t(t0 + lane) * pieces;
            of_token[lane] = FORMAT == FP8_ROW ? s[0] / 448.0f : s[b];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Left left(x + j0, dextents<int, 2>(columns, tokens), array<int, 2>({1, k}));
        Right right((threadgroup half*)codes, dextents<int, 2>(columns, rows), array<int, 2>({1, PIECE}));
        product.run(left, right, dots);
        UNROLL
        for (ushort i = 0; i < T; ++i) {
            const auto place = dots.get_multidimensional_index(i);
            float scale = of_row[place[0]];
            if (ROUNDED) scale *= of_token[place[1]];
            total[i] = fma(scale, dots[i], total[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = y + at.z * (size_t(a.m) * a.n);
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = dots.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(t0 + place[1]) * a.n + r0 + place[0]] = total[i];
    }
}

// ---- The MX formats ----
//
// The scales are powers of two, one for 32 columns. A few tokens, fqm_rows_mx: as fqm_rows, but the codes are unpacked once for
// all tokens, and a lane has one group at a time. More, fqm_tile_mx: the four groups of a piece differ by powers of two, and
// float16 has room for that. The codes are unpacked as if all groups had one scale, shifted, which is exact as long as no
// number falls below float16's normal ones. The activations of mul_mxfp8 are made so as well. Where groups are farther apart,
// their numbers stay unshifted and the tile multiplies the four groups of the piece one by one. Real weights hardly do that.
//
// The GPU takes subnormal numbers for zero. mul_mxfp8 may have activations around 2^-126 and still is exact, so the sums of a
// token of very small (or large) ones are kept multiplied with 2^lift.

constant int GROUP = 32;  // columns that share a scale
// How far codes are shifted up. 6 * 2^13 and 448 * 2^7 are float16 numbers, but with float32 activations up to 2^110 or so the
// sums of a piece have to stay finite: there the numbers get no larger than those of NVFP4.
constant int HEADROOM = FORMAT == MXFP4 ? (MX_CODES ? 13 : 8) : (MX_CODES ? 7 : 2);
constant int REACH = HEADROOM + (FORMAT == MXFP4 ? 13 : 5);  // 0.5 * 2^-13 and 2^(-9 - 5) are normal float16 numbers

inline float power(int e) { return e < -126 ? 0.0f : as_type<float>(uint(e + 127) << 23); }  // 2^e, e up to 127
inline half half_power(int e) { return as_type<half>(ushort((e + 15) << 10)); }              // e from -14 to 15

inline int lift_of(device const short* exponents, int groups) {  // of a token
    if (exponents[0] >= -60 && exponents[0] <= 20) return 0;  // nearly always. Groups without a number have -126
    int most = -126;
    for (int g = 0; g < groups; ++g) most = max(most, int(exponents[g]));
    return most < -60 ? 30 : most > 60 ? -50 : 0;
}
// v / 2^lift, rounded where that is a subnormal number
inline float lowered(float v, int lift) {
    const float size = abs(v);
    if (lift <= 0 || !(size < power(lift - 126))) return v * power(-lift);
    return as_type<float>(uint(rint(size * power(100) * power(49 - lift))) | (as_type<uint>(v) & 0x80000000));
}

// mul_mxfp8: 128 activations of a token, a lane four, as float16 numbers and an exponent for each group.
kernel void fqm_codes_mx(constant FqmArgs& a [[buffer(0)]], device const float* x [[buffer(3)]], device half* out [[buffer(5)]],
                         device short* exponents [[buffer(6)]], uint2 at [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const int j = at.x * PIECE + lane * 4;
    if (j >= int(a.k)) return;
    const uint4 bits = uint4(*(device const packed_uint4*)(x + size_t(at.y) * a.k + j)), size = bits & 0x7fffffff;
    uint peak = max(max(size.x, size.y), max(size.z, size.w));
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 2));
    peak = max(peak, simd_shuffle_xor(peak, 4));
    // the smallest e with peak <= 448 * 2^e = 1.75 * 2^(e + 8)
    const int e = int(peak >> 23) - 127 - 8 + ((peak & 0x7fffff) > 0x600000);
    const bool live = e >= -126;  // else the group is zero
    float4 p = 0.0f;
    if (live) {
        const float4 v = select(as_type<float4>(size) * power(-e), float4(size) * power(-e - 149), size < 0x800000);
        UNROLL
        for (int i = 0; i < 4; ++i) p[i] = nearest(v[i], 3, -6, 448.0f);
        p = as_type<float4>(as_type<uint4>(p) | (bits & 0x80000000));
    }
    const int most = simd_max(live ? e : -126), least = simd_min(live ? e : 128);
    const int common = most - min(7, most + 126);
    const bool apart = most - least > 12;
    if (live && !apart) p *= power(e - common);
    *(device packed_half4*)(out + size_t(at.y) * a.k + j) = packed_half4(half4(p));
    if (lane % 8 == 0) exponents[(size_t(at.y) * a.k + j) / GROUP] = apart ? (live ? e : most) : common;
}

kernel void fqm_rows_mx(constant FqmArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                        device const float* x [[buffer(3)]], device float* y [[buffer(4)]], device const half* x_codes [[buffer(5)]],
                        device const short* x_scales [[buffer(6)]], uint at [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr int MOST = FQM_FEW_MX(false);
    const int k = a.k, m = a.m, r0 = at * FQM_ROWS, rows = min(FQM_ROWS, int(a.n) - r0), groups = k / GROUP;
    const size_t stride = row_bytes(a);
    int lift[MOST];
    float sum[MOST][FQM_ROWS];
    UNROLL
    for (int t = 0; t < MOST; ++t) {
        lift[t] = MX_CODES && t < TOKENS ? lift_of(x_scales + t * groups, groups) : 0;
        UNROLL
        for (int r = 0; r < FQM_ROWS; ++r) sum[t][r] = 0.0f;
    }
    for (int g = lane; g < groups; g += 32) {
        const int j = g * GROUP;
        half4 w[FQM_ROWS][8];
        float scale[FQM_ROWS];
        UNROLL
        for (int r = 0; r < FQM_ROWS; ++r) {
            const size_t row = r0 + min(r, rows - 1);
            const int s = scales[row * groups + g];
            scale[r] = s == 255 ? NAN : power(max(s, 1) - 127);
            UNROLL
            for (int h = 0; h < 2; ++h) unpack(W + row * stride, scales, j + 16 * h, k, w[r] + 4 * h, s ? 1.0h : 0.5h);
        }
        UNROLL
        for (int t = 0; t < MOST; ++t) {
            if (t >= TOKENS) continue;
            float d[FQM_ROWS];
            UNROLL
            for (int r = 0; r < FQM_ROWS; ++r) d[r] = 0.0f;
            UNROLL
            for (int i = 0; i < 8; ++i) {
                const size_t from = size_t(t) * k + j + 4 * i;
                const float4 v = MX_CODES ? float4(half4(*(device const packed_half4*)(x_codes + from))) : float4(*(device const packed_float4*)(x + from));
                UNROLL
                for (int r = 0; r < FQM_ROWS; ++r) d[r] += dot(float4(w[r][i]), v);
            }
            const float of_token = MX_CODES ? power(x_scales[t * groups + g] + lift[t]) : 1.0f;
            UNROLL
            for (int r = 0; r < FQM_ROWS; ++r) sum[t][r] = fma(scale[r], MX_CODES ? d[r] * of_token : d[r], sum[t][r]);
        }
    }
    UNROLL
    for (int t = 0; t < MOST; ++t) {
        if (t >= TOKENS || t >= m) continue;
        UNROLL
        for (int r = 0; r < FQM_ROWS; ++r) {
            const float s = simd_sum(sum[t][r]);
            if (int(lane) == r && r < rows) y[size_t(t) * a.n + r0 + r] = MX_CODES ? lowered(s, lift[t]) : s;
        }
    }
}

// X: float, or for mul_mxfp8 half.
template <int T, typename X>
kernel void fqm_tile_mx(constant FqmArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                        device float* x_float [[buffer(3)]], device float* y [[buffer(4)]], device half* x_codes [[buffer(5)]],
                        device const short* x_scales [[buffer(6)]], uint3 at [[threadgroup_position_in_grid]],
                        uint3 grid [[threadgroups_per_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int R = 32, GROUPS = PIECE / GROUP;
    constexpr bool ROUNDED = is_same_v<X, half>;
    threadgroup half4 codes[R][PIECE / 4];
    threadgroup float of_row[R], of_token[T];

    const int lane = lane_, k = a.k, r0 = at.x * R, t0 = at.y * T, pieces = (k + PIECE - 1) / PIECE;
    const int rows = min(R, int(a.n) - r0), tokens = min(T, int(a.m) - t0);
    device const uchar* row = W + size_t(r0 + lane) * row_bytes(a);
    device const uchar* row_scales = scales + size_t(r0 + lane) * (k / GROUP);
    device const short* token_scales = x_scales + size_t(t0 + lane) * (k / GROUP);
    device X* x = (ROUNDED ? (device X*)x_codes : (device X*)x_float) + size_t(t0) * k;
    const int lift = ROUNDED && lane < tokens ? lift_of(token_scales, k / GROUP) : 0;

    constexpr auto shape = matmul2d_descriptor(T, R, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device X, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<threadgroup half, dextents<int, 2>, tensor_inline> Right;
    auto dots = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[T];
    UNROLL
    for (int i = 0; i < T; ++i) total[i] = 0.0f;

    const int first = int(at.z) * pieces / int(grid.z), end = int(at.z + 1) * pieces / int(grid.z);
    for (int b = first; b < end; ++b) {
        const int j0 = b * PIECE, columns = min(PIECE, k - j0);
        int4 e = 1, of_groups = 0;  // exponents: of the row's groups + 127, and of the token's
        bool apart = false;
        if (lane < rows) {
            int4 s;
            UNROLL
            for (int g = 0; g < GROUPS; ++g) s[g] = row_scales[b * GROUPS + (g * GROUP < columns ? g : 0)];
            const int4 number = select(s, int4(1), s == 255);
            const int most = max(max(max(number.x, number.y), max(number.z, number.w)), 1);
            const int least = min(min(number.x, number.y), min(number.z, number.w));
            apart = most - least > REACH;
            e = apart ? max(number, 1) : int4(most - min(HEADROOM, most - 1));
            UNROLL
            for (int g = 0; g < GROUPS; ++g) {
                if (g * GROUP >= columns) continue;
                const half factor = s[g] == 255 ? half(NAN) : half_power(number[g] - e[g]);
                UNROLL
                for (int h = 0; h < 2; ++h) {
                    half4 w[4];
                    unpack(row, scales, j0 + g * GROUP + 16 * h, k, w, factor);
                    UNROLL
                    for (int i = 0; i < 4; ++i) codes[lane][g * (GROUP / 4) + 4 * h + i] = w[i];
                }
            }
        }
        if (ROUNDED && lane < tokens) {
            UNROLL
            for (int g = 0; g < GROUPS; ++g) of_groups[g] = token_scales[b * GROUPS + (g * GROUP < columns ? g : 0)];
            apart = apart || any(of_groups != of_groups.x);
        }
        // one product for the piece, or one a group
        const int width = simd_any(apart) ? GROUP : PIECE;
        for (int j = 0; j < columns; j += width) {
            of_row[lane] = power(e[j / GROUP] - 127);
            if (ROUNDED && lane < T) of_token[lane] = power(of_groups[j / GROUP] + lift);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int count = min(width, columns - j);
            Left left(x + j0 + j, dextents<int, 2>(count, tokens), array<int, 2>({1, k}));
            Right right((threadgroup half*)codes + j, dextents<int, 2>(count, rows), array<int, 2>({1, PIECE}));
            product.run(left, right, dots);
            UNROLL
            for (ushort i = 0; i < T; ++i) {
                const auto place = dots.get_multidimensional_index(i);
                total[i] = fma(of_row[place[0]], ROUNDED ? dots[i] * of_token[place[1]] : dots[i], total[i]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup int* lifts = (threadgroup int*)of_row;
    lifts[lane] = lift;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = y + at.z * (size_t(a.m) * a.n);
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = dots.get_multidimensional_index(i);
        const float v = ROUNDED && grid.z == 1 ? lowered(total[i], lifts[place[1]]) : total[i];
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(t0 + place[1]) * a.n + r0 + place[0]] = v;
    }
}

kernel void fqm_add(constant FqmArgs& a [[buffer(0)]], device float* y [[buffer(4)]], device const float* parts [[buffer(7)]],
                    uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint p = 0; p < a.splits; ++p) s += parts[p * (size_t(a.m) * a.n) + i];
    y[i] = s;
}
kernel void fqm_add_mx(constant FqmArgs& a [[buffer(0)]], device float* y [[buffer(4)]], device const short* x_scales [[buffer(6)]],
                       device const float* parts [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint p = 0; p < a.splits; ++p) s += parts[p * (size_t(a.m) * a.n) + i];
    y[i] = lowered(s, lift_of(x_scales + i / a.n * (a.k / GROUP), a.k / GROUP));
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
KERNEL("fqm_round", fqm_prepare<float, true>)
KERNEL("fqm_codes", fqm_prepare<half, false>)
KERNEL("fqm_tile_mul_16", fqm_tile<16, float>)
KERNEL("fqm_tile_mul_32", fqm_tile<32, float>)
KERNEL("fqm_tile_mul_quant_16", fqm_tile<16, half>)
KERNEL("fqm_tile_mul_quant_32", fqm_tile<32, half>)
KERNEL("fqm_tile_mx_mul_16", fqm_tile_mx<16, float>)
KERNEL("fqm_tile_mx_mul_32", fqm_tile_mx<32, float>)
KERNEL("fqm_tile_mx_mul_mxfp8_16", fqm_tile_mx<16, half>)
KERNEL("fqm_tile_mx_mul_mxfp8_32", fqm_tile_mx<32, half>)
