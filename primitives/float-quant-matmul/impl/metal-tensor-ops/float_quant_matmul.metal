// An NVFP4 or FP8 matrix times float32 activations on Metal. Formulas: ../../SPEC.md. How to dispatch:
// float_quant_matmul_metal.h.
//
// - A few tokens, fqm_rows: float32 multiply-adds, a lane 32 columns at a time.
// - More, fqm_tile: 32 rows by up to 32 tokens with the tensor operations of the M5, 128 columns a product.
//
// float16 holds every FP8 number exactly, and every product of an FP4 number and an FP8 scale too: six bits
// between 2^-10 and 2688. So the codes are unpacked to float16, an NVFP4 group's scale included, and the scales in
// float32 are applied to the sums: no weight is rounded. The activations of mul stay float32. The rounded ones of
// mul_quant are such numbers themselves and are multiplied as float16, their scales apart.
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
enum { NVFP4 = 0, FP8_TENSOR = 1, FP8_ROW = 2, FP8_BLOCK = 3 };
constant int PIECE = 128;  // columns that share all float32 scales

// ---- Weights ----

// The bits of an FP8 number in the places of float16's: the exponent's bias differs by 8, for subnormal ones as well.
inline half4 e4m3(uchar4 code) {
    const ushort4 c = ushort4(code), size = c & 127;
    const half4 v = as_type<half4>(size << 7 | (c & 128) << 8) * 256.0h;
    return select(v, half4(NAN), size == 127);
}
inline half4 e2m1(ushort4 code) { return as_type<half4>((code & 7) << 9 | (code & 8) << 12) * 16384.0h; }

// Columns j .. j + 15 of a row; zeros from column k on.
inline void unpack(device const uchar* row, device const uchar* scales, int j, int k, thread half4* w) {
    if (FORMAT == NVFP4) {
        const uint2 q = uint2(*(device const packed_uint2*)(row + j / 2));
        const half s = e4m3(uchar4(scales[j / 16])).x;
        UNROLL
        for (int i = 0; i < 4; ++i) w[i] = s * e2m1(ushort4(q[i / 2] >> 16 * (i % 2)) >> ushort4(0, 4, 8, 12) & 15);
    } else if (SIXTEENS) {
        const uint4 q = uint4(*(device const packed_uint4*)(row + j));
        UNROLL
        for (int i = 0; i < 4; ++i) w[i] = e4m3(as_type<uchar4>(q[i]));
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
inline size_t row_bytes(constant FqmArgs& a) { return FORMAT == NVFP4 ? a.k / 2 : a.k; }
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
    constexpr auto shape = matmul2d_descriptor(T, R, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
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

kernel void fqm_add(constant FqmArgs& a [[buffer(0)]], device float* y [[buffer(4)]], device const float* parts [[buffer(7)]],
                    uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint p = 0; p < a.splits; ++p) s += parts[p * (size_t(a.m) * a.n) + i];
    y[i] = s;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
KERNEL("fqm_round", fqm_prepare<float, true>)
KERNEL("fqm_codes", fqm_prepare<half, false>)
KERNEL("fqm_tile_mul_16", fqm_tile<16, float>)
KERNEL("fqm_tile_mul_32", fqm_tile<32, float>)
KERNEL("fqm_tile_mul_quant_16", fqm_tile<16, half>)
KERNEL("fqm_tile_mul_quant_32", fqm_tile<32, half>)
