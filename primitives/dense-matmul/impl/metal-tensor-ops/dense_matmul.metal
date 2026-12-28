// A float32, float16 or bfloat16 matrix times float32 activations on Metal. Formulas: ../../SPEC.md. How to dispatch:
// dense_matmul_metal.h.
//
// - Few tokens, dm_rows and dm_rows_f32: float32 multiply-adds, a row to a simdgroup.
// - Else dm_tile: 32 rows by 16 or 32 tokens with the tensor operations of the M5, both operands read from where they lie. These
//   multiply bfloat16 and float16 four times as fast as float32, also one with the other. So dm_split_halves makes two float16 of an
//   activation for mul, and dm_split one or two bfloat16 for mul_bf16 and mul_bf16x2. Only float32 weights, and bfloat16 ones
//   with fewer tokens, where reading takes longer than multiplying, meet the float32 activations themselves.
//
// Compile with -fmetal-math-mode=safe: the NaN have to arrive.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "dense_matmul_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int ROUNDED [[function_constant(0)]];  // dm_rows: 0 mul, 1 mul_bf16, 2 mul_bf16x2

// ---- Activations ----

// The bits of the nearest bfloat16, halves to the even one.
template <typename U>
inline U nearest(U bits) {
    const U size = bits & 0x7fffffff;
    return select((bits + 0x7fff + (bits >> 16 & 1)) >> 16, U(0x7fc0), size > 0x7f800000);  // NaN could wrap round to 0
}
inline float4 rounded(float4 v) {
    if (ROUNDED == 0) return v;
    const float4 high = as_type<float4>(nearest(as_type<uint4>(v)) << 16);
    if (ROUNDED == 1) return high;
    return high + as_type<float4>(nearest(as_type<uint4>(v - high)) << 16);  // exact: the low one ends where v does
}
kernel void dm_split(constant DmArgs& a [[buffer(0)]], device const float* x [[buffer(2)]], device ushort* out [[buffer(4)]],
                     uint2 at [[thread_position_in_grid]]) {
    const size_t i = size_t(at.y) * a.k + at.x, all = size_t(a.m) * a.k;
    float rest = x[i];
    for (int d = 0; d < a.digits; ++d) {
        const uint high = nearest(as_type<uint>(rest));
        out[d * all + i] = ushort(high);
        rest -= as_type<float>(high << 16);  // exact
    }
}

// Each 128 columns of a token are first multiplied with a power of two that brings the largest of them to 2^13 .. 2^14. Then two
// float16 together are as close to an activation as a float32 is, down to 2^-16 of that largest one, and within 2^-38 of it below.
// `scales` has what undoes the powers. If more than 3/4 of the 128 lie so far below that they lose digits, it is NaN, and the tile is
// done in float32: the few large ones may meet nothing but zeros. A simdgroup takes 128 columns.
inline float power(int e) { return as_type<float>(uint(e + 127) << 23); }  // -126 <= e <= 127
kernel void dm_split_halves(constant DmArgs& a [[buffer(0)]], device const float* x [[buffer(2)]], device half* out [[buffer(4)]],
                            device float* scales [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort l [[thread_index_in_simdgroup]]) {
    const int group = tg.x * 4 + sg, j = group * DM_SUM + 4 * l, there = a.k - j;
    if (group >= dm_scales(a.k)) return;
    const size_t i = size_t(tg.y) * a.k + j, all = size_t(a.m) * a.k;
    float4 v = 0.0f;
    if (there >= 4) v = *(device const packed_float4*)(x + i);
    else
        UNROLL
        for (int c = 0; c < 3; ++c)
            if (c < there) v[c] = x[i + c];
    const float4 size = abs(v);
    const float peak = simd_max(max(max(size.x, size.y), max(size.z, size.w)));
    const int e = peak > 0.0f ? max(int(as_type<uint>(peak) >> 23) - 127 - 13, -126) : 0;
    v *= power(-e);
    const half4 first = half4(v), second = half4(v - float4(first));  // the difference is exact
    // Below 2^-17 of the peak digits are lost. Their number decides and not what is lost: next to a second idle one, less large,
    // that would seem nothing
    const float2 count = simd_sum(float2(dot(float4(size != 0.0f), 1.0f), dot(float4(size != 0.0f && abs(v) < 0x1p-4f), 1.0f)));
    if (l == 0) scales[size_t(tg.y) * dm_scales(a.k) + group] = count.y * 4 > count.x * 3 ? NAN : power(e);
    if (there >= 4) *(device packed_half4*)(out + i) = first, *(device packed_half4*)(out + all + i) = second;
    else
        UNROLL
        for (int c = 0; c < 3; ++c)
            if (c < there) out[i + c] = first[c], out[all + i + c] = second[c];
}

// ---- A few tokens ----

struct Eight {
    float4 a, b;
};
inline Eight eight(device const half* p) { return {float4(half4(*(device const packed_half4*)p)), float4(half4(*(device const packed_half4*)(p + 4)))}; }
inline Eight eight(device const ushort* f) {  // bfloat16: the high half of a float32
    return {as_type<float4>(uint4(f[0], f[1], f[2], f[3]) << 16), as_type<float4>(uint4(f[4], f[5], f[6], f[7]) << 16)};
}
inline float4 four(device const float* p) { return float4(*(device const packed_float4*)p); }
inline float one(device const float* p) { return *p; }
inline float one(device const half* p) { return *p; }
inline float one(device const ushort* p) { return as_type<float>(uint(*p) << 16); }

// A simdgroup computes 2 rows, one after the other; its lanes stride the row's units of 32 columns.
template <typename E, int M>
kernel void dm_rows(constant DmArgs& a [[buffer(0)]], device const E* W [[buffer(1)]], device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort l [[thread_index_in_simdgroup]]) {
    const int units = a.k / 32;
    for (int r2 = 0; r2 < 2; ++r2) {
        const int row = (tg * 4 + sg) * 2 + r2;
        if (row >= a.n) return;
        device const E* w = W + size_t(row) * a.k;
        float acc[M];
        UNROLL
        for (int i = 0; i < M; ++i) acc[i] = 0.0f;
        for (int u = l; u < units; u += 32) {
            UNROLL
            for (int q = 0; q < 4; ++q) {
                const int j = u * 32 + q * 8;
                const Eight v = eight(w + j);
                UNROLL
                for (int i = 0; i < M; ++i) {
                    device const float* xp = x + size_t(i) * a.k + j;
                    acc[i] += dot(v.a, rounded(four(xp))) + dot(v.b, rounded(four(xp + 4)));
                }
            }
        }
        const int j = units * 32 + l;  // what is left of the row, a column a lane
        if (j < a.k) {
            UNROLL
            for (int i = 0; i < M; ++i) acc[i] = fma(one(w + j), rounded(float4(x[size_t(i) * a.k + j])).x, acc[i]);
        }
        UNROLL
        for (int i = 0; i < M; ++i) {
            const float s = simd_sum(acc[i]);
            if (l == 0) y[size_t(i) * a.n + row] = s;
        }
    }
}

// float32 weights: a row a simdgroup, and 4 columns a lane.
template <int M>
kernel void dm_rows_f32(constant DmArgs& a [[buffer(0)]], device const float* W [[buffer(1)]], device const float* x [[buffer(2)]],
                        device float* y [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort l [[thread_index_in_simdgroup]]) {
    const int row = tg * 4 + sg, k4 = a.k / 4;
    if (row >= a.n) return;
    device const float* w = W + size_t(row) * a.k;
    float acc[M];
    UNROLL
    for (int i = 0; i < M; ++i) acc[i] = 0.0f;
    for (int u = l; u < k4; u += 32) {
        const float4 v = four(w + 4 * u);
        UNROLL
        for (int i = 0; i < M; ++i) acc[i] += dot(v, four(x + size_t(i) * a.k + 4 * u));
    }
    const int j = k4 * 4 + l;
    if (j < a.k) {
        UNROLL
        for (int i = 0; i < M; ++i) acc[i] = fma(w[j], x[size_t(i) * a.k + j], acc[i]);
    }
    UNROLL
    for (int i = 0; i < M; ++i) {
        const float s = simd_sum(acc[i]);
        if (l == 0) y[size_t(i) * a.n + row] = s;
    }
}

// ---- Tiles ----

// 32 rows from r0 on by T tokens from t0 on, over columns begin .. end - 1. An activation is the sum of PARTS numbers, a whole x
// apart. scales: of dm_split_halves, or null. False if a result is no finite number. AGAIN: only such results are replaced.
template <int T, int PARTS, int SUM, bool SCALED, bool AGAIN, typename E, typename X>
inline bool tile(constant DmArgs& a, device E* W, device X* x, device const float* scales, int r0, int t0, int begin, int end, device float* out) {
    constexpr int R = 32;
    const int rows = min(R, a.n - r0), tokens = min(T, a.m - t0);
    // Not relaxed_precision (the last false): it rounds float32 activations.
    constexpr auto shape = matmul2d_descriptor(T, R, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device X, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<device E, dextents<int, 2>, tensor_inline> Right;
    auto sums = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[T];
    UNROLL
    for (ushort i = 0; i < T; ++i) total[i] = 0.0f;
    for (int j = begin; j < end; j += SUM) {
        const int columns = min(SUM, end - j);
        UNROLL
        for (ushort i = 0; i < T; ++i) sums[i] = 0.0f;
        Right right(W + size_t(r0) * a.k + j, dextents<int, 2>(columns, rows), array<int, 2>({1, a.k}));
        UNROLL
        for (int d = 0; d < PARTS; ++d) {
            Left left(x + (d * size_t(a.m) + t0) * a.k + j, dextents<int, 2>(columns, tokens), array<int, 2>({1, a.k}));
            product.run(left, right, sums);
        }
        UNROLL
        for (ushort i = 0; i < T; ++i) {
            if (SCALED) {
                const int token = t0 + min(int(sums.get_multidimensional_index(i)[1]), tokens - 1);
                total[i] = fma(sums[i], scales[token * size_t(dm_scales(a.k)) + j / DM_SUM], total[i]);
            } else {
                total[i] += sums[i];
            }
        }
    }
    bool finite = true;
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) {
            device float* to = out + size_t(place[1]) * a.n + place[0];
            if (!AGAIN || !isfinite(*to)) *to = total[i];
            finite = finite && isfinite(total[i]);
        }
    }
    return !SCALED || simd_all(finite);
}
// The first and the last column of a piece, and where its results go.
#define PIECE(T)                                                                                      \
    const int r0 = at.x * 32, t0 = at.y * T, begin = at.z * a.piece, end = min(a.k, begin + a.piece); \
    device float* out = y + (at.z * size_t(a.m) + t0) * a.n + r0;

template <typename E>
kernel void dm_tile(constant DmArgs& a [[buffer(0)]], device E* W [[buffer(1)]], device float* x [[buffer(2)]], device float* y [[buffer(3)]],
                    uint3 at [[threadgroup_position_in_grid]]) {
    PIECE(16)  // 8 would do for float32, but of two bfloat16 operands the compiler (Metal 32023) makes wrong products then
    tile<16, 1, DM_SUM_FLOAT, false, false>(a, W, x, nullptr, r0, t0, begin, end, out);
}
template <int DIGITS>
kernel void dm_tile_rounded(constant DmArgs& a [[buffer(0)]], device bfloat* W [[buffer(1)]], device float* y [[buffer(3)]], device bfloat* x [[buffer(4)]],
                            uint3 at [[threadgroup_position_in_grid]]) {
    PIECE(32)
    tile<32, DIGITS, DM_SUM, false, false>(a, W, x, nullptr, r0, t0, begin, end, out);
}
template <typename E, int T>
kernel void dm_tile_halves(constant DmArgs& a [[buffer(0)]], device E* W [[buffer(1)]], device float* x [[buffer(2)]], device float* y [[buffer(3)]],
                           device half* halves [[buffer(4)]], device const float* scales [[buffer(6)]], uint3 at [[threadgroup_position_in_grid]]) {
    PIECE(T)
    if (!tile<T, 2, DM_SUM, true, false>(a, W, halves, scales, r0, t0, begin, end, out))
        // NaN and infinities, digits lost, or weights so large that they overflow with activations made larger
        tile<T, 1, DM_SUM_FLOAT, false, true>(a, W, x, nullptr, r0, t0, begin, end, out);
}

kernel void dm_add(constant DmArgs& a [[buffer(0)]], device float* y [[buffer(3)]], device const float* parts [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (int p = 0; p < a.pieces; ++p) s += parts[p * (size_t(a.m) * a.n) + i];
    y[i] = s;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define ROWS(m)                                                                                  \
    KERNEL("dm_rows_f32_" #m, dm_rows_f32<m>) KERNEL("dm_rows_f16_" #m, dm_rows<half, m>) \
    KERNEL("dm_rows_bf16_" #m, dm_rows<ushort, m>)
ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8)
KERNEL("dm_tile_f32", dm_tile<float>)
KERNEL("dm_tile_bf16", dm_tile<bfloat>)
KERNEL("dm_rounded_1", dm_tile_rounded<1>)
KERNEL("dm_rounded_2", dm_tile_rounded<2>)
KERNEL("dm_halves_f16_16", dm_tile_halves<half, 16>)
KERNEL("dm_halves_f16_32", dm_tile_halves<half, 32>)
KERNEL("dm_halves_bf16_16", dm_tile_halves<bfloat, 16>)
KERNEL("dm_halves_bf16_32", dm_tile_halves<bfloat, 32>)
