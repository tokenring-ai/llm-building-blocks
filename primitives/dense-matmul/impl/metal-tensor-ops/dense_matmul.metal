// A float32, float16 or bfloat16 matrix times float32 activations on Metal. Formulas: ../../SPEC.md. How to dispatch:
// dense_matmul_metal.h.
//
// - Few tokens, dm_rows and dm_rows_f32: float32 multiply-adds, a row to a simdgroup.
// - Else dm_tile: 32 rows by 16 or 32 tokens with the tensor operations of the M5, both operands read from where they lie. These
//   multiply bfloat16 and float16 four times as fast as float32. So dm_split makes three bfloat16 of an activation for mul, which
//   hold it exactly, and one or two for mul_bf16 and mul_bf16x2. Only float32 weights, and bfloat16 ones with fewer tokens,
//   where reading takes longer than multiplying, meet the float32 activations themselves.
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

// A simdgroup computes 32 rows by T tokens over a piece of the columns. DIGITS: bfloat16 numbers an activation, or 0 for its float32.
template <typename E, int DIGITS>
kernel void dm_tile(constant DmArgs& a [[buffer(0)]], device E* W [[buffer(1)]], device float* x_float [[buffer(2)]],
                    device float* y [[buffer(3)]], device bfloat* x_digits [[buffer(4)]], uint3 at [[threadgroup_position_in_grid]]) {
    // Tiles of 8 tokens would do for float32, but of two bfloat16 operands the compiler (Metal 32023) makes wrong products then.
    constexpr int R = 32, T = DIGITS ? 32 : 16, SUM = DIGITS ? DM_SUM : DM_SUM_FLOAT;
    typedef conditional_t<DIGITS == 0, float, bfloat> X;
    const int r0 = at.x * R, t0 = at.y * T, rows = min(R, a.n - r0), tokens = min(T, a.m - t0);
    const int begin = at.z * a.piece, end = min(a.k, begin + a.piece);
    device X* x = DIGITS ? (device X*)x_digits : (device X*)x_float;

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
        for (int d = 0; d < max(DIGITS, 1); ++d) {
            Left left(x + (d * size_t(a.m) + t0) * a.k + j, dextents<int, 2>(columns, tokens), array<int, 2>({1, a.k}));
            product.run(left, right, sums);
        }
        UNROLL
        for (ushort i = 0; i < T; ++i) total[i] += sums[i];
    }
    device float* out = y + (at.z * size_t(a.m) + t0) * a.n + r0;
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(place[1]) * a.n + place[0]] = total[i];
    }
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
KERNEL("dm_tile_f32_0", dm_tile<float, 0>)
KERNEL("dm_tile_f16_3", dm_tile<half, 3>)
KERNEL("dm_tile_bf16_0", dm_tile<bfloat, 0>)
KERNEL("dm_tile_bf16_1", dm_tile<bfloat, 1>)
KERNEL("dm_tile_bf16_2", dm_tile<bfloat, 2>)
KERNEL("dm_tile_bf16_3", dm_tile<bfloat, 3>)
