// A matrix in bitsandbytes' 4-bit types times float32 activations on Metal. Formulas: ../../SPEC.md. How to dispatch: bnb4_matmul_metal.h.
//
// - mul, up to 12 tokens, bn_rows: each code becomes a float32 weight in registers and goes into a multiply-add, a row to a simdgroup.
// - mul, bn_tile: 32 rows are unpacked into threadgroup memory, 128 columns at a time, and multiplied with 32 tokens a simdgroup by the
//   tensor operations of the M5. These multiply bfloat16 and float16 four times as fast as float32. So an entry of the table is the sum of
//   two float16, and an activation of three bfloat16, which hold its float32. Five of the six products count. A block's scale is
//   applied to its sum.
// - mul_f16, bn_tile_f16: the same with weights and activations rounded to one float16 each, and a new sum every 128 columns.
//
// Compile with -fmetal-math-mode=safe: mul_f16 defines the rounding of every step.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "bnb4_matmul_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant bool ROUNDED [[function_constant(0)]];

inline float power(int e) { return as_type<float>(uint(e + 127) << 23); }  // 2^e, for -126 .. 127

// 32 codes, from four words: of the two columns of a byte the first is in its high half.
inline void unpack(device const uint* words, thread uchar4* q) {
    const uint4 v = uint4(*(device const packed_uint4*)words);
    UNROLL
    for (int i = 0; i < 4; ++i) {
        const uchar4 even = as_type<uchar4>(v[i] >> 4 & 0x0f0f0f0f), odd = as_type<uchar4>(v[i] & 0x0f0f0f0f);
        q[2 * i] = uchar4(even.x, odd.x, even.y, odd.y);
        q[2 * i + 1] = uchar4(even.z, odd.z, even.w, odd.w);
    }
}
inline float4 look(constant float* table, uchar4 q) { return float4(table[q.x], table[q.y], table[q.z], table[q.w]); }

// ---- Activations ----

// mul_f16: 2^p of each token, with 2^13 <= 2^-p * (its largest activation) < 2^14
kernel void bn_peak(constant BnArgs& a [[buffer(0)]], device const float* x [[buffer(4)]], device float* powers [[buffer(7)]],
                    uint token [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float all[32];
    float4 high = 0.0f;
    for (uint j = 4 * t; j < uint(a.k); j += 4096) high = max(high, abs(float4(*(device const packed_float4*)(x + size_t(token) * a.k + j))));
    const float peak = simd_max(max(max(high.x, high.y), max(high.z, high.w)));
    if (lane == 0) all[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const float size = simd_max(all[lane]);
    if (lane == 0) powers[token] = size > 0.0f ? power(int(as_type<uint>(size) >> 23) - 127 - 13) : 1.0f;
}

kernel void bn_prepare(constant BnArgs& a [[buffer(0)]], device const float* x [[buffer(4)]], device void* out [[buffer(6)]],
                       device const float* powers [[buffer(7)]], uint2 at [[thread_position_in_grid]]) {
    const size_t i = size_t(at.y) * a.k + 4 * at.x;
    const float4 v = float4(*(device const packed_float4*)(x + i));
    if (ROUNDED) {
        *(device packed_half4*)((device half*)out + i) = half4(v / powers[at.y]);
        return;
    }
    // Three bfloat16, each the nearest to what the ones before leave, halves to the even one.
    device ushort* to = (device ushort*)out + i;
    float4 rest = v;
    UNROLL
    for (int d = 0; d < BN_DIGITS; ++d) {
        const uint4 bits = as_type<uint4>(rest), high = (bits + 0x7fff + (bits >> 16 & 1)) >> 16;
        *(device packed_ushort4*)(to + d * (size_t(a.m) * a.k)) = ushort4(high);
        rest -= as_type<float4>(high << 16);  // exact
    }
}

// ---- mul, a few tokens ----

// A simdgroup computes 2 rows, one after the other; its lanes stride the row's units of 32 columns.
template <int M>
kernel void bn_rows(constant BnArgs& a [[buffer(0)]], device const uint* codes [[buffer(1)]], device const float* scales [[buffer(2)]],
                    constant float* code [[buffer(3)]], device const float* x [[buffer(4)]], device float* y [[buffer(5)]],
                    uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort l [[thread_index_in_simdgroup]]) {
    const int units = a.k / 32;
    for (int r2 = 0; r2 < 2; ++r2) {
        const int row = (tg * 4 + sg) * 2 + r2;
        if (row >= a.n) return;
        float acc[M];
        UNROLL
        for (int i = 0; i < M; ++i) acc[i] = 0.0f;
        for (int u = l; u < units; u += 32) {
            const float scale = scales[size_t(row) * a.blocks + u * 32 / a.block];
            uchar4 q[8];
            unpack(codes + (size_t(row) * units + u) * 4, q);
            float dots[M];
            UNROLL
            for (int i = 0; i < M; ++i) dots[i] = 0.0f;
            UNROLL
            for (int e = 0; e < 4; ++e) {
                const float4 low = look(code, q[2 * e]), high = look(code, q[2 * e + 1]);
                UNROLL
                for (int i = 0; i < M; ++i) {
                    device const packed_float4* xp = (device const packed_float4*)(x + size_t(i) * a.k + u * 32 + e * 8);
                    dots[i] += dot(low, float4(xp[0])) + dot(high, float4(xp[1]));
                }
            }
            UNROLL
            for (int i = 0; i < M; ++i) acc[i] = fma(scale, dots[i], acc[i]);
        }
        UNROLL
        for (int i = 0; i < M; ++i) {
            const float s = simd_sum(acc[i]);
            if (l == 0) y[size_t(i) * a.n + row] = s;
        }
    }
}

// ---- Tiles ----

// G simdgroups unpack 32 rows by 128 columns together, and each multiplies them with 32 tokens.
template <int G>
kernel void bn_tile(constant BnArgs& a [[buffer(0)]], device const uint* codes [[buffer(1)]], device const float* scales [[buffer(2)]],
                    constant float* code [[buffer(3)]], device float* y [[buffer(5)]], device bfloat* x_all [[buffer(6)]],
                    uint3 at [[threadgroup_position_in_grid]], uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int R = 32, T = 32, C = BN_COLUMNS, UNITS = C / 32;
    const int sg = sg_, lane = lane_, r0 = at.x * R, rows = min(R, a.n - r0), t0 = (at.y * G + sg) * T, tokens = min(T, a.m - t0);
    const int begin = at.z * a.piece, end = min(a.k, begin + a.piece);
    threadgroup half4 weights[2][R][C / 4];
    threadgroup float of_row[UNITS][R];  // the scale of each 32 columns
    threadgroup half2 table[16];         // the parts of the table's entries, times 2^up: the largest is in [2^14, 2^15)
    device bfloat* x = x_all + size_t(t0) * a.k;

    const float peak = simd_max(abs(code[lane % 16]));
    const int up = clamp(14 + 127 - int(as_type<uint>(peak) >> 23), -100, 100);
    if (sg == 0 && lane < 16) {
        const float v = code[lane] * power(up);
        const half first = half(v);
        table[lane] = half2(first, half(v - float(first)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto shape = matmul2d_descriptor(T, R, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device bfloat, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<threadgroup half, dextents<int, 2>, tensor_inline> Right;
    auto sums = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[T];
    UNROLL
    for (ushort i = 0; i < T; ++i) total[i] = 0.0f;
    for (int j0 = begin; j0 < end; j0 += C) {
        const int columns = min(C, end - j0);
        if (lane < rows) {
            UNROLL
            for (int u = sg; u < UNITS; u += G) {  // 32 columns of a row
                const int j = j0 + 32 * u;
                if (j >= end) break;
                uchar4 q[8];
                unpack(codes + (size_t(r0 + lane) * (a.k / 32) + j / 32) * 4, q);
                of_row[u][lane] = scales[size_t(r0 + lane) * a.blocks + j / a.block];
                UNROLL
                for (int i = 0; i < 8; ++i) {
                    const half2 v0 = table[q[i].x], v1 = table[q[i].y], v2 = table[q[i].z], v3 = table[q[i].w];
                    weights[0][lane][8 * u + i] = half4(v0.x, v1.x, v2.x, v3.x);
                    weights[1][lane][8 * u + i] = half4(v0.y, v1.y, v2.y, v3.y);
                }
            }
        }
        if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tokens > 0) {
            for (int c = 0; c < columns; c += a.step) {  // columns that have one scale
                const int width = min(a.step, columns - c), u = c / 32;
                UNROLL
                for (ushort i = 0; i < T; ++i) sums[i] = 0.0f;
                UNROLL
                for (int d = BN_DIGITS - 1; d >= 0; --d) {  // the smallest parts first; the last ones' product counts for nothing
                    Left left(x + d * (size_t(a.m) * a.k) + j0 + c, dextents<int, 2>(width, tokens), array<int, 2>({1, a.k}));
                    UNROLL
                    for (int p = d == BN_DIGITS - 1 ? 0 : 1; p >= 0; --p) {
                        Right right((threadgroup half*)weights[p] + c, dextents<int, 2>(width, rows), array<int, 2>({1, C}));
                        product.run(left, right, sums);
                    }
                }
                UNROLL
                for (ushort i = 0; i < T; ++i) total[i] = fma(of_row[u][sums.get_multidimensional_index(i)[0]], sums[i], total[i]);
            }
        }
        if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = y + (at.z * size_t(a.m) + t0) * a.n + r0;
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(place[1]) * a.n + place[0]] = total[i] * power(-up);
    }
}

// The same with weights and activations rounded to float16.
template <int G>
kernel void bn_tile_f16(constant BnArgs& a [[buffer(0)]], device const uint* codes [[buffer(1)]], device const float* scales [[buffer(2)]],
                        constant float* code [[buffer(3)]], device float* y [[buffer(5)]], device half* x_all [[buffer(6)]],
                        device const float* powers [[buffer(7)]], uint3 at [[threadgroup_position_in_grid]],
                        uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int R = 32, T = 32, C = BN_COLUMNS, UNITS = C / 32;
    const int sg = sg_, lane = lane_, r0 = at.x * R, rows = min(R, a.n - r0), t0 = (at.y * G + sg) * T, tokens = min(T, a.m - t0);
    const int begin = at.z * a.piece, end = min(a.k, begin + a.piece);
    threadgroup half4 weights[R][C / 4];
    device half* x = x_all + size_t(t0) * a.k;

    constexpr auto shape = matmul2d_descriptor(T, R, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device half, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<threadgroup half, dextents<int, 2>, tensor_inline> Right;
    auto sums = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[T];
    UNROLL
    for (ushort i = 0; i < T; ++i) total[i] = 0.0f;
    for (int j0 = begin; j0 < end; j0 += C) {
        const int columns = min(C, end - j0);
        if (lane < rows) {
            UNROLL
            for (int u = sg; u < UNITS; u += G) {
                const int j = j0 + 32 * u;
                if (j >= end) break;
                uchar4 q[8];
                unpack(codes + (size_t(r0 + lane) * (a.k / 32) + j / 32) * 4, q);
                const float scale = scales[size_t(r0 + lane) * a.blocks + j / a.block];
                UNROLL
                for (int i = 0; i < 8; ++i) weights[lane][8 * u + i] = half4(look(code, q[i]) * scale);
            }
        }
        if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tokens > 0) {
            Left left(x + j0, dextents<int, 2>(columns, tokens), array<int, 2>({1, a.k}));
            Right right((threadgroup half*)weights, dextents<int, 2>(columns, rows), array<int, 2>({1, C}));
            product.run(left, right, sums);
            UNROLL
            for (ushort i = 0; i < T; ++i) total[i] += sums[i];
        }
        if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = y + (at.z * size_t(a.m) + t0) * a.n + r0;
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(place[1]) * a.n + place[0]] = total[i] * powers[t0 + place[1]];
    }
}

kernel void bn_add(constant BnArgs& a [[buffer(0)]], device float* y [[buffer(5)]], device const float* parts [[buffer(8)]],
                   uint i [[thread_position_in_grid]]) {
    const size_t all = size_t(a.m) * a.n;
    float s = 0.0f;
    for (int p = 0; p < a.pieces; ++p) s += parts[p * all + i];
    y[i] = s;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define ROWS(m) KERNEL("bn_rows_" #m, bn_rows<m>)
ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8)
ROWS(9) ROWS(10) ROWS(11) ROWS(12)
KERNEL("bn_tile_1", bn_tile<1>) KERNEL("bn_tile_2", bn_tile<2>) KERNEL("bn_tile_4", bn_tile<4>)
KERNEL("bn_tile_f16_1", bn_tile_f16<1>) KERNEL("bn_tile_f16_2", bn_tile_f16<2>) KERNEL("bn_tile_f16_4", bn_tile_f16<4>)
