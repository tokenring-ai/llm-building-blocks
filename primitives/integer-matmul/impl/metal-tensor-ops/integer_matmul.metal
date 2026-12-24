// A matrix of grouped integers times float32 activations on Metal. Formulas: ../../SPEC.md. The rows it reads:
// integer_rows.h. How to dispatch: integer_matmul_metal.h.
//
// - mul, up to 8 tokens, ig_rows: each code becomes a float32 weight in registers and goes into a multiply-add, a row to a simdgroup.
// - mul, ig_tile: 32 rows are unpacked into threadgroup memory, 128 columns at a time, and multiplied with 32 tokens a simdgroup by the
//   tensor operations of the M5. These multiply bfloat16 and float16 four times as fast as float32. So a weight is the integer
//   q - z, which float16 holds exactly, and an activation three bfloat16, which hold its float32; a group's scale is applied to its sum.
// - mul_f16, ig_tile_f16: the same with weights and activations rounded to one float16 each, and a new sum every 128 columns.
// - mul_a8, ig_bytes: weights and activations are bytes, and the tensor operations multiply them from where they lie. The sum
//   over all columns is an integer and exact.
//
// Compile with -fmetal-math-mode=safe: the rounded operations define the rounding of every step.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "integer_matmul_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int BITS [[function_constant(0)]];
constant int SCALE [[function_constant(1)]];  // 0 float16, 1 bfloat16, 2 float32
constant int OFFSET [[function_constant(2)]];
constant bool SIGNED [[function_constant(3)]];
constant int OPERATION [[function_constant(4)]];
constant bool ORDERED [[function_constant(5)]];
constant int ACT [[function_constant(6)]];

// ---- Weights ----

inline float number(device const uchar* p, size_t i) {
    if (SCALE == 0) return ((device const half*)p)[i];
    if (SCALE == 1) return as_type<float>(uint(((device const ushort*)p)[i]) << 16);
    return ((device const float*)p)[i];
}
inline float code_of(uint v) { return SIGNED ? float(as_type<char>(uchar(v))) : float(v); }

// A group's scale and what goes with it: the bias, or the zero point.
struct Group {
    float scale, offset;
};
inline Group group_of(constant IgArgs& a, device const uchar* scales, device const uchar* offsets, size_t row, int g) {
    const size_t i = row * a.groups + g;
    Group w = {number(scales, i), 0.0f};
    if (OFFSET == IG_MIDDLE) w.offset = 1 << (BITS - 1);
    if (OFFSET == IG_BIASES) w.offset = number(offsets, i);
    if (OFFSET == IG_ZEROS) {
        device const uint* line = (device const uint*)offsets + row * a.zero_words;
        const uint bit = g * BITS, shift = bit % 32;
        uint v = line[bit / 32] >> shift;
        if (shift + BITS > 32) v |= line[bit / 32 + 1] << (32 - shift);
        w.offset = code_of(v & ((1u << BITS) - 1)) + a.zero_add;
    }
    return w;
}
// Rounded once: q - z is exact.
inline float4 weigh(Group w, float4 q) { return OFFSET == IG_BIASES ? fma(w.scale, q, w.offset) : w.scale * (q - w.offset); }

// As s * (q - z) + rest with an integer z that leaves q - z exact in float16. A bias is split that way too: a sum of codes and a bias
// apart would nearly cancel where the weights are small.
struct Parts {
    float scale, zero, rest;
};
inline Parts parts_of(Group w) {
    if (OFFSET != IG_BIASES) return {w.scale, w.offset, 0.0f};
    const float z = w.scale == 0.0f ? 0.0f : clamp(rint(-w.offset / w.scale), -1024.0f, 1024.0f);
    return {w.scale, z, fma(w.scale, z, w.offset)};
}

// 32 codes, from `BITS` words.
inline void unpack(device const uint* words, thread float4* q) {
    if (BITS == 8) {
        const uint4 low = uint4(*(device const packed_uint4*)words), high = uint4(*(device const packed_uint4*)(words + 4));
        UNROLL
        for (int i = 0; i < 8; ++i) {
            const uint v = i < 4 ? low[i] : high[i - 4];
            q[i] = SIGNED ? float4(as_type<char4>(v)) : float4(as_type<uchar4>(v));
        }
    } else if (BITS == 4) {
        const uint4 v = uint4(*(device const packed_uint4*)words);
        UNROLL
        for (int i = 0; i < 4; ++i) {
            const float4 even = float4(as_type<uchar4>(v[i] & 0x0f0f0f0f)), odd = float4(as_type<uchar4>(v[i] >> 4 & 0x0f0f0f0f));
            q[2 * i] = float4(even.x, odd.x, even.y, odd.y);
            q[2 * i + 1] = float4(even.z, odd.z, even.w, odd.w);
        }
    } else {
        uint v[6];
        UNROLL
        for (int i = 0; i < 6; ++i) v[i] = i < BITS ? words[i] : 0;
        UNROLL
        for (int i = 0; i < 32; ++i) {
            const int bit = i * BITS, word = bit / 32, shift = bit % 32;
            uint c = v[min(word, 5)] >> shift;
            if (shift + BITS > 32) c |= v[min(word + 1, 5)] << ((32 - shift) & 31);
            q[i / 4][i % 4] = float(c & ((1u << BITS) - 1));
        }
    }
}

// ---- Activations ----

// The smallest and the largest activation of each token, 0 among them.
kernel void ig_peak(constant IgArgs& a [[buffer(0)]], device const float* x [[buffer(5)]], device float2* peaks [[buffer(8)]],
                    uint token [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 all[32];
    float4 low = 0.0f, high = 0.0f;
    for (uint j = 4 * t; j < uint(a.k); j += 4096) {
        const float4 v = float4(*(device const packed_float4*)(x + size_t(token) * a.k + j));
        low = min(low, v), high = max(high, v);
    }
    float2 peak(simd_min(min(min(low.x, low.y), min(low.z, low.w))), simd_max(max(max(high.x, high.y), max(high.z, high.w))));
    if (lane == 0) all[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    peak = float2(simd_min(all[lane].x), simd_max(all[lane].y));
    if (lane == 0) peaks[token] = peak;
}

inline float power(int e) { return as_type<float>(uint(e + 127) << 23); }  // 2^e, for -126 .. 127
// p of mul_f16: 2^13 <= 2^-p * peak < 2^14
inline int exponent_of(float2 peak) {
    const float size = max(-peak.x, peak.y);
    return size > 0.0f ? int(as_type<uint>(size) >> 23) - 127 - 13 : 0;
}
// Scale and zero point of mul_a8.
inline float2 rounding_of(constant IgArgs& a, float2 peak) {
    if (ACT >= 2) return float2(a.x_scale, ACT == 3 ? a.x_zero : 0.0f);
    float s = ACT == 1 ? (peak.y - peak.x) / 255.0f : max(-peak.x, peak.y) / 127.5f;
    if (s == 0.0f) s = 0x1p-23f;
    return float2(s, ACT == 1 ? rint(clamp(-128.0f - peak.x / s, -128.0f, 127.0f)) : 0.0f);
}

kernel void ig_prepare(constant IgArgs& a [[buffer(0)]], device const int* order [[buffer(4)]], device const float* x [[buffer(5)]],
                       device void* out [[buffer(7)]], device const float2* peaks [[buffer(8)]], uint2 at [[thread_position_in_grid]]) {
    const size_t row = size_t(at.y) * a.k, i = row + 4 * at.x;
    float4 v;
    if (ORDERED) {
        const int4 from = int4(*(device const packed_int4*)(order + 4 * at.x));
        UNROLL
        for (int e = 0; e < 4; ++e) v[e] = x[row + from[e]];
    } else {
        v = float4(*(device const packed_float4*)(x + i));
    }
    if (OPERATION == IG_MUL) {
        if (a.digits == 0) {  // only to put them in order
            *(device packed_float4*)((device float*)out + i) = v;
            return;
        }
        // Three bfloat16, each the nearest to what the ones before leave, halves to the even one.
        device ushort* to = (device ushort*)out + i;
        float4 rest = v;
        UNROLL
        for (int d = 0; d < IG_DIGITS; ++d) {
            const uint4 bits = as_type<uint4>(rest), high = (bits + 0x7fff + (bits >> 16 & 1)) >> 16;
            *(device packed_ushort4*)(to + d * (size_t(a.m) * a.k)) = ushort4(high);
            rest -= as_type<float4>(high << 16);  // exact
        }
    } else if (OPERATION == IG_MUL_F16) {
        *(device packed_half4*)((device half*)out + i) = half4(v * power(-exponent_of(peaks[at.y])));
    } else {
        const float2 s = rounding_of(a, peaks[at.y]);
        *(device packed_char4*)((device char*)out + i) = char4(rint(clamp(v / s.x + s.y, -128.0f, 127.0f)));
    }
}

// With biases: the sum of each 32 activations. A simdgroup makes four of them.
kernel void ig_sums(constant IgArgs& a [[buffer(0)]], device const float* x [[buffer(5)]], device float* sums [[buffer(10)]],
                    uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int j = at.x * 128 + 4 * lane;
    const float s = j < a.k ? quad_sum(dot(float4(*(device const packed_float4*)(x + size_t(at.y) * a.k + j)), 1.0f)) : 0.0f;
    const float all = s + simd_shuffle_xor(s, ushort(4));
    if (lane % 8 == 0 && j < a.k) sums[size_t(at.y) * (a.k / 32) + j / 32] = all;
}

// ---- mul, a few tokens ----

// A simdgroup computes 2 rows, one after the other; its lanes stride the row's units of 32 columns.
template <int M>
kernel void ig_rows(constant IgArgs& a [[buffer(0)]], device const uint* codes [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                    device const uchar* offsets [[buffer(3)]], device const float* x [[buffer(5)]], device float* y [[buffer(6)]],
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
            const Group w = group_of(a, scales, offsets, row, u * 32 / a.group);
            float4 q[8];
            unpack(codes + size_t(row) * a.row_words + u * BITS, q);
            UNROLL
            for (int e = 0; e < 4; ++e) {
                const float4 low = weigh(w, q[2 * e]), high = weigh(w, q[2 * e + 1]);
                UNROLL
                for (int i = 0; i < M; ++i) {
                    device const packed_float4* xp = (device const packed_float4*)(x + size_t(i) * a.k + u * 32 + e * 8);
                    acc[i] += dot(low, float4(xp[0])) + dot(high, float4(xp[1]));
                }
            }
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
kernel void ig_tile(constant IgArgs& a [[buffer(0)]], device const uint* codes [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                    device const uchar* offsets [[buffer(3)]], device float* y [[buffer(6)]], device bfloat* x_all [[buffer(7)]],
                    device const float* x_sums [[buffer(10)]], uint3 at [[threadgroup_position_in_grid]],
                    uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int R = 32, T = 32, C = IG_COLUMNS, UNITS = C / 32;
    const int sg = sg_, lane = lane_, r0 = at.x * R, rows = min(R, a.n - r0), t0 = (at.y * G + sg) * T, tokens = min(T, a.m - t0);
    const int begin = at.z * a.piece, end = min(a.k, begin + a.piece);
    threadgroup half4 weights[R][C / 4];
    threadgroup float2 of_row[UNITS][R];      // scale and rest of each 32 columns
    threadgroup float of_token[G][UNITS][T];  // the sum of a product's activations, where it begins
    device bfloat* x = x_all + size_t(t0) * a.k;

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
                float4 q[8];
                unpack(codes + size_t(r0 + lane) * a.row_words + j / 32 * BITS, q);
                const Parts w = parts_of(group_of(a, scales, offsets, r0 + lane, j / a.group));
                of_row[u][lane] = float2(w.scale, w.rest);
                UNROLL
                for (int i = 0; i < 8; ++i) weights[lane][8 * u + i] = half4(q[i] - w.zero);
            }
        }
        if (OFFSET == IG_BIASES && lane < tokens) {
            float s = 0.0f;
            UNROLL
            for (int u = UNITS - 1; u >= 0; --u) {  // from the end of each product to its beginning
                if (32 * (u + 1) % a.step == 0) s = 0.0f;
                if (32 * u < columns) s += x_sums[size_t(t0 + lane) * (a.k / 32) + j0 / 32 + u];
                of_token[sg][u][lane] = s;
            }
        }
        if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tokens > 0) {
            for (int c = 0; c < columns; c += a.step) {  // columns that have one scale
                const int width = min(a.step, columns - c), u = c / 32;
                UNROLL
                for (ushort i = 0; i < T; ++i) sums[i] = 0.0f;
                Right right((threadgroup half*)weights + c, dextents<int, 2>(width, rows), array<int, 2>({1, C}));
                UNROLL
                for (int d = 0; d < IG_DIGITS; ++d) {
                    Left left(x + d * (size_t(a.m) * a.k) + j0 + c, dextents<int, 2>(width, tokens), array<int, 2>({1, a.k}));
                    product.run(left, right, sums);
                }
                UNROLL
                for (ushort i = 0; i < T; ++i) {
                    const auto place = sums.get_multidimensional_index(i);
                    const float2 w = of_row[u][place[0]];
                    total[i] = fma(w.x, sums[i], total[i]);
                    if (OFFSET == IG_BIASES) total[i] = fma(w.y, of_token[sg][u][place[1]], total[i]);
                }
            }
        }
        if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = y + (at.z * size_t(a.m) + t0) * a.n + r0;
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(place[1]) * a.n + place[0]] = total[i];
    }
}

// The same with weights and activations rounded to float16.
template <int G>
kernel void ig_tile_f16(constant IgArgs& a [[buffer(0)]], device const uint* codes [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                        device const uchar* offsets [[buffer(3)]], device float* y [[buffer(6)]], device half* x_all [[buffer(7)]],
                        device const float2* peaks [[buffer(8)]], uint3 at [[threadgroup_position_in_grid]],
                        uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int R = 32, T = 32, C = IG_COLUMNS, UNITS = C / 32;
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
                float4 q[8];
                unpack(codes + size_t(r0 + lane) * a.row_words + j / 32 * BITS, q);
                const Group w = group_of(a, scales, offsets, r0 + lane, j / a.group);
                UNROLL
                for (int i = 0; i < 8; ++i) weights[lane][8 * u + i] = half4(weigh(w, q[i]));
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
        if (int(place[0]) < rows && int(place[1]) < tokens)
            out[size_t(place[1]) * a.n + place[0]] = total[i] * power(exponent_of(peaks[t0 + place[1]]));
    }
}

// mul_a8. Any partial sum of bytes over up to 65536 columns fits into an integer.
kernel void ig_bytes(constant IgArgs& a [[buffer(0)]], device char* codes [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                     device const int* row_sums [[buffer(3)]], device float* y [[buffer(6)]], device char* x [[buffer(7)]],
                     device const float2* peaks [[buffer(8)]], uint3 at [[threadgroup_position_in_grid]]) {
    constexpr int R = 32, T = 32;
    const int r0 = at.x * R, t0 = at.y * T, rows = min(R, a.n - r0), tokens = min(T, a.m - t0);
    const int begin = at.z * a.piece, columns = min(a.piece, a.k - begin);
    constexpr auto shape = matmul2d_descriptor(T, R, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> Bytes;
    auto sums = product.get_destination_cooperative_tensor<Bytes, Bytes, int>();
    Bytes left((device int8_t*)x + size_t(t0) * a.k + begin, dextents<int, 2>(columns, tokens), array<int, 2>({1, a.k}));
    Bytes right((device int8_t*)codes + size_t(r0) * a.k + begin, dextents<int, 2>(columns, rows), array<int, 2>({1, a.k}));
    product.run(left, right, sums);
    device int* part = (device int*)y + (at.z * size_t(a.m) + t0) * a.n + r0;
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        if (int(place[0]) >= rows || int(place[1]) >= tokens) continue;
        const size_t to = size_t(place[1]) * a.n + place[0];
        if (a.pieces > 1) {
            part[to] = sums[i];
        } else {
            const float2 s = rounding_of(a, peaks[t0 + place[1]]);
            ((device float*)part)[to] = number(scales, r0 + place[0]) * s.x * float(sums[i] - int(s.y) * row_sums[r0 + place[0]]);
        }
    }
}

kernel void ig_add(constant IgArgs& a [[buffer(0)]], device const uchar* scales [[buffer(2)]], device const int* row_sums [[buffer(3)]],
                   device float* y [[buffer(6)]], device const float2* peaks [[buffer(8)]], device const float* parts [[buffer(9)]],
                   uint i [[thread_position_in_grid]]) {
    const size_t all = size_t(a.m) * a.n;
    if (OPERATION == IG_MUL_A8) {
        int s = 0;
        for (int p = 0; p < a.pieces; ++p) s += ((device const int*)parts)[p * all + i];
        const float2 x = rounding_of(a, peaks[i / a.n]);
        y[i] = number(scales, i % a.n) * x.x * float(s - int(x.y) * row_sums[i % a.n]);
    } else {
        float s = 0.0f;
        for (int p = 0; p < a.pieces; ++p) s += parts[p * all + i];
        y[i] = s;
    }
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define ROWS(m) KERNEL("ig_rows_" #m, ig_rows<m>)
ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8)
KERNEL("ig_tile_1", ig_tile<1>) KERNEL("ig_tile_2", ig_tile<2>) KERNEL("ig_tile_4", ig_tile<4>)
KERNEL("ig_tile_f16_1", ig_tile_f16<1>) KERNEL("ig_tile_f16_2", ig_tile_f16<2>) KERNEL("ig_tile_f16_4", ig_tile_f16<4>)
