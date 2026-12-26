// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// A matrix in one of the Gyro trellis formats times float32 activations on Metal. Format: ../../SPEC.md. How to dispatch: gyro_matmul_metal.h.
//
// - A few tokens, gyro_rows: float32 multiply-adds, a lane 32 columns at a time, the decoded weights shared by up to 4 tokens.
// - More, gyro_direct: the tensor operations of the M5, with the weights decoded straight into the registers of an operand.
// - Many, gyro_shared: as well, with the rows unpacked to threadgroup memory for 128 tokens at a time.
//
// The products are taken of the codebook's own float16 numbers, and a block's scale is applied to the sums: no weight is rounded.
// The codebook is copied to threadgroup memory: lookups in constant memory at an index of each lane's own are slow.
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67, engine/metal/kernels/quant.metal (deq_tq, deq_tqp), moe.metal and
// moe_mm.metal (stage_w, mm_down2, mm_down3, mm_gu4): reading the states with windows of 16-bit words around the ring, the codebook in
// threadgroup memory, float32 products for few tokens with every decoded weight shared by several (moe_down); for more the rows of a tile unpacked to float16 in threadgroup memory, or
// decoded in runs of 4 columns into the right operand's registers and shared by tiles of 16 tokens.
// Changed for llm-building-blocks: any width, all six types in every kernel, a matrix instead of a layer's experts, a lane decodes 32
// columns at once, exact weights in the tiles (Strata rounds each to float16), float32 activations as two float16 numbers, splits of
// the columns. The staging loop around the decoding is that of ../../../quantized-matmul/impl/metal-tables (MIT). New here: `decode`.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "gyro_codebook.h"
#include "gyro_matmul_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int TQ2_T = 144, TQK6 = 145, TQP5 = 147, TQP6 = 148;
constant int POINTS = 2048;
template <int F> constexpr constant int BITS = F == TQ2_T ? 8 : F == TQP5 ? 5 : F == TQK6 || F == TQP6 ? 6 : 7;
template <int F> constexpr constant bool PAIRS = F >= TQP5;            // two weights a state
template <int F> constexpr constant int STATES = PAIRS<F> ? 16 : 8;    // for 32 columns
template <int F> constexpr constant int STEP = STATES<F> * BITS<F> / 8;  // bytes for 32 columns
template <int F> constexpr constant int BYTES = 2 + 4 * STEP<F>;       // of a block

inline void copy_table(threadgroup uint* to, int lane, int lanes) {
    for (int i = lane; i < POINTS; i += lanes) to[i] = gyro_codebook[2 * i] | uint(gyro_codebook[2 * i + 1]) << 16;
}

// What multiplies the block's scale in columns 32 i .. 32 i + 31. The hash of a state has the two points in bits 21-31 and 10-20.
template <int F>
inline void unpack(device const uchar* block, int i, threadgroup const uint* table, thread half4* w) {
    device const ushort* q = (device const ushort*)(block + 2);
    uint x[STATES<F>];
    if (F == TQ2_T) {  // the bytes run the other way
        const uint before = block[2 + (8 * i + 31) % 32];
        const uint4 v = uint4(*(device const packed_ushort4*)(q + 4 * i));
        UNROLL
        for (int j = 0; j < 8; ++j) {
            const uint now = v[j / 2] >> 8 * (j % 2) & 255, last = j == 0 ? before : v[max(j - 1, 0) / 2] >> 8 * ((j + 1) % 2) & 255;
            x[j] = last << 8 | now;
        }
    } else {
        constexpr int HALVES = ((STATES<F> - 1) * BITS<F> + 15 + STEP<F> % 2 * 8 + 15) / 16, RING = 2 * STEP<F>;
        constexpr int WORDS = (HALVES + 1) / 2;
        const int first = (3 - i) * STEP<F>;
        uint w32[WORDS + 1];
        UNROLL
        for (int j = 0; j <= WORDS; ++j) w32[j] = 0;
        UNROLL
        for (int j = 0; j < HALVES; ++j) {
            const int at = first / 2 + j;
            w32[j / 2] |= uint(q[at < RING ? at : at - RING]) << 16 * (j % 2);
        }
        if (STEP<F> % 2 && first % 2)
            UNROLL
            for (int j = 0; j < WORDS; ++j) w32[j] = w32[j] >> 8 | w32[j + 1] << 24;
        UNROLL
        for (int j = 0; j < STATES<F>; ++j) {
            const int at = (STATES<F> - 1 - j) * BITS<F>, r = at % 32;
            x[j] = w32[at / 32] >> r;
            if (r > 17) x[j] |= w32[at / 32 + 1] << (32 - r);
        }
    }
    UNROLL
    for (int j = 0; j < 8; ++j) {
        uint2 at;
        if (PAIRS<F>) {
            at = uint2(x[2 * j], x[(2 * j + 1) % STATES<F>]) % 32768 * 0x9E3779B1 >> 21;
        } else {
            at = uint2(x[j] % 32768 * 0x9E3779B1) >> uint2(21, 10) & 2047;
        }
        w[j] = half4(as_type<half2>(table[at.x]), as_type<half2>(table[at.y]));
    }
}
inline float scale_of(device const uchar* block) { return float(*(device const half*)block); }

// ---- A few tokens ----

// L lanes share a row, and T tokens each decoded weight. The 8 simdgroups of a threadgroup share a copy of the table.
template <int F, int T, int L, bool ROUNDED>
kernel void gyro_rows(constant GyroArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const packed_float4* x_all [[buffer(2)]],
                      device float* y [[buffer(3)]], uint2 at [[threadgroup_position_in_grid]], uint thread_ [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint table[POINTS];
    copy_table(table, thread_, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = (at.x * 8 + sg) * (32 / L) + lane / L, t0 = at.y * T, tokens = min(uint(T), a.m - t0);
    device const uchar* row = W + size_t(r < a.n ? r : 0) * (size_t(a.k / 128) * BYTES<F>);
    device const packed_float4* x[T];
    float sum[T];
    UNROLL
    for (uint t = 0; t < T; ++t) {
        x[t] = x_all + size_t(t0 + (t < tokens ? t : 0)) * (a.k / 4);
        sum[t] = 0.0f;
    }
    for (uint g = lane % L; g < a.k / 32; g += L) {
        device const uchar* block = row + g / 4 * BYTES<F>;
        half4 w[8];
        unpack<F>(block, g % 4, table, w);
        float d[T];
        UNROLL
        for (uint t = 0; t < T; ++t) d[t] = 0.0f;
        UNROLL
        for (uint i = 0; i < 8; ++i) {
            const float4 c = float4(w[i]);
            UNROLL
            for (uint t = 0; t < T; ++t) {
                const float4 v = float4(x[t][g * 8 + i]);
                d[t] += dot(c, ROUNDED ? float4(half4(v)) : v);
            }
        }
        const float scale = scale_of(block);
        UNROLL
        for (uint t = 0; t < T; ++t) sum[t] = fma(scale, d[t], sum[t]);
    }
    UNROLL
    for (uint t = 0; t < T; ++t) {
        float s = sum[t];
        UNROLL
        for (ushort o = 1; o < L; o *= 2) s += simd_shuffle_xor(s, o);
        if (lane % L == 0 && r < a.n && t < tokens) y[size_t(t0 + t) * a.n + r] = s;
    }
}

// ---- More tokens ----

kernel void gyro_half(constant GyroArgs& a [[buffer(0)]], device const packed_float4* x [[buffer(2)]], device packed_half4* out [[buffer(4)]],
                      uint2 at [[thread_position_in_grid]]) {
    const size_t i = size_t(at.y) * (a.k / 4) + at.x;
    out[i] = packed_half4(half4(float4(x[i])));
}

// For `mul`: x is the sum of two float16 numbers, the nearest one and the rest, [2][m][k], times a scale by 128 columns, a power of two
// that brings their largest to 2^14 .. 2^15. The tensor operations are much faster on float16 than on float32, and exact sums of both
// parts go to the same float32 number. A threadgroup is a simdgroup with 128 columns.
kernel void gyro_two_halves(constant GyroArgs& a [[buffer(0)]], device const packed_float4* x [[buffer(2)]],
                            device packed_half4* out [[buffer(4)]], device float* scale [[buffer(5)]],
                            uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const size_t block = size_t(at.y) * (a.k / 128) + at.x, i = block * 32 + lane;
    const float4 v = float4(x[i]);
    const float4 m = abs(v);
    const int e = as_type<uint>(simd_max(max(max(m.x, m.y), max(m.z, m.w)))) >> 23;  // the largest is 2^(e - 127) or a little more
    const int up = clamp(127 + 14 - e, -113, 126);
    if (lane == 0) scale[block] = as_type<float>(uint(127 - up) << 23);
    const float4 s = v * as_type<float>(uint(127 + up) << 23);
    const half4 high = half4(s);
    out[i] = packed_half4(high);
    out[size_t(a.m) * (a.k / 4) + i] = packed_half4(half4(s - float4(high)));
}

typedef tensor<device half, dextents<int, 2>, tensor_inline> Left;
inline Left tokens_of(device half* x, int columns, int tokens, uint k) {
    return Left(x, dextents<int, 2>(columns, tokens), array<int, 2>({1, int(k)}));
}

// Columns k .. k + 3 (a multiple of 4) of a row: what multiplies the block's scale.
template <int F>
inline half4 run_of(device const uchar* row, int k, threadgroup const uint* table) {
    device const uchar* block = row + k / 128 * BYTES<F> + 2;
    device const ushort* q = (device const ushort*)block;
    constexpr int STEPS = 4 * STATES<F>, RING = 2 * STEP<F>;
    const auto hash = [&](int t) {
        uint s;
        if (F == TQ2_T) {
            s = uint(block[(t + 31) % 32]) << 8 | block[t];
        } else {
            const int bit = (STEPS - 1 - t) * BITS<F>, at = bit / 16;
            s = (uint(q[at]) | uint(q[at + 1 < RING ? at + 1 : 0]) << 16) >> bit % 16;
        }
        return s % 32768 * 0x9E3779B1;
    };
    const int t = k % 128 / (PAIRS<F> ? 2 : 4);
    const uint x = hash(t), second = PAIRS<F> ? hash(t + 1) >> 21 : x >> 10 & 2047;
    return half4(as_type<half2>(table[x >> 21]), as_type<half2>(table[second]));
}

// A simdgroup computes 32 rows by G * 16 tokens. It decodes 32 columns at a time straight into the registers of the right operand,
// and multiplies G tiles of tokens by them.
template <int F, int G, bool ROUNDED>
kernel void gyro_direct(constant GyroArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* y [[buffer(3)]],
                        device half* x_all [[buffer(4)]], device const float* scale [[buffer(5)]],
                        uint3 at [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int R = 32, T = 16, K = 32, IN = R * K / 32, OUT = T * R / 32;  // IN and OUT: a lane's share of the operand and of the sums
    threadgroup uint table[POINTS];
    copy_table(table, sg * 32 + lane, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r0 = (at.x * 4 + sg) * R, t0 = at.y * (T * G), rows = min(R, int(a.n) - r0), blocks = a.k / 128;
    if (rows <= 0) return;
    const size_t stride = size_t(blocks) * BYTES<F>, rest = size_t(a.m) * a.k;
    device const uchar* first_row = W + size_t(r0) * stride;
    device half* x = x_all + size_t(t0) * a.k;

    constexpr auto shape = matmul2d_descriptor(T, R, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    auto right = product.template get_right_input_cooperative_tensor<half, half, float>();
    typedef decltype(product.template get_destination_cooperative_tensor<Left, decltype(right), float>()) Dots;
    Dots d0 = product.template get_destination_cooperative_tensor<Left, decltype(right), float>();
    Dots d1 = d0;
    // The places of the operand's numbers: runs of 4 columns of a row, and in the second half the same rows 16 columns on. Metal does
    // not promise it, so ask; were it otherwise, the outputs would be NaN.
    ushort2 place[IN / 8], out_place[OUT];
    bool known = right.get_capacity() == IN && d0.get_capacity() == OUT;
    UNROLL
    for (ushort i = 0; i < IN / 8; ++i) {
        const auto p = right.get_multidimensional_index(ushort(4 * i));
        place[i] = ushort2(p[0], p[1]);
        UNROLL
        for (ushort j = 0; j < 8; ++j) {
            const auto o = right.get_multidimensional_index(ushort(4 * i + j % 4 + j / 4 * (IN / 2)));
            known = known && int(o[0]) == int(p[0]) + j % 4 + j / 4 * 16 && int(o[1]) == int(p[1]);
        }
    }
    float total[G][OUT];
    UNROLL
    for (ushort i = 0; i < OUT; ++i) {
        const auto p = d0.get_multidimensional_index(i);
        out_place[i] = ushort2(p[0], p[1]);
        UNROLL
        for (int g = 0; g < G; ++g) total[g][i] = known ? 0.0f : NAN;
    }

    const int first = int(at.z) * blocks / int(grid.z), end = int(at.z + 1) * blocks / int(grid.z);
    for (int b = first; b < end; ++b) {
        UNROLL
        for (ushort i = 0; i < OUT; ++i) {
            d0[i] = 0.0f;
            if (G > 1) d1[i] = 0.0f;
        }
        for (int c = 0; c < 128; c += K) {
            UNROLL
            for (ushort i = 0; i < IN / 8; ++i) {
                device const uchar* row = first_row + size_t(place[i].y < rows ? place[i].y : 0) * stride;
                const int k = b * 128 + c + place[i].x;
                const half4 v = run_of<F>(row, k, table), w = run_of<F>(row, k + 16, table);
                UNROLL
                for (ushort j = 0; j < 4; ++j) right[4 * i + j] = v[j], right[4 * i + j + IN / 2] = w[j];
            }
            const auto multiply = [&](int g, thread Dots& d) {
                const int tokens = min(T, int(a.m) - t0 - g * T);
                if (tokens <= 0) return;
                device half* from = x + size_t(g * T) * a.k + b * 128 + c;
                Left high = tokens_of(from, K, tokens, a.k), low = tokens_of(from + rest, K, tokens, a.k);
                product.run(high, right, d);
                if (!ROUNDED) product.run(low, right, d);
            };
            multiply(0, d0);
            if (G > 1) multiply(1, d1);
        }
        UNROLL
        for (ushort i = 0; i < OUT; ++i) {
            const float d = out_place[i].x < rows ? scale_of(first_row + out_place[i].x * stride + b * BYTES<F>) : 0.0f;
            UNROLL
            for (int g = 0; g < G; ++g) {
                const int t = t0 + g * T + out_place[i].y;
                float s = g == 0 ? d0[i] : d1[i];
                if (!ROUNDED) s *= t < int(a.m) ? scale[size_t(t) * blocks + b] : 0.0f;
                total[g][i] = fma(d, s, total[g][i]);
            }
        }
    }
    device float* out = y + at.z * (size_t(a.m) * a.n);
    UNROLL
    for (ushort i = 0; i < OUT; ++i) {
        UNROLL
        for (int g = 0; g < G; ++g) {
            const int r = out_place[i].x, t = t0 + g * T + out_place[i].y;
            if (r < rows && t < int(a.m)) out[size_t(t) * a.n + r0 + r] = total[g][i];
        }
    }
}

// A simdgroup computes 32 rows by 32 tokens; the 4 simdgroups of a threadgroup have the same rows, which they unpack together to
// threadgroup memory, 128 columns at a time.
template <int F, bool ROUNDED>
kernel void gyro_shared(constant GyroArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* y [[buffer(3)]],
                        device half* x_all [[buffer(4)]], device const float* scale [[buffer(5)]],
                        uint3 at [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                        uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int R = 32, T = 32;
    threadgroup uint table[POINTS];
    threadgroup half4 codes[R][32];
    threadgroup float of_row[R];

    const int lane = lane_, sg = sg_, r0 = at.x * R, t0 = (at.y * 4 + sg) * T, blocks = a.k / 128;
    const int rows = min(R, int(a.n) - r0), tokens = min(T, int(a.m) - t0);  // tokens may be zero or less in the last threadgroup
    device const uchar* row = W + size_t(r0 + lane) * (size_t(blocks) * BYTES<F>);
    device half* x = x_all + size_t(t0) * a.k;
    const size_t rest = size_t(a.m) * a.k;
    copy_table(table, sg * 32 + lane, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto shape = matmul2d_descriptor(T, R, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<threadgroup half, dextents<int, 2>, tensor_inline> Right;
    auto dots = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[T];
    UNROLL
    for (int i = 0; i < T; ++i) total[i] = 0.0f;

    const int first = int(at.z) * blocks / int(grid.z), end = int(at.z + 1) * blocks / int(grid.z);
    for (int b = first; b < end; ++b) {
        device const uchar* block = row + b * BYTES<F>;
        if (lane < rows) {
            if (sg == 0) of_row[lane] = scale_of(block);
            half4 w[8];
            unpack<F>(block, sg, table, w);
            UNROLL
            for (int j = 0; j < 8; ++j) codes[lane][sg * 8 + j] = w[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tokens > 0) {
            UNROLL
            for (ushort i = 0; i < T; ++i) dots[i] = 0.0f;
            Right right((threadgroup half*)codes, dextents<int, 2>(128, rows), array<int, 2>({1, 128}));
            Left high = tokens_of(x + b * 128, 128, tokens, a.k), low = tokens_of(x + b * 128 + rest, 128, tokens, a.k);
            product.run(high, right, dots);
            if (!ROUNDED) product.run(low, right, dots);
            UNROLL
            for (ushort i = 0; i < T; ++i) {
                const auto place = dots.get_multidimensional_index(i);
                float s = dots[i];
                if (!ROUNDED) s *= int(place[1]) < tokens ? scale[size_t(t0 + place[1]) * blocks + b] : 0.0f;
                total[i] = fma(of_row[place[0]], s, total[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = y + at.z * (size_t(a.m) * a.n);
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = dots.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(t0 + place[1]) * a.n + r0 + place[0]] = total[i];
    }
}

kernel void gyro_add(constant GyroArgs& a [[buffer(0)]], device float* y [[buffer(3)]], device const float* parts [[buffer(6)]],
                     uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint p = 0; p < a.splits; ++p) s += parts[p * (size_t(a.m) * a.n) + i];
    y[i] = s;
}

// ---- Decoding ----

template <int F>
kernel void gyro_decode(device const uchar* W [[buffer(1)]], device packed_float4* w [[buffer(3)]], uint i [[thread_position_in_grid]],
                        uint thread_ [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    threadgroup uint table[POINTS];
    copy_table(table, thread_, threads);  // the last threadgroup may be smaller
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar* block = W + size_t(i / 4) * BYTES<F>;
    half4 c[8];
    unpack<F>(block, i % 4, table, c);
    const float d = scale_of(block);
    UNROLL
    for (uint j = 0; j < 8; ++j) w[size_t(i) * 8 + j] = packed_float4(d * float4(c[j]));
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define ROWS(F, T, L)                                                     \
    KERNEL("gyro_rows_mul_" #F "_" #T "_" #L, gyro_rows<F, T, L, false>) \
    KERNEL("gyro_rows_mul_f16_" #F "_" #T "_" #L, gyro_rows<F, T, L, true>)
#define FORMAT(F)                                                            \
    ROWS(F, 1, 16) ROWS(F, 2, 8) ROWS(F, 2, 16) ROWS(F, 4, 8) ROWS(F, 4, 16) \
    KERNEL("gyro_direct_mul_" #F "_1", gyro_direct<F, 1, false>)             \
    KERNEL("gyro_direct_mul_" #F "_2", gyro_direct<F, 2, false>)             \
    KERNEL("gyro_direct_mul_f16_" #F "_1", gyro_direct<F, 1, true>)          \
    KERNEL("gyro_direct_mul_f16_" #F "_2", gyro_direct<F, 2, true>)          \
    KERNEL("gyro_shared_mul_" #F, gyro_shared<F, false>)                     \
    KERNEL("gyro_shared_mul_f16_" #F, gyro_shared<F, true>)                  \
    KERNEL("gyro_decode_" #F, gyro_decode<F>)
FORMAT(144)
FORMAT(145)
FORMAT(146)
FORMAT(147)
FORMAT(148)
FORMAT(149)
