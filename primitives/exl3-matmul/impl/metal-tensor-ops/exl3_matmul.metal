// An EXL3 matrix times float32 activations on Metal. Formulas: ../../SPEC.md. How to dispatch: exl3_matmul_metal.h.
//
// The weights are decoded where they are used and never stored: a lane has 8 of a tile's 256 states, whose bits are next to
// each other.
// - A few tokens, exl3_few: float32 multiply-adds, the inputs rotated where they are needed.
// - More, exl3_many: 32 outputs by up to 32 tokens with the tensor operations of the M5. The weights are float16 by
//   definition; the activations are float32, or float16 for mul_f16.
//
// The codebook, the reading of the states and the order in a tile are ExLlamaV3's (MIT, Copyright (c) 2025 Turboderp; see
// LICENSE).
//
// Compile with -fmetal-math-mode=safe: mul_f16 defines the rounding of every step.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "exl3_matmul_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int HALVES [[function_constant(0)]];   // bits of a weight, times two
constant bool ROUNDED [[function_constant(1)]];  // mul_f16
constant float NORM = 0x1.6a09e6p-4f;             // 1 / sqrt(128)

// ---- Weights ----
//
// A tile of 256 states goes to the 32 lanes of a simdgroup, 8 states each: those of a run q = 0 .. 31. They are 4 inputs,
// 2 (q % 4) + {0, 1, 8, 9}, by 2 outputs, q / 4 + {0, 8}.

// Where a lane's states are in a tile: the first bit that they need.
struct Place {
    int word[3];
    uint shift;
};
inline Place place_of(int lane) {
    const int words = 4 * HALVES, first = 4 * HALVES * lane - 16, start = first < 0 ? first + 32 * words : first;
    Place p;
    UNROLL
    for (int i = 0; i < 3; ++i) {
        const int w = start / 32 + i;
        p.word[i] = w < words ? w : w - words;
    }
    p.shift = start % 32;
    return p;
}
inline half value_of(ushort state) {
    const uint x = uint(state) * 0x83dcd12du;
    const ushort2 sum = as_type<ushort2>((x & 0x00ff00ff) + (x >> 8 & 0x00ff00ff));
    return fma(half(ushort(1024 + sum.x + sum.y)), as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));  // rounded once
}
// w[j]: input 2 (lane % 4) + (j & 1) + 8 (j >> 1 & 1), output lane / 4 + 8 (j >> 2).
inline void decode(device const uint* tile, Place p, thread half* w) {
    const bool three = HALVES > 8 || HALVES == 7;  // else two words hold all 16 + 8 bits, wherever they start
    uint a = tile[p.word[0]], b = tile[p.word[1]], c = three ? tile[p.word[2]] : 0;
    // The highest bit of a word is its first. x >> 1 >> (31 - s) is x >> (32 - s), and zero for s = 0.
    a = a << p.shift | b >> 1 >> (31 - p.shift);
    b = b << p.shift | c >> 1 >> (31 - p.shift);
    c = c << p.shift;
    UNROLL
    for (int j = 0; j < 8; ++j) {
        const int at = (j + 1) * HALVES / 2;  // the first of the state's 16 bits
        const uint high = at < 32 ? a : at < 64 ? b : c, low = at < 32 ? b : c;
        const int s = at % 32;
        w[j] = value_of(ushort(s <= 16 ? high >> (16 - s) : high << (s - 16) | low >> (48 - s)));
    }
}

// ---- The rotations ----

// The Hadamard transform of 128 numbers, not normalised: number 32 j + lane is v[j].
inline void butterflies(thread float* v, int lane) {
    UNROLL
    for (int h = 1; h < 32; h *= 2) {
        const bool upper = lane & h;
        UNROLL
        for (int j = 0; j < 4; ++j) {
            const float other = simd_shuffle_xor(v[j], ushort(h));
            v[j] = upper ? other - v[j] : v[j] + other;
        }
    }
    UNROLL
    for (int h = 1; h < 4; h *= 2)
        UNROLL
        for (int j = 0; j < 4; ++j)
            if (!(j & h)) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

// 128 inputs of a token, `x` at the first of the lane's four. Rounded to float16 for mul_f16.
inline void rotate_input(device const float* x, device const half* suh, int lane, thread float* v) {
    UNROLL
    for (int j = 0; j < 4; ++j) v[j] = x[32 * j] * float(suh[32 * j]);
    butterflies(v, lane);
    UNROLL
    for (int j = 0; j < 4; ++j) v[j] = ROUNDED ? float(half(v[j] * NORM)) : v[j] * NORM;
}
kernel void exl3_before(constant Exl3Args& a [[buffer(0)]], device const half* suh [[buffer(2)]], device const float* x [[buffer(4)]],
                        device float* z [[buffer(6)]], uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int first = at.x * EXL3_BLOCK + lane;
    const size_t place = size_t(at.y) * a.k + first;
    float v[4];
    rotate_input(x + place, suh + first, lane, v);
    UNROLL
    for (int j = 0; j < 4; ++j) {
        if (ROUNDED) ((device half*)z)[place + 32 * j] = half(v[j]);
        else z[place + 32 * j] = v[j];
    }
}

kernel void exl3_after(constant Exl3Args& a [[buffer(0)]], device const half* svh [[buffer(3)]], device float* y [[buffer(5)]],
                       device const float* part [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const size_t row = size_t(at.y) * a.n;
    const int first = at.x * EXL3_BLOCK + lane;
    float v[4];
    UNROLL
    for (int j = 0; j < 4; ++j) v[j] = 0.0f;
    for (int p = 0; p < a.pieces; ++p)
        UNROLL
        for (int j = 0; j < 4; ++j) v[j] += part[p * (size_t(a.m) * a.n) + row + first + 32 * j];
    butterflies(v, lane);
    UNROLL
    for (int j = 0; j < 4; ++j) y[row + first + 32 * j] = v[j] * NORM * float(svh[first + 32 * j]);
}

// ---- A few tokens ----

// A threadgroup multiplies T tokens with 128 outputs of a piece of the inputs. Its 8 simdgroups rotate 8 blocks of 128
// inputs, those of T tokens, and then each has 16 of the outputs.
template <int T>
kernel void exl3_few(constant Exl3Args& a [[buffer(0)]], device const uint* tiles [[buffer(1)]], device const half* suh [[buffer(2)]],
                     device const float* x [[buffer(4)]], device float* part [[buffer(7)]], uint3 at [[threadgroup_position_in_grid]],
                     uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int BLOCKS = 8 / T, AT_ONCE = BLOCKS * EXL3_BLOCK / 16;  // tiles
    threadgroup float2 z[T][BLOCKS * EXL3_BLOCK / 2];
    const int sg = sg_, lane = lane_, column = at.y * (EXL3_BLOCK / 16) + sg, across = a.k / 16;
    const int begin = at.x * a.piece / 16, end = min(across, begin + a.piece / 16), t0 = at.z * T;
    const Place place = place_of(lane);
    float sum[T][2];
    UNROLL
    for (int t = 0; t < T; ++t) sum[t][0] = sum[t][1] = 0.0f;
    device const uint* tile = tiles + (size_t(column) * across + begin) * (4 * HALVES);
    for (int from = begin; from < end; from += AT_ONCE) {
        {
            const int t = sg / BLOCKS, first = from * 16 + sg % BLOCKS * EXL3_BLOCK + lane;
            if (first < 16 * end && t0 + t < a.m) {
                float v[4];
                rotate_input(x + size_t(t0 + t) * a.k + first, suh + first, lane, v);
                UNROLL
                for (int j = 0; j < 4; ++j) ((threadgroup float*)z[t])[sg % BLOCKS * EXL3_BLOCK + lane + 32 * j] = v[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int count = min(AT_ONCE, end - from);
        for (int i = 0; i < count; ++i, tile += 4 * HALVES) {
            half w[8];
            decode(tile, place, w);
            UNROLL
            for (int t = 0; t < T; ++t) {
                const float4 v = float4(z[t][8 * i + lane % 4], z[t][8 * i + lane % 4 + 4]);
                UNROLL
                for (int o = 0; o < 2; ++o)
                    sum[t][o] += fma(v.w, float(w[4 * o + 3]), fma(v.z, float(w[4 * o + 2]), fma(v.y, float(w[4 * o + 1]), v.x * float(w[4 * o]))));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    UNROLL
    for (int t = 0; t < T; ++t) {
        if (t0 + t >= a.m) break;
        UNROLL
        for (int o = 0; o < 2; ++o) {
            float s = sum[t][o];
            s += simd_shuffle_xor(s, ushort(1));
            s += simd_shuffle_xor(s, ushort(2));
            if (lane % 4 == 0) part[(at.x * size_t(a.m) + t0 + t) * a.n + column * 16 + lane / 4 + 8 * o] = s;
        }
    }
}

// ---- More tokens ----

// G simdgroups decode 64 inputs by 32 outputs together, and each multiplies them with T tokens. While they do, the next ones
// are not touched: there are two such tiles in turns.
template <int G, int T, typename Z>
kernel void exl3_many(constant Exl3Args& a [[buffer(0)]], device const uint* tiles [[buffer(1)]], device Z* z [[buffer(6)]],
                      device float* part [[buffer(7)]], uint3 at [[threadgroup_position_in_grid]], uint sg_ [[simdgroup_index_in_threadgroup]],
                      uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int INPUTS = 64, OUTPUTS = 32, TILES = INPUTS / 16 * (OUTPUTS / 16);
    threadgroup half weights[2][INPUTS][OUTPUTS];
    const int sg = sg_, lane = lane_, across = a.k / 16, columns = at.y * (OUTPUTS / 16);
    const int begin = at.x * a.piece, end = min(a.k, begin + a.piece), t0 = (at.z * G + sg) * T, tokens = min(T, a.m - t0);
    const Place place = place_of(lane);

    constexpr auto shape = matmul2d_descriptor(T, OUTPUTS, INPUTS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device Z, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<threadgroup half, extents<int, OUTPUTS, INPUTS>, tensor_inline> Right;
    auto sums = product.template get_destination_cooperative_tensor<Left, Right, float>();
    UNROLL
    for (ushort i = 0; i < T * OUTPUTS / 32; ++i) sums[i] = 0.0f;
    int turn = 0;
    for (int i0 = begin; i0 < end; i0 += INPUTS, turn ^= 1) {
        UNROLL
        for (int s = 0; s < TILES / G; ++s) {
            const int tile = sg + s * G, row = tile / 2, column = tile % 2;
            half w[8];
            decode(tiles + (size_t(columns + column) * across + i0 / 16 + row) * (4 * HALVES), place, w);
            UNROLL
            for (int j = 0; j < 8; ++j)
                weights[turn][16 * row + 2 * (lane % 4) + (j & 1) + 8 * (j >> 1 & 1)][16 * column + lane / 4 + 8 * (j >> 2)] = w[j];
        }
        if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tokens <= 0) continue;
        Left left(z + size_t(t0) * a.k + i0, dextents<int, 2>(INPUTS, tokens), array<int, 2>({1, a.k}));
        Right right((threadgroup half*)weights[turn], extents<int, OUTPUTS, INPUTS>());
        product.run(left, right, sums);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = part + (at.x * size_t(a.m) + t0) * a.n + at.y * OUTPUTS;
    UNROLL
    for (ushort i = 0; i < T * OUTPUTS / 32; ++i) {
        const auto p = sums.get_multidimensional_index(i);
        if (int(p[1]) < tokens) out[size_t(p[1]) * a.n + p[0]] = sums[i];
    }
}

// ---- decode and rows_first ----

// A simdgroup a tile.
kernel void exl3_decode(constant Exl3Args& a [[buffer(0)]], device const uint* trellis [[buffer(1)]], device half* r [[buffer(5)]],
                        uint2 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    threadgroup half tile[16][16];
    const int lane = lane_;
    half w[8];
    decode(trellis + (size_t(at.y) * (a.n / 16) + at.x) * (4 * HALVES), place_of(lane), w);
    UNROLL
    for (int j = 0; j < 8; ++j) tile[2 * (lane % 4) + (j & 1) + 8 * (j >> 1 & 1)][lane / 4 + 8 * (j >> 2)] = w[j];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half4* out = (device half4*)(r + (size_t(at.y) * 16 + lane / 2) * a.n + at.x * 16 + lane % 2 * 8);
    threadgroup const half4* row = (threadgroup const half4*)tile[lane / 2] + lane % 2 * 2;
    out[0] = row[0];
    out[1] = row[1];
}

// 16 bytes a thread: thread (i, c, r) those of number i of the tile of output c and input r.
kernel void exl3_rows_first(constant Exl3Args& a [[buffer(0)]], device const uint4* trellis [[buffer(1)]], device uint4* tiles [[buffer(5)]],
                            uint3 at [[thread_position_in_grid]]) {
    tiles[(size_t(at.y) * (a.k / 16) + at.z) * HALVES + at.x] = trellis[(size_t(at.z) * (a.n / 16) + at.y) * HALVES + at.x];
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
KERNEL("exl3_few_1", exl3_few<1>) KERNEL("exl3_few_2", exl3_few<2>) KERNEL("exl3_few_4", exl3_few<4>)
#define MANY(G, T)                                                            \
    KERNEL("exl3_many_" #G "_" #T, exl3_many<G, T, float>)                    \
    KERNEL("exl3_many_f16_" #G "_" #T, exl3_many<G, T, half>)
MANY(1, 16) MANY(1, 32) MANY(2, 32) MANY(4, 32)
