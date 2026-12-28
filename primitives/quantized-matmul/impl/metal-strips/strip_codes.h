// Reading a matrix in strips of 16 rows on Metal: how its numbers are coded, as function constants, and its decoder. The layout
// is described where the strips are written, in the host's `pack`. Kernels and host include this file.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
#endif

// Where a matrix has its sections, in bytes: MatrixAt::bytes from one matrix of a stack to the next.
struct MatrixAt {
    uint64_t scales, offsets, large_scales, large_offsets, codes, bytes;
    int32_t group, groups;  // columns that share a scale, and how many scales that makes in a row
    int32_t steps;          // of 16 columns in a row
    int32_t add;            // to a zero point, or the zero point itself
};

enum CodeKind { CODE_INTEGER, CODE_IQ4 };                                   // IQ4: one of 16 values
enum ScaleKind { SCALE_F16, SCALE_BF16, SCALE_F32, SCALE_U4, SCALE_U6, SCALE_S6, SCALE_I8 };  // S6: 0 .. 63 stand for -32 .. 31
// What is added to scale * code: nothing; -scale * add; -scale * (a stored zero point + add); a bias, a number like the scale; or
// -(a small whole number, coded like the scale) * (a float16 for 256 columns).
enum OffsetKind { OFFSET_NONE, OFFSET_CONSTANT, OFFSET_ZEROS, OFFSET_BIASES, OFFSET_MINIMA };

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int BITS [[function_constant(0)]];        // of a code: 2, 3, 4, 5, 6, 8
constant int CODE [[function_constant(1)]];        // CodeKind
constant bool SIGNED [[function_constant(2)]];     // codes of 8 bits only
constant int SCALE [[function_constant(3)]];       // ScaleKind
constant int OFFSET [[function_constant(4)]];      // OffsetKind
constant bool TWO_PARTS [[function_constant(5)]];  // the scale is a small whole number times a float16 for 256 columns

constant float IQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// 16 codes of a row, four bytes a word. `at`: the first byte of the step. The rows of a strip load neighbouring words.
inline uint4 load_codes(device const uchar* at, uint row) {
    device const uint* word = (device const uint*)at + row;
    if (BITS == 8) return uint4(word[0], word[16], word[32], word[48]);
    if (BITS >= 4) {
        const uint a = word[0], b = word[16];
        const uint4 low = uint4(a, a >> 4, b, b >> 4) & 0x0f0f0f0f;
        if (BITS == 5) {  // a bit mask of 64 bits for each word
            device const uchar* top = at + 128 + row / 2;
            const uint4 high = uint4(top[0], top[8], top[16], top[24]) >> (row % 2 * 4) & 15;
            return low | (high * 0x00204081 & 0x01010101) << 4;
        }
        if (BITS == 6) {
            const uint high = word[32];
            return low | (uint4(high, high >> 2, high >> 4, high >> 6) & 0x03030303) << 4;
        }
        return low;
    }
    const uint a = word[0];
    const uint4 low = uint4(a, a >> 2, a >> 4, a >> 6) & 0x03030303;
    if (BITS == 3) {
        device const uchar* top = at + 64 + row / 2;
        const uint4 high = uint4(top[0], top[8], top[16], top[24]) >> (row % 2 * 4) & 15;
        return low | (high * 0x00204081 & 0x01010101) << 2;
    }
    return low;
}
// The whole numbers of four codes. float16 holds each of them.
template <typename V>
inline V whole(uint code) {
    typedef decltype(V().x) E;
    if (CODE == CODE_IQ4) {
        const uchar4 c = as_type<uchar4>(code);
        return V(E(IQ4[c.x]), E(IQ4[c.y]), E(IQ4[c.z]), E(IQ4[c.w]));
    }
    return SIGNED ? V(as_type<char4>(code)) : V(as_type<uchar4>(code));
}

// Number `row` of 16 that lie densely, `bits` each
inline uint dense(device const uchar* p, uint bits, uint row) {
    const uint bit = row * bits, shift = bit % 8;
    p += bit / 8;
    uint v = p[0];
    if (bits % 4 != 0) v |= uint(p[1]) << 8;  // those of 2, 4 and 8 bits lie in one byte
    return v >> shift & ((1u << bits) - 1);
}
// Number `row` of 16 of a float type
inline float number(device const uchar* p, uint row) {
    if (SCALE == SCALE_BF16) return as_type<float>(uint(((device const ushort*)p)[row]) << 16);
    if (SCALE == SCALE_F32) return ((device const float*)p)[row];
    return ((device const half*)p)[row];
}
constant uint SCALE_BITS = SCALE == SCALE_F32                      ? 32
                           : SCALE == SCALE_U4                       ? 4
                           : SCALE == SCALE_U6 || SCALE == SCALE_S6 ? 6
                           : SCALE == SCALE_I8                       ? 8
                                                                     : 16;

// The scale of a row in group g of a strip, or for one of two parts the whole number.
inline float small_scale(device const uchar* w, constant MatrixAt& at, size_t strip, uint row, int g) {
    device const uchar* p = w + at.scales + (strip * at.groups + g) * (2 * SCALE_BITS);
    if (SCALE <= SCALE_F32) return number(p, row);
    if (SCALE == SCALE_I8) return as_type<char>(p[row]);
    const float v = dense(p, SCALE_BITS, row);
    return SCALE == SCALE_S6 ? v - 32.0f : v;
}
inline float small_minimum(device const uchar* w, constant MatrixAt& at, size_t strip, uint row, int g) {
    return dense(w + at.offsets + (strip * at.groups + g) * (2 * SCALE_BITS), SCALE_BITS, row);
}
// The float16 of 256 columns, for the scale and for the minimum
inline float2 large_parts(device const uchar* w, constant MatrixAt& at, size_t strip, uint row, int block) {
    const size_t i = (strip * (at.steps / 16) + block) * 16 + row;
    const half minimum = OFFSET == OFFSET_MINIMA ? ((device const half*)(w + at.large_offsets))[i] : 0.0h;
    return float2(((device const half*)(w + at.large_scales))[i], minimum);
}

// weight = scale * (whole - zero) + bias. The scale is small * large, 8 and 11 bits if it has two parts, exact in float32.
struct Group {
    float small, large, scale, zero, bias;
};
inline Group group_of(device const uchar* w, constant MatrixAt& at, size_t strip, uint row, int step) {
    const int g = step * 16 / at.group;
    const float small = small_scale(w, at, strip, row, g);
    Group s = {small, 1.0f, small, 0.0f, 0.0f};
    if (OFFSET == OFFSET_CONSTANT) s.zero = at.add;
    if (OFFSET == OFFSET_ZEROS) s.zero = int(dense(w + at.offsets + (strip * at.groups + g) * (2 * BITS), BITS, row)) + at.add;
    if (OFFSET == OFFSET_BIASES) s.bias = number(w + at.offsets + (strip * at.groups + g) * (2 * SCALE_BITS), row);
    if (TWO_PARTS) {
        const float2 large = large_parts(w, at, strip, row, step / 16);
        s.large = large.x, s.scale = small * large.x;
        if (OFFSET == OFFSET_MINIMA) s.bias = -large.y * small_minimum(w, at, strip, row, g);
    }
    return s;
}
constant bool HAS_BIAS = OFFSET == OFFSET_BIASES || OFFSET == OFFSET_MINIMA;
// Moves the bias, but for a rest, into `zero`, a whole number among the codes' values, when the two would nearly cancel: products
// with codes and with biases, summed apart, would lose digits. Integers less `zero` stay as exact as they are.
inline Group centred(Group g) {
    if (!HAS_BIAS || g.scale == 0.0f) return g;
    g.zero = clamp(rint(-g.bias / g.scale), 0.0f, float((1 << BITS) - 1));
    g.bias = fma(g.scale, g.zero, g.bias);
    return g;
}
// Rounded once
inline float4 weigh(Group g, float4 q) { return HAS_BIAS ? fma(g.scale, q, g.bias) : g.scale * (q - g.zero); }
#endif
