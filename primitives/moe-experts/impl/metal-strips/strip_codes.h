// Reading matrices in strips of 16 rows on Metal: how their numbers are coded, as function constants, and the decoder. The layout
// is in strips.h, whose `pack` writes the strips. Kernels and host include this file.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
#endif

// Where each expert's matrix has its sections, in bytes; `bytes` from one expert to the next.
struct MatrixAt {
    uint64_t scales, offsets, larges, large_minima, codes, bytes;
    int32_t rows, columns;
    int32_t group, groups;  // columns that share a scale, and how many scales that makes in a row
    int32_t steps;          // of 16 columns in a row
    int32_t sharing;        // FP8: 2^sharing rows have their scales in common
    int32_t add;            // to a zero point, or the zero point itself
};

// ScaleKind, OffsetKind and LargeKind have the numbers of moe_strips::Number, Offset and Large.
enum CodeKind { CODE_INTEGER, CODE_IQ4, CODE_E2M1, CODE_E4M3 };  // IQ4: one of 16 values; E2M1, E4M3: small floats, the latter in lines of 32 columns
enum ScaleKind { SCALE_F16, SCALE_BF16, SCALE_F32, SCALE_U4, SCALE_U6, SCALE_S6, SCALE_I8, SCALE_E4M3, SCALE_E8M0 };
// What is added to scale * code: nothing; -scale * add; -scale * (a stored zero point + add); a bias, a number like the scale; or
// -(a small whole number, coded like the scale) * (a float16 for 256 columns).
enum OffsetKind { OFFSET_NONE, OFFSET_CONSTANT, OFFSET_ZEROS, OFFSET_BIASES, OFFSET_MINIMA };
enum LargeKind { LARGE_NONE, LARGE_OF_256, LARGE_OF_EXPERT };  // a second scale: a float16 factor for 256 columns, a float32 divisor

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
constant int LARGE [[function_constant(5)]];       // LargeKind
constant bool TWO_PARTS = LARGE == LARGE_OF_256;   // the scale is a small whole number times the other

constant float VALUES[2][16] = {{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113},  // IQ4
                                {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6}};         // E2M1

// 16 codes of a row, four bytes a word. The rows of a strip load neighbouring words, but for FP8.
inline uint4 load_codes(device const uchar* codes, int step, uint row) {
    if (CODE == CODE_E4M3) return uint4(*(device const packed_uint4*)(codes + step / 2 * 512 + row * 32 + step % 2 * 16));
    device const uchar* at = codes + step * (32 * BITS);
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
// The values of four codes, whole numbers but for the small floats. float16 holds each of them.
template <typename V>
inline V whole(uint code) {
    typedef decltype(V().x) E;
    if (CODE == CODE_IQ4 || CODE == CODE_E2M1) {
        constant float* values = VALUES[CODE == CODE_E2M1];
        const uchar4 c = as_type<uchar4>(code);
        return V(E(values[c.x]), E(values[c.y]), E(values[c.z]), E(values[c.w]));
    }
    if (CODE == CODE_E4M3) {  // the exponents of float16 are larger by 8
        const ushort4 c = ushort4(as_type<uchar4>(code));
        return V(as_type<half4>(ushort4((c & 128) << 8 | (c & 127) << 7)) * 256.0h);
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
                           : SCALE >= SCALE_I8                       ? 8
                                                                     : 16;

// The scale of row r in group g of matrix w, or for one of two parts the whole number.
inline float small_scale(device const uchar* w, constant MatrixAt& at, int r, int g) {
    if (CODE == CODE_E4M3) return ((device const float*)(w + at.scales))[size_t(r >> at.sharing) * at.groups + g];
    device const uchar* p = w + at.scales + (size_t(r / 16) * at.groups + g) * (2 * SCALE_BITS);
    const uint row = r % 16;
    if (SCALE <= SCALE_F32) return number(p, row);
    if (SCALE == SCALE_I8) return as_type<char>(p[row]);
    if (SCALE == SCALE_E4M3) return float(as_type<half>(ushort(p[row] << 7))) * 256.0f;
    if (SCALE == SCALE_E8M0) return as_type<float>(uint(p[row]) << 23);  // 0 stands for 2^-127, less than float32's normal numbers
    const float v = dense(p, SCALE_BITS, row);
    return SCALE == SCALE_S6 ? v - 32.0f : v;
}
inline float small_minimum(device const uchar* w, constant MatrixAt& at, int r, int g) {
    return dense(w + at.offsets + (size_t(r / 16) * at.groups + g) * (2 * SCALE_BITS), SCALE_BITS, r % 16);
}
// The float16 of 256 columns, for the scale and for the minimum
inline float2 large_parts(device const uchar* w, constant MatrixAt& at, int r, int block) {
    const size_t i = (size_t(r / 16) * (at.steps / 16) + block) * 16 + r % 16;
    const half minimum = OFFSET == OFFSET_MINIMA ? ((device const half*)(w + at.large_minima))[i] : 0.0h;
    return float2(((device const half*)(w + at.larges))[i], minimum);
}

// weight = scale * (whole - zero) + bias. The scale is small * large; of two parts, 8 and 11 bits, it is exact in float32.
struct Group {
    float small, large, scale, zero, bias;
};
inline Group group_of(device const uchar* w, constant MatrixAt& at, int r, int step) {
    const int g = step * 16 / at.group;
    const float small = small_scale(w, at, r, g);
    Group s = {small, 1.0f, small, 0.0f, 0.0f};
    if (OFFSET == OFFSET_CONSTANT) s.zero = at.add;
    if (OFFSET == OFFSET_ZEROS) s.zero = int(dense(w + at.offsets + (size_t(r / 16) * at.groups + g) * (2 * BITS), BITS, r % 16)) + at.add;
    if (OFFSET == OFFSET_BIASES) s.bias = number(w + at.offsets + (size_t(r / 16) * at.groups + g) * (2 * SCALE_BITS), r % 16);
    if (TWO_PARTS) {
        const float2 large = large_parts(w, at, r, step / 16);
        s.large = large.x, s.scale = small * large.x;
        if (OFFSET == OFFSET_MINIMA) s.bias = -large.y * small_minimum(w, at, r, g);
    }
    if (LARGE == LARGE_OF_EXPERT) {
        const float divisor = *(device const float*)(w + at.larges);
        s.large = 1.0f / divisor, s.scale = small / divisor;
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
