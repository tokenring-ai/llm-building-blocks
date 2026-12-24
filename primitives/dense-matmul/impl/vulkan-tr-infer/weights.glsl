// Reading the weights: a float32, float16 or bfloat16 matrix [n][k] as the checkpoint has it (../../SPEC.md), in words.
// With an odd k every second row of 16-bit weights begins in the middle of a word. The buffer must be readable for 8 bytes
// beyond the matrix. Columns past the end of a row are zero, not the next row's: those may be NaN.
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 16);  // DenormPreserve
layout(set = 0, binding = 0) readonly buffer Weights { uint words[]; };
layout(set = 0, binding = 0) readonly buffer Fours { uvec4 words4[]; };  // the same; faster on an RTX 4070, slower on a Radeon 8060S

const uint F32 = 0, F16 = 1, BF16 = 30;  // TYPE

vec2 two(uint q) {
    return TYPE == BF16 ? vec2(uintBitsToFloat(q << 16), uintBitsToFloat(q & 0xffff0000u)) : unpackHalf2x16(q);
}

// Columns c and c + 1 of the 16-bit row that begins at weight `row`; 0 where there are none.
uint pair_bits(uint row, uint c) {
    const uint at = row + c;
    uint q = words[at / 2];
    if (ODD && (at & 1) == 1) q = q >> 16 | words[at / 2 + 1] << 16;
    return !TAIL || c + 1 < p.k ? q : c < p.k ? q & 0xffffu : 0;
}

// Columns c to c + 3 as float32.
vec4 four(uint row, uint c) {
    if (TYPE != F32) return vec4(two(pair_bits(row, c)), two(pair_bits(row, c + 2)));
    vec4 v;
    [[unroll]] for (uint e = 0; e < 4; ++e) v[e] = !TAIL || c + e < p.k ? uintBitsToFloat(words[row + min(c + e, p.k - 1)]) : 0.0;
    return v;
}

// The nearest bfloat16, halves to the even one. From 2^128 - 2^119 on that is infinity.
float bf16(float v) {
    const uint u = floatBitsToUint(v);
    return (u & 0x7fffffffu) >= 0x7f800000u ? v : uintBitsToFloat((u + 0x7fffu + (u >> 16 & 1)) & 0xffff0000u);
}

// 16 bytes of a row that begin at column c: a multiple of 16 bytes from the matrix's first if !TAIL.
uvec4 sixteen(uint row, uint c) { return words4[(row + c) / (TYPE == F32 ? 4 : 8)]; }
