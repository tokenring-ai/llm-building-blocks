// Reading NVFP4 weights (-DNVFP4) or FP8 ones as float16. Every weight, an NVFP4 one with its group's scale included, is
// exactly a float16. With -DMX the same codes are MXFP4's or MXFP8's: 32 columns have a power of two for a scale, which float16
// cannot hold, so it is kept apart.
//
// The bits of a code are moved to where a float16 has the same. That is the number divided by 256 (FP8) or 2^14 (FP4), and the
// subnormal ones are subnormal, so the arithmetic must preserve these. A word gives two weights at a time, and columns
// come in another order: 0 4 1 5 2 6 3 7 of 8 (NVFP4), 0 2 1 3 of 4 (FP8). prepare.comp brings the activations into the same.
//
// W and the scales are read in words, so the buffers must be readable a little beyond their ends (see binding.cpp).
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 16);  // DenormPreserve
layout(set = 0, binding = 0) readonly buffer Weights { uint words[]; };
layout(set = 0, binding = 1) readonly buffer Scale { uint scale_words[]; };

const uint TENSOR = 1, ROW = 2, BLOCK = 3;  // FP8's `format`

// 32 columns of a row as they are in the checkpoint
#ifdef MX
#ifdef NVFP4
const uint WORDS = 4;
#else
const uint WORDS = 8;
#endif
struct Raw { uint q[WORDS], scale; };
Raw load(uint row, uint c) {  // both multiples of 32
    Raw raw;
    [[unroll]] for (uint i = 0; i < WORDS; ++i) raw.q[i] = words[(row + c) / 32 * WORDS + i];
    raw.scale = scale_words[(row + c) / 128] >> (row + c) / 32 % 4 * 8 & 255;
    return raw;
}
// 2^(code - 127) = power * less: 2^-127 is subnormal in float32. `less` goes to the weights, where it is exact. 255 is NaN.
float power(uint code) { return uintBitsToFloat(clamp(code, 1, 254) << 23); }
float less(uint code) { return code == 0 ? 0.5 : 1.0; }
#elif defined(NVFP4)
struct Raw { uint q[4], scale; };
Raw load(uint row, uint c) {  // the first of the row's columns, a multiple of 16
    Raw raw;
    const uint at = (row + c) / 8, s = (row + c) / 16, w = scale_words[s / 4];
    [[unroll]] for (uint i = 0; i < 4; ++i) raw.q[i] = words[at + i];
    raw.scale = s % 4 == 3 ? w >> 24 | scale_words[s / 4 + 1] << 8 : w >> 8 * (s % 4);
    return raw;
}
#else
struct Raw { uint q[9]; };
Raw load(uint row, uint c) {
    Raw raw;
    [[unroll]] for (uint i = 0; i < 8; ++i) raw.q[i] = words[(row + c) / 4 + i];
    raw.q[8] = WHOLE ? 0 : words[(row + c) / 4 + 8];
    return raw;
}
#endif
#ifndef NVFP4
uint four(const Raw raw, uint row, uint i) {  // codes 4 i to 4 i + 3
    const uint shift = row % 4 * 8;
#ifdef MX
    return raw.q[i];
#else
    return WHOLE || shift == 0 ? raw.q[i] : raw.q[i] >> shift | raw.q[i + 1] << (32 - shift);
#endif
}
f16vec2 pair(uint q, uint i) {  // columns i and i + 2 of a word's four, divided by 256
    return unpackFloat2x16(i == 0 ? (q & 0x007f007f) << 7 | (q & 0x00800080) << 8 : (q >> 1 & 0x3f803f80) | (q & 0x80008000));
}
uint in_row(uint q, uint c) {  // the codes of columns c to c + 3 that there are
    const uint valid = min(max(p.k, c) - c, 4);
    return valid == 4 ? q : q & (1u << 8 * valid) - 1;
}
const uint NANS = 0x80808080;
uint nans(uint q) { return (q & 0x7f7f7f7f) + 0x01010101; }  // bit 7 of a byte is set for a NaN
#endif

// The scale of an NVFP4 group, never negative; a NaN as 480
float fp8_scale(uint code) {
    code &= 0x7f;
    return code < 8 ? float(code) / 512.0 : uintBitsToFloat((code << 20) + (120 << 23));
}

#ifdef NVFP4
f16vec2 pair(uint q, uint i) {  // columns i and i + 4 of a word's eight, divided by 2^14
    const uint v = q >> 4 * i;
    return unpackFloat2x16((v & 0x00070007) << 9 | (v & 0x00080008) << 12);
}
#endif
