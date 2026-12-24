// Reading ggml's IQ blocks: -DFORMAT=16 (IQ2_XXS), 17 (IQ2_XS), 18 (IQ3_XXS), 21 (IQ3_S), 22 (IQ2_S) or 23 (IQ4_XS). The
// layouts are ggml's (MIT, see LICENSE). A block has 256 columns, and they are read by groups of 32.
//
// The magnitudes come from the format's table (see tables.h), four columns a word, which each workgroup copies to shared
// memory. The signs are put on four columns at a time.
// W is read in words, so the buffer must be readable up to the next multiple of 4 bytes.
layout(set = 0, binding = 0) readonly buffer Weights { uint words[]; };
layout(set = 0, binding = 1) readonly buffer Table { uvec4 table_[]; };

const uint BLOCK = FORMAT == 16 ? 66 : FORMAT == 17 ? 74 : FORMAT == 18 ? 98 : FORMAT == 21 ? 110 : FORMAT == 22 ? 82 : 136;  // bytes
const uint SCALES = FORMAT == 17 || FORMAT == 22 ? 2 : 1;  // of a group
const float UNIT = FORMAT == 21 || FORMAT == 23 ? 1.0 : FORMAT == 18 ? 0.25 : 0.125;
const uint TABLE = FORMAT == 16 ? 512 : FORMAT == 17 ? 1024 : FORMAT == 18 ? 256 : FORMAT == 21 ? 512 : FORMAT == 22 ? 2048 : 256;  // words

shared uint magnitudes[TABLE];
void copy_table(uint id, uint threads) {
    for (uint i = id; i < TABLE / 4; i += threads) {
        const uvec4 w = table_[i];
        [[unroll]] for (uint j = 0; j < 4; ++j) magnitudes[4 * i + j] = w[j];
    }
}

float from_half(uint h) {  // by hand: the built-in conversion may take subnormal numbers for zero
    const uint a = h & 0x7fffu;
    const float v = a < 0x400u ? float(a) / 16777216.0 : uintBitsToFloat((a << 13) + 0x38000000u);
    return (h & 0x8000u) != 0 ? -v : v;
}

// A group as it is in the file, in whole words around it.
struct Raw { uint d, e, a[5], b[2]; };

Raw load(uint block, uint i) {  // byte of the block, which is even; group 0 .. 7
    Raw r;
    r.a[3] = r.a[4] = r.b[0] = r.b[1] = r.e = 0;
    const uint d = block / 4;
    r.d = words[d];
    uint at = block / 4;
#if FORMAT == 23
    if (true) {
        r.e = words[d + 1];
        r.b[0] = words[d + 2];
        at = (block + 8 + 16 * i) / 4;
        r.a[0] = words[at]; r.a[1] = words[at + 1]; r.a[2] = words[at + 2]; r.a[3] = words[at + 3]; r.a[4] = words[at + 4];
    }
#elif FORMAT == 22
    at = (block + 2 + 4 * i) / 4;
    r.a[0] = words[at]; r.a[1] = words[at + 1];
    at = (block + 34 + 4 * i) / 4;
    r.b[0] = words[at]; r.b[1] = words[at + 1];
    r.a[2] = words[(block + 66 + i) / 4];
    r.e = words[(block + 74 + i) / 4];
#else
    at = (block + 2 + 8 * i) / 4;
    r.a[0] = words[at]; r.a[1] = words[at + 1]; r.a[2] = words[at + 2];
#if FORMAT == 17
    r.e = words[(block + 66 + i) / 4];
#elif FORMAT == 18
    at = (block + 66 + 4 * i) / 4;
    r.b[0] = words[at]; r.b[1] = words[at + 1];
#elif FORMAT == 21
    at = (block + 74 + 4 * i) / 4;
    r.b[0] = words[at]; r.b[1] = words[at + 1];
    r.a[3] = words[(block + 66 + i) / 4];
    r.e = words[(block + 106 + i / 2) / 4];
#endif
#endif
    return r;
}

// The 32 bits at an even byte, from the words around it
uint even(uint low, uint high, uint at) { return (at & 2) != 0 ? low >> 16 | high << 16 : low; }
uint byte_(uint w, uint at) { return w >> 8 * (at & 3) & 255; }

// Four bytes, none of them zero, negated where the lowest four bits of s are set.
uint negate(uint g, uint s) {
    const uint ones = (s & 15) * 0x00204081u & 0x01010101u;
    return (g ^ ((ones << 8) - ones)) + ones;
}
uint eighth_sign(uint seven) { return seven | uint(bitCount(seven)) << 7; }  // makes their number even; bits above 7 are not read
uint four_values(uint q) {                                                      // of the codes in the lower halves of four bytes
    q |= q >> 4;
    return magnitudes[q & 255] | magnitudes[q >> 16 & 255] << 16;
}

// -> the 32 codes as signed bytes in the order of the columns, and what columns 0-15 and 16-31 are multiplied with.
void unpack(const Raw r, uint block, uint i, out uint code[8], out vec2 scale) {
    const float d = from_half((block & 2) != 0 ? r.d >> 16 : r.d & 0xffffu) * UNIT;
#if FORMAT == 23
    const uint head = even(r.d, r.e, block), low = even(r.e, r.b[0], block);
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint q = even(r.a[j], r.a[j + 1], block);
        code[j] = four_values(q & 0x0f0f0f0fu);
        code[4 + j] = four_values(q >> 4 & 0x0f0f0f0fu);
    }
    scale = vec2(d * float(int((low >> 4 * i & 15) | (head >> (16 + 2 * i) & 3) << 4) - 32));
#else
    const uint at = block + 2;
    const uint q0 = even(r.a[0], r.a[1], at), q1 = FORMAT == 22 ? 0 : even(r.a[1], r.a[2], at);
    const uint s = even(r.b[0], r.b[1], block + 2);  // 34, 66 and 74 are 2 beyond a multiple of 4 too
    const uint high = FORMAT == 22 ? byte_(r.a[2], at + i) : FORMAT == 21 ? byte_(r.a[3], at + i) : 0;
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        uint first, second, sign;  // the entries for four columns each, and 8 signs
#if FORMAT == 16
        first = 2 * (q0 >> 8 * l & 255);
        sign = eighth_sign(q1 >> 7 * l & 127);
#elif FORMAT == 17
        const uint v = (l < 2 ? q0 : q1) >> 16 * (l & 1) & 0xffffu;
        first = 2 * (v & 511);
        sign = eighth_sign(v >> 9);
#elif FORMAT == 22
        first = 2 * ((q0 >> 8 * l & 255) | (high >> 2 * l & 3) << 8);
        sign = s >> 8 * l;
#else
        const uint two = (l < 2 ? q0 : q1) >> 16 * (l & 1);
        first = two & 255;
        second = two >> 8 & 255;
#if FORMAT == 18
        sign = eighth_sign(s >> 7 * l & 127);
#else
        first |= (high >> 2 * l & 1) << 8;
        second |= (high >> (2 * l + 1) & 1) << 8;
        sign = s >> 8 * l;
#endif
#endif
        if (FORMAT != 18 && FORMAT != 21) second = first + 1;
        code[2 * l] = negate(magnitudes[first], sign);
        code[2 * l + 1] = negate(magnitudes[second], sign >> 4);
    }
    const uint e = FORMAT == 16 ? q1 >> 28 : FORMAT == 18 ? s >> 28 : FORMAT == 21 ? byte_(r.e, at + i / 2) >> 4 * (i & 1) & 15 : byte_(r.e, at + i);
    scale = d * vec2(2 * (e & 15) + 1, 2 * (SCALES == 2 ? e >> 4 : e & 15) + 1);
#endif
}
