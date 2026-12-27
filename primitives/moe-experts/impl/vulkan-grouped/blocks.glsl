// Reading the blocks of a GGUF matrix: Q8_0 (FORMAT 8), Q4_K (12) and IQ4_NL (20). The layouts are ggml's (MIT, see LICENSE).
// W is read in 16-byte pieces, so the buffer must be readable up to the next multiple of 16 bytes.
layout(set = 0, binding = 0) readonly buffer Weights { uvec4 W[]; };
layout(set = 0, binding = 0) readonly buffer Words { uint words[]; };  // the same bytes

const uint Q8_0 = 8, Q4_K = 12, IQ4_NL = 20;

float from_half(uint h) {  // by hand: the built-in conversion may take subnormal numbers for zero
    const uint a = h & 0x7fffu;
    const float v = a < 0x400u ? float(a) / 16777216.0 : uintBitsToFloat((a << 13) + 0x38000000u);
    return (h & 0x8000u) != 0 ? -v : v;
}

uint row_bytes(uint k) { return FORMAT == Q8_0 ? k / 32 * 34 : FORMAT == IQ4_NL ? k / 32 * 18 : k / 256 * 144; }

// What the codes of IQ4_NL stand for (ggml's kvalues_iq4nl).
const int iq4_value[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

// A Q8_0 block at byte `at`, which is even: its codes in order, four a word. Returns the scale.
float unpack_q8(const uvec4 c0, const uvec4 c1, const uvec4 c2, uint at, out uint codes[8]) {
    uint w[12] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w, c2.x, c2.y, c2.z, c2.w};
    [[unroll]] for (uint i = 0; i < 10; ++i) w[i] = (at & 8) != 0 ? w[i + 2] : w[i];
    [[unroll]] for (uint i = 0; i < 9; ++i) w[i] = (at & 4) != 0 ? w[i + 1] : w[i];
    const bool odd = (at & 2) != 0;  // the scale is the upper half of the first word
    [[unroll]] for (uint i = 0; i < 8; ++i) codes[i] = odd ? w[i + 1] : w[i] >> 16 | w[i + 1] << 16;
    return from_half(odd ? w[0] >> 16 : w[0] & 0xffffu);
}

// An IQ4_NL block at byte `at`, which is even: its 16 bytes, two codes in each. Returns the scale.
float unpack_iq4(const uvec4 c0, const uvec4 c1, uint at, out uint bytes[4]) {
    uint w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    [[unroll]] for (uint i = 0; i < 6; ++i) w[i] = (at & 8) != 0 ? w[i + 2] : w[i];
    [[unroll]] for (uint i = 0; i < 5; ++i) w[i] = (at & 4) != 0 ? w[i + 1] : w[i];
    const bool odd = (at & 2) != 0;
    [[unroll]] for (uint i = 0; i < 4; ++i) bytes[i] = odd ? w[i + 1] : w[i] >> 16 | w[i + 1] << 16;
    return from_half(odd ? w[0] >> 16 : w[0] & 0xffffu);
}

// Scale and minimum of sub-block i of a Q4_K block, from the block's first 16 bytes.
vec2 q4k_scale(uvec4 head, uint i) {
    const uint sh = (i & 3) * 8, a = head.y >> sh, b = head.z >> sh, c = head.w >> sh;
    const uint s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    return vec2(from_half(head.x & 0xffffu) * float(s), from_half(head.x >> 16) * float(m));
}
