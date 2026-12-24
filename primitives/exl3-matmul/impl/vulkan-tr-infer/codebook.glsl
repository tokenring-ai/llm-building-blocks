// Reading a tile of the EXL3 format, for the shaders here. A tile is 4 RATE2 uint32, RATE2 being twice the bits of a weight.
//
// The codebook, the reading of the states and the order in a tile are ExLlamaV3's (MIT, copyright Turboderp; see LICENSE).
layout(constant_id = 0) const uint RATE2 = 8;
const uint TILE = 4 * RATE2;

// The state's weight, a float16 number as a float32. Rounded by hand, halves to even: compilers take a conversion to float16 and
// back for nothing, and Vulkan does not say how it rounds. No weight is subnormal.
float weight(uint state) {
    const uint sum = dotPacked4x8EXT(state * 0x83DCD12Du, 0x01010101u);
    const uint u = floatBitsToUint(fma(float(1024 + sum), 0.00676727294921875, -10.3828125));
    return uintBitsToFloat((u + 0xfffu + (u >> 13 & 1u)) & 0xffffe000u);
}

// An invocation of a subgroup of 32 decodes the states 8 lane .. 8 lane + 7. Their bits, and the 16 - bits before them, are in
// at most three words that follow each other in the ring, the last at `lane_word(2)` or before. Shifted to a common start the
// states are at the same places for every lane, so the shifts that take them out are constants.
const uint LANE_BITS = 4 * RATE2 + 16;
const uint LANE_SHIFT = RATE2 % 4 == 0 ? 16u : RATE2 % 2 == 0 ? 24u : 28u;  // the largest distance to a word's start
const uint LANE_WORDS = (LANE_SHIFT + LANE_BITS + 31) / 32, LANE_START = 32 * TILE - 16;  // one ring further: nothing is negative
uint lane_word(uint lane, uint i) { return ((LANE_START + lane * 4 * RATE2) / 32 + i) % TILE; }
uvec3 lane_align(uint lane, uvec3 w) {
    const uint s = (LANE_START + lane * 4 * RATE2) % 32;
    return w * (1u << s) + (uvec3(w.yz, 0u) >> 1 >> (31 - s));  // w << s | ... makes NVIDIA's compiler crash for 4 and 8 bits
}
uint lane_state(uvec3 w, uint j) {  // j constant
    const uint at = (j + 1) * RATE2 / 2, i = at / 32, s = at % 32;
    const uint low = i < 2 ? w[min(i + 1, 2)] : 0u;
    return (s <= 16 ? w[i] >> (16 - min(s, 16)) : w[i] << (max(s, 16) - 16) | low >> (48 - max(s, 17))) & 0xffffu;
}
