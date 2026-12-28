// Reading the blocks of a GGUF matrix 16 bytes at a time. The layouts are ggml's (MIT, see LICENSE).
uint row_bytes(uint k) { return FORMAT == 8 ? k / 32 * 34 : k / 256 * 144; }

// A Q8_0 block at byte `at`, which is even: its codes in order, four a word. Returns the scale.
float unpack_q8(const uvec4 c0, const uvec4 c1, const uvec4 c2, uint at, out uint codes[8]) {
    uint w[12] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w, c2.x, c2.y, c2.z, c2.w};
    [[unroll]] for (uint i = 0; i < 10; ++i) w[i] = (at & 8) != 0 ? w[i + 2] : w[i];
    [[unroll]] for (uint i = 0; i < 9; ++i) w[i] = (at & 4) != 0 ? w[i + 1] : w[i];
    const bool odd = (at & 2) != 0;  // the scale is the upper half of the first word
    [[unroll]] for (uint i = 0; i < 8; ++i) codes[i] = odd ? w[i + 1] : w[i] >> 16 | w[i + 1] << 16;
    return from_half(odd ? w[0] >> 16 : w[0] & 0xffffu);
}
