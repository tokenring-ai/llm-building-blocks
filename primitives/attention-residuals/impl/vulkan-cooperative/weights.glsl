// Reading bfloat16 weights [n][k] as a checkpoint has them, in words. With an odd k every second row begins in the middle of a
// word. The buffers must be readable for 4 bytes beyond the matrix. Columns past the end of a row are zero, not the next row's.
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 16);  // DenormPreserve

// The word of columns c and c + 1 of the row that begins at weight `row`.
#define PAIR_BITS(words, row, c) pair_of(words[((row) + (c)) / 2], ODD ? words[((row) + (c)) / 2 + 1] : 0, (row) + (c), c)
uint pair_of(uint q, uint next, uint at, uint c) {
    if (ODD && (at & 1) == 1) q = q >> 16 | next << 16;
    return !TAIL || c + 1 < p.k ? q : c < p.k ? q & 0xffffu : 0;
}
vec2 two(uint q) { return vec2(uintBitsToFloat(q << 16), uintBitsToFloat(q & 0xffff0000u)); }
