// What all shaders here share. -DFORMAT: 8 Q8_0, 12 Q4_K, 30 bfloat16, 100 NVFP4. Except for the tiles, buffers are passed by address, so that a kernel can
// choose one of several matrices. A weight matrix must be readable for 44 bytes beyond its end.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Fours { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Floats { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer ToWords { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer ToFloats { float v[]; };

// Some values in a row, at an address made with at(). A driver joins loads whose addresses differ by a constant; it cannot when each index is
// computed in 32 bits and may wrap.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Few { uint v[9]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer FourFloats { float v[4]; };
uint64_t at(uvec2 address, uint words) { return packUint2x32(address) + uint64_t(words) * 4; }

// What split.glsl takes out of its groups: a word [m / 16][1 + k / 256], which is the call's number if anything was taken out, of these tokens and of
// 256 columns of theirs; bits of columns [m / 16][k / 256][8][16 tokens]; the numbers [m / 16][k / 256][256][16 tokens], only where a bit is set.
uint taken_marks(uint k, uint group) { return group * (1 + (k + 255) / 256); }
uint taken_bits(uint k, uint m, uint group) { const uint c = (k + 255) / 256, g = (m + 15) / 16; return (g * (1 + c) + 15) / 16 * 16 + group * c * 128; }
uint taken_numbers(uint k, uint m, uint group) { const uint c = (k + 255) / 256, g = (m + 15) / 16; return taken_bits(k, m, g) + group * c * 4096; }
// The splits of the products of token t: one more, from taken.comp, if anything was taken out.
uint splits_of(uvec2 taken, uint k, uint t, uint call, uint splits) { return splits + (Words(taken).v[taken_marks(k, t / 16)] == call ? 1 : 0); }

bool given(uvec2 address) { return (address.x | address.y) != 0; }

float from_half(uint h) {  // by hand: the built-in conversion may take subnormal numbers for zero
    const uint a = h & 0x7fffu;
    const float v = a < 0x400u ? float(a) / 16777216.0 : uintBitsToFloat((a << 13) + 0x38000000u);
    return (h & 0x8000u) != 0 ? -v : v;
}
// The nearest bfloat16, halves to the even one.
float to_bf16(float v) {
    const uint u = floatBitsToUint(v);
    return (u & 0x7fffffffu) >= 0x7f800000u ? v : uintBitsToFloat((u + 0x7fffu + (u >> 16 & 1)) & 0xffff0000u);
}
// Scale and minimum of sub-block i of a Q4_K block, from the block's first 16 bytes.
vec2 q4k_scale(uvec4 head, uint i) {
    const uint sh = (i & 3) * 8, a = head.y >> sh, b = head.z >> sh, c = head.w >> sh;
    const uint s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    return vec2(from_half(head.x & 0xffffu) * float(s), from_half(head.x >> 16) * float(m));
}
// The scale of an NVFP4 group, never negative
float fp8_scale(uint code) {
    code &= 0x7f;
    return code < 8 ? float(code) / 512.0 : uintBitsToFloat((code << 20) + (120 << 23));
}
