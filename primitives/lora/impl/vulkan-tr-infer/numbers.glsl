// Reading an adapter's matrix as words. A shader has these specialization constants first and the push constants p.
layout(constant_id = 0) const uint TYPE = 1;    // 0 float32, 1 float16, 30 bfloat16
layout(constant_id = 1) const uint TOKENS = 1;  // of a workgroup
layout(push_constant) uniform Push { uint n, k, m, r; } p;
layout(set = 0, binding = 0) readonly buffer Matrix { uint words[]; };

vec2 pair(uint v) { return TYPE == 1 ? unpackHalf2x16(v) : uintBitsToFloat(uvec2(v << 16, v & 0xffff0000u)); }
// Numbers at to at + 3. What lies behind a row's end is read too.
vec4 four(uint at) {
    if (TYPE == 0) return uintBitsToFloat(uvec4(words[at], words[at + 1], words[at + 2], words[at + 3]));
    const uint w = at / 2;
    if ((at & 1) == 0) return vec4(pair(words[w]), pair(words[w + 1]));
    const uvec3 v = uvec3(words[w], words[w + 1], words[w + 2]);
    return vec4(pair(v.x >> 16 | v.y << 16), pair(v.y >> 16 | v.z << 16));
}
uint pitch() { return (p.r + 3) & ~3u; }  // of a t in memory, filled up with zeros
