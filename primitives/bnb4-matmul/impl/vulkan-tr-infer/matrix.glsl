// Reading a matrix packed by strips.h, as words. A shader has these specialization constants first and the push constants p.
layout(constant_id = 0) const uint BLOCK = 64;     // columns a scale
layout(constant_id = 1) const bool ROUNDED = false;  // mul_f16
layout(push_constant) uniform Push {
    uint n, k, m, scales, codes;  // the last two in words
    float most, least;            // the largest and the smallest size of a number of the table that is not 0
} p;
layout(set = 0, binding = 0) readonly buffer Packed { uint words[]; };  // the table comes first

float entry(uint i) { return uintBitsToFloat(words[i]); }
float scale_of(uint r, uint c) { return uintBitsToFloat(words[p.scales + (r / 16 * (p.k / BLOCK) + c / BLOCK) * 16 + r % 16]); }
// The bytes of row r for the 32 columns from c; of a byte's two columns the first is in the high half.
uvec4 codes_of(uint r, uint c) {
    const uint at = p.codes + (r / 16 * (p.k / 32) + c / 32) * 64 + r % 16 * 4;
    return uvec4(words[at], words[at + 1], words[at + 2], words[at + 3]);
}
