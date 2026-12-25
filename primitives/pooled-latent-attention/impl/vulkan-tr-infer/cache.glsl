// The rows of the cache that a token reads, and the queries, for attend.comp and attend_fp8.comp. Rows are read 16 bytes at a time.
const uint F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30, FP8 = 100;  // `type` of ../../SPEC.md

layout(constant_id = 0) const uint TYPE = 1;
layout(constant_id = 1) const uint LATENT = 512;   // a multiple of 64 up to 512
layout(constant_id = 2) const uint ROPE = 64;      // a multiple of 16 up to 64, or 0
layout(constant_id = 3) const bool LISTS = false;  // idx, not span

layout(push_constant) uniform Push {
    uint m, heads, cap;
    uint span;    // entries of a list, or positions of a window: the most that a token reads
    uint pieces;  // the entries of a token are cut into so many, a workgroup each
    uint piece;   // attend.comp: entries of a piece, a multiple of 16
    float scale;  // attend.comp: times log2(e), for the logits count in powers of two there
} p;

layout(set = 0, binding = 0) readonly buffer QueryLatent { float ql[]; };   // [m][heads][LATENT]
layout(set = 0, binding = 1) readonly buffer QueryRope { float qr[]; };     // [m][heads][ROPE]
layout(set = 0, binding = 2) readonly buffer Latents { uvec4 latents[]; };  // [cap][LATENT] of any type
layout(set = 0, binding = 3) readonly buffer Scales { uint scales[]; };     // Q8_0: float16 [cap][LATENT / 32]; FP8: float32 [cap]
layout(set = 0, binding = 4) readonly buffer Ropes { uvec4 ropes[]; };      // float32 [cap][ROPE]
layout(set = 0, binding = 5) readonly buffer Reads { int reads[]; };        // idx [m][span] or span [m][2]
layout(set = 0, binding = 6) readonly buffer Sinks { float sinks[]; };      // [heads]
layout(set = 0, binding = 7) writeonly buffer Result { float result[]; };   // [m][heads][LATENT]; of pieces: [pieces][m][heads][LATENT]
layout(set = 0, binding = 8) writeonly buffer Heads { vec2 tops[]; };       // [pieces][m][heads]: how large the largest logit is, sum of the weights

// The row of the token's entry i; -1 past the last one.
int entry(uint i) {
    if (LISTS) return reads[gl_WorkGroupID.z * p.span + i];
    const int first = reads[2 * gl_WorkGroupID.z], last = reads[2 * gl_WorkGroupID.z + 1];
    return int(i) > last - first ? -1 : int((uint(first) + i) % p.cap);
}

// The power of two that brings a peak into [2^14, 2^15), as an exponent, within what a float32 can be.
int lift(uint peak) { return clamp(14 - (int(peak >> 23 & 255) - 127), -126, 126); }
float times(int e) { return uintBitsToFloat(uint(e + 127) << 23); }
// x at 11 significant bits, which a float16 holds. By hand: compilers take float(float16_t(x)) for x and lose the rest.
float upper(float x) { return uintBitsToFloat((floatBitsToUint(x) + 0x1000u) & 0xffffe000u); }
vec4 upper(vec4 x) { return uintBitsToFloat((floatBitsToUint(x) + 0x1000u) & 0xffffe000u); }
