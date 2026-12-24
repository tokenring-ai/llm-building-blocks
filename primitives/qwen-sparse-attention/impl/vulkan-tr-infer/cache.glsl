// The cache, the lists and the queries, for attend.comp and attend_plain.comp. attend.comp reads keys and values
// in pieces of 16 bytes, attend_plain.comp in words: the buffers must be readable up to the next multiple of that.
const uint F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30;  // ggml's numbers

layout(constant_id = 0) const uint K = 1;      // type of the keys
layout(constant_id = 1) const uint V = 1;      // and of the values
layout(constant_id = 2) const uint DIM = 128;  // channels of a head

layout(push_constant) uniform Push {
    uint m, k;       // tokens, and places of a list
    uint group;      // query heads that share a head of the cache
    uint kv_heads;
    uint piece;      // places of a list in a piece
    uint pieces;
    float scale;     // times log2(e): the logits count in powers of two
} p;

layout(set = 0, binding = 0) readonly buffer Query { float query[]; };        // [m][heads][DIM]
layout(set = 0, binding = 1) readonly buffer Keys { uvec4 keys[]; };          // [cap][kv_heads][DIM]
layout(set = 0, binding = 1) readonly buffer KeyWords { uint key_words[]; };  // the same bytes
layout(set = 0, binding = 2) readonly buffer KeyScales { uint key_scales[]; };  // Q8_0: [cap][kv_heads][DIM / 32], float16
layout(set = 0, binding = 3) readonly buffer Values { uvec4 values[]; };
layout(set = 0, binding = 3) readonly buffer ValueWords { uint value_words[]; };
layout(set = 0, binding = 4) readonly buffer ValueScales { uint value_scales[]; };
layout(set = 0, binding = 5) writeonly buffer Result { float result[]; };     // [m][heads][DIM]; of a piece: [pieces][m][heads][DIM]
layout(set = 0, binding = 6) writeonly buffer Heads { vec2 heads[]; };        // [pieces][m][heads]: exponent, sum of the weights
layout(set = 0, binding = 7) readonly buffer Lists { int list[]; };           // [m][k]: positions, then -1

const float NOTHING = -1e30;  // the exponent of a sum that has seen nothing yet
const float HIDDEN = -3e30;   // the logit of a place without a position

// How many places of the token's list have a position. Every invocation of the workgroup looks at one place, and then at
// one of those between the last with a position and the first without.
shared uint filled[32];
uint length_of(uint token) {
    uint lo = 0, hi = p.k;  // the first `lo` have one, those from `hi` on have none
    const uint all = gl_NumSubgroups * 32, id = gl_SubgroupID * 32 + gl_SubgroupInvocationID;
    while (lo < hi) {
        const uint stride = (hi - lo + all - 1) / all, at = lo + id * stride;
        const bool there = list[token * p.k + min(at, p.k - 1)] >= 0 && at < hi;
        const uint yes = subgroupAdd(there ? 1 : 0);
        if (subgroupElect()) filled[gl_SubgroupID] = yes;
        barrier();
        uint count = 0;
        for (uint s = 0; s < gl_NumSubgroups; ++s) count += filled[s];
        barrier();
        // the places lo, lo + stride, ... : the first `count` have a position
        if (count == 0) return lo;
        hi = min(hi, lo + count * stride);
        lo = lo + (count - 1) * stride + 1;
    }
    return lo;
}

float from_half(uint h) {  // by hand: the built-in conversion may take subnormal numbers for zero
    const uint a = h & 0x7fffu;
    const float v = a < 0x400u ? float(a) / 16777216.0 : uintBitsToFloat((a << 13) + 0x38000000u);
    return (h & 0x8000u) != 0 ? -v : v;
}
float power(float e) { return uintBitsToFloat(uint(int(max(e, -127.0)) + 127) << 23); }  // 2^e for e <= 127, 0 below 2^-126
