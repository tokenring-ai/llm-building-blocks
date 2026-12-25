// The cache and the queries, for attend.comp and attend_plain.comp. attend.comp reads keys and values
// in pieces of 16 bytes, attend_plain.comp in words: the buffers must be readable up to the next multiple of that.
const uint F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30;  // ggml's numbers

layout(constant_id = 0) const uint K = 1;      // type of the keys
layout(constant_id = 1) const uint V = 1;      // and of the values
layout(constant_id = 2) const uint DIM = 128;  // channels of a head

layout(push_constant) uniform Push {
    uint m, n;
    uint group;      // query heads that share a head of the cache
    uint kv_heads;
    uint window;     // 0: no limit
    uint first;      // the first position any query sees
    uint piece;      // positions in a piece
    uint pieces;
    uint cap;        // rows of the cache; position p is in row p % cap
    uint lap;        // the first position after `first` that is in row 0
    uint rel, extent;  // rows and columns of the table
    float scale;     // times log2(e): the logits count in powers of two
} p;

layout(set = 0, binding = 0) readonly buffer Query { float query[]; };        // [m][heads][DIM]
layout(set = 0, binding = 1) readonly buffer Keys { uvec4 keys[]; };          // [cap][kv_heads][DIM]
layout(set = 0, binding = 1) readonly buffer KeyWords { uint key_words[]; };  // the same bytes
layout(set = 0, binding = 2) readonly buffer KeyScales { uint key_scales[]; };  // Q8_0: [cap][kv_heads][DIM / 32], float16
layout(set = 0, binding = 3) readonly buffer Values { uvec4 values[]; };
layout(set = 0, binding = 3) readonly buffer ValueWords { uint value_words[]; };
layout(set = 0, binding = 4) readonly buffer ValueScales { uint value_scales[]; };
layout(set = 0, binding = 7) readonly buffer Relative { float relative[]; };  // [m][heads][rel]
layout(set = 0, binding = 8) readonly buffer Sinks { float sinks[]; };        // [m][heads]
layout(set = 0, binding = 9) readonly buffer Gates { float gates[]; };        // [m][heads][DIM]
layout(set = 0, binding = 5) writeonly buffer Result { float result[]; };     // [m][heads][DIM]; of a piece: [pieces][m][heads][DIM]
layout(set = 0, binding = 6) writeonly buffer Heads { vec2 heads[]; };        // [pieces][m][heads]: exponent, sum of the weights

const float NOTHING = -1e30;  // the exponent of a sum that has seen nothing yet
const float HIDDEN = -3e30;   // the logit of a position that a query does not see

// Queries are numbered within a head of the cache: the heads of the first token that use it, those of the next ...
uint queries() { return p.m * p.group; }
uint position_of(uint r) { return p.n - p.m + r / p.group; }
uint first_of(uint r) {
    const uint at = position_of(r);
    return p.window != 0 && at >= p.window ? at - p.window + 1 : 0;
}
uint row_of(uint at) { return at < p.lap ? at + p.cap - p.lap : at - p.lap; }  // where position `at` >= first is
uint output_of(uint kv, uint r) { return r / p.group * (p.group * p.kv_heads) + kv * p.group + r % p.group; }

float from_half(uint h) {  // by hand: the built-in conversion may take subnormal numbers for zero
    const uint a = h & 0x7fffu;
    const float v = a < 0x400u ? float(a) / 16777216.0 : uintBitsToFloat((a << 13) + 0x38000000u);
    return (h & 0x8000u) != 0 ? -v : v;
}
const float LOG2_E = 1.44269504;
float power(float e) { return uintBitsToFloat(uint(int(max(e, -127.0)) + 127) << 23); }  // 2^e for e <= 127, 0 below 2^-126
// What the sums of a query are to be multiplied by, once the sink is in.
float last_factor(float exponent, float sum, float sink) {
    const float s = max(sink * LOG2_E, NOTHING), most = max(exponent, ceil(s)), f = power(exponent - most);
    return f / fma(sum, f, exp2(max(s - most, -200.0)));
}
