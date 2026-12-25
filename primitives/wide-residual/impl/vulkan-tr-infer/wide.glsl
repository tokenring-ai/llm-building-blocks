// What the two shaders of the wide residual share. Formulas and shapes: ../../SPEC.md.
//
// Compiled with -DODD for rows whose length is no multiple of 4: these are then read number by number.
// Loops end at specialization constants, which are constants when the driver compiles, so that arrays stay in registers.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require
#define EACH(i, n) [[unroll]] for (uint i = 0; i < n; ++i)

layout(constant_id = 0) const uint HC = 3;     // streams, 1 to 8
layout(constant_id = 1) const uint ADDS = 1;   // addends, 0 to 2
layout(constant_id = 2) const uint READS = 1;  // 0 to 2
layout(push_constant) uniform Push {
    uint m, h;  // m: tokens to compute, the second addend's and the second read's distance in rows
    float max_forget, eps;
} p;

// READ(name, at, left) reads the numbers at .. at + 3 of a buffer, of which `left` exist; the others are 0. An index past the end
// is clamped and what came of it dropped: loads behind a condition wait for each other.
#ifdef ODD
#define ROW float
#define READ(name, at, left)                                                                                    \
    (vec4(name[at], name[at + min(1u, left - 1)], name[at + min(2u, left - 1)], name[at + min(3u, left - 1)]) * \
     vec4(1.0, float(left > 1), float(left > 2), float(left > 3)))
#define WRITE(name, at, left, value)     \
    {                                    \
        const uint a_ = at, l_ = left;   \
        const vec4 v_ = value;           \
        name[a_] = v_.x;                 \
        if (l_ > 1) name[a_ + 1] = v_.y; \
        if (l_ > 2) name[a_ + 2] = v_.z; \
        if (l_ > 3) name[a_ + 3] = v_.w; \
    }
#else
#define ROW vec4
#define READ(name, at, left) name[(at) / 4]
#define WRITE(name, at, left, value) name[(at) / 4] = value
#endif

layout(set = 0, binding = 0) buffer Streams { ROW streams[]; };              // [..][hc][h], in place if there is something to add
layout(set = 0, binding = 1) readonly buffer Y { ROW y[]; };                 // [adds][m][h]
layout(set = 0, binding = 2) readonly buffer Write { float write_[]; };      // [hc]
layout(set = 0, binding = 3) readonly buffer Retain { float retain[]; };     // [hc]
layout(set = 0, binding = 4) readonly buffer Read { float read_[]; };        // [reads][hc]

// An error in a weight goes into a whole row, and Vulkan promises little of exp() and of divisions. This rounds only at the end:
// e^-z = 2^k (one + rest), and the first quotient is corrected by what the sum and the division lost.
float sigmoid(float z) {
    z = clamp(z, -87.0, 87.0);  // 1e-38, the smallest normal number, and as good as 1
    precise const float k = roundEven(z * -1.44269504);
    precise float f = fma(k, -uintBitsToFloat(0x3f317200u), -z);  // ln 2 in two parts, the first with few bits
    f = fma(k, -uintBitsToFloat(0x35bfbe8eu), f);
    precise float q = fma(f, 1.0 / 5040.0, 1.0 / 720.0);
    q = fma(q, f, 1.0 / 120.0);
    q = fma(q, f, 1.0 / 24.0);
    q = fma(q, f, 1.0 / 6.0);
    q = fma(q, f, 0.5);
    q = fma(q * f, f, f);  // e^f - 1
    precise const float one = 1.0 + q, rest = q - (one - 1.0), power = uintBitsToFloat(uint(int(k) + 127) << 23);
    precise const float e = one * power, sum = 1.0 + e, big = max(1.0, e), lost = min(1.0, e) - (sum - big) + rest * power;
    precise const float r = 1.0 / sum;
    precise const float result = fma(r, fma(-r, sum, 1.0) - r * lost, r);
    return result;
}

// The weights do not depend on the token. There are at most 32: each invocation of a subgroup computes one, number 8 g + s that of
// stream s in group g, and all read them from there.
float mix_[2 * HC], take[HC], keep[HC];
void weights() {
    const uint lane = gl_SubgroupInvocationID, g = lane / 8, s = lane % 8;
    float z = 0.0;
    if (s < HC) {
        if (g < READS) z = read_[g * HC + s];
        if (ADDS > 0 && g == 2) z = write_[s];
        if (ADDS > 0 && g == 3) z = -retain[s];
    }
    z = sigmoid(z);
    if (g == 2) z = 2.0 * z;
    if (g == 3) z = fma(-p.max_forget, z, 1.0);
    EACH(i, HC) {
        EACH(r, READS) mix_[r * HC + i] = subgroupBroadcast(z, 8 * r + i);
        if (ADDS > 0) {
            take[i] = subgroupBroadcast(z, 16 + i);
            keep[i] = subgroupBroadcast(z, 24 + i);
        }
    }
}
