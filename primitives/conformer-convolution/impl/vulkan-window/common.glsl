// What both shaders share. An invocation has 4 channels next to each other.
#extension GL_EXT_control_flow_attributes : require
layout(constant_id = 0) const bool NARROW = false;  // fewer than 4 channels
layout(constant_id = 1) const bool FOURS = false;   // a multiple of 4
#define EACH(i, n) [[unroll]] for (int i = 0; i < n; ++i)

// The first channel of number `four` of a row's fours. The last one is moved back until it fits, and computed twice.
int begins(uint four, int channels) { return NARROW ? 0 : min(int(four) * 4, channels - 4); }

#define STORE(y, at, channels, v) EACH(i_, 4) if (!NARROW || i_ < channels) y[at + i_] = v[i_]

// Vulkan promises little of exp() and of divisions. This rounds only at the end: e^-z = 2^k (one + rest), and the first quotient is
// corrected by what the sum and the division lost.
vec4 sigmoid(vec4 z) {
    z = clamp(z, -87.0, 87.0);  // 1e-38, the smallest normal number, and as good as 1
    precise const vec4 k = roundEven(z * -1.44269504);
    precise vec4 f = fma(k, vec4(-uintBitsToFloat(0x3f317200u)), -z);  // ln 2 in two parts, the first with few bits
    f = fma(k, vec4(-uintBitsToFloat(0x35bfbe8eu)), f);
    precise vec4 q = fma(f, vec4(1.0 / 5040.0), vec4(1.0 / 720.0));
    q = fma(q, f, vec4(1.0 / 120.0));
    q = fma(q, f, vec4(1.0 / 24.0));
    q = fma(q, f, vec4(1.0 / 6.0));
    q = fma(q, f, vec4(0.5));
    q = fma(q * f, f, f);  // e^f - 1
    precise const vec4 one = 1.0 + q, rest = q - (one - 1.0), power = uintBitsToFloat(uvec4(ivec4(k) + 127) << 23);
    precise const vec4 e = one * power, sum = 1.0 + e, big = max(vec4(1.0), e), lost = min(vec4(1.0), e) - (sum - big) + rest * power;
    precise const vec4 r = 1.0 / sum;
    precise const vec4 result = fma(r, fma(-r, sum, vec4(1.0)) - r * lost, r);
    return result;
}
