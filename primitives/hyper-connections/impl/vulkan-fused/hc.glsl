// What the shaders of the hyper-connections share. Formulas and shapes: ../../SPEC.md.
//
// What takes the time is memory. A workgroup takes a token, and an invocation owns the same few columns of all its
// streams: it reads them once, keeps them over the one or two sums that everybody waits for, and writes what comes of them.
//
// Compiled with -DODD for rows whose length is no multiple of 4: these are then read number by number.
// Loops end at specialization constants, which are constants when the driver compiles, so that arrays stay in registers.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#define EACH(i, n) [[unroll]] for (uint i = 0; i < n; ++i)

layout(constant_id = 0) const uint HC = 4;  // streams, 1 to 8

// ROW(name) declares a buffer, READ(name, at, left) reads its numbers at .. at + 3, of which `left` exist; the others are 0.
// An index past the end is clamped and what came of it dropped: a load behind a condition is a branch, and loads
// then wait for each other.
#ifdef ODD
#define ROW float
#define ROW16 uint16_t
#define READ(name, at, left)                                                                                              \
    (vec4(name[at], name[at + min(1u, left - 1)], name[at + min(2u, left - 1)], name[at + min(3u, left - 1)]) *          \
     vec4(1.0, float(left > 1), float(left > 2), float(left > 3)))
#define READ16(name, at, left)                                                                                            \
    (uintBitsToFloat(uvec4(name[at], name[at + min(1u, left - 1)], name[at + min(2u, left - 1)], name[at + min(3u, left - 1)]) << 16) * \
     vec4(1.0, float(left > 1), float(left > 2), float(left > 3)))
#define WRITE_AS(type, name, at, left, value)  \
    {                                          \
        const uint a_ = at, l_ = left;         \
        const type v_ = value;                 \
        name[a_] = v_.x;                       \
        if (l_ > 1) name[a_ + 1] = v_.y;       \
        if (l_ > 2) name[a_ + 2] = v_.z;       \
        if (l_ > 3) name[a_ + 3] = v_.w;       \
    }
#define WRITE(name, at, left, value) WRITE_AS(vec4, name, at, left, value)
#define WRITE16(name, at, left, value) WRITE_AS(u16vec4, name, at, left, value)
#else
#define ROW vec4
#define ROW16 u16vec4
#define READ(name, at, left) name[(at) / 4]
#define READ16(name, at, left) uintBitsToFloat(uvec4(name[(at) / 4]) << 16)
#define WRITE(name, at, left, value) name[(at) / 4] = value
#define WRITE16(name, at, left, value) name[(at) / 4] = value
#endif

// To the nearest bfloat16, halves to even.
u16vec4 to_bf16(vec4 v) {
    const uvec4 b = floatBitsToUint(v);
    return u16vec4((b + 0x7fffu + (b >> 16 & 1u)) >> 16);
}

// `most` times the sigmoid of z. The factor goes into the exponent, or gates near the smallest normal number would pass
// through a smaller one, which a GPU may flush to 0.
float sigmoid(float z, float most) { return z < 0.0 ? exp(z + log(most)) / (1.0 + exp(z)) : most / (1.0 + exp(-z)); }
vec4 sigmoid(vec4 z) { return 1.0 / (1.0 + exp(-z)); }
