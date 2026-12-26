// What the two shaders of the short convolutions share. Formulas and shapes: ../../SPEC.md.
//
// An invocation has 4 channels of up to TOKENS tokens. It asks for all their inputs at once and then computes, instead of going from
// token to token. The tokens before its first one are inputs as well, so the workgroups do not wait for each other.
//
// Dispatch (ceil(channels / 256), ceil(m / TOKENS), 1).
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint TAPS = 4;    // up to 8
const uint TOKENS = 8;                        // at least TAPS - 1
const uint BEFORE = TAPS - 1;
// Arrays stay in registers only where a loop ends at a constant and is unrolled.
#define EACH(i, n) [[unroll]] for (uint i = 0; i < n; ++i)

// Channels c to c + 3 of a row that begins at number `row`; those past its end are 0 and are not written. With -DODD, for a number
// of channels that is no multiple of 4, they are read one by one.
#ifdef ODD
#define ROW float
#define READ(name, row) \
    (vec4(name[(row) + c], name[(row) + near.y], name[(row) + near.z], name[(row) + near.w]) * there)
#define WRITE(name, row, value)                             \
    {                                                       \
        const vec4 v_ = value;                              \
        const uint r_ = (row) + c;                          \
        EACH(k_, 4) if (c + k_ < n) name[r_ + k_] = v_[k_]; \
    }
#else
#define ROW vec4
#define READ(name, row) name[((row) + c) / 4]
#define WRITE(name, row, value) name[((row) + c) / 4] = value
#endif
