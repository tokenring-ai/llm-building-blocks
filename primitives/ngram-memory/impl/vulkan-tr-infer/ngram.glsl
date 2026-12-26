// What the shaders of the n-gram memory share. Formulas and shapes: ../../SPEC.md.
//
// Compiled with -DODD for an h that is no multiple of 4: rows are then read number by number. The file that includes this one defines
// GROUP_COLUMNS.
#extension GL_EXT_control_flow_attributes : require
// Loops end at specialization constants, which are constants when the driver compiles, so that arrays stay in registers.
#define EACH(i, n) [[unroll]] for (uint i = 0; i < n; ++i)

// An invocation has four columns of a row at a time, d + STEP * (0, 1, 2, 3): neighbours, or with -DODD each from another quarter of
// what its workgroup of GROUP_COLUMNS invocations has, so that a subgroup reads numbers that lie side by side with every load. FIRST(i):
// d of invocation i. READ(name, at, left) reads the numbers of columns d.. of the row that begins at `at` - d, of which `left` = h - d
// are not past its end; the others are 0. An index past the end is clamped and what came of it dropped: loads behind a condition wait for
// each other.
#ifdef ODD
#define ROW float
#define STEP GROUP_COLUMNS
#define FIRST(i) (i)
#define READ(name, at, left)                                                                                                         \
    (vec4(name[at], name[at + min(STEP, left - 1)], name[at + min(2 * STEP, left - 1)], name[at + min(3 * STEP, left - 1)]) * \
     vec4(1.0, float(left > STEP), float(left > 2 * STEP), float(left > 3 * STEP)))
#define WRITE(name, at, left, value)                   \
    {                                                  \
        const uint a_ = at, l_ = left;                 \
        const vec4 v_ = value;                         \
        name[a_] = v_.x;                               \
        if (l_ > STEP) name[a_ + STEP] = v_.y;         \
        if (l_ > 2 * STEP) name[a_ + 2 * STEP] = v_.z; \
        if (l_ > 3 * STEP) name[a_ + 3 * STEP] = v_.w; \
    }
#else
#define ROW vec4
#define STEP 1u
#define FIRST(i) ((i) * 4)
#define READ(name, at, left) name[(at) / 4]
#define WRITE(name, at, left, value) name[(at) / 4] = value
#endif

// z / (1 + e^-z). Vulkan lets exp(-z) be the more wrong the larger z is.
vec4 silu(vec4 z) {
    const vec4 a = clamp(z, -87.0, 87.0), k = roundEven(a * -1.44269504);
    vec4 f = fma(k, vec4(-0.693145751953125), -a);  // ln 2 in two parts, the first with few bits
    f = fma(k, vec4(-1.42860677e-6), f);
    vec4 e = fma(f, vec4(1.0 / 5040.0), vec4(1.0 / 720.0));
    e = fma(e, f, vec4(1.0 / 120.0));
    e = fma(e, f, vec4(1.0 / 24.0));
    e = fma(e, f, vec4(1.0 / 6.0));
    e = fma(e, f, vec4(0.5));
    e = fma(e * f, f, f) + 1.0;
    return z / fma(e, uintBitsToFloat(uvec4(ivec4(k) + 127) << 23), vec4(1.0));
}
