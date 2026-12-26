// What the two shaders of the per-layer embeddings share. Formulas and shapes: ../../SPEC.md.
//
// Compiled with -DODD for rows whose length is no multiple of 4: these are then read number by number.
#extension GL_EXT_control_flow_attributes : require
// Loops end at specialization constants, which are constants when the driver compiles, so that arrays stay in registers.
#define EACH(i, n) [[unroll]] for (uint i = 0; i < n; ++i)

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
