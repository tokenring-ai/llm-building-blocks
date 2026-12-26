// What the three shaders of the filter share: the arguments and what the filter sees of a token.
#define GROUP_COLUMNS 64u
#include "ngram.glsl"
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint K = 4;  // taps
layout(constant_id = 1) const uint DILATION = 3;
layout(push_constant) uniform Push {
    uint m, hc, h;
} p;
layout(set = 0, binding = 0) buffer Streams { ROW streams[]; };            // [m][hc][h]
layout(set = 0, binding = 1) readonly buffer Value { ROW value[]; };       // [m][h]
layout(set = 0, binding = 2) readonly buffer Scales { vec2 scales[]; };    // [m][hc], of ngram_gate.comp
layout(set = 0, binding = 3) readonly buffer Weight { float weight[]; };   // [hc][h][K]
layout(set = 0, binding = 4) readonly buffer Norm { ROW norm[]; };         // [hc][h]
layout(set = 0, binding = 5) buffer History { ROW history[]; };            // [PAST][hc][h]
#define COLUMN (gl_WorkGroupID.x * 256 + FIRST(gl_LocalInvocationIndex))  // the first of the four of an invocation
const uint PAST = (K - 1) * DILATION;
