// What the three shaders share. An invocation has 4 places at a time, that is 4 bins of a frame next to each other. Input frames that do
// not count are not used, output frames that do not count are written as zeros.
#extension GL_EXT_control_flow_attributes : require
layout(constant_id = 0) const int KERNEL = 3;
layout(constant_id = 1) const int STRIDE = 2;
layout(constant_id = 2) const int TERMS = 9;        // input channels (1 if depthwise) * KERNEL * KERNEL
layout(constant_id = 3) const bool PLAIN = false;   // the kernel is one number and all frames are one line
layout(constant_id = 4) const bool SHORT = false;   // the lines of the output have fewer than 4 bins
layout(constant_id = 5) const bool RELU = true;
layout(constant_id = 6) const bool X_FOURS = false;       // the lines of the input are a multiple of 4
layout(constant_id = 7) const bool WEIGHT_FOURS = false;  // TERMS is one
layout(push_constant) uniform Push {
    int out_, frames, bins, valid, pad;
    int to_frames, to_bins, to_valid;  // the output's
} p;
layout(set = 0, binding = 0) readonly restrict buffer X { float x[]; };  // [in][frames][bins]
layout(set = 0, binding = 0) readonly restrict buffer X4 { vec4 x4[]; };
layout(set = 0, binding = 1) readonly restrict buffer Weight { float weight[]; };  // [out][TERMS]
layout(set = 0, binding = 1) readonly restrict buffer Weight4 { vec4 weight4[]; };
layout(set = 0, binding = 2) readonly restrict buffer Bias { float bias[]; };    // [out]
layout(set = 0, binding = 3) writeonly restrict buffer Y { float y[]; };         // [out][to_frames][to_bins]

int up(int a, int b) { return (a + b - 1) / b; }

// Number `four` of the fours in a line: where it starts. The last one is moved back until it fits, and computed twice.
int begins(int four, int line) { return SHORT ? 0 : min(4 * four, line - 4); }

void store(uint to, int first, int line, int counted, vec4 v) {
    [[unroll]] for (int i = 0; i < 4; ++i)
        if (!SHORT || i < line) y[to + first + i] = first + i >= counted ? 0.0 : RELU ? max(v[i], 0.0) : v[i];
}

// What the kernel sees at one of its numbers, for 4 places
vec4 seen(uint from, int row, int column) {
    vec4 v;
    const uint line = (from * p.frames + clamp(row, 0, p.valid - 1)) * p.bins;
    [[unroll]] for (int i = 0; i < 4; ++i) {
        const int at = column + i * STRIDE;
        const float number = x[line + clamp(at, 0, p.bins - 1)];
        v[i] = row >= 0 && row < p.valid && at >= 0 && at < p.bins ? number : 0.0;
    }
    return v;
}
// The same for a term; frame and bin: of the first place.
vec4 term(int j, int frame, int bin, int line) {
    if (!PLAIN) return seen(j / (KERNEL * KERNEL), STRIDE * frame - p.pad + j / KERNEL % KERNEL, STRIDE * bin - p.pad + j % KERNEL);
    const uint at = uint(j) * line + bin;
    if (X_FOURS) return x4[at / 4];
    vec4 v;
    [[unroll]] for (int i = 0; i < 4; ++i) v[i] = x[at + (SHORT ? min(i, line - 1) : i)];
    return v;
}
