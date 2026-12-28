// A few tokens times rows of a matrix, in float32, straight from the checkpoint's bytes. The activations pass through shared memory, because all
// subgroups of a workgroup use them; a subgroup multiplies with ROWS rows of one matrix: subgroups that read two at a time are slower.
//
// Needs subgroups of exactly 32, and for NVFP4 float16 arithmetic that keeps subnormal numbers.
#if FORMAT == 100
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 16);  // DenormPreserve
#endif
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint TOKENS = 1;     // of a workgroup: 1, 2, 4 or 8
layout(constant_id = 1) const uint ROWS = 8;
layout(constant_id = 2) const uint SHARED = 8192;  // floats of shared memory for activations, at least 1024 * TOKENS
layout(constant_id = 3) const bool WHOLE = false;  // the columns are a multiple of 32
layout(constant_id = 8) const bool BY_FOUR = false;  // bfloat16 and NVFP4: read four words at once if WHOLE. Faster on an RTX 4070, not on a Radeon 8060S
const uint COLUMNS = SHARED / TOKENS;              // that are in shared memory at a time
#if FORMAT == 30
const uint EACH = 16;  // columns that an invocation multiplies at a time
#else
const uint EACH = 32;
#endif
const uint STEP = 32 * EACH;

shared vec4 xs[SHARED / 4];  // [TOKENS][COLUMNS]
shared float block[8][TOKENS];

// v becomes its sum over the workgroup, for all of its invocations
void block_sum(inout float v[TOKENS]) {
    [[unroll]] for (uint t = 0; t < TOKENS; ++t) {
        v[t] = subgroupAdd(v[t]);
        if (gl_SubgroupInvocationID == 0) block[gl_SubgroupID][t] = v[t];
    }
    barrier();
    [[unroll]] for (uint t = 0; t < TOKENS; ++t) {
        v[t] = 0.0;
        [[unroll]] for (uint i = 0; i < 8; ++i) v[t] += block[i][t];
    }
    barrier();
}

// Four floats of `from`, zeros for those from number `columns` on, where the first is number j
vec4 four(uvec2 from, uint index, uint j, uint columns) {
    vec4 v = vec4(0.0);
    if (WHOLE ? j < columns : j + 4 <= columns) {
        FourFloats all = FourFloats(at(from, index));
        return vec4(all.v[0], all.v[1], all.v[2], all.v[3]);
    }
    if (!WHOLE) [[unroll]] for (uint e = 0; e < 3; ++e)
        if (j + e < columns) v[e] = Floats(from).v[index + e];
    return v;
}
// Columns c0 to c0 + columns - 1 of tokens t0 .. of x [m][k], times the norm's weights if there are any, to shared memory, zeros behind them.
// Adds their squares (without the weights) to `squares`.
void stage(uvec2 x, uvec2 weight, uint k, uint m, uint t0, uint c0, uint columns, bool rounded, inout float squares[TOKENS]) {
    const bool norm = given(weight);
    for (uint i = gl_LocalInvocationIndex; i < (columns + STEP - 1) / STEP * STEP / 4; i += 256) {
        vec4 by = vec4(1.0);
        if (norm) by = four(weight, c0 + 4 * i, 4 * i, columns);
        [[unroll]] for (uint t = 0; t < TOKENS; ++t) {
            vec4 v = vec4(0.0);
            if (t0 + t < m) v = four(x, (t0 + t) * k + c0 + 4 * i, 4 * i, columns);
            if (norm) {
                [[unroll]] for (uint e = 0; e < 4; ++e) squares[t] = fma(v[e], v[e], squares[t]);
                v *= by;
            }
            if (rounded) [[unroll]] for (uint e = 0; e < 4; ++e) v[e] = to_bf16(v[e]);
            xs[t * (COLUMNS / 4) + i] = v;
        }
    }
}

// ---- What an invocation loads of a row, from column c on ----

#if FORMAT == 8
struct Raw { uint q[8], head; };
Raw load(uvec2 W, uvec2 S, uint k, uint r, uint c) {
    const uint byte = r * (k / 32 * 34) + c / 32 * 34;
    uint v[9];
    Few all = Few(at(W, byte / 4));
    [[unroll]] for (uint i = 0; i < 9; ++i) v[i] = all.v[i];
    const bool odd = (byte & 2) != 0;
    Raw raw;
    [[unroll]] for (uint i = 0; i < 8; ++i) raw.q[i] = odd ? v[i + 1] : v[i] >> 16 | v[i + 1] << 16;
    raw.head = odd ? v[0] >> 16 : v[0] & 0xffffu;
    return raw;
}
#elif FORMAT == 12
struct Raw { uvec4 q, head; };
Raw load(uvec2 W, uvec2 S, uint k, uint r, uint c) {
    const uint block_ = (r * (k / 256 * 144) + c / 256 * 144) / 16;
    return Raw(Fours(W).v[block_ + 1 + (gl_SubgroupInvocationID & 7)], Fours(W).v[block_]);
}
#elif FORMAT == 100
struct Raw { uint q[4], head; };
Raw load(uvec2 W, uvec2 S, uint k, uint r, uint c) {
    const uint first = r * (k / 8) + c / 8;
    const uint s = r * (k / 16) + c / 16, w = Words(S).v[s / 4];
    Raw raw;
    if (WHOLE && BY_FOUR) {
        const uvec4 q = Fours(W).v[first / 4];
        [[unroll]] for (uint i = 0; i < 4; ++i) raw.q[i] = q[i];
    } else {
        Few all = Few(at(W, first));
        [[unroll]] for (uint i = 0; i < 4; ++i) raw.q[i] = all.v[i];
    }
    raw.head = s % 4 == 3 ? w >> 24 | Words(S).v[s / 4 + 1] << 8 : w >> 8 * (s % 4);
    if (!WHOLE && c + 16 >= k) raw.head &= 0xff;  // columns that are not there have a zero scale
    return raw;
}
// Columns i and i + 4 of a word's eight, divided by 2^14: the bits of a code are moved to where a float16 has the same.
f16vec2 pair(uint q, uint i) {
    const uint v = q >> 4 * i;
    return unpackFloat2x16((v & 0x00070007) << 9 | (v & 0x00080008) << 12);
}
#else
struct Raw { uint q[8]; };
Raw load(uvec2 W, uvec2 S, uint k, uint r, uint c) {
    Raw raw;
    const uint first = r * k + c;
    if (WHOLE && BY_FOUR) {
        const uvec4 a = Fours(W).v[first / 8], b = Fours(W).v[first / 8 + 1];
        [[unroll]] for (uint i = 0; i < 4; ++i) raw.q[i] = a[i], raw.q[i + 4] = b[i];
        return raw;
    }
    if (WHOLE) {
        Few all = Few(at(W, first / 2));
        [[unroll]] for (uint i = 0; i < 8; ++i) raw.q[i] = all.v[i];
        return raw;
    }
    [[unroll]] for (uint i = 0; i < 8; ++i) {  // with odd k every second row begins in the middle of a word
        const uint a = first + 2 * i;
        raw.q[i] = c + 2 * i >= k ? 0 : (a & 1) == 0 ? Words(W).v[a / 2] : Words(W).v[a / 2] >> 16 | Words(W).v[a / 2 + 1] << 16;
        if (c + 2 * i + 1 >= k) raw.q[i] &= 0xffff;
    }
    return raw;
}
#endif

const uint PARTS = EACH / 4;  // vec4 of activations that belong to a Raw

float product(const Raw raw, const vec4 v[PARTS]) {
    float s = 0.0;
#if FORMAT == 8
    [[unroll]] for (uint i = 0; i < 8; ++i)
        [[unroll]] for (uint e = 0; e < 4; ++e) s = fma(float(bitfieldExtract(int(raw.q[i]), int(8 * e), 8)), v[i][e], s);
    return s * from_half(raw.head);
#elif FORMAT == 12
    [[unroll]] for (uint h = 0; h < 2; ++h) {
        const vec2 by = q4k_scale(raw.head, (gl_SubgroupInvocationID & 6) + h);
        float group = 0.0, total = 0.0;
        [[unroll]] for (uint i = 0; i < 4; ++i)
            [[unroll]] for (uint e = 0; e < 4; ++e) {
                group = fma(float(raw.q[i] >> (8 * e + 4 * h) & 15), v[4 * h + i][e], group);
                total += v[4 * h + i][e];
            }
        s = fma(group, by.x, fma(total, -by.y, s));
    }
    return s;
#elif FORMAT == 100
    [[unroll]] for (uint h = 0; h < 2; ++h) {
        float group = 0.0;
        [[unroll]] for (uint i = 0; i < 2; ++i) {
            [[unroll]] for (uint e = 0; e < 4; ++e) {
                const f16vec2 w = pair(raw.q[2 * h + i], e);
                group = fma(float(w.x), v[4 * h + 2 * i][e], group);
                group = fma(float(w.y), v[4 * h + 2 * i + 1][e], group);
            }
        }
        s = fma(group, fp8_scale(raw.head >> 8 * h) * 16384.0, s);
    }
    return s;
#else
    [[unroll]] for (uint i = 0; i < 8; ++i) {
        s = fma(uintBitsToFloat(raw.q[i] << 16), v[i / 2][i % 2 * 2], s);
        s = fma(uintBitsToFloat(raw.q[i] & 0xffff0000u), v[i / 2][i % 2 * 2 + 1], s);
    }
    return s;
#endif
}

// sum += products of rows r0 .. r0 + ROWS - 1 (of n) with the activations in shared memory, an invocation's part of them
void multiply(uvec2 W, uvec2 S, uint k, uint n, uint r0, uint c0, uint columns, uint turn, inout float sum[ROWS][TOKENS]) {
    const uint lane = gl_SubgroupInvocationID, steps = (columns + STEP - 1) / STEP;
    for (uint i = 0; i < steps; ++i) {
        // Rows of NVFP4 and bfloat16 are often a power of two apart: subgroups that read the same columns would all wait for one memory channel.
        const uint j0 = (FORMAT == 100 || FORMAT == 30 ? (i + turn) % steps : i) * STEP;
        // Q4_K: 16 columns from c and 16 from c + 32, which are in the same 16 bytes
        const uint wanted = j0 + (FORMAT == 12 ? lane / 8 * 256 + (lane & 6) * 32 + (lane & 1) * 16 : EACH * lane);
        const bool there = wanted < columns;
        const uint c = there ? wanted : 0;
        Raw raw[ROWS];
        [[unroll]] for (uint r = 0; r < ROWS; ++r) raw[r] = load(W, S, k, min(r0 + r, n - 1), c0 + c);
        [[unroll]] for (uint t = 0; t < TOKENS; ++t) {
            vec4 v[PARTS];
            [[unroll]] for (uint e = 0; e < PARTS; ++e) v[e] = xs[t * (COLUMNS / 4) + c / 4 + (FORMAT == 12 ? e % 4 + e / 4 * 8 : e)];
            [[unroll]] for (uint r = 0; r < ROWS; ++r) {
                const float s = product(raw[r], v);
                sum[r][t] += there ? s : 0.0;
            }
        }
    }
}
