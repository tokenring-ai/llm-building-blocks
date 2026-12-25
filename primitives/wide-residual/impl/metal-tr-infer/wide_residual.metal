// The wide residual on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch: wide_residual_metal.h.
//
// What takes the time is memory. One threadgroup takes a token, and a thread owns the same few columns of all its streams: it loads
// them once, writes them back with the new output in them, and keeps only their sums for the reads, in registers, until the
// threadgroup has the sum of the squares.
//
// The weights do not depend on the token. Their sigmoids are taken from `constant` memory at fixed places, which lets the compiler
// compute them once for a dispatch and not in each thread.
//
// Compile with -fmetal-math-mode=relaxed; the sigmoid asks for the safe mode, as its corrections must not be simplified away.
#include <metal_stdlib>
#include "wide_residual_metal.h"
using namespace metal;

constant uint HC [[function_constant(0)]];
constant uint V [[function_constant(1)]];
constant bool ODD [[function_constant(2)]];
constant uint ADDS [[function_constant(3)]];
constant uint READS [[function_constant(4)]];
constant bool ROWS [[function_constant(5)]];

// Loops end at a constant of the compiler and skip what the function constants rule out: that way arrays stay in registers.
#define EACH(i, n, most) for (uint i = 0; i < most; ++i) if (i < n)

// Of a weight. An error in one goes into a whole row, so this rounds only at the end: e^-z = 2^k (one + rest), and the first
// quotient is corrected by what the sum and the division lost.
inline float sigmoid(float z) {
#pragma METAL fp math_mode(safe)
    z = clamp(z, -87.0f, 87.0f);  // 1e-38, the smallest normal number, and as good as 1
    const float k = rint(z * -1.44269504f);
    float f = fma(k, -0x1.62e4p-1f, -z);  // ln 2 in two parts, the first with few bits
    f = fma(k, -0x1.7f7d1cp-20f, f);
    float p = fma(f, 1.0f / 5040.0f, 1.0f / 720.0f);
    p = fma(p, f, 1.0f / 120.0f);
    p = fma(p, f, 1.0f / 24.0f);
    p = fma(p, f, 1.0f / 6.0f);
    p = fma(p, f, 0.5f);
    p = fma(p * f, f, f);  // e^f - 1
    const float one = 1.0f + p, rest = p - (one - 1.0f), power = as_type<float>(uint(int(k) + 127) << 23);
    const float e = one * power, sum = 1.0f + e, big = max(1.0f, e), lost = min(1.0f, e) - (sum - big) + rest * power;
    const float q = 1.0f / sum;
    return fma(q, fma(-q, sum, 1.0f) - q * lost, q);
}

// Columns d to d + 3 of a row of n numbers; those past its end are 0 and are not written.
inline float4 load4(device const float* p, uint d, uint n) {
    if (!ODD) return *(device const packed_float4*)(p + d);
    float4 v = 0.0f;
    for (uint i = 0; i < 4; ++i)
        if (d + i < n) v[i] = p[d + i];
    return v;
}
inline void store4(device float* p, uint d, uint n, float4 v) {
    if (!ODD) *(device packed_float4*)(p + d) = v;
    else
        for (uint i = 0; i < 4; ++i)
            if (d + i < n) p[d + i] = v[i];
}

// What a write does to a stream: keep * stream + take * y.
struct Write {
    float keep[8], take[8];
};
inline Write weights(constant WideShape& a, constant float* write, constant float* retain) {
    Write w;
    EACH(s, HC, 8) {
        w.keep[s] = fma(-a.max_forget, sigmoid(-retain[s]), 1.0f);
        w.take[s] = 2.0f * sigmoid(write[s]);
    }
    return w;
}
// The sum of the outputs of token t.
inline float4 output(constant WideShape& a, device const float* y, uint t, uint d) {
    const float4 v = load4(y + size_t(t) * a.h, d, a.h);
    return ADDS == 2 ? v + load4(y + size_t(a.m + t) * a.h, d, a.h) : v;
}

kernel void wide_write(constant WideShape& a [[buffer(0)]],
                       device float* streams [[buffer(1)]],   // [m][hc][h], in place
                       device const float* y [[buffer(2)]],   // [adds][m][h]
                       constant float* write [[buffer(3)]],   // [hc]
                       constant float* retain [[buffer(4)]],  // [hc]
                       uint2 at [[thread_position_in_grid]]) {
    const Write w = weights(a, write, retain);
    device float* row = streams + size_t(at.y) * HC * a.h;
    const uint d = 4 * at.x;
    const float4 more = output(a, y, at.y, d);
    float4 v[8];
    EACH(s, HC, 8) v[s] = load4(row + size_t(s) * a.h, d, a.h);
    EACH(s, HC, 8) store4(row + size_t(s) * a.h, d, a.h, fma(w.keep[s], v[s], w.take[s] * more));
}

kernel void wide_read(constant WideShape& a [[buffer(0)]],
                      device float* streams [[buffer(1)]],      // [..][hc][h]; changed in place if there is something to add
                      device const float* y [[buffer(2)]],      // [adds][m][h]
                      constant float* write [[buffer(3)]],      // [hc]
                      constant float* retain [[buffer(4)]],     // [hc]
                      constant float* read [[buffer(5)]],       // [reads][hc]
                      device const float* norm [[buffer(6)]],   // [reads][h]
                      device float* x [[buffer(7)]],            // [reads][m][h]
                      device const int* rows [[buffer(8)]],     // [m]
                      threadgroup float2* shared [[threadgroup(0)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    float mix[16];
    EACH(r, READS, 2) EACH(s, HC, 8) mix[r * 8 + s] = sigmoid(read[r * HC + s]);
    Write w;
    if (ADDS) w = weights(a, write, retain);

    device float* row = streams + size_t(ROWS ? uint(rows[t]) : t) * HC * a.h;
    float4 z[16];
    float2 squares = 0.0f;
    EACH(i, V, 8) {
        const uint d = 4 * (tid + i * 32 * sgs);
        EACH(r, READS, 2) z[r * 8 + i] = 0.0f;
        if (d >= a.h) continue;
        float4 v[8], more = 0.0f;
        EACH(s, HC, 8) v[s] = load4(row + size_t(s) * a.h, d, a.h);
        if (ADDS) more = output(a, y, t, d);
        EACH(s, HC, 8) {
            if (ADDS) {
                v[s] = fma(w.keep[s], v[s], w.take[s] * more);
                store4(row + size_t(s) * a.h, d, a.h, v[s]);
            }
            EACH(r, READS, 2) z[r * 8 + i] = fma(mix[r * 8 + s], v[s], z[r * 8 + i]);
        }
        EACH(r, READS, 2) squares[r] += dot(z[r * 8 + i], z[r * 8 + i]);
    }
    squares = simd_sum(squares);
    if (lane == 0) shared[sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = simd_sum(lane < sgs ? shared[lane] : 0.0f);
    EACH(r, READS, 2) {
        const float f = 1.0f / sqrt(squares[r] / float(a.h) + a.eps);
        EACH(i, V, 8) {
            const uint d = 4 * (tid + i * 32 * sgs);
            if (d < a.h) store4(x + (size_t(r) * a.m + t) * a.h, d, a.h, z[r * 8 + i] * f * load4(norm + r * a.h, d, a.h));
        }
    }
}
