// Per-layer embeddings from a token table on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch: per_layer_embedding_metal.h.
//
// `inputs` and `add` are one kernel: a threadgroup takes a row, scales it to a size of 1 and adds it to another one. A thread has a few
// times four columns and keeps them in registers until the threadgroup has the sum of the squares.
//
// Compile with -fmetal-math-mode=relaxed.
#include <metal_stdlib>
#include "per_layer_embedding_metal.h"
using namespace metal;

constant uint V [[function_constant(0)]];
constant bool ODD [[function_constant(1)]];
constant bool OLD [[function_constant(2)]];

// Loops end at a constant of the compiler and skip what the function constants rule out: that way arrays stay in registers.
#define EACH(i, n, most) for (uint i = 0; i < most; ++i) if (i < n)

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

kernel void ple_rows(constant PleRows& a [[buffer(0)]],
                     device float* result [[buffer(1)]],
                     device const float* old [[buffer(2)]],
                     device const float* y [[buffer(3)]],
                     device const float* norm [[buffer(4)]],  // [h]
                     threadgroup float* shared [[threadgroup(0)]],
                     uint2 at [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = a.h;
    const size_t row = (size_t(at.y) * grid.x + at.x) * h;
    float4 ys[8], olds[8], norms[8];
    float sum = 0.0f;
    EACH(i, V, 8) {
        const uint d = 4 * (tid + i * 32 * sgs);
        if (d >= h) continue;
        ys[i] = load4(y + row, d, h);
        norms[i] = load4(norm, d, h);
        if (OLD) olds[i] = load4(old + row, d, h);
        sum += dot(ys[i], ys[i]);
    }
    sum = simd_sum(sum);
    if (sgs > 1) {
        if (lane == 0) shared[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(lane < sgs ? shared[lane] : 0.0f);
    }
    const float by = a.by / precise::sqrt(sum / float(h) * a.square + a.eps);
    EACH(i, V, 8) {
        const uint d = 4 * (tid + i * 32 * sgs);
        if (d < h) store4(result + row, d, h, OLD ? fma(by * ys[i], norms[i], a.keep * olds[i]) : by * ys[i] * norms[i]);
    }
}

kernel void ple_gate(constant PleGate& a [[buffer(0)]],
                     device float* result [[buffer(1)]],        // [m][dim]
                     device const float* x [[buffer(2)]],       // [m][dim]
                     device const float* inputs [[buffer(3)]],  // [m][layers][dim]
                     uint2 at [[thread_position_in_grid]]) {
    const uint d = 4 * at.x;
    const float4 v = load4(x + size_t(at.y) * a.dim, d, a.dim);
    const float4 u = 0.7978845608028654f * fma(0.044715f * v * v, v, v);
    const float4 gelu = v / (1.0f + precise::exp(-2.0f * u));  // v / 2 * (1 + tanh(u))
    store4(result + size_t(at.y) * a.dim, d, a.dim, gelu * load4(inputs + a.first + size_t(at.y) * a.apart, d, a.dim));
}
