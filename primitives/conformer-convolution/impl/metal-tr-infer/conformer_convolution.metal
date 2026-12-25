// The gate and the depthwise convolution of a Conformer layer on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// conformer_convolution_metal.h. Compile with -fmetal-math-mode=relaxed.
//
// A thread has 4 channels. In cc_convolve it computes 4 or 8 rows of them together, and goes over the taps 8 at a time with a window of the
// input in registers. So it reads a number of the input once for all rows that need it, and any number of taps takes the same registers.
#include <metal_stdlib>
#include "conformer_convolution_metal.h"
using namespace metal;

constant bool ODD [[function_constant(0)]];
constant int TAPS [[function_constant(1)]];
constant bool NORM [[function_constant(2)]];
constant bool SILU [[function_constant(3)]];

#define EACH(i, n) _Pragma("clang loop unroll(full)") for (int i = 0; i < n; ++i)

// Safe, as exp may be infinite.
inline float4 sigmoid(float4 z) {
#pragma METAL fp math_mode(safe)
    return 1.0f / (1.0f + precise::exp(-z));
}

// Channels c to c + 3 of a row of n; those past its end are 0 and are not written.
inline float4 load4(device const float* p, int c, int n) {
    if (!ODD) return *(device const packed_float4*)(p + c);
    float4 v = 0.0f;
    EACH(i, 4) if (c + i < n) v[i] = p[c + i];
    return v;
}
inline void store4(device float* p, int c, int n, float4 v) {
    if (!ODD) *(device packed_float4*)(p + c) = v;
    else EACH(i, 4) if (c + i < n) p[c + i] = v[i];
}

kernel void cc_gate(constant CcArgs& a [[buffer(0)]],
                    device const float* x [[buffer(1)]],  // [n][2 channels]
                    device float* y [[buffer(2)]],        // [n][channels]
                    uint2 at [[thread_position_in_grid]]) {
    const int c = 4 * at.x, r = at.y, n = a.channels;
    device const float* row = x + size_t(r) * 2 * n;
    store4(y + size_t(r) * n, c, n, r < a.valid ? load4(row, c, n) * sigmoid(load4(row + n, c, n)) : 0.0f);
}

// Channels c to c + 3 of row r of the input, which is zero outside of the clip.
inline float4 input(constant CcArgs& a, device const float* x, int r, int c) {
    return r >= 0 && r < a.n ? load4(x + size_t(r) * a.channels, c, a.channels) : 0.0f;
}

template <int ROWS>
kernel void cc_convolve(constant CcArgs& a [[buffer(0)]],
                        device const float* x [[buffer(1)]],           // [n][channels]
                        device const float* weight [[buffer(2)]],      // [channels][taps]
                        device const float* bias [[buffer(3)]],        // [channels]
                        device const float* norm_scale [[buffer(4)]],  // [channels]
                        device const float* norm_shift [[buffer(5)]],  // [channels]
                        device float* y [[buffer(6)]],                 // [n][channels]
                        uint2 at [[thread_position_in_grid]]) {
    const int c = 4 * at.x, r0 = ROWS * at.y, first = r0 - a.before, n = a.channels;
    const int4 channel = min(c + int4(0, 1, 2, 3), n - 1);  // past the end the last one again, for nothing
    float4 in[ROWS + 8], sum[ROWS];
    EACH(i, ROWS) in[i] = input(a, x, first + i, c), sum[i] = 0.0f;
    for (int j0 = 0; j0 < TAPS; j0 += 8) {
        float4 w[8];
        EACH(j, 8) {
            if (j0 + j < TAPS) EACH(k, 4) w[j][k] = weight[size_t(channel[k]) * TAPS + j0 + j];
            if (j0 + j + 1 < TAPS) in[ROWS + j] = input(a, x, first + ROWS + j0 + j, c);
        }
        EACH(j, 8) if (j0 + j < TAPS) EACH(i, ROWS) sum[i] = fma(w[j], in[i + j], sum[i]);
        EACH(i, ROWS) in[i] = in[i + 8];
    }
    const float4 b = load4(bias, c, n);  // last, as it may be larger than all else
    float4 scale = 1.0f, shift = 0.0f;
    if (NORM) scale = load4(norm_scale, c, n), shift = load4(norm_shift, c, n);
    EACH(i, ROWS) {
        if (r0 + i >= a.n) break;
        float4 z = sum[i] + b;
        if (NORM) z = fma(z, scale, shift);
        if (SILU) z *= sigmoid(z);
        store4(y + size_t(r0 + i) * n, c, n, z);
    }
}
template [[host_name("cc_convolve_4")]] kernel decltype(cc_convolve<4>) cc_convolve<4>;
template [[host_name("cc_convolve_8")]] kernel decltype(cc_convolve<8>) cc_convolve<8>;
