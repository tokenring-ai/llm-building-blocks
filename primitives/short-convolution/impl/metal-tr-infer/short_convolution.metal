// Short depthwise convolutions on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch: short_convolution_metal.h.
//
// A thread has 4 channels of CONV_TOKENS tokens. It asks for all their inputs at once and then computes, instead of going from
// token to token. The tokens before its first one are inputs as well, so the threadgroups do not wait for each other. Only the first
// tokens need the history, so the thread that has read it also writes the new one.
//
// Compile with -fmetal-math-mode=relaxed.
#include <metal_stdlib>
#include "short_convolution_metal.h"
using namespace metal;

constant uint TAPS [[function_constant(0)]];
constant bool ODD [[function_constant(1)]];
constant uint FORM [[function_constant(2)]];
constant uint BEFORE = TAPS - 1;
constant bool BF16 = FORM == 1, GATED = FORM == 2;

// Loops end at a constant of the compiler and skip what the function constants rule out: that way arrays stay in registers.
#define EACH(i, n, most) _Pragma("clang loop unroll(full)") for (uint i = 0; i < most; ++i) if (i < n)

// Channels c to c + 3 of a row of n; those past its end are 0 and are not written.
inline float4 load4(device const float* p, uint c, uint n) {
    if (!ODD || c + 4 <= n) return *(device const packed_float4*)(p + c);
    float4 v = 0.0f;
    for (uint i = 0; i < 4; ++i)
        if (c + i < n) v[i] = p[c + i];
    return v;
}
inline void store4(device float* p, uint c, uint n, float4 v) {
    if (!ODD || c + 4 <= n) *(device packed_float4*)(p + c) = v;
    else
        for (uint i = 0; i < 4; ++i)
            if (c + i < n) p[c + i] = v[i];
}

inline float4 round_bf16(float4 v) {  // halves to even; stays float32
    const uint4 bits = as_type<uint4>(v);
    return as_type<float4>((bits + 0x7fffu + (bits >> 16 & 1u)) & 0xffff0000u);
}
inline float4 product(float4 a, float4 b) {  // rounded once, whatever is done with it
#pragma METAL fp math_mode(safe) contract(off)
    return a * b;
}
// A token's input as it goes into the sum and into the history.
inline float4 input(device const float* in, uint t, uint c, uint n) {
    device const float* row = in + size_t(t) * (GATED ? 3 : 1) * n;
    const float4 v = load4(row, c, n);
    return GATED ? product(v, load4(row + 2 * size_t(n), c, n)) : BF16 ? round_bf16(v) : v;
}

kernel void conv_causal(constant ConvCausal& a [[buffer(0)]],
                        device const float* in [[buffer(1)]],      // [m][channels], or [m][3][channels] for `gated`
                        device float* history [[buffer(2)]],       // [taps - 1][channels], the oldest first
                        device const float* weight [[buffer(3)]],  // [channels][taps], the oldest first
                        device float* y [[buffer(4)]],             // [m][channels]
                        uint2 at [[thread_position_in_grid]]) {
    const uint c = 4 * at.x, n = a.channels, t0 = CONV_TOKENS * at.y, tokens = min(uint(CONV_TOKENS), a.m - t0);
    // Every index is a constant of the compiler, not of the function: else the arrays leave the registers. So token t0 + t is now[7 + t],
    // and w[lag] the weight of the input `lag` tokens earlier.
    float4 now[CONV_TOKENS + 7], after[CONV_TOKENS], w[8];
    EACH(lag, TAPS, 8) if (lag > 0) now[7 - lag] = t0 ? input(in, t0 - lag, c, n) : load4(history + (BEFORE - lag) * n, c, n);
    EACH(lag, TAPS, 8) {
        EACH(k, 4, 4) w[lag][k] = weight[min(c + k, n - 1) * TAPS + BEFORE - lag];
    }
    EACH(t, tokens, CONV_TOKENS) {
        now[7 + t] = input(in, t0 + t, c, n);
        if (GATED) after[t] = load4(in + (size_t(t0 + t) * 3 + 1) * n, c, n);
    }
    EACH(t, tokens, CONV_TOKENS) {
        float4 v = w[0] * now[7 + t];
        EACH(i, 7, 7) if (7 - i < TAPS) v = fma(w[7 - i], now[t + i], v);
        v = GATED ? v * after[t] : v / (1.0f + precise::exp(-v));
        store4(y + size_t(t0 + t) * n, c, n, BF16 ? round_bf16(v) : v);
    }
    if (t0 == 0) EACH(i, BEFORE, 7) {
        const uint row = a.m + i;  // of the history and the inputs, one after the other; behind the row that it goes to
        store4(history + i * n, c, n, row < BEFORE ? load4(history + row * n, c, n) : input(in, row - BEFORE, c, n));
    }
}

kernel void conv_inside(constant ConvInside& a [[buffer(0)]],
                        device const float* x [[buffer(1)]],       // [m][channels]
                        device const float* weight [[buffer(2)]],  // [sides][taps][channels], by lag
                        device const float* own [[buffer(3)]],     // [m][sides][taps][channels / group], by lag
                        device const int* segment [[buffer(4)]],   // [m]
                        device float* y [[buffer(5)]],             // [m][channels]
                        uint2 at [[thread_position_in_grid]]) {
    const uint c = 4 * at.x, n = a.channels, t0 = CONV_TOKENS * at.y, tokens = min(uint(CONV_TOKENS), a.m - t0);
    const uint groups = n / a.group;
    const uint4 of = min(c + uint4(0, 1, 2, 3), n - 1) / a.group;
    float4 now[CONV_TOKENS + 7], w[8], more[CONV_TOKENS][8];  // as in conv_causal
    bool same[CONV_TOKENS][8];
    EACH(lag, TAPS, 8) {
        if (lag > 0 && t0 > 0) now[7 - lag] = load4(x + size_t(t0 - lag) * n, c, n);
        w[lag] = load4(weight + size_t(a.side * TAPS + lag) * n, c, n);
    }
    // All of this before the first write: a load does not move ahead of one.
    EACH(t, tokens, CONV_TOKENS) {
        now[7 + t] = load4(x + size_t(t0 + t) * n, c, n);
        EACH(lag, TAPS, 8) {
            device const float* row = own + ((size_t(t0 + t) * a.sides + a.side) * TAPS + lag) * groups;
            more[t][lag] = ODD ? float4(row[of.x], row[of.y], row[of.z], row[of.w]) : float4(row[of.x]);
            same[t][lag] = t0 + t >= lag && segment[max(t0 + t, lag) - lag] == segment[t0 + t];
        }
    }
    EACH(t, tokens, CONV_TOKENS) {
        float4 sum = 0.0f;
        bool all = true;
        EACH(lag, TAPS, 8) {
            all = all && same[t][lag];
            sum = all ? fma(w[lag] + more[t][lag], now[7 + t - lag], sum) : sum;
        }
        store4(y + size_t(t0 + t) * n, c, n, sum);
    }
}
