// The scaled causal convolution with residual on Metal. Formulas and layouts: ../../SPEC.md.
//
// A thread has 4 channels of up to SC_TOKENS tokens. It asks for all their inputs at once and then computes, instead of going from
// token to token. Only the first tokens need the history, so the thread that has read it also writes the new one.
//
// dispatchThreads(ceil(channels / 4), ceil(m / SC_TOKENS)). Compile with -fmetal-math-mode=relaxed.
#include <metal_stdlib>
#include "scaled_convolution_metal.h"
using namespace metal;

constant uint TAPS [[function_constant(0)]];   // 2 to 8
constant bool OWN [[function_constant(1)]];    // dynamic
constant bool ODD [[function_constant(2)]];    // channels is no multiple of 4
constant bool SPLIT [[function_constant(3)]];  // 4 channels may be of several heads
constant uint BEFORE = TAPS - 1;

// Loops end at a constant of the compiler and skip what the function constants rule out: that way arrays stay in registers.
#define EACH(i, n, most) _Pragma("clang loop unroll(full)") for (uint i = 0; i < most; ++i) if (i < n)

// Channels c to c + 3 of a row of n; those past its end are 0 and are not written.
inline float4 load4(device const float* p, uint c, uint n) {
    if (!ODD) return *(device const packed_float4*)(p + c);
    float4 v = 0.0f;
    for (uint i = 0; i < 4; ++i)
        if (c + i < n) v[i] = p[c + i];
    return v;
}
inline void store4(device float* p, uint c, uint n, float4 v) {
    if (!ODD) *(device packed_float4*)(p + c) = v;
    else
        for (uint i = 0; i < 4; ++i)
            if (c + i < n) p[c + i] = v[i];
}

kernel void sc_block(constant ScArgs& a [[buffer(0)]],
                     device const float* x [[buffer(1)]],       // [m][channels]
                     device float* history [[buffer(2)]],       // [taps - 1][channels], the oldest first
                     device const float* weight [[buffer(3)]],  // static: [channels][taps], the oldest first; dynamic: [taps][channels], by lag
                     device const float* own [[buffer(4)]],     // [m][heads][taps], by lag
                     device float* y [[buffer(5)]],             // [m][channels]
                     uint2 at [[thread_position_in_grid]]) {
    const uint c = 4 * at.x, n = a.channels, t0 = SC_TOKENS * at.y, tokens = min(uint(SC_TOKENS), a.m - t0);
    float4 in[SC_TOKENS + 7], w[8], more[SC_TOKENS][8];  // in: the BEFORE inputs before the first token, then those of the tokens
    EACH(i, BEFORE, 7) in[i] = t0 ? load4(x + size_t(t0 + i - BEFORE) * n, c, n) : load4(history + i * n, c, n);
    EACH(t, tokens, SC_TOKENS) in[BEFORE + t] = load4(x + size_t(t0 + t) * n, c, n);
    EACH(lag, TAPS, 8) {
        if (OWN) {
            w[lag] = load4(weight + lag * n, c, n);
        } else {
            EACH(k, 4, 4) w[lag][k] = weight[min(c + k, n - 1) * TAPS + BEFORE - lag];
        }
    }
    if (OWN) {
        const uint size = n / a.heads;
        const uint4 head = min(c + uint4(0, 1, 2, 3), n - 1) / size;
        EACH(t, tokens, SC_TOKENS) {
            device const float* row = own + size_t(t0 + t) * a.heads * TAPS;
            EACH(lag, TAPS, 8) {
                if (SPLIT) {
                    EACH(k, 4, 4) more[t][lag][k] = row[head[k] * TAPS + lag];
                } else {
                    more[t][lag] = row[head.x * TAPS + lag];
                }
            }
        }
    }
    EACH(t, tokens, SC_TOKENS) {
        float4 sum = in[BEFORE + t];
        EACH(lag, TAPS, 8) sum = fma(OWN ? w[lag] + more[t][lag] : w[lag], in[BEFORE + t - lag], sum);
        store4(y + size_t(t0 + t) * n, c, n, a.scale * sum);
    }
    if (t0 == 0) EACH(i, BEFORE, 7) {
        const uint row = a.m + i;  // of the history and x, one after the other
        store4(history + i * n, c, n, row < BEFORE ? in[row] : load4(x + size_t(row - BEFORE) * n, c, n));
    }
}
