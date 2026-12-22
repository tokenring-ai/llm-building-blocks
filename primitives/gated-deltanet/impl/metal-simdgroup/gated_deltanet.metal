// The Gated DeltaNet recurrence on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// gated_deltanet_metal.h.
//
// The state's columns do not depend on each other. A simdgroup keeps 8 of them in registers through all
// tokens, each lane a few of their rows, so that a product with a key or a query needs shuffles only and no
// token needs a barrier. Four simdgroups share the work that is the same for all columns: they normalise
// 8 tokens at a time into threadgroup memory. The next 8 are on their way from memory meanwhile.
//
// A decay is one number a head, so the state is not multiplied by it. The kernel carries the product of
// the decays beside the state, writes what a token adds divided by it, and only multiplies the state when
// the product gets small.
//
// Compile with -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise: a state that forgets nothing
// adds up the rounding errors of all tokens, and the kernel splits off those of the decays, which the fast
// mode would take for zero.
#include <metal_stdlib>
#include "gated_deltanet_metal.h"
using namespace metal;

constant uint DK [[function_constant(0)]];       // 1 to 256
constant bool PARTIAL [[function_constant(1)]];  // dv is no multiple of 32
constant bool NORM [[function_constant(2)]];
constant uint ROWS = (DK + 31) / 32;  // rows a lane holds: lane * ROWS and the next
constant uint EACH = ROWS > 4 ? 1 : 2;  // tokens a simdgroup prepares
constant uint BATCH = 4 * EACH;
constant uint COLUMNS = 32;  // of a threadgroup

// exp(g), and the part of it that rounding took, relative to it.
inline float2 decay_of(float g) {
    if (g < -0.35f) return float2(exp(g), 0.0f);
    float p = fma(g, 1.0f / 40320, 1.0f / 5040);  // exp(g) - 1 = g + g^2 p
    p = fma(g, p, 1.0f / 720);
    p = fma(g, p, 1.0f / 120);
    p = fma(g, p, 1.0f / 24);
    p = fma(g, p, 1.0f / 6);
    p = fma(g, p, 0.5f);
    p = fma(g * g, p, g);
    const float d = 1.0f + p;
    return float2(d, p - (d - 1.0f));
}

// 1 / x to a few units in the last place, at a seventh of the exact division's price.
inline float inverse(float x) {
#pragma METAL fp math_mode(fast)
    return 1.0f / x;
}

struct Inputs {  // of this head
    device const float *q, *k, *v, *g, *beta;
};
// One token as it comes from memory: the lane's rows, and one column of the threadgroup's 32.
struct Raw {
    float q[8], k[8], v, g, beta;
};
inline Raw fetch(Inputs in, constant GatedDeltaNetArgs& a, uint t, uint row, uint column) {
    Raw x;
    const bool live = t < a.m;
    const size_t at = size_t(t) * a.nk * DK + row, gate = size_t(t) * a.nv;
    for (uint r = 0; r < 8; ++r)
        if (r < ROWS) {
            x.q[r] = live && row + r < DK ? in.q[at + r] : 0.0f;
            x.k[r] = live && row + r < DK ? in.k[at + r] : 0.0f;
        }
    x.v = live && column < a.dv ? in.v[gate * a.dv + column] : 0.0f;
    x.g = live ? in.g[gate] : 0.0f;
    x.beta = live ? in.beta[gate] : 0.0f;
    return x;
}

inline float4 load4(device const float* p, uint c, uint dv) {
    if (!PARTIAL) return *(device const packed_float4*)(p + c);
    float4 v = 0.0f;
    for (uint i = 0; i < 4; ++i)
        if (c + i < dv) v[i] = p[c + i];
    return v;
}
inline void store4(device float* p, uint c, uint dv, float4 v) {
    if (!PARTIAL) *(device packed_float4*)(p + c) = v;
    else
        for (uint i = 0; i < 4; ++i)
            if (c + i < dv) p[c + i] = v[i];
}

// The sums of 8 columns over a simdgroup: lane l gets that of column COLUMN(l). Halving the columns with
// every exchange takes 9 shuffles, which cost next to nothing; 8 simd_sums take as long as 44 multiplications.
#define COLUMN(l) (((l) & 1) * 4 + ((l) & 2) + ((l) >> 2 & 1))
inline float sum8(float4 a, float4 b, uint lane) {
    const bool odd1 = lane & 1, odd2 = lane & 2, odd4 = lane & 4;
    const float4 x = (odd1 ? b : a) + simd_shuffle_xor(odd1 ? a : b, 1);
    const float2 y = (odd2 ? x.zw : x.xy) + simd_shuffle_xor(odd2 ? x.xy : x.zw, 2);
    float z = (odd4 ? y.y : y.x) + simd_shuffle_xor(odd4 ? y.x : y.y, 4);
    z += simd_shuffle_xor(z, 8);
    return z + simd_shuffle_xor(z, 16);
}

// Threadgroup (32 columns, value head) of 4 simdgroups.
kernel void gated_deltanet(constant GatedDeltaNetArgs& a [[buffer(0)]],
                           device const float* q [[buffer(1)]],     // [m][nk][dk]
                           device const float* k [[buffer(2)]],     // [m][nk][dk]
                           device const float* v [[buffer(3)]],     // [m][nv][dv]
                           device const float* g [[buffer(4)]],     // [m][nv]
                           device const float* beta [[buffer(5)]],  // [m][nv]
                           device float* state [[buffer(6)]],       // [nv][dk][dv], in place
                           device float* y [[buffer(7)]],           // [m][nv][dv]
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[8 * 128], ks[8 * 128];  // [BATCH][row]
    threadgroup float vs[8][COLUMNS], betas[8];
    threadgroup float2 decays[8];
    const uint pitch = 32 * ROWS, h = tg.y, row = lane * ROWS, key = a.periodic ? h % a.nk : h / (a.nv / a.nk);
    const uint column0 = COLUMNS * tg.x, c0 = column0 + 8 * sg, column = COLUMN(lane);
    const Inputs in{q + key * DK, k + key * DK, v + h * a.dv, g + h, beta + h};
    device float* mine = state + (size_t(h) * DK + row) * a.dv;
    float4 S[8][2];  // the state is fade (1 + slip) S
    float fade = 1.0f, slip = 0.0f;
    for (uint r = 0; r < 8; ++r)
        for (uint c = 0; c < 2; ++c)
            S[r][c] = r < ROWS && row + r < DK ? load4(mine + r * a.dv, c0 + 4 * c, a.dv) : 0.0f;
    Raw next[2];
    for (uint e = 0; e < EACH; ++e) next[e] = fetch(in, a, sg * EACH + e, row, column0 + lane);
    for (uint t0 = 0; t0 < a.m; t0 += BATCH) {
        for (uint e = 0; e < EACH; ++e) {
            const uint i = sg * EACH + e;
            float2 size = 1.0f;
            if (NORM) {
                size = 0.0f;
                for (uint r = 0; r < 8; ++r)
                    if (r < ROWS) size += float2(next[e].q[r] * next[e].q[r], next[e].k[r] * next[e].k[r]);
                size = 1.0f / sqrt(simd_sum(size) + a.eps);
            }
            size.x *= 1.0f / sqrt(float(DK));
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) {
                    qs[i * pitch + row + r] = next[e].q[r] * size.x;
                    ks[i * pitch + row + r] = next[e].k[r] * size.y;
                }
            vs[i][lane] = next[e].v;
            if (lane == 0) {
                betas[i] = next[e].beta;
                decays[i] = decay_of(next[e].g);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t0 + BATCH < a.m)
            for (uint e = 0; e < EACH; ++e) next[e] = fetch(in, a, t0 + BATCH + sg * EACH + e, row, column0 + lane);
        const uint tokens = min(BATCH, a.m - t0);
        for (uint i = 0; i < tokens; ++i) {
            const float faded = fade * decays[i].x;
            if (faded < 0x1p-16f) {
                const float f = fma(fade, slip, fade) * decays[i].x;
                for (uint r = 0; r < 8; ++r)
                    if (r < ROWS)
                        for (uint c = 0; c < 2; ++c) S[r][c] *= f;
                fade = 1.0f;
                slip = 0.0f;
            } else {
                slip += fma(fade, decays[i].x, -faded) * inverse(faded) + decays[i].y;
                fade = faded;
            }
            const float f = fma(fade, slip, fade);
            float4 read[2] = {0.0f, 0.0f}, out[2] = {0.0f, 0.0f};
            float ki[8];
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) {
                    ki[r] = ks[i * pitch + row + r];
                    for (uint c = 0; c < 2; ++c) read[c] = fma(S[r][c], ki[r], read[c]);
                }
            const float d = betas[i] * (vs[i][8 * sg + column] - f * sum8(read[0], read[1], lane)) * inverse(f);
            const float4 delta[2] = {  // from the lanes that have columns 0 to 7
                float4(simd_broadcast(d, 0), simd_broadcast(d, 4), simd_broadcast(d, 2), simd_broadcast(d, 6)),
                float4(simd_broadcast(d, 1), simd_broadcast(d, 5), simd_broadcast(d, 3), simd_broadcast(d, 7))};
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) {
                    const float qi = qs[i * pitch + row + r];
                    for (uint c = 0; c < 2; ++c) {
                        S[r][c] = fma(ki[r], delta[c], S[r][c]);
                        out[c] = fma(S[r][c], qi, out[c]);
                    }
                }
            const float result = f * sum8(out[0], out[1], lane);
            if (lane < 8 && c0 + column < a.dv) y[(size_t(t0 + i) * a.nv + h) * a.dv + c0 + column] = result;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float f = fma(fade, slip, fade);
    for (uint r = 0; r < 8; ++r)
        if (r < ROWS && row + r < DK)
            for (uint c = 0; c < 2; ++c) store4(mine + r * a.dv, c0 + 4 * c, a.dv, f * S[r][c]);
}
