// Kimi Delta Attention's recurrence on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch: kda_metal.h.
//
// The state's columns do not depend on each other. A simdgroup keeps 8 of them in registers through all
// tokens, each lane a few of their rows, so that a product with a key or a query needs shuffles only and no
// token needs a barrier. Four simdgroups share the work that is the same for all columns: they normalise
// 8 tokens at a time into threadgroup memory. The next 8 are on their way from memory meanwhile.
//
// Compile with -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise: a state that forgets almost
// nothing adds up the rounding errors of all tokens, and decay_of splits a rounding error off, which the
// fast mode would take for zero.
#include <metal_stdlib>
#include "kda_metal.h"
using namespace metal;

constant uint DK [[function_constant(0)]];       // 1 to 256
constant bool PARTIAL [[function_constant(1)]];  // dv is no multiple of 32
constant uint ROWS = (DK + 31) / 32;             // rows a lane holds: lane * ROWS and the next
constant uint EACH = ROWS > 4 ? 1 : 2;           // tokens a simdgroup prepares
constant uint BATCH = 4 * EACH;
constant uint COLUMNS = 32;                      // of a threadgroup

// exp(g), and the part of it that rounding took, relative to it. The state is put right by the sum of
// these after every batch. Otherwise tokens that fade the state by much the same tiny amount all fade it by
// the same wrong amount, and after some hundred of them the error is several times what it has to be.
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

struct Inputs {  // of this head
    device const float *q, *k, *g, *v, *beta;
};
// One token as it comes from memory: the lane's rows, and one column of the threadgroup's 32.
struct Raw {
    float q[8], k[8], g[8], v, beta;
};
inline Raw fetch(Inputs in, constant KdaArgs& a, uint t, uint row, uint column) {
    Raw x;
    const size_t gate = size_t(t) * a.heads, at = gate * DK + row;
    for (uint r = 0; r < 8; ++r)
        if (r < ROWS) {
            const bool live = t < a.m && row + r < DK;
            x.q[r] = live ? in.q[at + r] : 0.0f;
            x.k[r] = live ? in.k[at + r] : 0.0f;
            x.g[r] = live ? in.g[at + r] : 0.0f;
        }
    x.v = t < a.m && column < a.dv ? in.v[gate * a.dv + column] : 0.0f;
    x.beta = t < a.m ? in.beta[gate] : 0.0f;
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

// Threadgroup (32 columns, head) of 4 simdgroups.
kernel void kda_scan(constant KdaArgs& a [[buffer(0)]],
                     device const float* q [[buffer(1)]],     // [m][heads][dk]
                     device const float* k [[buffer(2)]],     // [m][heads][dk]
                     device const float* v [[buffer(3)]],     // [m][heads][dv]
                     device const float* g [[buffer(4)]],     // [m][heads][dk]
                     device const float* beta [[buffer(5)]],  // [m][heads]
                     device float* state [[buffer(6)]],       // [heads][dk][dv], in place
                     device float* y [[buffer(7)]],           // [m][heads][dv]
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[8 * 128], ks[8 * 128], decays[8 * 128];  // [BATCH][row]
    threadgroup float slips[4 * 256];                             // [simdgroup][row]
    threadgroup float vs[8][COLUMNS];
    threadgroup float betas[8];
    constexpr uint WIDTH = 256;  // of a row of slips
    const uint pitch = 32 * ROWS, h = tg.y, row = lane * ROWS;
    const uint column0 = COLUMNS * tg.x, c0 = column0 + 8 * sg, column = COLUMN(lane);
    const Inputs in{q + h * DK, k + h * DK, g + h * DK, v + h * a.dv, beta + h};
    device float* mine = state + (size_t(h) * DK + row) * a.dv;
    float4 S[8][2];
    for (uint r = 0; r < 8; ++r)
        for (uint c = 0; c < 2; ++c)
            S[r][c] = r < ROWS && row + r < DK ? load4(mine + r * a.dv, c0 + 4 * c, a.dv) : 0.0f;
    Raw next[2];
    for (uint e = 0; e < EACH; ++e) next[e] = fetch(in, a, sg * EACH + e, row, column0 + lane);
    for (uint t0 = 0; t0 < a.m; t0 += BATCH) {
        float slip[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint e = 0; e < EACH; ++e) {
            const uint i = sg * EACH + e;
            float2 size = 0.0f;
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) size += float2(next[e].q[r] * next[e].q[r], next[e].k[r] * next[e].k[r]);
            size = 1.0f / sqrt(simd_sum(size) + a.qk_eps);
            size.x *= 1.0f / sqrt(float(DK));
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) {
                    const uint at = i * pitch + row + r;
                    const float2 d = decay_of(next[e].g[r]);
                    qs[at] = next[e].q[r] * size.x;
                    ks[at] = next[e].k[r] * size.y;
                    decays[at] = d.x;
                    slip[r] += d.y;
                }
            vs[i][lane] = next[e].v;
            if (lane == 0) betas[i] = next[e].beta;
        }
        for (uint r = 0; r < 8; ++r)
            if (r < ROWS) slips[sg * WIDTH + row + r] = slip[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t0 + BATCH < a.m)
            for (uint e = 0; e < EACH; ++e) next[e] = fetch(in, a, t0 + BATCH + sg * EACH + e, row, column0 + lane);
        const uint tokens = min(BATCH, a.m - t0);
        for (uint i = 0; i < tokens; ++i) {
            float4 read[2] = {0.0f, 0.0f}, out[2] = {0.0f, 0.0f};
            float key[8];
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) {
                    const float d = decays[i * pitch + row + r];
                    key[r] = ks[i * pitch + row + r];
                    for (uint c = 0; c < 2; ++c) {
                        S[r][c] *= d;
                        read[c] = fma(S[r][c], key[r], read[c]);
                    }
                }
            const float d = betas[i] * (vs[i][8 * sg + column] - sum8(read[0], read[1], lane));
            const float4 delta[2] = {  // from the lanes that have columns 0 to 7
                float4(simd_broadcast(d, 0), simd_broadcast(d, 4), simd_broadcast(d, 2), simd_broadcast(d, 6)),
                float4(simd_broadcast(d, 1), simd_broadcast(d, 5), simd_broadcast(d, 3), simd_broadcast(d, 7))};
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) {
                    const float query = qs[i * pitch + row + r];
                    for (uint c = 0; c < 2; ++c) {
                        S[r][c] = fma(key[r], delta[c], S[r][c]);
                        out[c] = fma(S[r][c], query, out[c]);
                    }
                }
            const float result = sum8(out[0], out[1], lane);
            if (lane < 8 && c0 + column < a.dv) y[(size_t(t0 + i) * a.heads + h) * a.dv + c0 + column] = result;
        }
        for (uint r = 0; r < 8; ++r)
            if (r < ROWS) {
                float f = 0.0f;
                for (uint s = 0; s < 4; ++s) f += slips[s * WIDTH + row + r];
                for (uint c = 0; c < 2; ++c) S[r][c] = fma(S[r][c], f, S[r][c]);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 8; ++r)
        if (r < ROWS && row + r < DK)
            for (uint c = 0; c < 2; ++c) store4(mine + r * a.dv, c0 + 4 * c, a.dv, S[r][c]);
}
