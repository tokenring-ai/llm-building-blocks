// The Gated Delta Product recurrence on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// gated_delta_product_metal.h.
//
// The state's columns do not depend on each other. A simdgroup keeps 4 of them in registers through all
// tokens, each lane a few of their rows, so that a product with a key or a query needs shuffles only and no
// update needs a barrier. The simdgroups of a threadgroup share the work that is the same for all columns: they
// normalise the keys and queries of up to 8 tokens at a time into threadgroup memory. The next ones are on their
// way from memory meanwhile.
//
// A decay is one number a head and token, so the state is not multiplied by it. The kernel carries the product
// of the decays beside the state, writes what an update adds divided by it, and only multiplies the state when
// the product gets small.
//
// Compile with -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise: a state that forgets nothing
// adds up the rounding errors of all tokens, and the kernel splits off those of the decays, which the fast
// mode would take for zero.
#include <metal_stdlib>
#include "gated_delta_product_metal.h"
using namespace metal;

constant uint DK [[function_constant(0)]];       // 1 to 256
constant uint NH [[function_constant(1)]];       // 1 to 16
constant bool PARTIAL [[function_constant(2)]];  // dv is no multiple of a threadgroup's columns
constant bool NORM [[function_constant(3)]];
constant uint GROUPS [[function_constant(4)]];   // simdgroups of a threadgroup, 4 or 8
constant uint COLUMNS = 4 * GROUPS;              // of the state
constant uint ROWS = GDP_ROWS(DK);               // rows a lane holds: lane * ROWS and the next
constant uint STEPS = NH + 1;                    // vectors of a token: its keys, then its query
constant uint TOKENS = GDP_BATCH(DK, NH, GROUPS);
constant uint VECTORS = TOKENS * STEPS;
constant uint EACH = (VECTORS + GROUPS - 1) / GROUPS;  // vectors a simdgroup prepares, at most MOST
constant uint MOST = 8;
#define UNROLL _Pragma("clang loop unroll(full)")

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
// One vector as it comes from memory: the lane's rows of an update's key or of the token's query, and with an
// update one of the threadgroup's columns of its value.
struct Raw {
    float x[8], v;
    float gate;  // an update's beta, or the token's g beside its query
};
inline Raw fetch(Inputs in, constant GatedDeltaProductArgs& a, uint t0, uint i, uint row, uint column) {
    Raw o;
    const uint t = t0 + i / STEPS, r = i % STEPS;
    const bool live = t < a.m && i < VECTORS, query = r == NH;
    const size_t token = size_t(t) * a.nk, values = size_t(t) * a.nv;
    device const float* x = query ? in.q + token * DK : in.k + (token * NH + r) * DK;
    UNROLL
    for (uint e = 0; e < 8; ++e)
        if (e < ROWS) o.x[e] = live && row + e < DK ? x[row + e] : 0.0f;
    o.v = live && !query && column < a.dv ? in.v[(values * NH + r) * a.dv + column] : 0.0f;
    o.gate = !live ? 0.0f : query ? in.g[values] : in.beta[values * NH + r];
    return o;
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

// The sums of 4 columns over a simdgroup: lane l gets that of column COLUMN(l). Shuffles cost next to nothing; a
// simd_sum takes as long as five multiplications.
#define COLUMN(l) (((l) & 1) * 2 + ((l) >> 1 & 1))
inline float sum4(float4 a, uint lane) {
    const bool odd1 = lane & 1, odd2 = lane & 2;
    const float2 y = (odd1 ? a.zw : a.xy) + simd_shuffle_xor(odd1 ? a.xy : a.zw, 1);
    float z = (odd2 ? y.y : y.x) + simd_shuffle_xor(odd2 ? y.x : y.y, 2);
    z += simd_shuffle_xor(z, 4);
    z += simd_shuffle_xor(z, 8);
    return z + simd_shuffle_xor(z, 16);
}

// Threadgroup (COLUMNS columns, value head) of GROUPS simdgroups.
kernel void gated_delta_product(constant GatedDeltaProductArgs& a [[buffer(0)]],
                                device const float* q [[buffer(1)]],     // [m][nk][dk]
                                device const float* k [[buffer(2)]],     // [m][nk][nh][dk]
                                device const float* v [[buffer(3)]],     // [m][nv][nh][dv]
                                device const float* g [[buffer(4)]],     // [m][nv]
                                device const float* beta [[buffer(5)]],  // [m][nv][nh]
                                device float* state [[buffer(6)]],       // [nv][dk][dv], in place
                                device float* y [[buffer(7)]],           // [m][nv][dv]
                                threadgroup float* shared [[threadgroup(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint pitch = 32 * ROWS, h = tg.y, row = lane * ROWS, key = a.periodic ? h % a.nk : h / (a.nv / a.nk);
    threadgroup float* xs = shared;                          // [VECTORS][row]: normalised
    threadgroup float* vs = xs + VECTORS * pitch;            // [VECTORS][column]
    threadgroup float4* gates = (threadgroup float4*)(vs + VECTORS * COLUMNS);  // [VECTORS]: beta, or a decay's two parts
    const uint column0 = COLUMNS * tg.x, c0 = column0 + 4 * sg, column = COLUMN(lane);
    const Inputs in{q + key * DK, k + key * NH * DK, v + h * NH * a.dv, g + h, beta + h * NH};
    device float* mine = state + (size_t(h) * DK + row) * a.dv;
    float4 S[8];  // the state is fade (1 + slip) S
    float fade = 1.0f, slip = 0.0f;
    UNROLL
    for (uint r = 0; r < 8; ++r)
        S[r] = r < ROWS && row + r < DK ? load4(mine + r * a.dv, c0, a.dv) : 0.0f;
    Raw next[MOST];
    UNROLL
    for (uint e = 0; e < MOST; ++e)
        if (e < EACH) next[e] = fetch(in, a, 0, e * GROUPS + sg, row, column0 + lane);
    for (uint t0 = 0; t0 < a.m; t0 += TOKENS) {
        UNROLL
        for (uint e = 0; e < MOST; ++e) {
            const uint i = e * GROUPS + sg;
            if (e >= EACH || i >= VECTORS) continue;
            const bool query = i % STEPS == NH;
            float size = 1.0f;
            if (NORM) {
                size = 0.0f;
                UNROLL
                for (uint r = 0; r < 8; ++r)
                    if (r < ROWS) size += next[e].x[r] * next[e].x[r];
                size = 1.0f / sqrt(simd_sum(size) + a.eps);
            }
            if (query) size *= 1.0f / sqrt(float(DK));
            UNROLL
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) xs[i * pitch + row + r] = next[e].x[r] * size;
            if (lane < COLUMNS) vs[i * COLUMNS + lane] = next[e].v;
            if (lane == 0) gates[i] = query ? float4(decay_of(next[e].gate), 0.0f, 0.0f) : float4(next[e].gate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t0 + TOKENS < a.m) {
            UNROLL
            for (uint e = 0; e < MOST; ++e)
                if (e < EACH) next[e] = fetch(in, a, t0 + TOKENS, e * GROUPS + sg, row, column0 + lane);
        }
        const uint tokens = min(TOKENS, a.m - t0);
        for (uint i = 0; i < tokens; ++i) {
            const uint first = i * STEPS;
            const float2 decay = gates[first + NH].xy;
            const float faded = fade * decay.x;
            if (faded < 0x1p-16f) {
                const float f = fma(fade, slip, fade) * decay.x;
                UNROLL
                for (uint r = 0; r < 8; ++r)
                    if (r < ROWS) S[r] *= f;
                fade = 1.0f;
                slip = 0.0f;
            } else {
                slip += fma(fade, decay.x, -faded) * inverse(faded) + decay.y;
                fade = faded;
            }
            const float f = fma(fade, slip, fade), inverse_f = inverse(f);
            // Each pass over the rows adds what the last update found and reads for the next one, or for the query.
            float4 read = 0.0f;
            float x[8];
            UNROLL
            for (uint r = 0; r < 8; ++r)
                if (r < ROWS) {
                    x[r] = xs[first * pitch + row + r];
                    read = fma(S[r], x[r], read);
                }
            for (uint u = 0; u < NH; ++u) {
                const uint at = first + u;
                const float d = gates[at].x * (vs[at * COLUMNS + 4 * sg + column] - f * sum4(read, lane)) * inverse_f;
                const float4 delta(simd_broadcast(d, 0), simd_broadcast(d, 2), simd_broadcast(d, 1), simd_broadcast(d, 3));
                read = 0.0f;
                UNROLL
                for (uint r = 0; r < 8; ++r)
                    if (r < ROWS) {
                        const float then = xs[(at + 1) * pitch + row + r];
                        S[r] = fma(x[r], delta, S[r]);
                        read = fma(S[r], then, read);
                        x[r] = then;
                    }
            }
            const float result = f * sum4(read, lane);
            if (lane < 4 && c0 + column < a.dv) y[(size_t(t0 + i) * a.nv + h) * a.dv + c0 + column] = result;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float f = fma(fade, slip, fade);
    UNROLL
    for (uint r = 0; r < 8; ++r)
        if (r < ROWS && row + r < DK) store4(mine + r * a.dv, c0, a.dv, f * S[r]);
}
