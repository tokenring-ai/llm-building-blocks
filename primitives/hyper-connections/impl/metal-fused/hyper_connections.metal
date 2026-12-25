// Hyper-connections on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch: hyper_connections_metal.h.
//
// What takes the time is memory. One threadgroup takes a token, and a thread owns the same few columns of all its
// streams: it reads them once, keeps them in registers over the one or two sums that everybody waits for, and writes
// what comes of them. All that is needed is asked for before anything is waited for.
//
// Compile with -fmetal-math-mode=relaxed, not with the fast mode: it assumes that nothing is infinite, and exp may be.
#include <metal_stdlib>
#include "hyper_connections_metal.h"
using namespace metal;

constant uint HC [[function_constant(0)]];     // streams, 1 to 8
constant uint V [[function_constant(1)]];      // float4 columns a thread owns
constant bool ODD [[function_constant(2)]];    // h is no multiple of 4
constant bool ADD [[function_constant(3)]];    // hc_norm: add gate times y first
constant bool BF16 [[function_constant(4)]];   // xn, gates
constant uint PARTS [[function_constant(5)]];  // hc_norm_post: threadgroups a token
constant uint SLICE [[function_constant(6)]];  // hc_pre_part: columns a threadgroup takes, in units of 128
constant bool KEEP = HC * V <= 32;  // a thread's streams fit in its registers; if not, they are read twice

constant uint DOTS = 2 * HC;          // rows of W
constant uint DOT4 = (DOTS + 3) / 4;  // float4 that hold a number for each
constant bool WIDE = HC > 4;
// Rows of W whose columns a thread asks for at once: 16 float4. With a stream's worth at a time, threads mostly wait
// (45% slower at 256 tokens); with 32 float4 the registers are full, and it takes four times as long.
constant uint AHEAD = HC <= 2 ? 8 : HC <= 4 ? 4 : 2;

// Loops end at a constant of the compiler and skip what the function constants rule out: that way arrays stay in registers.
#define EACH(i, n, most) for (uint i = 0; i < most; ++i) if (i < n)

// `most` times the sigmoid of z. The factor goes into the exponent, or gates near the smallest normal number would pass
// through a smaller one, which is flushed to 0.
inline float sigmoid(float z, float most) {
    return z < 0.0f ? exp(z + log(most)) / (1.0f + exp(z)) : most / (1.0f + exp(-z));
}
inline float4 sigmoid(float4 z) { return 1.0f / (1.0f + exp(-z)); }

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
inline float4 load4(device const ushort* p, uint d, uint n) {
    if (!ODD) return as_type<float4>(uint4(*(device const packed_ushort4*)(p + d)) << 16);
    uint4 v = 0;
    for (uint i = 0; i < 4; ++i)
        if (d + i < n) v[i] = p[d + i];
    return as_type<float4>(v << 16);
}
// To the nearest bfloat16, halves to even.
inline void store4(device ushort* p, uint d, uint n, float4 v) {
    const uint4 b = as_type<uint4>(v);
    const ushort4 r = ushort4((b + 0x7fff + (b >> 16 & 1)) >> 16);
    if (!ODD) *(device packed_ushort4*)(p + d) = r;
    else
        for (uint i = 0; i < 4; ++i)
            if (d + i < n) p[d + i] = r[i];
}

// Where a thread is in its threadgroup, and that threadgroup's size.
struct Place {
    uint tid, width, sgs, sg, lane;
};
#define PLACE                                                                                                     \
    uint tid [[thread_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],                             \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// ---- scalar gates

// The sums of a token.
struct Sums {
    float4 v[4];    // the dots of its streams with the 2 HC rows of W
    float squares;
};

// Adds the products of the streams' columns d to `s`, and keeps the columns.
inline void add_columns(device const float* streams, device const float* W, uint h, uint d, thread Sums& s,
                        thread float4* keep) {
    float4 x[8], w[32];
    EACH(j, HC, 8) keep[j] = x[j] = load4(streams + size_t(j) * h, d, h);
    EACH(j, HC, 8) s.squares += dot(x[j], x[j]);
    EACH(b, (DOTS + AHEAD - 1) / AHEAD, 16) {
        EACH(i, AHEAD, 8) if (b * AHEAD + i < DOTS)
            EACH(j, HC, 8) w[(i * HC + j) & 31] = load4(W + (size_t(b * AHEAD + i) * HC + j) * h, d, h);
        EACH(i, AHEAD, 8) if (b * AHEAD + i < DOTS) {
            float t = 0.0f;
            EACH(j, HC, 8) t += dot(w[(i * HC + j) & 31], x[j]);
            const uint r = b * AHEAD + i;
            s.v[(r / 4) & 3][r % 4] += t;
        }
    }
}

// From the sums of a token to its gates: gate[] into the block; the others go to `post`.
inline void gates_of(thread Sums& s, constant HcPre& a, constant float* base, device float* post, uint lane, bool first,
                     thread float4* gate) {
    const float f = 1.0f / sqrt(s.squares / float(HC * a.h) + a.mix_eps);
    EACH(i, HC, 8) {
        const float z = s.v[i / 4][i % 4] * f * a.scale[0] + base[i];
        gate[i / 4][i % 4] = sigmoid(z, 1.0f) + a.gate_eps;
    }
    if (first && lane < HC) {
        const uint r = HC + lane;
        const float z = s.v[r / 4][r % 4] * f * a.scale[1] + base[r];
        post[lane] = sigmoid(z, a.magnitude) + a.gate_eps;
    }
}

// The mixed row and its norm.
inline void mix_and_norm(constant HcPre& a, device const float* streams, device const float* norm, device float* x,
                         thread const float4* gate, thread const float4* keep, threadgroup float* shared, Place at) {
    float4 z[8], w[8];
    float squares = 0.0f;
    EACH(i, V, 8) {
        const uint d = 4 * (at.tid + i * at.width);
        float4 v = 0.0f;
        w[i] = 0.0f;
        if (d < a.h) {
            w[i] = load4(norm, d, a.h);
            EACH(j, HC, 8) v = fma(KEEP ? keep[(i * HC + j) & 31] : load4(streams + size_t(j) * a.h, d, a.h), gate[j / 4][j % 4], v);
        }
        z[i] = v;
        squares += dot(v, v);
    }
    squares = simd_sum(squares);
    if (at.lane == 0) shared[at.sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = simd_sum(at.lane < at.sgs ? shared[at.lane] : 0.0f);
    const float f = 1.0f / sqrt(squares / float(a.h) + a.rms_eps);
    EACH(i, V, 8) {
        const uint d = 4 * (at.tid + i * at.width);
        if (d < a.h) store4(x, d, a.h, z[i] * f * w[i]);
    }
}

// Many tokens: a threadgroup for each.
kernel void hc_pre(constant HcPre& a [[buffer(0)]],
                   constant float* base [[buffer(1)]],         // [2 hc]
                   device const float* streams0 [[buffer(2)]],  // [m][hc][h]
                   device const float* W [[buffer(3)]],         // [2 hc][k]
                   device const float* norm [[buffer(4)]],      // [h]
                   device float* x [[buffer(5)]],               // [m][h]
                   device float* post [[buffer(6)]],            // [m][hc]
                   uint t [[threadgroup_position_in_grid]],
                   threadgroup float4* shared [[threadgroup(0)]], PLACE) {
    const Place at{tid, 32 * sgs, sgs, sg, lane};
    device const float* streams = streams0 + size_t(t) * HC * a.h;
    Sums s{{0.0f, 0.0f, 0.0f, 0.0f}, 0.0f};
    float4 keep[32], other[8];
    EACH(i, V, 8) {
        const uint d = 4 * (at.tid + i * at.width);
        if (d < a.h) {
            add_columns(streams, W, a.h, d, s, other);
            if (KEEP) EACH(j, HC, 8) keep[(i * HC + j) & 31] = other[j];
        } else if (KEEP) EACH(j, HC, 8) keep[(i * HC + j) & 31] = 0.0f;
    }
    EACH(i, DOT4, 4) s.v[i] = simd_sum(s.v[i]);
    s.squares = simd_sum(s.squares);
    if (at.lane == 0) {
        EACH(i, DOT4, 4) shared[at.sg * (DOT4 + 1) + i] = s.v[i];
        shared[at.sg * (DOT4 + 1) + DOT4].x = s.squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    EACH(i, DOT4, 4) s.v[i] = simd_sum(at.lane < at.sgs ? shared[at.lane * (DOT4 + 1) + i] : 0.0f);
    s.squares = simd_sum(at.lane < at.sgs ? shared[at.lane * (DOT4 + 1) + DOT4].x : 0.0f);
    float4 gate[2];
    gates_of(s, a, base, post + t * HC, at.lane, at.sg == 0, gate);
    mix_and_norm(a, streams, norm, x + size_t(t) * a.h, gate, keep, (threadgroup float*)(shared + sgs * (DOT4 + 1)), at);
}

// A few tokens. The sums first, a threadgroup of 256 threads for 128 SLICE columns of a token's streams in a row;
// simdgroup i of its 8 takes rows i, i + 8 and i + 16 of W, the one after the last being the streams themselves.
kernel void hc_pre_part(constant HcPre& a [[buffer(0)]],
                        device const float* streams [[buffer(2)]],
                        device const float* W [[buffer(3)]],
                        device float* part [[buffer(7)]],  // [m][slices][2 hc + 1]
                        uint2 g [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint k = HC * a.h;
    float4 x[4], w[3][4];
    EACH(j, SLICE, 4) {
        const uint d = (g.x * SLICE + j) * 128 + 4 * lane;
        x[j] = d < k ? load4(streams + size_t(g.y) * k, d, k) : 0.0f;
        EACH(i, DOTS / 8 + 1, 3) {
            const uint r = sg + 8 * i;
            w[i][j] = r < DOTS && d < k ? load4(W + size_t(r) * k, d, k) : x[j];
        }
    }
    device float* p = part + (g.y * a.slices + g.x) * (DOTS + 1);
    EACH(i, DOTS / 8 + 1, 3) {
        float s = 0.0f;
        EACH(j, SLICE, 4) s += dot(w[i][j], x[j]);
        s = simd_sum(s);
        if (lane == 0 && sg + 8 * i <= DOTS) p[sg + 8 * i] = s;
    }
}

// Then the rest, a threadgroup a token. The streams come in while the sums are added up.
kernel void hc_pre_finish(constant HcPre& a [[buffer(0)]],
                          constant float* base [[buffer(1)]],
                          device const float* streams0 [[buffer(2)]],
                          device const float* norm [[buffer(4)]],
                          device float* x [[buffer(5)]],
                          device float* post [[buffer(6)]],
                          device const float* part [[buffer(7)]],
                          uint t [[threadgroup_position_in_grid]],
                   threadgroup float4* shared [[threadgroup(0)]], PLACE) {
    const Place at{tid, 32 * sgs, sgs, sg, lane};
    device const float* streams = streams0 + size_t(t) * HC * a.h;
    float4 keep[32];
    if (KEEP) EACH(i, V, 8) {
        const uint d = 4 * (at.tid + i * at.width);
        EACH(j, HC, 8) keep[(i * HC + j) & 31] = d < a.h ? load4(streams + size_t(j) * a.h, d, a.h) : 0.0f;
    }
    Sums s{{0.0f, 0.0f, 0.0f, 0.0f}, 0.0f};
    for (uint c = at.lane; c < a.slices; c += 32) {
        device const float* p = part + (t * a.slices + c) * (DOTS + 1);
        EACH(i, DOTS, 16) s.v[i / 4][i % 4] += p[i];
        s.squares += p[DOTS];
    }
    EACH(i, DOT4, 4) s.v[i] = simd_sum(s.v[i]);
    s.squares = simd_sum(s.squares);
    float4 gate[2];
    gates_of(s, a, base, post + t * HC, at.lane, at.sg == 0, gate);
    mix_and_norm(a, streams, norm, x + size_t(t) * a.h, gate, keep, (threadgroup float*)shared, at);
}

// PARTS threadgroups a token: each sums the squares of the whole row y, a few KB, and adds to its share of the streams.
kernel void hc_norm_post(constant HcShape& a [[buffer(0)]],
                         device float* streams0 [[buffer(1)]],      // [m][hc][h], in place
                         device const float* y [[buffer(2)]],       // [m][h]
                         device const float* post [[buffer(3)]],    // [m][hc]
                         device const float* norm [[buffer(4)]],    // [h]
                         uint2 g [[threadgroup_position_in_grid]],
                   threadgroup float4* shared [[threadgroup(0)]], PLACE) {
    const Place at{tid, 32 * sgs, sgs, sg, lane};
    const uint t = g.y;
    device float* streams = streams0 + size_t(t) * HC * a.h;
    float4 v[8], x[32];
    float squares = 0.0f;
    EACH(i, V, 8) {
        const uint d = 4 * (at.tid + i * at.width);
        v[i] = d < a.h ? load4(y + size_t(t) * a.h, d, a.h) : 0.0f;
        if (KEEP) EACH(j, HC, 8) if (j % PARTS == g.x && d < a.h) x[(i * HC + j) & 31] = load4(streams + size_t(j) * a.h, d, a.h);
    }
    EACH(i, V, 8) squares += dot(v[i], v[i]);
    squares = simd_sum(squares);
    if (at.lane == 0) shared[at.sg].x = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = simd_sum(at.lane < at.sgs ? shared[at.lane].x : 0.0f);
    const float f = 1.0f / sqrt(squares / float(a.h) + a.rms_eps);
    EACH(i, V, 8) {
        const uint d = 4 * (at.tid + i * at.width);
        if (d >= a.h) break;
        const float4 u = v[i] * f * load4(norm, d, a.h);
        EACH(j, HC, 8) if (j % PARTS == g.x) {
            const float4 old = KEEP ? x[(i * HC + j) & 31] : load4(streams + size_t(j) * a.h, d, a.h);
            store4(streams + size_t(j) * a.h, d, a.h, fma(u, post[t * HC + j], old));
        }
    }
}

// ---- channel gates

// The norms of all streams of a token, and its next gates. These are sums over products of the normalised numbers; a
// stream's factor can be taken out of them, and so all sums are formed on the one way through the streams: for each stream
// its squares and what it gives to each gate.
template <typename T>
inline void norm_token(constant HcShape& a, device float* streams, device const float* y, device const float* post,
                       device const float* norms, device const float* inject, device T* xn, device float* next_post,
                       threadgroup float4* shared, Place at) {
    float4 x[32];
    float4 sums[18];  // [0..1] squares by stream, [2 + 2 s ..] the shares of stream s
    for (uint i = 0; i < 18; ++i) sums[i] = 0.0f;
    float4 gate[2];
    if (ADD) EACH(s, HC, 8) gate[s / 4][s % 4] = post[s];
    EACH(i, V, 8) {
        const uint d = 4 * (at.tid + i * at.width);
        if (d < a.h) {
            const float4 add = ADD ? load4(y, d, a.h) : 0.0f;
            float4 v[8], w[8], to[8];
            EACH(s, HC, 8) v[s] = load4(streams + size_t(s) * a.h, d, a.h);
            EACH(s, HC, 8) w[s] = load4(norms + size_t(s) * a.h, d, a.h);
            EACH(s, HC, 8) {
                if (ADD) {
                    v[s] = fma(add, gate[s / 4][s % 4], v[s]);
                    store4(streams + size_t(s) * a.h, d, a.h, v[s]);
                }
                sums[s / 4][s % 4] += dot(v[s], v[s]);
                v[s] *= w[s];
                if (KEEP) x[(i * HC + s) & 31] = v[s];
                EACH(r, HC, 8) to[r] = load4(inject + (size_t(r) * HC + s) * a.h, d, a.h);
                EACH(r, HC, 8) sums[2 + 2 * s + r / 4][r % 4] += dot(v[s], to[r]);
            }
        }
    }
    EACH(i, 18, 18) if (i / 2 <= HC && (i % 2 == 0 || WIDE)) {
        const float4 v = simd_sum(sums[i]);
        if (at.lane == 0) shared[at.sg * (WIDE ? 2 * HC + 2 : HC + 1) + (WIDE ? i : i / 2)] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    EACH(i, 18, 18) if (i / 2 <= HC && (i % 2 == 0 || WIDE))
        sums[i] = simd_sum(at.lane < at.sgs ? shared[at.lane * (WIDE ? 2 * HC + 2 : HC + 1) + (WIDE ? i : i / 2)] : 0.0f);
    float4 f[2], z[2] = {0.0f, 0.0f};
    for (uint i = 0; i < 2; ++i) f[i] = 1.0f / sqrt(sums[i] / float(a.h) + a.rms_eps);
    EACH(s, HC, 8) {
        z[0] += sums[2 + 2 * s] * f[s / 4][s % 4];
        if (WIDE) z[1] += sums[3 + 2 * s] * f[s / 4][s % 4];
    }
    if (at.tid < HC) next_post[at.tid] = sigmoid(z[at.tid / 4][at.tid % 4] / float(HC), 2.0f);
    EACH(i, V, 8) {
        const uint d = 4 * (at.tid + i * at.width);
        if (d >= a.h) break;
        EACH(s, HC, 8) {
            const float4 v = KEEP ? x[(i * HC + s) & 31]
                                  : load4(streams + size_t(s) * a.h, d, a.h) * load4(norms + size_t(s) * a.h, d, a.h);
            store4(xn + size_t(s) * a.h, d, a.h, v * f[s / 4][s % 4]);
        }
    }
}

kernel void hc_norm(constant HcShape& a [[buffer(0)]],
                    device float* streams [[buffer(1)]],       // [m][hc][h], changed if ADD
                    device const float* y [[buffer(2)]],       // [m][h], if ADD
                    device const float* post [[buffer(3)]],    // [m][hc], if ADD
                    device const float* norms [[buffer(4)]],   // [hc][h]
                    device const float* inject [[buffer(5)]],  // [hc][k]
                    device void* xn [[buffer(6)]],             // [m][hc][h] float32 or bfloat16
                    device float* next_post [[buffer(7)]],     // [m][hc]
                    uint t [[threadgroup_position_in_grid]],
                   threadgroup float4* shared [[threadgroup(0)]], PLACE) {
    const Place at{tid, 32 * sgs, sgs, sg, lane};
    const size_t row = size_t(t) * HC * a.h;
    if (BF16)
        norm_token(a, streams + row, y + size_t(t) * a.h, post + t * HC, norms, inject, (device ushort*)xn + row,
                   next_post + t * HC, shared, at);
    else
        norm_token(a, streams + row, y + size_t(t) * a.h, post + t * HC, norms, inject, (device float*)xn + row,
                   next_post + t * HC, shared, at);
}

template <typename T>
inline float4 mix_columns(device const T* xn, device const T* gates, uint h, uint d) {
    float4 v = 0.0f;
    EACH(s, HC, 8) v = fma(load4(xn + size_t(s) * h, d, h), sigmoid(load4(gates + size_t(s) * h, d, h)), v);
    return v / float(HC);
}

// A thread takes 4 channels of one token through all streams.
kernel void hc_mix(constant HcShape& a [[buffer(0)]],
                   device const void* xn [[buffer(1)]],     // [m][hc][h] float32 or bfloat16
                   device const void* gates [[buffer(2)]],  // [m][hc][h] of the same type
                   device float* x [[buffer(3)]],           // [m][h]
                   uint2 i [[thread_position_in_grid]]) {
    const size_t row = size_t(i.y) * HC * a.h;
    const float4 v = BF16 ? mix_columns((device const ushort*)xn + row, (device const ushort*)gates + row, a.h, 4 * i.x)
                          : mix_columns((device const float*)xn + row, (device const float*)gates + row, a.h, 4 * i.x);
    store4(x + size_t(i.y) * a.h, 4 * i.x, a.h, v);
}

kernel void hc_post(constant HcShape& a [[buffer(0)]],
                    device float* streams [[buffer(1)]],     // [m][hc][h], in place
                    device const float* y [[buffer(2)]],     // [m][h]
                    device const float* post [[buffer(3)]],  // [m][hc]
                    uint2 i [[thread_position_in_grid]]) {
    const uint d = 4 * i.x, t = i.y;
    const float4 add = load4(y + size_t(t) * a.h, d, a.h);
    device float* st = streams + size_t(t) * HC * a.h;
    float4 v[8];
    EACH(s, HC, 8) v[s] = load4(st + size_t(s) * a.h, d, a.h);
    EACH(s, HC, 8) store4(st + size_t(s) * a.h, d, a.h, fma(add, post[t * HC + s], v[s]));
}
