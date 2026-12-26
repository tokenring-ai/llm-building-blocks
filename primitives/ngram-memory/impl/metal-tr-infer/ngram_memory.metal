// The n-gram memory on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch: ngram_memory_metal.h.
//
// ngram_gate: a threadgroup takes one stream of one token and goes over its row once. A thread asks for all of its columns at once and
// keeps them in registers while the threadgroup adds up the four sums that the gate and the norms need, and then writes. For one token
// that is all of inject_conv, too: the filter then sees nothing but the history and the token itself.
//
// For more tokens it leaves two numbers a stream, the gate and the gate over the size of the gated value: what the filter sees of a
// token is that token's value times the second. ngram_filter has 4 channels of one token to a thread, and ngram_history then moves the
// history on. Threads with the inputs of several tokens, as in short-convolution, need so many registers that they are slower.
//
// Compile with -fmetal-math-mode=relaxed.
#include <metal_stdlib>
#include "ngram_memory_metal.h"
using namespace metal;

constant uint KIND [[function_constant(0)]];
constant uint V [[function_constant(1)]];
constant bool ODD [[function_constant(2)]];
constant uint TAPS [[function_constant(3)]];
constant uint DILATION [[function_constant(4)]];
constant bool PLAIN = KIND == NG_PLAIN, NORMED = KIND == NG_NORMED, SCALES = KIND == NG_SCALES, ONE = KIND == NG_ONE;
constant bool HAS_LIVE = PLAIN || NORMED;
constant uint PAST = (TAPS - 1) * DILATION;

// Loops end at a constant of the compiler and skip what the function constants rule out: that way arrays stay in registers.
#define EACH(i, n, most) _Pragma("clang loop unroll(full)") for (uint i = 0; i < most; ++i) if (i < n)

// Columns d to d + 3 of a row of n numbers; those past its end are 0 and are not written.
template <class P>
inline float4 load4(P p, uint d, uint n) {
    if (!ODD || d + 4 <= n) return float4(*(device const packed_float4*)(p + d));
    float4 v = 0.0f;
    for (uint i = 0; i < 4; ++i)
        if (d + i < n) v[i] = p[d + i];
    return v;
}
inline void store4(device float* p, uint d, uint n, float4 v) {
    if (!ODD || d + 4 <= n) *(device packed_float4*)(p + d) = v;
    else
        for (uint i = 0; i < 4; ++i)
            if (d + i < n) p[d + i] = v[i];
}
// Weight number t of channels d to d + 3 of a stream.
inline float4 tap(device const float* weight, uint t, uint d, uint n) {
    const uint4 at = min(d + uint4(0, 1, 2, 3), n - 1) * TAPS + t;
    return float4(weight[at.x], weight[at.y], weight[at.z], weight[at.w]);
}
inline float4 silu(float4 v) { return v / (1.0f + precise::exp(-v)); }

struct Columns {
    float4 x, v, gain, offset;
};

kernel void ngram_gate(constant NgramArgs& a [[buffer(NG_ARGS)]],
                       device float* streams [[buffer(NG_STREAMS)]],         // [m][hc][h]
                       device const float* key [[buffer(NG_KEY)]],           // [m][hc][h]
                       device const float* value [[buffer(NG_VALUE)]],       // [m][h]
                       device const uchar* live [[buffer(NG_LIVE), function_constant(HAS_LIVE)]],  // [m]
                       device const float* key_norm [[buffer(NG_KEY_NORM)]],      // [hc][h]
                       device const float* query_norm [[buffer(NG_QUERY_NORM)]],  // [hc][h]
                       device const float* key_bias [[buffer(NG_KEY_BIAS), function_constant(NORMED)]],      // [hc][h]
                       device const float* value_bias [[buffer(NG_VALUE_BIAS), function_constant(NORMED)]],  // [h]
                       device const float* gain [[buffer(NG_GAIN)]],
                       device const float* offset [[buffer(NG_OFFSET), function_constant(NORMED)]],  // [hc][h]
                       device const float* weight [[buffer(NG_WEIGHT), function_constant(ONE)]],     // [hc][h][TAPS]
                       device float* history [[buffer(NG_HISTORY), function_constant(ONE)]],         // [PAST][hc][h]
                       device float2* numbers [[buffer(NG_NUMBERS), function_constant(SCALES)]],     // [m][hc]
                       threadgroup float4* shared [[threadgroup(0)]],
                       uint2 at [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint s = at.x, token = at.y, h = a.h;
    if (HAS_LIVE && live[token] == 0) return;
    const size_t own = size_t(s) * h, wide = size_t(a.hc) * h, row = token * wide + own;
    Columns c[NG_WIDEST];
    float4 sums = 0.0f;  // x * x, k * k, x * k * w, v * v
    EACH(i, V, NG_WIDEST) {
        const uint d = 4 * (tid + i * 32 * sgs);
        if (d >= h) continue;
        c[i].x = load4(streams + row, d, h);
        c[i].v = load4(value + size_t(token) * h, d, h);
        float4 k = load4(key + row, d, h);
        const float4 w = load4(key_norm + own, d, h) * load4(query_norm + own, d, h);
        if (NORMED) {
            k += load4(key_bias + own, d, h);
            c[i].v += load4(value_bias, d, h);
            c[i].gain = load4(gain, d, h);
            c[i].offset = load4(offset + own, d, h);
        }
        if (ONE) c[i].gain = load4(gain + own, d, h);
        sums += float4(dot(c[i].x, c[i].x), dot(k, k), dot(c[i].x * w, k), PLAIN ? 0.0f : dot(c[i].v, c[i].v));
    }
    sums = simd_sum(sums);
    if (sgs > 1) {
        if (lane == 0) shared[sg] = sums;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums = simd_sum(lane < sgs ? shared[lane] : float4(0.0f));
    }
    const float4 mean = sums / float(h);
    const float match = sums.z / precise::sqrt(mean.x + a.eps) / precise::sqrt(mean.y + a.eps) / precise::sqrt(float(h));
    const float root = precise::sqrt(max(fabs(match), 1e-6f));
    const float gate = 1.0f / (1.0f + precise::exp(match > 0.0f ? -root : match < 0.0f ? root : a.zero_sign ? -root : 0.0f));
    const float by = PLAIN ? 0.0f : NORMED ? 1.0f / precise::sqrt(mean.w + a.eps) : gate / precise::sqrt(gate * gate * mean.w + a.eps);
    if (SCALES) {
        if (tid == 0) numbers[size_t(token) * a.hc + s] = float2(gate, by);
        return;
    }
    EACH(i, V, NG_WIDEST) {
        const uint d = 4 * (tid + i * 32 * sgs);
        if (d >= h) continue;
        const float4 x = c[i].x, v = c[i].v;
        float4 r;
        if (PLAIN) r = fma(gate, v, x);
        if (NORMED) r = fma(by * v * c[i].gain, gate + c[i].offset, x);
        if (ONE) {
            const float4 seen = by * v * c[i].gain;
            device const float* w = weight + own * TAPS;
            device float* past = history + own;
            float4 sum = tap(w, TAPS - 1, d, h) * seen;
            for (uint t = 0; t + 1 < TAPS; ++t) sum = fma(tap(w, t, d, h), load4(past + t * DILATION * wide, d, h), sum);
            for (uint t = 0; t + 1 < PAST; ++t) store4(past + t * wide, d, h, load4(past + (t + 1) * wide, d, h));
            store4(past + (PAST - 1) * wide, d, h, seen);
            r = x + fma(gate, v, silu(sum));
        }
        store4(streams + row, d, h, r);
    }
}

// What the filter sees of token t: channels d to d + 3 of stream s.
struct Seen {
    device const float *value, *norm;
    device const float2* numbers;
    uint hc, h, s, d;
    float4 unit;
    float4 of(uint t, float4 v) const { return numbers[size_t(t) * hc + s].y * v * unit; }
    float4 load(uint t) const { return load4(value + size_t(t) * h, d, h); }
};

kernel void ngram_filter(constant NgramArgs& a [[buffer(NG_ARGS)]],
                             device float* streams [[buffer(NG_STREAMS)]],
                             device const float* value [[buffer(NG_VALUE)]],
                             device const float* norm [[buffer(NG_GAIN)]],
                             device const float* weight [[buffer(NG_WEIGHT)]],
                             device const float* history [[buffer(NG_HISTORY)]],
                             device const float2* numbers [[buffer(NG_NUMBERS)]],
                             uint3 at [[thread_position_in_grid]]) {
    const uint d = 4 * at.x, s = at.y, token = at.z, h = a.h;
    const size_t own = size_t(s) * h, wide = size_t(a.hc) * h;
    const Seen seen = {value, norm, numbers, a.hc, h, s, d, load4(norm + own, d, h)};
    float4 sum = 0.0f;
    for (uint t = 0; t < TAPS; ++t) {
        const uint back = (TAPS - 1 - t) * DILATION;
        const float4 row = token < back ? load4(history + (PAST + token - back) * wide + own, d, h) : seen.of(token - back, seen.load(token - back));
        sum = fma(tap(weight + own * TAPS, t, d, h), row, sum);
    }
    device float* to = streams + token * wide + own;
    store4(to, d, h, load4(to, d, h) + fma(numbers[size_t(token) * a.hc + s].x, seen.load(token), silu(sum)));
}
// And the history after it, oldest row first: a row is read before it is replaced.
kernel void ngram_history(constant NgramArgs& a [[buffer(NG_ARGS)]],
                          device const float* value [[buffer(NG_VALUE)]],
                          device const float* norm [[buffer(NG_GAIN)]],
                          device float* history [[buffer(NG_HISTORY)]],
                          device const float2* numbers [[buffer(NG_NUMBERS)]],
                          uint2 at [[thread_position_in_grid]]) {
    const uint d = 4 * at.x, s = at.y, h = a.h;
    const size_t own = size_t(s) * h, wide = size_t(a.hc) * h;
    const Seen seen = {value, norm, numbers, a.hc, h, s, d, load4(norm + own, d, h)};
    for (uint t = 0; t < PAST; ++t) {
        const uint row = t + a.m;
        store4(history + t * wide + own, d, h, row < PAST ? load4(history + row * wide + own, d, h) : seen.of(row - PAST, seen.load(row - PAST)));
    }
}
