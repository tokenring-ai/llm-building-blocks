// The Sinkhorn residual on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch: sinkhorn_metal.h.
//
// The mixing matrix stays in registers: a thread holds what one source stream gives to all the others,
// and the 4 or 8 threads of a token add up over the sources with quad operations. In `pre` the dot
// products are taken in slices, so that one token fills the GPU; one threadgroup a token then does
// everything else.
//
// Compile with -fmetal-math-mode=relaxed. Its divisions are not correctly rounded, but later
// normalisations undo what earlier ones got wrong, and the errors measured are those of the safe mode,
// which takes 0.7 us longer. Not with the fast mode: it assumes that nothing is infinite.
#include <metal_stdlib>
#include "sinkhorn_metal.h"
using namespace metal;

constant uint HC [[function_constant(0)]];       // streams, 1 to 8
constant uint VECTORS [[function_constant(1)]];  // sinkhorn_finish: float4 columns a thread owns
constant uint SLICE [[function_constant(3)]];    // columns of a slice of the mix, a multiple of 128 up to 1024
constant bool ODD [[function_constant(2)]];      // sinkhorn_finish: h is not a multiple of 4
constant bool EARLY = HC * VECTORS <= 8;
constant bool WIDE = HC > 4;
constant uint LANES = HC > 4 ? 8 : 4;  // threads a token's matrix takes, one per source; the spare ones hold zeros
constant uint ROWS = 2 * HC + HC * HC;

inline float sigmoid(float z) { return 1.0f / (1.0f + exp(-z)); }

// One source stream's row of the matrix, by destination.
struct Row {
    float4 lo, hi;
    float sum() const { return dot(lo, 1.0f) + (WIDE ? dot(hi, 1.0f) : 0.0f); }
    void scale(float4 a, float4 b) {
        lo *= a;
        if (WIDE) hi *= b;
    }
};

inline float4 over_sources(float4 v) {
    v = quad_sum(v);
    if (WIDE) v += simd_shuffle_xor(v, 4);
    return v;
}

// `split` of one token by LANES threads; `src` is the thread's number among them.
template <typename Mixes>
inline void split_token(uint src, Mixes mixes, constant SinkhornSplit& a, constant float* base, device float* pre,
                        device float* post, device float* comb, thread float& gate) {
    const bool live = src < HC;
    gate = 0.0f;
    if (live) {
        gate = sigmoid(mixes[src] * a.scale[0] + base[src]) + a.eps;
        pre[src] = gate;
        post[src] = 2.0f * sigmoid(mixes[HC + src] * a.scale[1] + base[HC + src]);
    }
    Row c{0.0f, 0.0f};
    if (live) {
        float peak = -INFINITY;
        const uint at = 2 * HC + src * HC;
        for (uint i = 0; i < 8; ++i)
            if (i < HC) {
                const float v = mixes[at + i] * a.scale[2] + base[at + i];
                if (i < 4) c.lo[i] = v;
                else c.hi[i - 4] = v;
                peak = max(peak, v);
            }
        const bool4 in_lo = uint4(0, 1, 2, 3) < HC, in_hi = uint4(4, 5, 6, 7) < HC;
        c.lo = select(float4(0.0f), exp(c.lo - peak), in_lo);
        if (WIDE) c.hi = select(float4(0.0f), exp(c.hi - peak), in_hi);
        const float f = 1.0f / c.sum();
        c.scale(f, f);
        c.lo += select(float4(0.0f), float4(a.eps), in_lo);
        if (WIDE) c.hi += select(float4(0.0f), float4(a.eps), in_hi);
    }
    for (uint i = 0;; ++i) {
        c.scale(1.0f / (over_sources(c.lo) + a.eps), WIDE ? 1.0f / (over_sources(c.hi) + a.eps) : float4(0.0f));
        if (i + 1 >= a.iters) break;
        const float f = 1.0f / (c.sum() + a.eps);
        c.scale(f, f);
    }
    if (live)
        for (uint i = 0; i < 8; ++i)
            if (i < HC) comb[src * HC + i] = i < 4 ? c.lo[i] : c.hi[i - 4];
}

kernel void sinkhorn_split(constant SinkhornSplit& a [[buffer(0)]],
                           constant float* base [[buffer(1)]],       // [R]
                           device const float* mixes [[buffer(2)]],  // [m][R]
                           device float* pre [[buffer(3)]],          // [m][hc]
                           device float* post [[buffer(4)]],         // [m][hc]
                           device float* comb [[buffer(5)]],         // [m][hc * hc]
                           uint g [[threadgroup_position_in_grid]],
                           uint width [[threads_per_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint at = g * width + sg * 32 + lane, t = at / LANES;
    if (t >= a.m) return;  // whole quads leave
    float gate;
    split_token(at % LANES, mixes + size_t(t) * ROWS, a, base, pre + t * HC, post + t * HC, comb + t * HC * HC, gate);
}

inline float4 load4(device const float* p, uint at, uint n) {
    if (!ODD) return *(device const packed_float4*)(p + at);
    float4 v = 0.0f;
    for (uint i = 0; i < 4; ++i)
        if (at + i < n) v[i] = p[at + i];
    return v;
}

// The first pass of `pre`, any shape. Threadgroup (c, t) of 256 threads takes slice c of token t: its
// dot with each row of W and its sum of squares, into part[t][c][R + 1]. Everything is loaded before
// anything is used: a trip to memory takes about a microsecond, and so there is one, not one a row.
kernel void sinkhorn_mix(constant SinkhornMix& a [[buffer(0)]],
                         device const float* streams [[buffer(1)]],  // [m][k]
                         device const float* W [[buffer(2)]],        // [R][k]
                         device float* part [[buffer(3)]],
                         uint2 g [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint N = 8;
    float4 x[N], w[11][N];  // rows sg, sg + 8, ..; the one after the last is x itself
    for (uint j = 0; j < N; ++j)
        if (128 * j < SLICE) {
        const uint c = g.x * SLICE + 128 * j + 4 * lane;
        x[j] = c < a.k ? load4(streams + size_t(a.first + g.y) * a.k, c, a.k) : 0.0f;
        for (uint i = 0; i < 11; ++i)
            if (8 * i <= ROWS) {
                const uint r = sg + 8 * i;
                w[i][j] = r < ROWS && c < a.k ? load4(W + size_t(r) * a.k, c, a.k) : x[j];
            }
    }
    device float* p = part + (size_t(a.first + g.y) * a.slices + g.x) * (ROWS + 1);
    for (uint i = 0; i < 11; ++i)
        if (8 * i <= ROWS) {
            float s = 0.0f;
            for (uint j = 0; j < N; ++j)
        if (128 * j < SLICE) s += dot(w[i][j], x[j]);
            s = simd_sum(s);
            if (lane == 0 && sg + 8 * i <= ROWS) p[sg + 8 * i] = s;
        }
}

// The same for blocks of 8 tokens, an even number of streams and slices of a multiple of 32 columns.
// Threadgroup (c, 64 tokens, 24 rows) of 8 simdgroups multiplies 8 x 8 matrices out of threadgroup
// memory: read in place, each would touch 8 rows a power of two apart, which fight for the same cache sets.
kernel void sinkhorn_mix_blocks(constant SinkhornMix& a [[buffer(0)]],
                                device const float* streams [[buffer(1)]],
                                device const float* W [[buffer(2)]],
                                device float* part [[buffer(3)]],
                                uint3 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 xs[64 * 8], ws[24 * 8];
    const uint c0 = g.x * SLICE, t0 = g.y * 64, r0 = g.z * 24;
    const uint tokens = min(64u, a.m / 8 * 8 - t0), rows = min(24u, ROWS - r0);
    simdgroup_float8x8 acc[3];
    for (uint r = 0; r < 3; ++r) acc[r] = simdgroup_float8x8(0.0f);
    float squares[2] = {0.0f, 0.0f};
    for (uint c = c0; c < c0 + SLICE; c += 32) {
        for (uint i = 0; i < 2; ++i) {
            const uint e = tid + 256 * i, t = e / 8;
            const float4 v = t < tokens ? *(device const float4*)(streams + size_t(t0 + t) * a.k + c + e % 8 * 4) : 0.0f;
            xs[e] = v;
            squares[i] += dot(v, v);
        }
        if (tid / 8 < rows) ws[tid] = *(device const float4*)(W + size_t(r0 + tid / 8) * a.k + c + tid % 8 * 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (8 * sg < tokens)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 x, w;
                simdgroup_load(x, (threadgroup const float*)xs + 256 * sg + 8 * j, 32);
                for (uint r = 0; r < 3; ++r)
                    if (8 * r < rows) {
                        simdgroup_load(w, (threadgroup const float*)ws + 256 * r + 8 * j, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(acc[r], x, w, acc[r]);
                    }
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint stride = a.slices * (ROWS + 1);
    device float* p = part + size_t(t0) * stride + g.x * (ROWS + 1);
    if (8 * sg < tokens)
        for (uint r = 0; r < 3; ++r)
            if (8 * r < rows) simdgroup_store(acc[r], p + size_t(8 * sg) * stride + r0 + 8 * r, stride);
    if (r0 == 0)
        for (uint i = 0; i < 2; ++i) {  // 8 neighbours hold one token's squares
            float v = quad_sum(squares[i]);
            v += simd_shuffle_xor(v, 4);
            const uint t = (tid + 256 * i) / 8;
            if (lane % 8 == 0 && t < tokens) p[size_t(t) * stride + ROWS] = v;
        }
}

// The rest of `pre`, one threadgroup a token, whose threads own VECTORS float4 columns each.
kernel void sinkhorn_finish(constant SinkhornPre& a [[buffer(0)]],
                            constant float* base [[buffer(1)]],
                            device const float* streams [[buffer(2)]],  // [m][hc][h]
                            device const float* norm [[buffer(3)]],     // [h]
                            device const float* part [[buffer(4)]],
                            device float* x [[buffer(5)]],  // [m][h]
                            device float* pre [[buffer(6)]],
                            device float* post [[buffer(7)]],
                            device float* comb [[buffer(8)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint width [[threads_per_threadgroup]],
                            uint sgs [[simdgroups_per_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float mixes[81], gates[8], sums[32];
    // The streams do not depend on the split: if they fit in registers, they come in while it runs.
    device const float* s0 = streams + size_t(t) * HC * a.h;
    float4 early[8];
    if (EARLY)
        for (uint i = 0; i < 8; ++i)
            if (i < HC * VECTORS) {
                const uint d = 4 * (tid + i / HC * width);
                early[i] = d < a.h ? load4(s0 + size_t(i % HC) * a.h, d, a.h) : 0.0f;
            }
    device const float* p = part + size_t(t) * a.slices * (ROWS + 1);
    for (uint r = sg; r <= ROWS; r += sgs) {
        float s = 0.0f;
        for (uint c = lane; c < a.slices; c += 32) s += p[size_t(c) * (ROWS + 1) + r];
        s = simd_sum(s);
        if (lane == 0) mixes[r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        const float f = 1.0f / sqrt(mixes[ROWS] / float(HC * a.h) + a.mix_eps);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = lane; r < 80; r += 32)
            if (r < ROWS) mixes[r] *= f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < LANES) {
            float gate;
            split_token(lane, mixes, a.split, base, pre + t * HC, post + t * HC, comb + t * HC * HC, gate);
            gates[lane] = gate;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 z[8];
    float squares = 0.0f;
    for (uint i = 0; i < 8; ++i)
        if (i < VECTORS) {
            const uint d = 4 * (tid + i * width);
            float4 v = 0.0f;
            if (d < a.h)
                for (uint s = 0; s < 8; ++s)
                    if (s < HC) v = fma(EARLY ? early[(i * HC + s) & 7] : load4(s0 + size_t(s) * a.h, d, a.h), gates[s], v);
            z[i] = v;
            squares += dot(v, v);
        }
    squares = simd_sum(squares);
    if (lane == 0) sums[sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = simd_sum(lane < sgs ? sums[lane] : 0.0f);
    const float f = 1.0f / sqrt(squares / float(a.h) + a.rms_eps);
    device float* out = x + size_t(t) * a.h;
    for (uint i = 0; i < 8; ++i)
        if (i < VECTORS) {
            const uint d = 4 * (tid + i * width);
            if (d >= a.h) break;
            const float4 v = z[i] * f * load4(norm, d, a.h);
            if (!ODD) *(device packed_float4*)(out + d) = v;
            else
                for (uint e = 0; e < 4; ++e)
                    if (d + e < a.h) out[d + e] = v[e];
        }
}

// `post`: a thread takes 4 values of one token (or the last few) through all streams.
kernel void sinkhorn_post(constant SinkhornPost& a [[buffer(0)]],
                          device float* streams [[buffer(1)]],     // [m][hc][h], in place
                          device const float* y [[buffer(2)]],     // [m][h]
                          device const float* post [[buffer(3)]],  // [m][hc]
                          device const float* comb [[buffer(4)]],  // [m][hc * hc]
                          uint2 i [[thread_position_in_grid]]) {
    const uint d = 4 * i.x, t = i.y;
    device float* st = streams + size_t(t) * HC * a.h;
    device const float* c = comb + size_t(t) * HC * HC;
    const float4 add = load4(y + size_t(t) * a.h, d, a.h);
    float4 old[8];
    for (uint s = 0; s < 8; ++s)
        if (s < HC) old[s] = load4(st + size_t(s) * a.h, d, a.h);
    for (uint dst = 0; dst < 8; ++dst)
        if (dst < HC) {
            float4 v = add * post[t * HC + dst];
            for (uint src = 0; src < 8; ++src)
                if (src < HC) v = fma(old[src], c[dst * a.dst_stride + src * a.src_stride], v);
            device float* out = st + size_t(dst) * a.h + d;
            if (!ODD) *(device packed_float4*)out = v;
            else
                for (uint e = 0; e < 4; ++e)
                    if (d + e < a.h) out[e] = v[e];
        }
}
