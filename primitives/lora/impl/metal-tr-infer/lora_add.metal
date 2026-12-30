// t = scale * (a x), then y = y0 + b t, all in float32. See lora_add_metal.h.
//
// - lo_low: 4 rows of a by up to 4 tokens a threadgroup, whose simdgroups share out the columns.
// - lo_high: 256 rows of b by up to 8 tokens a threadgroup, a row a thread, with 32 numbers of each t at a time in threadgroup memory.
#include <metal_stdlib>
#include "lora_add_metal.h"
using namespace metal;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int TYPE [[function_constant(0)]];

inline float number(device const uchar* p, size_t i) {
    if (TYPE == 0) return ((device const float*)p)[i];
    if (TYPE == 1) return ((device const half*)p)[i];
    return as_type<float>(uint(((device const ushort*)p)[i]) << 16);
}
inline float4 four(device const uchar* p, size_t i) {
    if (TYPE == 0) return float4(*(device const packed_float4*)((device const float*)p + i));
    if (TYPE == 1) return float4(half4(*(device const packed_half4*)((device const half*)p + i)));
    return as_type<float4>(uint4(ushort4(*(device const packed_ushort4*)((device const ushort*)p + i))) << 16);
}
inline int pitch_of(int r) { return (r + 3) & ~3; }  // of a t in memory, filled up with zeros

template <int M>
kernel void lo_low(constant LoArgs& p [[buffer(0)]], device const uchar* a [[buffer(1)]], device const float* scale [[buffer(3)]],
                   device const float* x [[buffer(4)]], device float* t [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]],
                   uint me_ [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 part[8][M];
    const int me = me_, j = at.x * 4, s0 = at.y * M, rows = min(4, p.r - j), tokens = min(M, p.m - s0);
    float4 sum[M];  // of the four rows
    UNROLL
    for (int q = 0; q < M; ++q) sum[q] = 0.0f;
    for (int c = (sg * 32 + lane) * 8; c < p.k; c += 2048) {
        float4 w[4][2];
        UNROLL
        for (int i = 0; i < 4; ++i) {
            const size_t from = size_t(j + min(i, rows - 1)) * p.k + c;
            w[i][0] = four(a, from), w[i][1] = four(a, from + 4);
        }
        UNROLL
        for (int q = 0; q < M; ++q) {
            device const packed_float4* from = (device const packed_float4*)(x + size_t(s0 + min(q, tokens - 1)) * p.k + c);
            const float4 v[2] = {float4(from[0]), float4(from[1])};
            UNROLL
            for (int h = 0; h < 2; ++h)
                UNROLL
                for (int e = 0; e < 4; ++e) sum[q] = fma(float4(w[0][h][e], w[1][h][e], w[2][h][e], w[3][h][e]), v[h][e], sum[q]);
        }
    }
    UNROLL
    for (int q = 0; q < M; ++q) {
        const float4 s = simd_sum(sum[q]);
        if (lane == 0) part[sg][q] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int q = me / 4, i = me % 4;
    if (q >= tokens) return;
    float s = 0.0f;
    UNROLL
    for (int g = 0; g < 8; ++g) s += part[g][q][i];
    t[size_t(s0 + q) * pitch_of(p.r) + j + i] = i < rows ? scale[j + i] * s : 0.0f;
}

template <int M>
kernel void lo_high(constant LoArgs& p [[buffer(0)]], device const uchar* b [[buffer(2)]], device const float* y0 [[buffer(5)]],
                    device float* y [[buffer(6)]], device const float4* t [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]],
                    uint me_ [[thread_index_in_threadgroup]]) {
    threadgroup float4 ts[M][8];
    const int me = me_, row = at.x * 256 + me, r = min(row, p.n - 1), s0 = at.y * M, tokens = min(M, p.m - s0), all = pitch_of(p.r) / 4;
    float sum[M];
    UNROLL
    for (int q = 0; q < M; ++q) sum[q] = 0.0f;
    for (int first = 0; first < all; first += 8) {  // fours
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (me < 8 * tokens) ts[me / 8][me % 8] = first + me % 8 < all ? t[size_t(s0 + me / 8) * all + first + me % 8] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL
        for (int i = 0; i < 8; ++i) {
            const int j = (first + i) * 4;
            if (j >= p.r) break;
            float4 w = 0.0f;
            const size_t from = size_t(r) * p.r + j;
            if (j + 4 <= p.r) w = four(b, from);
            else
                for (int e = 0; e < p.r - j; ++e) w[e] = number(b, from + e);
            UNROLL
            for (int q = 0; q < M; ++q)
                if (q < tokens) {
                    const float4 v = ts[q][i];
                    sum[q] = fma(w.w, v.w, fma(w.z, v.z, fma(w.y, v.y, fma(w.x, v.x, sum[q]))));
                }
        }
    }
    if (row >= p.n) return;
    UNROLL
    for (int q = 0; q < M; ++q)
        if (q < tokens) y[size_t(s0 + q) * p.n + row] = y0[size_t(s0 + q) * p.n + row] + sum[q];
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
KERNEL("lo_low_1", lo_low<1>) KERNEL("lo_low_4", lo_low<4>)
KERNEL("lo_high_1", lo_high<1>) KERNEL("lo_high_8", lo_high<8>)
