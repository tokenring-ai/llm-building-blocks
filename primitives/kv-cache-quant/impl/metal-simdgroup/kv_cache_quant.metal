// The rotated, block-quantized key/value cache on Metal. Formats and formulas: ../../SPEC.md. How to
// dispatch: kv_cache_quant_metal.h.
//
// Rows are contiguous, so a tensor is one run of values here. A simdgroup takes 128 of them, 4 consecutive
// ones a lane, or as many more as are rotated together. A step of the transform is then within a lane's
// vector, a shuffle, or between a lane's vectors; a block of 32 is 8 lanes and its largest value takes 3
// shuffles. Nothing goes through threadgroup memory.
//
// Compile with -fmetal-math-mode=safe: codes have to be exact, and the fast mode's 1 / d is not the
// nearest float.
#include <metal_stdlib>
#include "kv_cache_quant_metal.h"
using namespace metal;

constant uint LOG [[function_constant(0)]];
constant uint BITS [[function_constant(1)]];

// N: vectors of 4 values a lane has.
template <uint N>
inline void transform(thread float4* v, uint lane) {
    for (uint i = 0; i < N; ++i) {
        float4 x = v[i];
        if (LOG > 0) x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
        if (LOG > 1) x = float4(x.xy + x.zw, x.xy - x.zw);
#define STEP(bit)                                              \
    if (LOG > 2 + bit) {                                       \
        const float4 other = simd_shuffle_xor(x, 1 << bit);    \
        x = lane >> bit & 1 ? other - x : other + x;           \
    }
        STEP(0) STEP(1) STEP(2) STEP(3) STEP(4)
#undef STEP
        v[i] = x;
    }
    for (uint step = 1; step < N; step *= 2)
        for (uint i = 0; i < N; ++i)
            if (!(i & step)) {
                const float4 a = v[i], b = v[i + step];
                v[i] = a + b;
                v[i + step] = a - b;
            }
    const float scale = 1.0f / sqrt(float(1u << LOG));
    for (uint i = 0; i < N; ++i) v[i] *= scale;
}

template <uint N>
kernel void kv_hadamard(constant KvCacheArgs& a [[buffer(0)]], device float* x [[buffer(1)]],
                        uint thread_index [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint unit = thread_index / 32;
    float4 v[N];
    const size_t first = (size_t(unit) * N * 32 + lane) * 4;
    for (uint i = 0; i < N; ++i) {
        const size_t at = first + i * 128;
        v[i] = 0.0f;
        if (at + 4 <= a.values) v[i] = *(device const packed_float4*)(x + at);
        else
            for (uint c = 0; c < 4; ++c)
                if (at + c < a.values) v[i][c] = x[at + c];
    }
    transform<N>(v, lane);
    for (uint i = 0; i < N; ++i) {
        const size_t at = first + i * 128;
        if (at + 4 <= a.values) *(device packed_float4*)(x + at) = v[i];
        else
            for (uint c = 0; c < 4; ++c)
                if (at + c < a.values) x[at + c] = v[i][c];
    }
}

// The value of largest magnitude in a block of 8 lanes, the first of several, as its bits. Integers
// compare numbers below float's normal range too, which the GPU takes for zero.
inline uint peak_of(float4 v, uint lane) {
    const uint4 x = as_type<uint4>(v), size = x & 0x7fffffff;
    uint2 p = uint2(size.y > size.x ? x.y : x.x, size.w > size.z ? x.w : x.z);
    uint best = (p.y & 0x7fffffff) > (p.x & 0x7fffffff) ? p.y : p.x;
#define STEP(bit)                                                                 \
    {                                                                             \
        const uint other = simd_shuffle_xor(best, 1 << bit);                      \
        const uint s = best & 0x7fffffff, o = other & 0x7fffffff;                 \
        best = o > s || (o == s && (lane >> bit & 1)) ? other : best;             \
    }
    STEP(0) STEP(1) STEP(2)
#undef STEP
    return best;
}

template <uint N>
kernel void kv_encode(constant KvCacheArgs& a [[buffer(0)]],
                      device const packed_float4* x [[buffer(1)]],
                      device uint* codes [[buffer(2)]],
                      device ushort* scales [[buffer(3)]],
                      uint thread_index [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint unit = thread_index / 32;
    float4 v[N];
    const uint blocks = a.values / 32, block0 = unit * N * 4 + lane / 8, l = lane % 8;
    for (uint i = 0; i < N; ++i)
        v[i] = block0 + 4 * i < blocks ? float4(x[size_t(block0 + 4 * i) * 8 + l]) : 0.0f;
    if (LOG > 0) transform<N>(v, lane);
    for (uint i = 0; i < N; ++i) {
        const uint block = block0 + 4 * i, peak = peak_of(v[i], lane);
        const float size = as_type<float>(peak & 0x7fffffff) / (BITS == 8 ? 127.0f : 8.0f);
        const bool negative = BITS == 4 && (peak >> 31 == 0 || peak == 0x80000000);
        const float inverse = size >= 0x1p-126f ? 1.0f / (negative ? -size : size) : 0.0f;
        const float4 y = v[i] * inverse;
        uint word;
        if (BITS == 8) {
            word = as_type<uint>(char4(round(y)));
        } else {
            word = as_type<uint>(uchar4(min(floor(y + 8.5f), 15.0f)));
            word |= simd_shuffle_xor(word, 4) << 4;
        }
        if (block >= blocks) continue;
        if (BITS == 8) codes[size_t(block) * 8 + l] = word;
        else if (l < 4) codes[size_t(block) * 4 + l] = word;
        if (l == 0) scales[block] = as_type<ushort>(half(size)) | (negative ? 0x8000 : 0);
    }
}

template <uint N>
kernel void kv_decode(constant KvCacheArgs& a [[buffer(0)]],
                      device const uint* codes [[buffer(1)]],
                      device const half* scales [[buffer(2)]],
                      device packed_float4* x [[buffer(3)]],
                      uint thread_index [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint unit = thread_index / 32;
    float4 v[N];
    const uint blocks = a.values / 32, block0 = unit * N * 4 + lane / 8, l = lane % 8;
    for (uint i = 0; i < N; ++i) {
        const uint block = block0 + 4 * i;
        v[i] = 0.0f;
        if (block >= blocks) continue;
        const float4 q = BITS == 8 ? float4(as_type<char4>(codes[size_t(block) * 8 + l]))
                                   : float4(as_type<uchar4>(codes[size_t(block) * 4 + l % 4] >> (l & 4) & 0x0f0f0f0f)) - 8.0f;
        v[i] = float(scales[block]) * q;
    }
    if (LOG > 0) transform<N>(v, lane);
    for (uint i = 0; i < N; ++i)
        if (block0 + 4 * i < blocks) x[size_t(block0 + 4 * i) * 8 + l] = v[i];
}

#define KERNELS(N)                                                                             \
    template [[host_name("kv_hadamard_" #N)]] kernel decltype(kv_hadamard<N>) kv_hadamard<N>;  \
    template [[host_name("kv_encode_" #N)]] kernel decltype(kv_encode<N>) kv_encode<N>;        \
    template [[host_name("kv_decode_" #N)]] kernel decltype(kv_decode<N>) kv_decode<N>;
KERNELS(1)
KERNELS(2)
KERNELS(4)
KERNELS(8)
KERNELS(16)
KERNELS(32)
