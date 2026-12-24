// Eight weights of a row, as one lane of a warp reads them: straight from the file's bytes with aligned loads, and
// multiplied in float32. Lane l takes columns 8 l to 8 l + 7 of every 256.
// Portions derived from ggml (MIT, see LICENSE): the block layouts.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace moe_tr {

enum { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, BFLOAT16 = 30, NVFP4 = 100 };

// Columns and bytes of a block.
struct Block {
    int columns, bytes;
};
__host__ __device__ constexpr Block block_of(int type) {
    switch (type) {
        case Q4_0: return {32, 18};
        case Q4_1: return {32, 20};
        case Q5_0: return {32, 22};
        case Q5_1: return {32, 24};
        case Q8_0: return {32, 34};
        case Q2_K: return {256, 84};
        case Q3_K: return {256, 110};
        case Q4_K: return {256, 144};
        case Q5_K: return {256, 176};
        case Q6_K: return {256, 210};
        case BFLOAT16: return {16, 32};
        case NVFP4: return {16, 8};
        default: return {0, 0};
    }
}

struct Row {
    const uint8_t* data;
    const uint8_t* scale;  // NVFP4 only
};

__device__ __forceinline__ float half_at(const uint8_t* p) { return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p))); }
// Four bytes at p, which a block size that is a multiple of four keeps aligned; the other blocks take two loads.
template <int T>
__device__ __forceinline__ uint32_t word_at(const uint8_t* p) {
    if constexpr (block_of(T).bytes % 4 == 0) {
        return *reinterpret_cast<const uint32_t*>(p);
    } else {
        return reinterpret_cast<const uint16_t*>(p)[0] | (uint32_t(reinterpret_cast<const uint16_t*>(p)[1]) << 16);
    }
}

// Weights s * q + o.
template <int T>
struct Unit {
    static constexpr bool offset = T == Q4_K || T == Q5_K || T == Q2_K || T == Q4_1 || T == Q5_1;
    float s, o;
    int8_t q[8];

    __device__ __forceinline__ void load(const Row& row, int c) {
        o = 0.f;
        const uint8_t* b = row.data + size_t(c / block_of(T).columns) * block_of(T).bytes;
        const int i = c % block_of(T).columns;  // the first column in its block
        if constexpr (T == Q4_K || T == Q5_K) {
            // d, dmin, 12 bytes of 6-bit scales and mins, Q5_K's fifth bits (bit j of byte i % 32), then nibbles: 32-column
            // pieces 2 p and 2 p + 1 share the bytes 32 p ..
            const int j = i >> 5, at = i & 31;
            const uint32_t s0 = word_at<T>(b + 4), s1 = word_at<T>(b + 8), s2 = word_at<T>(b + 12);
            uint32_t scale, low;
            if (j < 4) {
                scale = (s0 >> (8 * j)) & 63u, low = (s1 >> (8 * j)) & 63u;
            } else {
                const uint32_t both = (s2 >> (8 * (j - 4))) & 255u;
                scale = (both & 15u) | (((s0 >> (8 * (j - 4) + 6)) & 3u) << 4), low = (both >> 4) | (((s1 >> (8 * (j - 4) + 6)) & 3u) << 4);
            }
            s = half_at(b) * float(scale), o = -half_at(b + 2) * float(low);
            const uint8_t* codes = b + (T == Q5_K ? 48 : 16) + 32 * (j >> 1) + at;
            const uint32_t w[2] = {word_at<T>(codes), word_at<T>(codes + 4)};
            uint32_t high[2] = {0u, 0u};
            if constexpr (T == Q5_K) {
                high[0] = word_at<T>(b + 16 + at), high[1] = word_at<T>(b + 20 + at);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t)
                q[t] = int8_t(((w[t >> 2] >> (8 * (t & 3) + 4 * (j & 1))) & 15u) | (((high[t >> 2] >> (8 * (t & 3) + j)) & 1u) << 4));
        } else if constexpr (T == Q6_K) {
            // Low nibbles (128 bytes), upper two bits (64), 16 int8 scales, d.
            const int half = i >> 7, j = (i >> 5) & 3, at = i & 31;
            const uint8_t *lo = b + 64 * half + 32 * (j & 1) + at, *hi = b + 128 + 32 * half + at;
            const uint32_t l[2] = {word_at<T>(lo), word_at<T>(lo + 4)}, h[2] = {word_at<T>(hi), word_at<T>(hi + 4)};
            s = half_at(b + 208) * float(int8_t(b[192 + (i >> 4)]));
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int v = 8 * (t & 3);
                q[t] = int8_t(int(((l[t >> 2] >> (v + 4 * (j >> 1))) & 15u) | (((h[t >> 2] >> (v + 2 * j)) & 3u) << 4)) - 32);
            }
        } else if constexpr (T == Q3_K) {
            // Third bits (32 bytes), lower two bits (64), 12 bytes of 6-bit scales, d.
            const int half = i >> 7, j = (i >> 5) & 3, at = i & 31, u = i >> 4;
            const uint8_t *lo = b + 32 + 32 * half + at, *hi = b + at, *sc = b + 96;
            const uint32_t l[2] = {word_at<T>(lo), word_at<T>(lo + 4)}, h[2] = {word_at<T>(hi), word_at<T>(hi + 4)};
            const int nibble = u < 8 ? sc[u] & 15 : sc[u - 8] >> 4;
            s = half_at(b + 108) * float((nibble | (((sc[8 + (u & 3)] >> (2 * (u >> 2))) & 3) << 4)) - 32);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int v = 8 * (t & 3);
                q[t] = int8_t(int((l[t >> 2] >> (v + 2 * j)) & 3u) - (((h[t >> 2] >> (v + 4 * half + j)) & 1u) ? 0 : 4));
            }
        } else if constexpr (T == Q2_K) {
            // 16 bytes of scale and min nibbles, two bits a weight (64), d, dmin.
            const int half = i >> 7, j = (i >> 5) & 3;
            const uint8_t* codes = b + 16 + 32 * half + (i & 31);
            const uint32_t l[2] = {word_at<T>(codes), word_at<T>(codes + 4)}, sc = b[i >> 4];
            s = half_at(b + 80) * float(sc & 15u), o = -half_at(b + 82) * float(sc >> 4);
#pragma unroll
            for (int t = 0; t < 8; ++t) q[t] = int8_t((l[t >> 2] >> (8 * (t & 3) + 2 * j)) & 3u);
        } else if constexpr (T == Q8_0) {
            const uint32_t w[2] = {word_at<T>(b + 2 + i), word_at<T>(b + 6 + i)};
            s = half_at(b);
#pragma unroll
            for (int t = 0; t < 8; ++t) q[t] = int8_t(w[t >> 2] >> (8 * (t & 3)));
        } else {
            // Q4_0, Q4_1, Q5_0, Q5_1: d, the offset of the _1 types, the fifth bits of Q5, then nibbles: column j below 16 in
            // the low half of byte j, column 16 + j in its high half.
            constexpr bool five = T == Q5_0 || T == Q5_1, one = T == Q4_1 || T == Q5_1;
            constexpr int bits = one ? 4 : 2, codes = bits + (five ? 4 : 0), centre = T == Q4_0 ? 8 : T == Q5_0 ? 16 : 0;
            const uint32_t w[2] = {word_at<T>(b + codes + (i & 15)), word_at<T>(b + codes + (i & 15) + 4)};
            const uint32_t high = five ? word_at<T>(b + bits) >> i : 0u;
            s = half_at(b);
            if constexpr (one) {
                o = half_at(b + 2);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t)
                q[t] = int8_t(int(((w[t >> 2] >> (8 * (t & 3) + 4 * (i >> 4))) & 15u) | (((high >> t) & 1u) << 4)) - centre);
        }
    }
    __device__ __forceinline__ float dot(const float* x) const {
        float d = 0.f;
#pragma unroll
        for (int t = 0; t < 8; ++t) d = fmaf(float(q[t]), x[t], d);
        d *= s;
        if constexpr (offset) {
            float sum = 0.f;
#pragma unroll
            for (int t = 0; t < 8; ++t) sum += x[t];
            d = fmaf(o, sum, d);
        }
        return d;
    }
};

template <>
struct Unit<BFLOAT16> {
    uint4 w;
    __device__ __forceinline__ void load(const Row& row, int c) { w = *reinterpret_cast<const uint4*>(row.data + size_t(c) * 2); }
    __device__ __forceinline__ float dot(const float* x) const {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&w);
        float d = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f = __bfloat1622float2(p[t]);
            d = fmaf(f.x, x[2 * t], d);
            d = fmaf(f.y, x[2 * t + 1], d);
        }
        return d;
    }
};

__device__ __forceinline__ float e4m3(uint32_t c) {
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    const float v = e == 0 ? float(m) * (1.f / 512.f) : (1.f + float(m) * 0.125f) * __uint_as_float((e + 120u) << 23);
    return (c & 0x80u) ? -v : v;
}
// The two E2M1 values of a byte, the low nibble first: by the card's own instruction, or as the bits of a float16 / 2^14.
__device__ __forceinline__ float2 e2m1x2(uint32_t n) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    uint32_t out;
    asm("{\n .reg .b8 b;\n mov.b32 {b, _, _, _}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b;\n}" : "=r"(out) : "r"(n));
    return __half22float2(*reinterpret_cast<__half2*>(&out));
#else
    uint32_t b = ((n & 7u) << 9) | ((n & 8u) << 12) | (((n >> 4) & 7u) << 25) | (((n >> 4) & 8u) << 28);
    return __half22float2(__hmul2(*reinterpret_cast<__half2*>(&b), __float2half2_rn(16384.f)));
#endif
}

// Without the expert's global scale, by which the caller divides the sum.
template <>
struct Unit<NVFP4> {
    uint32_t w;
    float s;
    __device__ __forceinline__ void load(const Row& row, int c) {
        w = *reinterpret_cast<const uint32_t*>(row.data + c / 2);
        s = e4m3(row.scale[c / 16]);
    }
    __device__ __forceinline__ float dot(const float* x) const {
        float d = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f = e2m1x2((w >> (8 * t)) & 255u);
            d = fmaf(f.x, x[2 * t], d);
            d = fmaf(f.y, x[2 * t + 1], d);
        }
        return d * s;
    }
};

}  // namespace moe_tr
