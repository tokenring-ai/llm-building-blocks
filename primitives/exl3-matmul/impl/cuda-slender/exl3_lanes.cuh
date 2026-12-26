// EXL3 trellis tiles laid out for the 32 lanes of a warp, their decoding, and the rotation.
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine, include/slender/kernels/exl3_la.hpp and
// src/kernels/cuda/exl3_kernels.cu at 8beb8f65497b3e66a1e33a1fd04ebd2249c69ae8).
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
// The codebook, the reading of the states and the order in a tile are ExLlamaV3's: Copyright (c) 2025 Turboderp (MIT). See LICENSE.
//
// Changed: one decoder for every rate, whose shifts are constants, in place of one written by hand for each rate and a
// general one with shifts computed at run time; only the codebook mul1; the products of the rotation are never fused.
//
// The layout ("lanes"), B = 2 bits numbers of 32 bits a lane, as large as the trellis:
//   [n / 128][k / 128][8 columns of tiles][32 B] uint32, one such unit is 8 tiles, one below the other: 128 inputs, 16 outputs
// Lane t decodes states 8t .. 8t + 7 of each of the 8 tiles. They end in bits 4Bt .. 4B(t + 1) - 1 of the ring: these 4B bits, the
// first the highest, are the lane's share of a tile. Its 8 shares are packed into B words from the lowest bit up. The words
// of the 32 lanes are stored by 4, then 2, then 1 of each lane, whatever adds up to B, so that a warp loads whole cache lines.
// What a state needs of the bits before its share comes from the lane before, by a shuffle.
#pragma once
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>

namespace exl3_slender {

inline __host__ __device__ size_t unit_at(int block_n, int block_k, int column, int blocks_k, int B) {
    return ((size_t(block_n) * blocks_k + block_k) * 8 + column) * (32 * B);
}

// Where word w of a lane is in its unit.
inline __host__ __device__ int word_at(int w, int lane, int B) {
    const int fours = B / 4 * 4, twos = fours + (B & 2);
    if (w < fours) return w / 4 * 128 + lane * 4 + w % 4;
    if (w < twos) return fours * 32 + lane * 2 + (w - fours);
    return twos * 32 + lane;
}

template <int B>
struct Words {
    uint32_t w[B];
};

template <int B>
__device__ __forceinline__ Words<B> load_unit(const uint32_t* unit, int lane) {
    Words<B> r;
    constexpr int fours = B / 4 * 4;
#pragma unroll
    for (int i = 0; i < fours; i += 4) {
        uint32_t a, b, c, d;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(unit + i * 32 + lane * 4));
        r.w[i] = a, r.w[i + 1] = b, r.w[i + 2] = c, r.w[i + 3] = d;
    }
    if constexpr ((B & 2) != 0) {
        uint32_t a, b;
        asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(a), "=r"(b) : "l"(unit + fours * 32 + lane * 2));
        r.w[fours] = a, r.w[fours + 1] = b;
    }
    if constexpr ((B & 1) != 0) {
        uint32_t a;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a) : "l"(unit + (B - 1) * 32 + lane));
        r.w[B - 1] = a;
    }
    return r;
}

// Bits AT .. AT + 31 of the number whose lowest word is w[0]; those beyond its COUNT words are 0. The words stay as they are.
template <int AT, int COUNT>
__device__ __forceinline__ uint32_t bits_from(const uint32_t (&w)[COUNT]) {
    constexpr int i = AT / 32, shift = AT % 32;
    if constexpr (i >= COUNT) return 0;
    else if constexpr (shift == 0) return w[i];
    else if constexpr (i + 1 < COUNT) return __funnelshift_r(w[i], w[i + 1], shift);
    else return w[i] >> shift;
}

// Two weights, as two float16. dp4a adds the bytes of the state times the multiplier to 0x6400, which makes it the bits of the float16
// 1024 + sum. The fused multiply-add rounds once.
__device__ __forceinline__ uint32_t codebook(uint32_t s0, uint32_t s1) {
    uint32_t a, b;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(s0 * 0x83DCD12Du), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(b) : "r"(s1 * 0x83DCD12Du), "r"(0x01010101u), "r"(0x6400u));
    const uint32_t v = __byte_perm(a, b, 0x5410), scale = 0x1EEE1EEEu, offset = 0xC931C931u;
    half2 hv, hs, ho;
    memcpy(&hv, &v, 4), memcpy(&hs, &scale, 4), memcpy(&ho, &offset, 4);
    const half2 w = __hfma2(hv, hs, ho);
    uint32_t bits;
    memcpy(&bits, &w, 4);
    return bits;
}

// A lane's 8 weights of a tile. With g = lane / 4 and i = lane % 4 * 2:
// left[0] inputs i, i + 1 and left[1] inputs i + 8, i + 9 of output g; right the same of output g + 8.
struct Weights {
    uint32_t left[2], right[2];
};

template <int B, int TILE>
__device__ __forceinline__ Weights decode_tile(const Words<B>& u, int lane) {
    constexpr int share = 4 * B;
    uint32_t low = bits_from<TILE * share>(u.w), high = 0;
    if constexpr (share < 32) low &= (1u << share) - 1;
    if constexpr (share > 32) high = bits_from<TILE * share + 32>(u.w);
    if constexpr (share > 32 && share < 64) high &= (1u << (share - 32)) - 1;
    const uint32_t before = __shfl_sync(0xffffffffu, low, (lane - 1) & 31);
    uint32_t v[3];  // the share, and above it the end of the lane's before
    if constexpr (share < 16) {
        const uint32_t two_before = __shfl_sync(0xffffffffu, low, (lane - 2) & 31);
        v[0] = low | before << share | two_before << 2 * share, v[1] = 0, v[2] = 0;
    } else if constexpr (share < 32) {
        v[0] = low | before << share, v[1] = before >> (32 - share), v[2] = 0;
    } else if constexpr (share == 32) {
        v[0] = low, v[1] = before, v[2] = 0;
    } else if constexpr (share < 64) {
        v[0] = low, v[1] = high | before << (share - 32), v[2] = before >> (64 - share);
    } else {
        v[0] = low, v[1] = high, v[2] = before;
    }
    // state j ends (j + 1) B / 2 bits, rounded down, into the share
    const auto s = [&](auto j) { return bits_from<share - (decltype(j)::value + 1) * B / 2>(v) & 0xffffu; };
    Weights w;
    w.left[0] = codebook(s(std::integral_constant<int, 0>()), s(std::integral_constant<int, 1>()));
    w.left[1] = codebook(s(std::integral_constant<int, 2>()), s(std::integral_constant<int, 3>()));
    w.right[0] = codebook(s(std::integral_constant<int, 4>()), s(std::integral_constant<int, 5>()));
    w.right[1] = codebook(s(std::integral_constant<int, 6>()), s(std::integral_constant<int, 7>()));
    return w;
}

// use(tile, weights) for the 8 tiles of a unit.
template <int B, class Use, int... TILE>
__device__ __forceinline__ void each_tile(const Words<B>& u, int lane, Use&& use, std::integer_sequence<int, TILE...>) {
    (use(TILE, decode_tile<B, TILE>(u, lane)), ...);
}
template <int B, class Use>
__device__ __forceinline__ void each_tile(const Words<B>& u, int lane, Use&& use) {
    each_tile<B>(u, lane, use, std::make_integer_sequence<int, 8>());
}

__device__ __forceinline__ float2 floats(uint32_t two) {
    half2 v;
    memcpy(&v, &two, 4);
    return __half22float2(v);
}

__device__ __forceinline__ uint32_t halves(float a, float b) {
    const half2 v = __floats2half2_rn(a, b);
    uint32_t bits;
    memcpy(&bits, &v, 4);
    return bits;
}

// Four numbers of a row of 128 for each lane, 4 lane .. 4 lane + 3.
__device__ __forceinline__ float4 four_halves(const uint16_t* p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const float2 a = floats(v.x), b = floats(v.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 times(float4 a, float4 b) {  // never fused with the sum that follows
    return make_float4(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y), __fmul_rn(a.z, b.z), __fmul_rn(a.w, b.w));
}

// v H for such a row, by a warp: distances 1 and 2 within the lane, 4 to 64 between lanes.
__device__ __forceinline__ float4 rotate(float4 v, int lane) {
    const float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    v = make_float4(a + c, b + d, a - c, b - d);
#pragma unroll
    for (int far = 1; far < 32; far <<= 1) {
        const float4 o = make_float4(__shfl_xor_sync(0xffffffffu, v.x, far), __shfl_xor_sync(0xffffffffu, v.y, far),
                                     __shfl_xor_sync(0xffffffffu, v.z, far), __shfl_xor_sync(0xffffffffu, v.w, far));
        const float sign = lane & far ? -1.f : 1.f;
        v = make_float4(__fmaf_rn(sign, v.x, o.x), __fmaf_rn(sign, v.y, o.y), __fmaf_rn(sign, v.z, o.z), __fmaf_rn(sign, v.w, o.w));
    }
    const float s = 0x1.6a09e6p-4f;  // 0x3DB504F3
    return make_float4(__fmul_rn(v.x, s), __fmul_rn(v.y, s), __fmul_rn(v.z, s), __fmul_rn(v.w, s));
}

__device__ __forceinline__ float silu(float v) { return __fdividef(v, 1.f + __expf(-v)); }
__device__ __forceinline__ float4 gated(float4 g, float4 u) {
    return make_float4(silu(g.x) * u.x, silu(g.y) * u.y, silu(g.z) * u.z, silu(g.w) * u.w);
}

}  // namespace exl3_slender
