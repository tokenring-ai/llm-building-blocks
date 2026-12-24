// Decoding GGUF's block formats to float32 on the GPU, as ggml's dequantize_row functions do: 32 columns of a row at a time,
// and for Q4_K, Q5_K and Q6_K a lane's share of a superblock, read with one or a few aligned loads and multiplied at once.
// Portions derived from ggml (MIT, see LICENSE): the block layouts and the tables.
#pragma once
#include "rows_tables.cuh"

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace gguf_rows {

__device__ __forceinline__ float half_at(uint16_t h) { return __half2float(__ushort_as_half(h)); }

__device__ __forceinline__ void apply8(float scale, uint64_t grid, uint8_t signs, float* w) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float s = (signs & (1u << j)) ? -1.f : 1.f;
        w[j] = scale * float((grid >> (8 * j)) & 0xffu) * s;
    }
}

// Decodes columns [32*sub, 32*sub+32) of one quantized row into w.
template <int T>
__device__ __forceinline__ void decode32(const uint8_t* row, int sub, float* w) {
    [[maybe_unused]] const int b = sub >> 3, ib = sub & 7;
    if constexpr (T == 16) {
        const uint8_t* block = row + b * 66;
        float d = half_at(*reinterpret_cast<const uint16_t*>(block));
        const uint8_t* aux = block + 2 + 8 * ib;
        uint32_t aux1 = uint32_t(aux[4]) | (uint32_t(aux[5]) << 8) | (uint32_t(aux[6]) << 16) | (uint32_t(aux[7]) << 24);
        float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l)
            apply8(db, IQ2XXS_GRID[aux[l]], KSIGNS[(aux1 >> (7 * l)) & 127u], w + 8 * l);
    } else if constexpr (T == 8) {
        // Q8_0: one f16 scale and 32 int8 values per 34-byte block (`sub` indexes 32-column blocks).
        const uint8_t* block = row + sub * 34;
        float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
        const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = d * float(q[j]);
    } else if constexpr (T == 17) {
        const uint8_t* block = row + b * 74;
        float d = half_at(*reinterpret_cast<const uint16_t*>(block));
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(block + 2) + 4 * ib;
        uint8_t sc = block[66 + ib];
        float db0 = d * (0.5f + float(sc & 0xf)) * 0.25f;
        float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t packed = qs[l];
            apply8(l < 2 ? db0 : db1, IQ2XS_GRID[packed & 511u], KSIGNS[packed >> 9], w + 8 * l);
        }
    } else if constexpr (T == 18) {
        const uint8_t* block = row + b * 98;
        float d = half_at(*reinterpret_cast<const uint16_t*>(block));
        const uint8_t* qs = block + 2 + 8 * ib;
        const uint8_t* sc = block + 66 + 4 * ib;
        uint32_t aux = uint32_t(sc[0]) | (uint32_t(sc[1]) << 8) | (uint32_t(sc[2]) << 16) | (uint32_t(sc[3]) << 24);
        float db = d * (0.5f + float(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t grid = uint64_t(IQ3XXS_GRID[qs[2 * l]]) | (uint64_t(IQ3XXS_GRID[qs[2 * l + 1]]) << 32);
            apply8(db, grid, KSIGNS[(aux >> (7 * l)) & 127u], w + 8 * l);
        }
    } else if constexpr (T == 22) {
        const uint8_t* block = row + b * 82;
        float d = half_at(*reinterpret_cast<const uint16_t*>(block));
        const uint8_t* qs = block + 2;
        uint8_t qh = block[66 + ib];
        uint8_t sc = block[74 + ib];
        float db0 = d * (0.5f + float(sc & 0xf)) * 0.25f;
        float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t idx = uint32_t(qs[ib * 4 + l]) | ((uint32_t(qh) << (8 - 2 * l)) & 0x300u);
            apply8(l < 2 ? db0 : db1, IQ2S_GRID[idx], qs[32 + ib * 4 + l], w + 8 * l);
        }
    } else if constexpr (T == 21) {
        // IQ3_S (110 bytes): a 4-bit scale per 32 columns, 9-bit grid indices (qs and qh), sign bytes
        const uint8_t* block = row + b * 110;
        const float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
        const uint8_t* qs = block + 2 + 8 * ib;
        const int qh = block[66 + ib];
        const uint8_t* sg = block + 74 + 4 * ib;
        const float db = d * float(1 + 2 * ((block[106 + ib / 2] >> (4 * (ib & 1))) & 15));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g0 = IQ3S_GRID[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
            const uint32_t g1 = IQ3S_GRID[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
            apply8(db, uint64_t(g0) | (uint64_t(g1) << 32), sg[l], w + 8 * l);
        }
    } else if constexpr (T == 10 || T == 11) {
        // Q2_K (84 bytes: scales, qs, d, dmin) and Q3_K (110: hmask, qs, scales, d): 2-bit codes of
        // quarter j of half n at qs[32 n + l], a scale (and Q2_K a min) per 16 columns
        const int n = ib >> 2, j = ib & 3;
        if constexpr (T == 10) {
            const uint8_t* block = row + b * 84;
            const float d = half_at(uint16_t(block[80]) | (uint16_t(block[81]) << 8));
            const float dmin = half_at(uint16_t(block[82]) | (uint16_t(block[83]) << 8));
            const uint8_t* q = block + 16 + 32 * n;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int sc = block[8 * n + 2 * j + h];
                const float dl = d * float(sc & 15), ml = dmin * float(sc >> 4);
#pragma unroll
                for (int l = 0; l < 16; ++l) w[16 * h + l] = dl * float((q[16 * h + l] >> (2 * j)) & 3) - ml;
            }
        } else {
            const uint8_t* block = row + b * 110;
            const float d = half_at(uint16_t(block[108]) | (uint16_t(block[109]) << 8));
            const uint8_t* q = block + 32 + 32 * n;
            const uint8_t* hm = block;
            const uint8_t* sc = block + 96;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int u = 8 * n + 2 * j + h;
                const int lo = u < 8 ? sc[u] & 15 : sc[u - 8] >> 4;
                const int hi = (sc[8 + (u & 3)] >> (2 * (u >> 2))) & 3;
                const float dl = d * float((lo | (hi << 4)) - 32);
#pragma unroll
                for (int l = 0; l < 16; ++l)
                    w[16 * h + l] = dl * float(int((q[16 * h + l] >> (2 * j)) & 3) - ((hm[16 * h + l] >> (4 * n + j)) & 1 ? 0 : 4));
            }
        }
    } else if constexpr (T == 12) {
        const uint8_t* block = row + b * 144;
        float d = half_at(*reinterpret_cast<const uint16_t*>(block));
        float dmin = half_at(*reinterpret_cast<const uint16_t*>(block + 2));
        const uint8_t* sc = block + 4;
        int sv, mv;
        if (ib < 4) {
            sv = sc[ib] & 63;
            mv = sc[ib + 4] & 63;
        } else {
            sv = (sc[ib + 4] & 0xf) | ((sc[ib - 4] >> 6) << 4);
            mv = (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4);
        }
        float scale = d * float(sv), mn = dmin * float(mv);
        const uint8_t* q = block + 16 + 32 * (ib >> 1);
        int shift = (ib & 1) * 4;
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = scale * float((q[j] >> shift) & 0xf) - mn;
    } else if constexpr (T == 13) {
        const uint8_t* block = row + b * 176;
        float d = half_at(*reinterpret_cast<const uint16_t*>(block));
        float dmin = half_at(*reinterpret_cast<const uint16_t*>(block + 2));
        const uint8_t* sc = block + 4;
        int sv, mv;
        if (ib < 4) {
            sv = sc[ib] & 63;
            mv = sc[ib + 4] & 63;
        } else {
            sv = (sc[ib + 4] & 0xf) | ((sc[ib - 4] >> 6) << 4);
            mv = (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4);
        }
        float scale = d * float(sv), mn = dmin * float(mv);
        const uint8_t* qh = block + 16;
        const uint8_t* q = block + 48 + 32 * (ib >> 1);
        int shift = (ib & 1) * 4;
#pragma unroll
        for (int j = 0; j < 32; ++j)
            w[j] = scale * float(((q[j] >> shift) & 0xf) | (((qh[j] >> ib) & 1) << 4)) - mn;
    } else if constexpr (T == 14) {
        const uint8_t* block = row + b * 210;
        float d = half_at(*reinterpret_cast<const uint16_t*>(block + 208));
        int half = ib >> 2, r = ib & 3;
        const uint8_t* ql = block + 64 * half + ((r & 1) ? 32 : 0);
        const uint8_t* qh = block + 128 + 32 * half;
        const int8_t* scl = reinterpret_cast<const int8_t*>(block + 192) + 8 * half + 2 * r;
        int lshift = (r >> 1) * 4, hshift = 2 * r;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int qv = int(((ql[j] >> lshift) & 0xf) | (((qh[j] >> hshift) & 3) << 4)) - 32;
            w[j] = d * float(scl[j / 16]) * float(qv);
        }
    } else if constexpr (T == 2) {
        // Q4_0 (18 bytes / 32 columns): f16 scale, 16 nibble bytes (low=0..15, high=16..31), -8.
        const uint8_t* block = row + sub * 18;
        const float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = block[2 + j];
            w[j] = d * float(int(q & 0xfu) - 8);
            w[16 + j] = d * float(int(q >> 4) - 8);
        }
    } else if constexpr (T == 3) {
        // Q4_1 (20 bytes / 32 columns): f16 d, f16 m, 16 nibble bytes.
        const uint8_t* block = row + sub * 20;
        const float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
        const float m = half_at(uint16_t(block[2]) | (uint16_t(block[3]) << 8));
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = block[4 + j];
            w[j] = d * float(q & 0xfu) + m;
            w[16 + j] = d * float(q >> 4) + m;
        }
    } else if constexpr (T == 6) {
        // Q5_0 (22 bytes / 32 columns): f16 d, u32 qh, 16 nibble bytes, -16.
        const uint8_t* block = row + sub * 22;
        const float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
        const uint32_t qh = uint32_t(block[2]) | (uint32_t(block[3]) << 8) | (uint32_t(block[4]) << 16) | (uint32_t(block[5]) << 24);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = block[6 + j];
            const int x0 = int((q & 0xfu) | (((qh >> j) & 1u) << 4)) - 16;
            const int x1 = int((q >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            w[j] = d * float(x0);
            w[16 + j] = d * float(x1);
        }
    } else if constexpr (T == 7) {
        // Q5_1 (24 bytes / 32 columns): f16 d, f16 m, u32 qh, 16 nibble bytes.
        const uint8_t* block = row + sub * 24;
        const float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
        const float m = half_at(uint16_t(block[2]) | (uint16_t(block[3]) << 8));
        const uint32_t qh = uint32_t(block[4]) | (uint32_t(block[5]) << 8) | (uint32_t(block[6]) << 16) | (uint32_t(block[7]) << 24);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = block[8 + j];
            w[j] = d * float((q & 0xfu) | (((qh >> j) & 1u) << 4)) + m;
            w[16 + j] = d * float((q >> 4) | (((qh >> (j + 16)) & 1u) << 4)) + m;
        }
    } else if constexpr (T == 19) {
        // IQ1_S (50 bytes / 256 columns): f16 d, qs[32], qh[16].
        const uint8_t* block = row + b * 50;
        const float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
        const uint16_t qh = uint16_t(block[34 + 2 * ib]) | (uint16_t(block[35 + 2 * ib]) << 8);
        const float dl = d * float(2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned g = IQ1_GRID_NIB[block[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8)];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                w[8 * l + j] = dl * (float(int((g >> (8 * j)) & 15u) - 1) + delta);
                w[8 * l + 4 + j] = dl * (float(int((g >> (8 * j + 4)) & 15u) - 1) + delta);
            }
        }
    } else if constexpr (T == 20) {
        // IQ4_NL (18 bytes / 32 columns): f16 d, 16 nibble bytes into KVALUES_IQ4NL.
        const uint8_t* block = row + sub * 18;
        const float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = block[2 + j];
            w[j] = d * float(IQ4NL_VALUES[q & 0xfu]);
            w[16 + j] = d * float(IQ4NL_VALUES[q >> 4]);
        }
    } else if constexpr (T == 23) {
        // IQ4_XS (136 bytes / 256 columns): f16 d, scales_h, scales_l[4], qs[128].
        const uint8_t* block = row + b * 136;
        const float d = half_at(uint16_t(block[0]) | (uint16_t(block[1]) << 8));
        const uint16_t sh = uint16_t(block[2]) | (uint16_t(block[3]) << 8);
        const int ls = int(((block[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
        const float dl = d * float(ls - 32);
        const uint8_t* q = block + 8 + 16 * ib;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            w[j] = dl * float(IQ4NL_VALUES[q[j] & 0xfu]);
            w[16 + j] = dl * float(IQ4NL_VALUES[q[j] >> 4]);
        }
    } else if constexpr (T == 29) {
        // IQ1_M (56 bytes / 256 columns): qs[32], qh[16], scales[8].
        const uint8_t* block = row + b * 56;
        const uint32_t s01 = uint32_t(block[48]) | (uint32_t(block[49]) << 8) | (uint32_t(block[50]) << 16) | (uint32_t(block[51]) << 24);
        const uint32_t s23 = uint32_t(block[52]) | (uint32_t(block[53]) << 8) | (uint32_t(block[54]) << 16) | (uint32_t(block[55]) << 24);
        const uint16_t db = uint16_t(((s01 >> 12) & 0xfu) | ((s01 >> 24) & 0xf0u) | ((s23 >> 4) & 0xf00u) | ((s23 >> 16) & 0xf000u));
        const float d = half_at(db);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int u = 2 * ib + h;
            const uint32_t ws = u < 8 ? s01 : s23;
            const int sc = int((ws >> (16 * ((u >> 2) & 1) + 3 * (u & 3))) & 7u);
            const float dl = d * float(2 * sc + 1);
            const uint8_t qhb = block[32 + 2 * ib + h];
#pragma unroll
            for (int hl = 0; hl < 2; ++hl) {
                const int l = 2 * h + hl;
                const unsigned qhn = hl ? (qhb >> 4) : (qhb & 0xfu);
                const float delta = (qhn & 8u) ? -0.125f : 0.125f;
                const unsigned g = IQ1_GRID_NIB[block[4 * ib + l] | ((qhn & 7u) << 8)];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w[8 * l + j] = dl * (float(int((g >> (8 * j)) & 15u) - 1) + delta);
                    w[8 * l + 4 + j] = dl * (float(int((g >> (8 * j + 4)) & 15u) - 1) + delta);
                }
            }
        }
    } else {
        static_assert(T == 16, "a type without a decoder");
    }
}
// The (scale, min) pair of sub-block `is` of a Q4_K/Q5_K super-block (get_scale_min_k4).
__device__ __forceinline__ void kq_scale_min(const uint8_t* sc, int is, int* sv, int* mv) {
    if (is < 4) {
        *sv = sc[is] & 63;
        *mv = sc[is + 4] & 63;
    } else {
        *sv = (sc[is + 4] & 0xf) | ((sc[is - 4] >> 6) << 4);
        *mv = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
    }
}

// Lane `lane`'s share of one Q4_K (144 bytes) or Q5_K (176 bytes) super-block of 256 columns
// dotted with x: columns 4 * (lane % 8) .. + 4 of sub-blocks 2j and 2j + 1, j = lane / 8. Same
// values as decode32; the warp reads the super-block's quants with one coalesced 32-bit load.
template <bool Q5>
__device__ __forceinline__ float q45k_lane(const uint8_t* block, const float* x, int lane) {
    const int j = lane >> 3, l0 = 4 * (lane & 7);
    const float d = half_at(*reinterpret_cast<const uint16_t*>(block));
    const float dmin = half_at(*reinterpret_cast<const uint16_t*>(block + 2));
    int s1, m1, s2, m2;
    kq_scale_min(block + 4, 2 * j, &s1, &m1);
    kq_scale_min(block + 4, 2 * j + 1, &s2, &m2);
    const float sc1 = d * float(s1), mn1 = dmin * float(m1);
    const float sc2 = d * float(s2), mn2 = dmin * float(m2);
    const uint32_t qs = *reinterpret_cast<const uint32_t*>(block + (Q5 ? 48 : 16) + 32 * j + l0);
    const uint32_t qh = Q5 ? *reinterpret_cast<const uint32_t*>(block + 16 + l0) : 0u;
    const float4 xa = *reinterpret_cast<const float4*>(x + 64 * j + l0);
    const float4 xb = *reinterpret_cast<const float4*>(x + 64 * j + 32 + l0);
    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float acc = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t q = (qs >> (8 * t)) & 0xffu, h = (qh >> (8 * t)) & 0xffu;
        const float lo = sc1 * float((q & 0xf) | (((h >> (2 * j)) & 1) << 4)) - mn1;
        const float hi = sc2 * float((q >> 4) | (((h >> (2 * j + 1)) & 1) << 4)) - mn2;
        acc = fmaf(lo, xs[t], acc);
        acc = fmaf(hi, xs[4 + t], acc);
    }
    return acc;
}

// Lane `lane`'s share of one Q6_K super-block (210 bytes): columns 2t, 2t + 1 (t = lane % 16) of
// the four 32-column sub-blocks of half lane / 16.
__device__ __forceinline__ float q6k_lane(const uint8_t* block, const float* x, int lane) {
    const int half = lane >> 4, j0 = 2 * (lane & 15);
    const float d = half_at(*reinterpret_cast<const uint16_t*>(block + 208));
    const uint8_t* ql = block + 64 * half + j0;
    const uint32_t lo = *reinterpret_cast<const uint16_t*>(ql);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(ql + 32);
    const uint32_t qh = *reinterpret_cast<const uint16_t*>(block + 128 + 32 * half + j0);
    const int8_t* scl = reinterpret_cast<const int8_t*>(block + 192) + 8 * half + j0 / 16;
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t ql2 = (r & 1) ? hi : lo;
        const int lshift = (r >> 1) * 4, hshift = 2 * r;
        const float scale = d * float(scl[2 * r]);
        const float2 xv = *reinterpret_cast<const float2*>(x + 128 * half + 32 * r + j0);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int qv = int((((ql2 >> (8 * e)) >> lshift) & 0xf) | ((((qh >> (8 * e)) >> hshift) & 3) << 4)) - 32;
            acc = fmaf(scale * float(qv), e ? xv.y : xv.x, acc);
        }
    }
    return acc;
}


// The two lane functions above for MT tokens at once: the lane's weights are decoded once and
// dotted with each token's activations (x + t * ldx), accumulated into acc[t].
// The order of the additions is that of the functions for one token, so a token's output does not depend on the others.
template <bool Q5, int MT>
__device__ __forceinline__ void q45k_lane_mt(const uint8_t* block, const float* x, int ldx, int lane, float (&acc)[MT],
                                             int m) {
    const int j = lane >> 3, l0 = 4 * (lane & 7);
    const float d = half_at(*reinterpret_cast<const uint16_t*>(block));
    const float dmin = half_at(*reinterpret_cast<const uint16_t*>(block + 2));
    int s1, m1, s2, m2;
    kq_scale_min(block + 4, 2 * j, &s1, &m1);
    kq_scale_min(block + 4, 2 * j + 1, &s2, &m2);
    const float sc1 = d * float(s1), mn1 = dmin * float(m1);
    const float sc2 = d * float(s2), mn2 = dmin * float(m2);
    const uint32_t qs = *reinterpret_cast<const uint32_t*>(block + (Q5 ? 48 : 16) + 32 * j + l0);
    const uint32_t qh = Q5 ? *reinterpret_cast<const uint32_t*>(block + 16 + l0) : 0u;
    float w[8];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t q = (qs >> (8 * t)) & 0xffu, h = (qh >> (8 * t)) & 0xffu;
        w[t] = sc1 * float((q & 0xf) | (((h >> (2 * j)) & 1) << 4)) - mn1;
        w[4 + t] = sc2 * float((q >> 4) | (((h >> (2 * j + 1)) & 1) << 4)) - mn2;
    }
#pragma unroll
    for (int tk = 0; tk < MT; ++tk) {
        if (tk >= m) break;
        const float4 xa = *reinterpret_cast<const float4*>(x + size_t(tk) * ldx + 64 * j + l0);
        const float4 xb = *reinterpret_cast<const float4*>(x + size_t(tk) * ldx + 64 * j + 32 + l0);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float a = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            a = fmaf(w[t], xs[t], a);
            a = fmaf(w[4 + t], xs[4 + t], a);
        }
        acc[tk] += a;
    }
}

template <int MT>
__device__ __forceinline__ void q6k_lane_mt(const uint8_t* block, const float* x, int ldx, int lane, float (&acc)[MT],
                                            int m) {
    const int half = lane >> 4, j0 = 2 * (lane & 15);
    const float d = half_at(*reinterpret_cast<const uint16_t*>(block + 208));
    const uint8_t* ql = block + 64 * half + j0;
    const uint32_t lo = *reinterpret_cast<const uint16_t*>(ql);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(ql + 32);
    const uint32_t qh = *reinterpret_cast<const uint16_t*>(block + 128 + 32 * half + j0);
    const int8_t* scl = reinterpret_cast<const int8_t*>(block + 192) + 8 * half + j0 / 16;
    float w[8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t ql2 = (r & 1) ? hi : lo;
        const int lshift = (r >> 1) * 4, hshift = 2 * r;
        const float scale = d * float(scl[2 * r]);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int qv = int((((ql2 >> (8 * e)) >> lshift) & 0xf) | ((((qh >> (8 * e)) >> hshift) & 3) << 4)) - 32;
            w[2 * r + e] = scale * float(qv);
        }
    }
#pragma unroll
    for (int tk = 0; tk < MT; ++tk) {
        if (tk >= m) break;
        float a = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 xv = *reinterpret_cast<const float2*>(x + size_t(tk) * ldx + 128 * half + 32 * r + j0);
            a = fmaf(w[2 * r], xv.x, a);
            a = fmaf(w[2 * r + 1], xv.y, a);
        }
        acc[tk] += a;
    }
}

}  // namespace gguf_rows
