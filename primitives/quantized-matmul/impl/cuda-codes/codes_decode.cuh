// GGUF's block formats as scaled integer codes. Every format here has the shape w[r][c] = s * q[r][c] + o, with q an
// integer of at most 128 in magnitude and one pair (s, o) per row and 16 columns (a "unit"). Block layouts: ../../SPEC.md.
// Derived in part from ggml (MIT, Copyright (c) 2023-2026 The ggml authors): see LICENSE.
//
// A unit is read in two steps, so that a kernel can keep the loads of the next one in flight while it computes: `raw16`
// (or `graw` and `gassemble`, aligned words with no arithmetic between) gives its bytes, `decode16` its codes as four words of
// signed bytes, its scale and its offset. `lane_block` and `kq_chunk` read the 32 or 64 columns whose bytes lie together.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "codes_tables.cuh"

namespace gguf_codes {

// ggml's numbers of the types.
enum Format : int {
    F_Q4_0 = 2, F_Q4_1 = 3, F_Q5_0 = 6, F_Q5_1 = 7, F_Q8_0 = 8, F_Q2K = 10, F_Q3K = 11, F_Q4K = 12, F_Q5K = 13, F_Q6K = 14,
    F_IQ3XXS = 18, F_IQ1S = 19, F_IQ4NL = 20, F_IQ3S = 21, F_IQ2S = 22, F_IQ4XS = 23, F_IQ1M = 29,
};

// Columns and bytes of a block; 0 for a type that is not here.
__host__ __device__ constexpr int block_bytes(int f) {
    return f == F_Q4_0 ? 18 : f == F_Q4_1 ? 20 : f == F_Q5_0 ? 22 : f == F_Q5_1 ? 24 : f == F_Q8_0 ? 34 : f == F_Q2K ? 84 : f == F_Q3K ? 110
         : f == F_Q4K ? 144 : f == F_Q5K ? 176 : f == F_Q6K ? 210 : f == F_IQ3XXS ? 98 : f == F_IQ1S ? 50 : f == F_IQ4NL ? 18
         : f == F_IQ3S ? 110 : f == F_IQ2S ? 82 : f == F_IQ4XS ? 136 : f == F_IQ1M ? 56 : 0;
}
__host__ __device__ constexpr int block_columns(int f) { return f < F_Q2K || f == F_IQ4NL ? 32 : 256; }

template <int F> struct Super {
    static constexpr int cols = block_columns(F), bytes = block_bytes(F);
    // bytes of one row of K columns
    __host__ __device__ static size_t row(int K) { return size_t(K / cols) * bytes; }
};
template <int F> struct KQ {
    static constexpr bool any = F == F_Q2K || F == F_Q3K || F == F_Q4K || F == F_Q5K || F == F_Q6K;
    static constexpr bool min = F == F_Q2K || F == F_Q4K || F == F_Q5K;
};
// The legacy 32-column blocks: whether a block has the offset m (Q4_1 / Q5_1) and a qh word (Q5),
// and the byte offsets of qh and the sixteen code bytes.
template <int F> struct Legacy {
    static constexpr bool any = F == F_Q4_0 || F == F_Q4_1 || F == F_Q5_0 || F == F_Q5_1;
    static constexpr bool min = F == F_Q4_1 || F == F_Q5_1;
    static constexpr bool five = F == F_Q5_0 || F == F_Q5_1;
    static constexpr int qh = min ? 4 : 2;
    static constexpr int qs = (min ? 4 : 2) + (five ? 4 : 0);
    // the symmetric formats' code centre (q - 8, q - 16)
    static constexpr int centre = min ? 0 : five ? 16 : 8;
};

// A thread block's copy of a format's tables in shared memory: `tab_load` fills it, then __syncthreads.
template <int F> struct Tab {};
template <> struct Tab<F_IQ4NL> { alignas(16) signed char v[16]; };
template <> struct Tab<F_IQ4XS> { alignas(16) signed char v[16]; };
template <> struct Tab<F_IQ3XXS> { unsigned grid[256]; unsigned char signs[128]; };
template <> struct Tab<F_IQ3S> { unsigned grid[512]; };
template <> struct Tab<F_IQ2S> { unsigned long long grid[1024]; };
template <> struct Tab<F_IQ1M> { unsigned grid[2048]; };
template <> struct Tab<F_IQ1S> { unsigned grid[2048]; };
template <int F>
__device__ __forceinline__ void tab_load(Tab<F>& t) {
    if constexpr (F == F_IQ4NL || F == F_IQ4XS) {
        for (int i = threadIdx.x; i < 16; i += blockDim.x) t.v[i] = IQ4NL_VALUES[i];
    } else if constexpr (F == F_IQ3XXS) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) t.grid[i] = IQ3XXS_GRID[i];
        for (int i = threadIdx.x; i < 128; i += blockDim.x) t.signs[i] = KSIGNS[i];
    } else if constexpr (F == F_IQ3S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) t.grid[i] = IQ3S_GRID[i];
    } else if constexpr (F == F_IQ2S) {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) t.grid[i] = IQ2S_GRID[i];
    } else if constexpr (F == F_IQ1M || F == F_IQ1S) {
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) t.grid[i] = IQ1_GRID_NIB[i];
    }
}

// An IQ4_XS superblock's 6-bit scale of 32-column sub-block ib (the weights are d * (ls - 32) * kvalue).
__device__ __forceinline__ int iq4xs_ls(const uint8_t* b, int ib) {
    const unsigned sh = unsigned(b[2]) | (unsigned(b[3]) << 8);
    return int(((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4));
}

// An IQ1_M superblock's f16 scale (the top nibbles of its four scale words, bytes 48 .. 55) and the
// 3-bit scale of 16-column unit u (0 .. 15): dl = d * (2 sc + 1).
__device__ __forceinline__ unsigned short iq1m_d_bits(unsigned s01, unsigned s23) {
    return (unsigned short)(((s01 >> 12) & 0xfu) | ((s01 >> 24) & 0xf0u) | ((s23 >> 4) & 0xf00u) | ((s23 >> 16) & 0xf000u));
}
__device__ __forceinline__ int iq1m_sc(unsigned s01, unsigned s23, int u) {
    const unsigned w = u < 8 ? s01 : s23;
    // unit u: scale word u / 4 (its half of the 32-bit pair), bits 3 (u % 4)
    return int((w >> (16 * ((u >> 2) & 1) + 3 * (u & 3))) & 7u);
}
// An IQ1_M 8-column run's grid word (nibbles g + 1, `IQ1_GRID_NIB`) and delta sign: run l (0 .. 3) of
// 32-column group ib, from its qs byte and its qh byte (two runs a byte).
template <typename TabT>
__device__ __forceinline__ unsigned iq1m_run(const TabT& tab, unsigned qs, unsigned qh, int l, bool& neg) {
    const unsigned h = l & 1 ? qh >> 4 : qh;
    neg = (h & 8u) != 0;
    return tab.grid[qs | ((h & 7u) << 8)];
}

// 6-bit scale and min of 32-column sub-block j of a Q4_K / Q5_K superblock from its
// twelve scale bytes packed as three little-endian words (bytes 4..15).
__device__ __forceinline__ void k4_scale_min_w(
    unsigned a, unsigned b, unsigned c, int j, int& sc, int& m) {
    if (j < 4) {
        sc = int((a >> (8 * j)) & 63u);
        m = int((b >> (8 * j)) & 63u);
    } else {
        const int k = j - 4;
        const unsigned cj = (c >> (8 * k)) & 255u;
        sc = int((cj & 15u) | (((a >> (8 * k + 6)) & 3u) << 4));
        m = int((cj >> 4) | (((b >> (8 * k + 6)) & 3u) << 4));
    }
}

// Signed 6-bit scale of 16-column unit u (0..15) of a Q3_K superblock from its twelve scale bytes.
__device__ __forceinline__ int k3_scale(const uint8_t* sc, int u) {
    const int lo = u < 8 ? sc[u] & 15 : sc[u - 8] >> 4;
    const int hi = (sc[8 + (u & 3)] >> (2 * (u >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// The low bit of each byte from four bits.
__device__ __forceinline__ unsigned spread4(unsigned b) { return ((b & 15u) * 0x00204081u) & 0x01010101u; }
// Four positive grid bytes (each in 1..127, never 0), negated where the four sign bits say.
// Because no byte is 0, (g_k ^ 0xff) + 1 never carries out of bit 7, so a single 32-bit add
// replaces the emulated __vsub4 sequence bit-exactly.
__device__ __forceinline__ int signed4(unsigned g, unsigned bits) {
    const unsigned s = spread4(bits);
    const unsigned m = s * 0xffu;
    return int((g ^ m) + s);
}
__device__ __forceinline__ unsigned u16_le(const uint8_t* p) { return unsigned(*reinterpret_cast<const unsigned short*>(p)); }

// A 16-column unit's bytes as loaded (`raw16`), decoded apart (`decode16`) so a tile can load the
// next step's units before it multiplies the current one and decode them after.
struct Raw16 {
    unsigned w[6];
};
__device__ __forceinline__ unsigned u8_at(const uint8_t* p) { return unsigned(*p); }
// Row r's bytes of the unit at columns c .. c + 15 (c a multiple of 16).
template <int F>
__device__ __forceinline__ void raw16(const uint8_t* __restrict__ W, int K, int r, int c, Raw16& R) {
    if constexpr (F == F_IQ4NL) {
        const uint8_t* b = W + size_t(r) * Super<F>::row(K) + size_t(c >> 5) * 18;
        R.w[4] = u16_le(b);
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = u16_le(b + 2 + 4 * t) | (u16_le(b + 4 + 4 * t) << 16);
    } else if constexpr (F == F_IQ4XS) {
        // the sub-block's 16 code bytes (both halves' nibbles), d and the 6-bit scale
        const uint8_t* b = W + size_t(r) * Super<F>::row(K) + size_t(c >> 8) * 136;
        const int ib = (c & 255) >> 5;
        R.w[4] = u16_le(b) | (unsigned(iq4xs_ls(b, ib)) << 16);
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = u16_le(b + 8 + 16 * ib + 4 * t) | (u16_le(b + 10 + 16 * ib + 4 * t) << 16);
    } else if constexpr (F == F_Q8_0) {
        const uint8_t* b = W + size_t(r) * Super<F>::row(K) + size_t(c >> 5) * 34;
        const int cc = c & 31;
        R.w[4] = u16_le(b);
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = u16_le(b + 2 + cc + 4 * t) | (u16_le(b + 4 + cc + 4 * t) << 16);
    } else if constexpr (Legacy<F>::any) {
        // d (and m), qh, the sixteen code bytes (both halves' nibbles): 2-byte loads (the blocks and
        // the staged rows are 2-byte aligned)
        using LG = Legacy<F>;
        const uint8_t* b = W + size_t(r) * Super<F>::row(K) + size_t(c >> 5) * Super<F>::bytes;
        R.w[4] = u16_le(b) | (LG::min ? u16_le(b + 2) << 16 : 0u);
        R.w[5] = LG::five ? u16_le(b + LG::qh) | (u16_le(b + LG::qh + 2) << 16) : 0u;
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = u16_le(b + LG::qs + 4 * t) | (u16_le(b + LG::qs + 2 + 4 * t) << 16);
    } else if constexpr (KQ<F>::any) {
        // the unit's sixteen codes (unsigned bytes, final values), d (and dmin), the unit's scale
        // (and min): K-quant superblocks are 16- (Q4_K, Q5_K), 4- (Q2_K) or 2-byte aligned
        const uint8_t* b = W + size_t(r) * Super<F>::row(K) + size_t(c >> 8) * Super<F>::bytes;
        const int i = c & 255, hh = (i >> 4) & 1;
        if constexpr (F == F_Q4K || F == F_Q5K) {
            const int sb = i >> 5;
            const unsigned* h = reinterpret_cast<const unsigned*>(b);
            R.w[4] = h[0];
            int sc, mn;
            k4_scale_min_w(h[1], h[2], h[3], sb, sc, mn);
            R.w[5] = unsigned(sc) | (unsigned(mn) << 16);
            const uint4 qv = *reinterpret_cast<const uint4*>(b + (F == F_Q5K ? 48 : 16) + 32 * (sb >> 1) + 16 * hh);
            const unsigned qw[4] = {qv.x, qv.y, qv.z, qv.w};
            const int sh = 4 * (sb & 1);
#pragma unroll
            for (int t = 0; t < 4; t++) R.w[t] = (qw[t] >> sh) & 0x0f0f0f0fu;
            if constexpr (F == F_Q5K) {
                const uint4 hv = *reinterpret_cast<const uint4*>(b + 16 + 16 * hh);
                const unsigned hw[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
                for (int t = 0; t < 4; t++) R.w[t] |= ((hw[t] >> sb) & 0x01010101u) << 4;
            }
        } else if constexpr (F == F_Q6K) {
            const int n = i >> 7, j = (i & 127) >> 5;
            R.w[4] = u16_le(b + 208) | ((unsigned(b[192 + (i >> 4)]) & 0xffu) << 16);
            const uint8_t* ql = b + 64 * n + 32 * (j & 1) + 16 * hh;
            const uint8_t* qh = b + 128 + 32 * n + 16 * hh;
#pragma unroll
            for (int t = 0; t < 4; t++) {
                const unsigned l = u16_le(ql + 4 * t) | (u16_le(ql + 4 * t + 2) << 16);
                const unsigned hi = u16_le(qh + 4 * t) | (u16_le(qh + 4 * t + 2) << 16);
                R.w[t] = ((l >> (4 * (j >> 1))) & 0x0f0f0f0fu) | (((hi >> (2 * j)) & 0x03030303u) << 4);
            }
        } else {
            const int n = i >> 7, j = (i & 127) >> 5;
            if constexpr (F == F_Q3K) {
                R.w[4] = u16_le(b + 108) | (unsigned(k3_scale(b + 96, i >> 4) & 0xffff) << 16);
                const uint8_t* qs = b + 32 + 32 * n + 16 * hh;
                const uint8_t* hm = b + 16 * hh;
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const unsigned q2 = u16_le(qs + 4 * t) | (u16_le(qs + 4 * t + 2) << 16);
                    const unsigned hb = u16_le(hm + 4 * t) | (u16_le(hm + 4 * t + 2) << 16);
                    R.w[t] = ((q2 >> (2 * j)) & 0x03030303u) | (((hb >> (4 * n + j)) & 0x01010101u) << 2);
                }
            } else {
                const unsigned sc = b[i >> 4];
                R.w[4] = *reinterpret_cast<const unsigned*>(b + 80);
                R.w[5] = (sc & 15u) | ((sc >> 4) << 16);
                const unsigned* qs = reinterpret_cast<const unsigned*>(b + 16 + 32 * n + 16 * hh);
#pragma unroll
                for (int t = 0; t < 4; t++) R.w[t] = (qs[t] >> (2 * j)) & 0x03030303u;
            }
        }
    } else if constexpr (F == F_IQ1M) {
        // the four scale words, the unit's two qs bytes and its qh byte
        const uint8_t* b = W + size_t(r) * Super<F>::row(K) + size_t(c >> 8) * 56;
        const int i = c & 255, ib = i >> 5, hh = (i & 31) >> 4;
        R.w[0] = u16_le(b + 48) | (u16_le(b + 50) << 16);
        R.w[1] = u16_le(b + 52) | (u16_le(b + 54) << 16);
        R.w[2] = u16_le(b + 4 * ib + 2 * hh) | (u8_at(b + 32 + 2 * ib + hh) << 16);
    } else if constexpr (F == F_IQ1S) {
        const uint8_t* b = W + size_t(r) * Super<F>::row(K) + size_t(c >> 8) * 50;
        const int i = c & 255, ib = i >> 5, hh = (i & 31) >> 4;
        R.w[0] = u16_le(b) | (u16_le(b + 34 + 2 * ib) << 16);
        R.w[1] = u16_le(b + 2 + 4 * ib + 2 * hh);
    } else {
        const uint8_t* b = W + size_t(r) * Super<F>::row(K) + size_t(c >> 8) * (F == F_IQ3XXS ? 98 : F == F_IQ3S ? 110 : 82);
        const int i = c & 255, ib = i >> 5, hh = (i & 31) >> 4;
        if constexpr (F == F_IQ3XXS) {
            R.w[0] = u16_le(b);
            R.w[1] = u16_le(b + 66 + 4 * ib) | (u16_le(b + 68 + 4 * ib) << 16);
            R.w[2] = u16_le(b + 2 + ib * 8 + 4 * hh) | (u16_le(b + 4 + ib * 8 + 4 * hh) << 16);
        } else if constexpr (F == F_IQ3S) {
            R.w[0] = u16_le(b) | (u8_at(b + 106 + ib / 2) << 16) | (u8_at(b + 66 + ib) << 24);
            R.w[1] = u16_le(b + 2 + ib * 8 + 4 * hh) | (u16_le(b + 4 + ib * 8 + 4 * hh) << 16);
            R.w[2] = u16_le(b + 74 + ib * 4 + 2 * hh);
        } else {
            R.w[0] = u16_le(b) | (u8_at(b + 74 + ib) << 16) | (u8_at(b + 66 + ib) << 24);
            R.w[1] = u16_le(b + 2 + ib * 4 + 2 * hh) | (u16_le(b + 2 + 32 + ib * 4 + 2 * hh) << 16);
        }
    }
}

// An L2 prefetch of the bytes `raw16` reads for row r at columns c .. c + 15.
template <int F>
__device__ __forceinline__ void prefetch16(const uint8_t* __restrict__ W, int K, int r, int c) {
    const uint8_t* p;
    int span;
    p = W + size_t(r) * Super<F>::row(K) + size_t(c / Super<F>::cols) * Super<F>::bytes;
    span = Super<F>::bytes;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
    if (((reinterpret_cast<size_t>(p) & 127) + span) > 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + span - 1));
}

// The unit's codes as four words of signed bytes in column order, with its scale s and offset o:
// w = s * q + o (c the unit's first column, as given to raw16).
template <int F>
__device__ __forceinline__ void decode16(const Raw16& R, int c, int q[4], float& s, float& o, const Tab<F>& tab) {
    if constexpr (F == F_Q8_0) {
        s = __half2float(__ushort_as_half((unsigned short)R.w[4]));
        o = 0.f;
#pragma unroll
        for (int t = 0; t < 4; t++) q[t] = int(R.w[t]);
    } else if constexpr (Legacy<F>::any) {
        using LG = Legacy<F>;
        s = __half2float(__ushort_as_half((unsigned short)(R.w[4] & 0xffffu)));
        o = LG::min ? __half2float(__ushort_as_half((unsigned short)(R.w[4] >> 16))) : 0.f;
        const int hh = (c & 31) >> 4;
#pragma unroll
        for (int t = 0; t < 4; t++) {
            unsigned v = (R.w[t] >> (4 * hh)) & 0x0f0f0f0fu;
            if constexpr (LG::five) {
                v |= spread4(R.w[5] >> (16 * hh + 4 * t)) << 4;
            }
            if constexpr (LG::centre != 0) {
                v = __vsub4(v, unsigned(LG::centre) * 0x01010101u);
            }
            q[t] = int(v);
        }
    } else if constexpr (KQ<F>::any) {
        const float d = __half2float(__ushort_as_half((unsigned short)(R.w[4] & 0xffffu)));
        if constexpr (KQ<F>::min) {
            s = d * float(R.w[5] & 0xffffu);
            o = -__half2float(__ushort_as_half((unsigned short)(R.w[4] >> 16))) * float(R.w[5] >> 16);
#pragma unroll
            for (int t = 0; t < 4; t++) q[t] = int(R.w[t]);
        } else {
            // Q6_K: an int8 scale, codes - 32; Q3_K: a signed 6-bit scale, codes - 4
            s = d * float(F == F_Q6K ? int(int8_t(R.w[4] >> 16)) : int(short(R.w[4] >> 16)));
            o = 0.f;
#pragma unroll
            for (int t = 0; t < 4; t++) q[t] = int(__vsub4(R.w[t], (F == F_Q6K ? 32u : 4u) * 0x01010101u));
        }
    } else if constexpr (F == F_IQ1M) {
        const int i = c & 255, hh = (i & 31) >> 4;
        s = __half2float(__ushort_as_half(iq1m_d_bits(R.w[0], R.w[1]))) * float(2 * iq1m_sc(R.w[0], R.w[1], i >> 4) + 1) * 0.125f;
        o = 0.f;
#pragma unroll
        for (int lr = 0; lr < 2; lr++) {
            bool neg;
            const unsigned g = iq1m_run(tab, (R.w[2] >> (8 * lr)) & 255u, (R.w[2] >> 16) & 255u, 2 * hh + lr, neg);
            const unsigned dl = neg ? 0x09090909u : 0x07070707u;
            // 8 (g + 1) - 8 -+ 1 a byte
            q[2 * lr] = int(__vsub4((g & 0x0f0f0f0fu) << 3, dl));
            q[2 * lr + 1] = int(__vsub4(((g >> 4) & 0x0f0f0f0fu) << 3, dl));
        }
    } else if constexpr (F == F_IQ1S) {
        const int hh = (c & 31) >> 4;
        const unsigned qh = R.w[0] >> 16;
        s = __half2float(__ushort_as_half((unsigned short)(R.w[0] & 0xffffu))) * float(2 * ((qh >> 12) & 7u) + 1) * 0.125f;
        o = 0.f;
        const unsigned dl = (qh & 0x8000u) ? 0x09090909u : 0x07070707u;
#pragma unroll
        for (int lr = 0; lr < 2; lr++) {
            const unsigned g = tab.grid[((R.w[1] >> (8 * lr)) & 255u) | (((qh >> (3 * (2 * hh + lr))) & 7u) << 8)];
            q[2 * lr] = int(__vsub4((g & 0x0f0f0f0fu) << 3, dl));
            q[2 * lr + 1] = int(__vsub4(((g >> 4) & 0x0f0f0f0fu) << 3, dl));
        }
    } else if constexpr (F == F_IQ4NL || F == F_IQ4XS) {
        s = __half2float(__ushort_as_half((unsigned short)(R.w[4] & 0xffffu)));
        if constexpr (F == F_IQ4XS) {
            s *= float(int(R.w[4] >> 16) - 32);
        }
        o = 0.f;
        const int sh = 4 * ((c & 31) >> 4);
        // the codebook in four registers, looked up with byte permutes: the four nibbles of a word
        // packed as selectors, the low and high eight entries, then the byte by the index's bit 3
        const uint4 tv = *reinterpret_cast<const uint4*>(tab.v);
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const unsigned x = (R.w[t] >> sh) & 0x0f0f0f0fu;
            const unsigned p = (x & 0xfu) | ((x >> 4) & 0xf0u) | ((x >> 8) & 0xf00u) | ((x >> 12) & 0xf000u);
            const unsigned lo = __byte_perm(tv.x, tv.y, p & 0x7777u), hi = __byte_perm(tv.z, tv.w, p & 0x7777u);
            q[t] = int(__byte_perm(lo, hi, 0x3210u | ((p & 0x8888u) >> 1)));
        }
    } else {
        const int i = c & 255, ib = i >> 5, hh = (i & 31) >> 4;
        o = 0.f;
        if constexpr (F == F_IQ3XXS) {
            const float d = __half2float(__ushort_as_half((unsigned short)R.w[0]));
            const unsigned aux = R.w[1];
            s = d * (0.5f + float(aux >> 28)) * 0.5f;
#pragma unroll
            for (int lr = 0; lr < 2; lr++) {
                const int l = 2 * hh + lr;
                const unsigned sg = tab.signs[(aux >> (7 * l)) & 127];
                const unsigned qq = R.w[2] >> (16 * lr);
                q[2 * lr] = signed4(tab.grid[qq & 255], sg);
                q[2 * lr + 1] = signed4(tab.grid[(qq >> 8) & 255], sg >> 4);
            }
        } else if constexpr (F == F_IQ3S) {
            const float d = __half2float(__ushort_as_half((unsigned short)(R.w[0] & 0xffffu)));
            s = d * float(1 + 2 * (((R.w[0] >> 16) >> (4 * (ib & 1))) & 15));
            const int hi = R.w[0] >> 24;
#pragma unroll
            for (int lr = 0; lr < 2; lr++) {
                const int l = 2 * hh + lr;
                const unsigned qq = R.w[1] >> (16 * lr);
                const unsigned sg = R.w[2] >> (8 * lr);
                q[2 * lr] = signed4(tab.grid[(qq & 255) | ((hi << (8 - 2 * l)) & 256)], sg);
                q[2 * lr + 1] = signed4(tab.grid[((qq >> 8) & 255) | ((hi << (7 - 2 * l)) & 256)], sg >> 4);
            }
        } else {
            const float d = __half2float(__ushort_as_half((unsigned short)(R.w[0] & 0xffffu)));
            const unsigned sc = (R.w[0] >> 16) & 255, qh = R.w[0] >> 24;
            s = d * (0.5f + float(hh == 0 ? (sc & 15) : (sc >> 4))) * 0.25f;
#pragma unroll
            for (int lr = 0; lr < 2; lr++) {
                const int l = 2 * hh + lr;
                const int idx = ((R.w[1] >> (8 * lr)) & 255) | ((int(qh) << (8 - 2 * l)) & 0x300);
                const unsigned long long g = tab.grid[idx];
                const unsigned sg = (R.w[1] >> (16 + 8 * lr)) & 255;
                q[2 * lr] = signed4(unsigned(g), sg);
                q[2 * lr + 1] = signed4(unsigned(g >> 32), sg >> 4);
            }
        }
    }
}

// The unit's codes for the f16 tiles: four words of code bytes b in column order (unsigned) with the
// half2 base the codes are b - base of, and the scale and offset as halves: w = s * (b - base) + o.
// The signed codes are offset by 128, and the scale and the offset round to f16.
template <int F>
__device__ __forceinline__ void codes_half(const Raw16& R, int c, unsigned u[4], __half2& s2, __half2& o2, __half2& base, const Tab<F>& tab) {
    int q[4];
    float sc, of;
    decode16<F>(R, c, q, sc, of, tab);
    s2 = __float2half2_rn(sc);
    o2 = __float2half2_rn(of);
    base = __float2half2_rn(1152.f);
#pragma unroll
    for (int t = 0; t < 4; t++) u[t] = unsigned(q[t]) ^ 0x80808080u;
}

// Direct loads for the f16 tiles (`Direct<F>`): a unit's bytes as aligned words straight from global
// memory, with no arithmetic on them (`graw`), so a tile can issue the next step's loads and keep
// them in flight across the current step's products; `gassemble` then rebuilds `raw16`'s words from
// them (funnel shifts where a field is only 2-byte aligned) for `decode16`. This needs no staging
// buffer in shared memory, so two tiles fit an SM.
template <int F> struct Direct {
    static constexpr int words = Legacy<F>::any || F == F_IQ4NL ? 12 : F == F_IQ1M ? 4 : F == F_IQ1S ? 3
                               : F == F_IQ4XS ? 6 : F == F_IQ3XXS ? 5 : F == F_IQ3S ? 6 : F == F_IQ2S ? 5 : F == F_Q4K ? 8
                               : F == F_Q5K ? 12 : F == F_Q6K ? 18 : F == F_Q3K ? 24 : F == F_Q2K ? 6 : 0;
    static constexpr bool value = words > 0;
};
// Whether a tile of NT threads loads format F directly: the 32-column legacy blocks only in the
// 256-row tiles (in the 128-row ones, two to an SM over a full grid, their staged loads cost less).
template <int F, int NT>
__host__ __device__ constexpr bool direct_tiles() {
    return Direct<F>::value && (!(Legacy<F>::any || F == F_IQ4NL) || NT == 512);
}
template <int F> struct RawG {
    unsigned w[Direct<F>::words > 0 ? Direct<F>::words : 1];
};
// The block (32-column formats) or superblock holding row r's column c.
template <int F>
__device__ __forceinline__ const uint8_t* gblock(const uint8_t* W, int K, int r, int c) {
    return W + size_t(r) * Super<F>::row(K) + size_t(c / Super<F>::cols) * Super<F>::bytes;
}
// The aligned word holding byte p.
__device__ __forceinline__ unsigned gw(const uint8_t* p) { return __ldg(reinterpret_cast<const unsigned*>(reinterpret_cast<size_t>(p) & ~size_t(3))); }
// Byte p's value, the 2-byte field at even p, the 4-byte field at even p (two words: p's and p + 2's).
__device__ __forceinline__ unsigned gbyte(unsigned w, const uint8_t* p) { return (w >> (8 * (reinterpret_cast<size_t>(p) & 3))) & 255u; }
__device__ __forceinline__ unsigned ghalf(unsigned w, const uint8_t* p) { return (w >> (8 * (reinterpret_cast<size_t>(p) & 2))) & 0xffffu; }
__device__ __forceinline__ unsigned gquad(unsigned lo, unsigned hi, const uint8_t* p) { return reinterpret_cast<size_t>(p) & 2 ? __funnelshift_r(lo, hi, 16) : lo; }

// The 16-byte-aligned chunk holding byte p, and the next one when [p, p + len) reaches into it (a
// predicate on the address alone: past a matrix's end nothing is read).
__device__ __forceinline__ void gchunks(const uint8_t* p, int len, unsigned* w) {
    const uint4* q = reinterpret_cast<const uint4*>(reinterpret_cast<size_t>(p) & ~size_t(15));
    const uint4 a = __ldg(q);
    const uint4 b = (reinterpret_cast<size_t>(p) & 15) + len > 16 ? __ldg(q + 1) : make_uint4(0, 0, 0, 0);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}
// N words of the bytes from even p out of the two chunks `gchunks` loaded for it: a barrel shift by
// p's offset in its chunk (selects on constant indices, then a funnel shift for a 2-byte offset).
template <int N, int M = 8>
__device__ __forceinline__ void gextract(const unsigned* w, const uint8_t* p, unsigned* out) {
    static_assert(N + 4 <= M, "the bytes lie in the chunks given");
    const int o = int(reinterpret_cast<size_t>(p) & 15);
    unsigned v[M];
#pragma unroll
    for (int i = 0; i < M; i++) v[i] = w[i];
    if (o & 8) {
#pragma unroll
        for (int i = 0; i < M - 2; i++) v[i] = v[i + 2];
    }
    if (o & 4) {
#pragma unroll
        for (int i = 0; i < M - 1; i++) v[i] = v[i + 1];
    }
#pragma unroll
    for (int t = 0; t < N; t++) out[t] = o & 2 ? __funnelshift_r(v[t], v[t + 1], 16) : v[t];
}
// The 16-byte chunks holding the bytes [p, p + len) (len <= 32: at most three), the ones past the
// first only when the bytes reach into them.
__device__ __forceinline__ void gchunks3(const uint8_t* p, int len, unsigned* w) {
    const uint4* q = reinterpret_cast<const uint4*>(reinterpret_cast<size_t>(p) & ~size_t(15));
    const int o = int(reinterpret_cast<size_t>(p) & 15);
    const uint4 z = make_uint4(0, 0, 0, 0);
    const uint4 a = __ldg(q), b = o + len > 16 ? __ldg(q + 1) : z, c = o + len > 32 ? __ldg(q + 2) : z;
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    w[8] = c.x; w[9] = c.y; w[10] = c.z; w[11] = c.w;
}

template <int F>
__device__ __forceinline__ void graw(const uint8_t* __restrict__ W, int K, int r, int c, RawG<F>& R) {
    const uint8_t* b = gblock<F>(W, K, r, c);
    const int i = c & 255, ib = i >> 5, hh = (i >> 4) & 1;
    if constexpr (Legacy<F>::any || F == F_IQ4NL) {
        gchunks3(b, Super<F>::bytes, R.w);
    } else if constexpr (F == F_IQ1M) {
        R.w[0] = __ldg(reinterpret_cast<const unsigned*>(b + 48));
        R.w[1] = __ldg(reinterpret_cast<const unsigned*>(b + 52));
        R.w[2] = __ldg(reinterpret_cast<const unsigned*>(b + 4 * ib));
        R.w[3] = __ldg(reinterpret_cast<const unsigned*>(b + 32 + 4 * (ib >> 1)));
    } else if constexpr (F == F_IQ1S) {
        R.w[0] = gw(b);
        R.w[1] = gw(b + 34 + 2 * ib);
        R.w[2] = gw(b + 2 + 4 * ib + 2 * hh);
    } else if constexpr (F == F_IQ4XS) {
        R.w[0] = __ldg(reinterpret_cast<const unsigned*>(b));
        R.w[1] = __ldg(reinterpret_cast<const unsigned*>(b + 4));
        const uint2 v0 = __ldg(reinterpret_cast<const uint2*>(b + 8 + 16 * ib)), v1 = __ldg(reinterpret_cast<const uint2*>(b + 16 + 16 * ib));
        R.w[2] = v0.x; R.w[3] = v0.y; R.w[4] = v1.x; R.w[5] = v1.y;
    } else if constexpr (F == F_IQ3XXS) {
        const uint8_t* qs = b + 2 + 8 * ib + 4 * hh;
        R.w[0] = gw(b);
        R.w[1] = gw(qs);
        R.w[2] = gw(qs + 2);
        R.w[3] = gw(b + 66 + 4 * ib);
        R.w[4] = gw(b + 68 + 4 * ib);
    } else if constexpr (F == F_IQ3S) {
        const uint8_t* qs = b + 2 + 8 * ib + 4 * hh;
        R.w[0] = gw(b);
        R.w[1] = gw(qs);
        R.w[2] = gw(qs + 2);
        R.w[3] = gw(b + 66 + ib);
        R.w[4] = gw(b + 74 + 4 * ib + 2 * hh);
        R.w[5] = gw(b + 106 + (ib >> 1));
    } else if constexpr (F == F_IQ2S) {
        R.w[0] = gw(b);
        R.w[1] = gw(b + 74 + ib);
        R.w[2] = gw(b + 66 + ib);
        R.w[3] = gw(b + 2 + 4 * ib + 2 * hh);
        R.w[4] = gw(b + 34 + 4 * ib + 2 * hh);
    } else if constexpr (F == F_Q4K || F == F_Q5K) {
        const uint4 h = __ldg(reinterpret_cast<const uint4*>(b));
        R.w[0] = h.x; R.w[1] = h.y; R.w[2] = h.z; R.w[3] = h.w;
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(b + (F == F_Q5K ? 48 : 16) + 32 * (ib >> 1) + 16 * hh));
        R.w[4] = q.x; R.w[5] = q.y; R.w[6] = q.z; R.w[7] = q.w;
        if constexpr (F == F_Q5K) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(b + 16 + 16 * hh));
            R.w[8] = v.x; R.w[9] = v.y; R.w[10] = v.z; R.w[11] = v.w;
        }
    } else if constexpr (F == F_Q6K) {
        const int n = i >> 7, j = (i & 127) >> 5;
        gchunks(b + 64 * n + 32 * (j & 1) + 16 * hh, 16, R.w);
        gchunks(b + 128 + 32 * n + 16 * hh, 16, R.w + 8);
        R.w[16] = gw(b + 192 + (i >> 4));
        R.w[17] = gw(b + 208);
    } else if constexpr (F == F_Q3K) {
        const int n = i >> 7;
        gchunks(b + 32 + 32 * n + 16 * hh, 16, R.w);
        gchunks(b + 16 * hh, 16, R.w + 8);
        gchunks(b + 96, 14, R.w + 16);
    } else if constexpr (F == F_Q2K) {
        const int n = i >> 7;
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = __ldg(reinterpret_cast<const unsigned*>(b + 16 + 32 * n + 16 * hh) + t);
        R.w[4] = gw(b + (i >> 4));
        R.w[5] = __ldg(reinterpret_cast<const unsigned*>(b + 80));
    }
}
// An L2 prefetch of the unit's block or superblock.
template <int F>
__device__ __forceinline__ void gprefetch(const uint8_t* __restrict__ W, int K, int r, int c) {
    const uint8_t* p = gblock<F>(W, K, r, c);
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
    if (((reinterpret_cast<size_t>(p) & 127) + Super<F>::bytes) > 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + Super<F>::bytes - 1));
}
// `raw16`'s words of the unit from `graw`'s.
template <int F>
__device__ __forceinline__ void gassemble(const unsigned* __restrict__ Gw, const uint8_t* __restrict__ W, int K, int r, int c, Raw16& R) {
    const uint8_t* b = gblock<F>(W, K, r, c);
    const int i = c & 255, ib = i >> 5, hh = (i >> 4) & 1;
    if constexpr (Legacy<F>::any || F == F_IQ4NL) {
        // the block's words from b out of its chunks
        unsigned v[6];
        gextract<6, 12>(Gw, b, v);
        if constexpr (F == F_Q4_0 || F == F_IQ4NL) {
            R.w[4] = v[0] & 0xffffu;
            R.w[5] = 0;
#pragma unroll
            for (int t = 0; t < 4; t++) R.w[t] = __funnelshift_r(v[t], v[t + 1], 16);
        } else if constexpr (F == F_Q5_0) {
            R.w[4] = v[0] & 0xffffu;
            R.w[5] = __funnelshift_r(v[0], v[1], 16);
#pragma unroll
            for (int t = 0; t < 4; t++) R.w[t] = __funnelshift_r(v[t + 1], v[t + 2], 16);
        } else if constexpr (F == F_Q4_1) {
            R.w[4] = v[0];
            R.w[5] = 0;
#pragma unroll
            for (int t = 0; t < 4; t++) R.w[t] = v[t + 1];
        } else {
            R.w[4] = v[0];
            R.w[5] = v[1];
#pragma unroll
            for (int t = 0; t < 4; t++) R.w[t] = v[t + 2];
        }
    } else if constexpr (F == F_IQ1M) {
        R.w[0] = Gw[0];
        R.w[1] = Gw[1];
        R.w[2] = ((Gw[2] >> (16 * hh)) & 0xffffu) | (((Gw[3] >> (8 * ((2 * ib + hh) & 3))) & 255u) << 16);
    } else if constexpr (F == F_IQ1S) {
        R.w[0] = ghalf(Gw[0], b) | (ghalf(Gw[1], b + 34 + 2 * ib) << 16);
        R.w[1] = ghalf(Gw[2], b + 2 + 4 * ib + 2 * hh);
    } else if constexpr (F == F_IQ4XS) {
        const int ls = int(((Gw[1] >> (4 * ib)) & 15u) | (((Gw[0] >> (16 + 2 * ib)) & 3u) << 4));
        R.w[4] = (Gw[0] & 0xffffu) | (unsigned(ls) << 16);
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = Gw[2 + t];
    } else if constexpr (F == F_IQ3XXS) {
        R.w[0] = ghalf(Gw[0], b);
        R.w[1] = gquad(Gw[3], Gw[4], b + 66 + 4 * ib);
        R.w[2] = gquad(Gw[1], Gw[2], b + 2 + 8 * ib + 4 * hh);
    } else if constexpr (F == F_IQ3S) {
        R.w[0] = ghalf(Gw[0], b) | (gbyte(Gw[5], b + 106 + (ib >> 1)) << 16) | (gbyte(Gw[3], b + 66 + ib) << 24);
        R.w[1] = gquad(Gw[1], Gw[2], b + 2 + 8 * ib + 4 * hh);
        R.w[2] = ghalf(Gw[4], b + 74 + 4 * ib + 2 * hh);
    } else if constexpr (F == F_IQ2S) {
        R.w[0] = ghalf(Gw[0], b) | (gbyte(Gw[1], b + 74 + ib) << 16) | (gbyte(Gw[2], b + 66 + ib) << 24);
        R.w[1] = ghalf(Gw[3], b + 2 + 4 * ib + 2 * hh) | (ghalf(Gw[4], b + 34 + 4 * ib + 2 * hh) << 16);
    } else if constexpr (F == F_Q4K || F == F_Q5K) {
        R.w[4] = Gw[0];
        int sc, mn;
        k4_scale_min_w(Gw[1], Gw[2], Gw[3], ib, sc, mn);
        R.w[5] = unsigned(sc) | (unsigned(mn) << 16);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int t = 0; t < 4; t++) {
            unsigned v = (Gw[4 + t] >> sh) & 0x0f0f0f0fu;
            if constexpr (F == F_Q5K) {
                v |= ((Gw[8 + t] >> ib) & 0x01010101u) << 4;
            }
            R.w[t] = v;
        }
    } else if constexpr (F == F_Q6K) {
        const int n = i >> 7, j = (i & 127) >> 5;
        unsigned l[4], h[4];
        gextract<4>(Gw, b + 64 * n + 32 * (j & 1) + 16 * hh, l);
        gextract<4>(Gw + 8, b + 128 + 32 * n + 16 * hh, h);
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = ((l[t] >> (4 * (j >> 1))) & 0x0f0f0f0fu) | (((h[t] >> (2 * j)) & 0x03030303u) << 4);
        R.w[4] = ghalf(Gw[17], b + 208) | (gbyte(Gw[16], b + 192 + (i >> 4)) << 16);
    } else if constexpr (F == F_Q3K) {
        const int n = i >> 7, j = (i & 127) >> 5;
        unsigned q2[4], hb[4], sw[4];
        gextract<4>(Gw, b + 32 + 32 * n + 16 * hh, q2);
        gextract<4>(Gw + 8, b + 16 * hh, hb);
        // the scales (b + 96 .. 107) and d (108, 109)
        gextract<4>(Gw + 16, b + 96, sw);
        const unsigned d = sw[3] & 0xffffu;
        const int u = i >> 4;
        const unsigned lo = (u < 8 ? sw[u >> 2] >> (8 * (u & 3)) : sw[(u - 8) >> 2] >> (8 * ((u - 8) & 3) + 4)) & 15u;
        const unsigned hi = (sw[2] >> (8 * (u & 3) + 2 * (u >> 2))) & 3u;
        R.w[4] = d | (unsigned((int(lo | (hi << 4)) - 32) & 0xffff) << 16);
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = ((q2[t] >> (2 * j)) & 0x03030303u) | (((hb[t] >> (4 * n + j)) & 0x01010101u) << 2);
        (void)sw[3];
    } else if constexpr (F == F_Q2K) {
        const int j = (i & 127) >> 5;
        const unsigned sc = gbyte(Gw[4], b + (i >> 4));
        R.w[4] = Gw[5];
        R.w[5] = (sc & 15u) | ((sc >> 4) << 16);
#pragma unroll
        for (int t = 0; t < 4; t++) R.w[t] = (Gw[t] >> (2 * j)) & 0x03030303u;
    }
}

// Row r's codes at columns c .. c + 15 (c a multiple of 16) as four words of signed bytes in
// column order, with the 16 columns' scale s and offset o: w = s * q + o.
template <int F>
__device__ __forceinline__ void codes16(const uint8_t* __restrict__ W, int K, int r, int c, int q[4], float& s, float& o, const Tab<F>& tab) {
    Raw16 R;
    raw16<F>(W, K, r, c, R);
    decode16<F>(R, c, q, s, o, tab);
}

// Whether a format has an offset term, and whether its scale changes every 16 columns.
template <int F> struct Q8Fmt {
    static constexpr bool offset = Legacy<F>::min || KQ<F>::min;
    static constexpr bool s16 = F == F_IQ2S || F == F_IQ1M || F == F_Q6K || F == F_Q3K || F == F_Q2K;
};
__device__ __forceinline__ int dot16(const int q[4], int4 x) {
    int v = __dp4a(q[0], x.x, 0);
    v = __dp4a(q[1], x.y, v);
    v = __dp4a(q[2], x.z, v);
    return __dp4a(q[3], x.w, v);
}

// A unit's integer dot with the activations' int8 pair (P2: both levels, 256 q1 + q2) or the first
// level alone (in the same 1/256 units).
template <bool P2>
__device__ __forceinline__ int q8_dot(const int q[4], int4 x1, const int8_t* x2p) {
    if constexpr (P2) {
        const int4 x2 = *reinterpret_cast<const int4*>(x2p);
        return dot16(q, x1) * 256 + dot16(q, x2);
    } else {
        return dot16(q, x1) * 256;
    }
}

// The quantised rows: the two levels q1, q2 [m][K] int8 (q2 at q + plane), the scales d [m][K / 32],
// and s [m][K / 16] = d * (sum(q1) + sum(q2) / 256) of 16 columns.
struct Q8In {
    const int8_t* q;
    const float* d;
    const float* s;
    size_t plane;  // m * K
};

__host__ __device__ inline size_t al256(size_t n) { return (n + 255) / 256 * 256; }
// Bytes of the quantised rows of an [m][K] input (the f16 rows of the tensor-core path fit in them).
__host__ __device__ inline size_t q8_bytes(int m, int K) {
    return al256(2 * size_t(m) * K) + al256(size_t(m) * (K / 32) * 4) + al256(size_t(m) * (K / 16) * 4);
}
// The quantised rows' view of a scratch for an [m][K] input.
__host__ __device__ inline Q8In q8_view(void* scratch, int m, int K) {
    auto* base = static_cast<uint8_t*>(scratch);
    const size_t plane = size_t(m) * K;
    return Q8In{reinterpret_cast<const int8_t*>(base), reinterpret_cast<const float*>(base + al256(2 * plane)),
                reinterpret_cast<const float*>(base + al256(2 * plane) + al256(size_t(m) * (K / 32) * 4)), plane};
}

// An affine decoder multiplies (scale * code + offset) by a single
// activation. The paired sum in scratch is wrong for a first-level dot,
// even for a zero weight whose scale * code cancels its offset exactly.
template <bool P2>
__device__ __forceinline__ float q8_offset_sum(const Q8In& x, size_t at, int4 first) {
    if constexpr (P2) {
        return x.s[at / 16];
    }
    constexpr int ones = 0x01010101;
    int sum = __dp4a(first.x, ones, 0);
    sum = __dp4a(first.y, ones, sum);
    sum = __dp4a(first.z, ones, sum);
    sum = __dp4a(first.w, ones, sum);
    return x.d[at / 32] * float(sum);
}

// Four words of sixteen IQ4 code bytes (byte i: column i's nibble low, column 16 + i's high) as
// eight words of signed codes in column order: the nibbles are looked up in the codebook held in four
// registers with byte permutes (llama.cpp's get_int_from_table_16), both halves of a byte at once.
__device__ __forceinline__ void iq4_codes(const uint32_t q4w[4], const uint32_t tv[4], int q[8]) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t q4 = q4w[j];
        const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
        uint32_t t[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint32_t lo = __byte_perm(tv[0], tv[1], q4 >> (16 * i)), hi = __byte_perm(tv[2], tv[3], q4 >> (16 * i));
            t[i] = __byte_perm(lo, hi, sel >> (16 * i));
        }
        q[j] = int(__byte_perm(t[0], t[1], 0x6420));      // low nibbles: columns 4j .. 4j + 3
        q[4 + j] = int(__byte_perm(t[0], t[1], 0x7531));  // high nibbles: columns 16 + 4j ..
    }
}

// The formats whose decode lanes take a whole 32-column block (the 16-column units would load its
// bytes twice): IQ4_NL, IQ4_XS's sub-blocks, Q8_0, the legacy Q4 / Q5 blocks, IQ1_M's sub-blocks.
template <int F> struct LaneBlock {
    static constexpr bool value = F == F_IQ4NL || F == F_IQ4XS || F == F_Q8_0 || Legacy<F>::any || F == F_IQ1M || F == F_IQ1S;
};
// IQ3_S and IQ3_XXS also decode 32-column sub-blocks, pipelining compact raw bytes (`RawIq3`)
// across U=2 sub-blocks and streaming dp4a for R=1 to avoid register pressure under 64-reg bounds.
template <int F> struct LaneIq3 {
    static constexpr bool value = F == F_IQ3S || F == F_IQ3XXS;
};

// Sixteen Q4 / Q5 code bytes (four words: byte i column i's nibble low, column 16 + i's high) and qh
// as eight words of codes in column order, recentred for the symmetric formats.
template <int F>
__device__ __forceinline__ void legacy_codes(const uint32_t qs[4], uint32_t qh, int q[8]) {
    using LG = Legacy<F>;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t lo = qs[j] & 0x0f0f0f0fu, hi = (qs[j] >> 4) & 0x0f0f0f0fu;
        if constexpr (LG::five) {
            lo |= spread4(qh >> (4 * j)) << 4;
            hi |= spread4(qh >> (16 + 4 * j)) << 4;
        }
        if constexpr (LG::centre != 0) {
            lo = __vsub4(lo, unsigned(LG::centre) * 0x01010101u);
            hi = __vsub4(hi, unsigned(LG::centre) * 0x01010101u);
        }
        q[j] = int(lo);
        q[4 + j] = int(hi);
    }
}

// Block b (32 columns) of a row as eight words of signed codes in column order, its scales (s0 the
// first 16 columns', s1 the second's: they differ for IQ1_M alone) and offset (Q4_1 / Q5_1), with
// aligned word loads and no byte assembly:
// - IQ4_NL, Q4_0: 18 bytes at a 2-byte-aligned address, five aligned words;
// - IQ4_XS: sub-block b % 8 of superblock b / 8 (136 bytes, 8-byte aligned): the header's two words
//   (d, the scales) and the sixteen code bytes' four;
// - Q8_0: 34 bytes at a 2-byte-aligned address, nine aligned words;
// - Q4_1: 20 bytes, 4-byte aligned, five words; Q5_1: 24 bytes, 8-byte aligned, three pairs;
// - Q5_0: 22 bytes at a 2-byte-aligned address, six aligned words;
// - IQ1_M: sub-block b % 8 of superblock b / 8 (56 bytes, 8-byte aligned): the scale pair, the
//   sub-block's qs word and its qh half-word, the grid from the shared table.
template <int F>
__device__ __forceinline__ void lane_block(const uint8_t* __restrict__ Wr, int b, const uint32_t tv[4], const Tab<F>& tab, int q[8], float& s,
                                           float& s1, float& of) {
    of = 0.f;
    if constexpr (F == F_IQ4NL || F == F_Q4_0) {
        const uint8_t* p = Wr + size_t(b) * 18;
        const uint32_t* a = reinterpret_cast<const uint32_t*>(reinterpret_cast<size_t>(p) & ~size_t(3));
        const bool odd = (reinterpret_cast<size_t>(p) & 2) != 0;
        uint32_t w[5];
#pragma unroll
        for (int i = 0; i < 5; i++) w[i] = __ldg(a + i);
        s = __half2float(__ushort_as_half((unsigned short)(odd ? w[0] >> 16 : w[0] & 0xffffu)));
        uint32_t q4[4];
#pragma unroll
        for (int j = 0; j < 4; j++) q4[j] = odd ? w[j + 1] : __funnelshift_r(w[j], w[j + 1], 16);
        if constexpr (F == F_Q4_0) {
            legacy_codes<F>(q4, 0u, q);
        }
        else iq4_codes(q4, tv, q);
    } else if constexpr (F == F_Q4_1) {
        const uint32_t* a = reinterpret_cast<const uint32_t*>(Wr + size_t(b) * 20);
        uint32_t w[5];
#pragma unroll
        for (int i = 0; i < 5; i++) w[i] = __ldg(a + i);
        s = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xffffu)));
        of = __half2float(__ushort_as_half((unsigned short)(w[0] >> 16)));
        legacy_codes<F>(w + 1, 0u, q);
    } else if constexpr (F == F_Q5_1) {
        const uint2* a = reinterpret_cast<const uint2*>(Wr + size_t(b) * 24);
        const uint2 h = __ldg(a), c0 = __ldg(a + 1), c1 = __ldg(a + 2);
        s = __half2float(__ushort_as_half((unsigned short)(h.x & 0xffffu)));
        of = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
        const uint32_t qs[4] = {c0.x, c0.y, c1.x, c1.y};
        legacy_codes<F>(qs, h.y, q);
    } else if constexpr (F == F_Q5_0) {
        const uint8_t* p = Wr + size_t(b) * 22;
        const uint32_t* a = reinterpret_cast<const uint32_t*>(reinterpret_cast<size_t>(p) & ~size_t(3));
        const bool odd = (reinterpret_cast<size_t>(p) & 2) != 0;
        uint32_t w[6];
#pragma unroll
        for (int i = 0; i < 6; i++) w[i] = __ldg(a + i);
        s = __half2float(__ushort_as_half((unsigned short)(odd ? w[0] >> 16 : w[0] & 0xffffu)));
        const uint32_t qh = odd ? w[1] : __funnelshift_r(w[0], w[1], 16);
        uint32_t qs[4];
#pragma unroll
        for (int j = 0; j < 4; j++) qs[j] = odd ? w[j + 2] : __funnelshift_r(w[j + 1], w[j + 2], 16);
        legacy_codes<F>(qs, qh, q);
    } else if constexpr (F == F_IQ1M) {
        const uint8_t* sb = Wr + size_t(b >> 3) * 56;
        const int ib = b & 7;
        const uint2 sc = __ldg(reinterpret_cast<const uint2*>(sb + 48));
        const uint32_t qs = __ldg(reinterpret_cast<const uint32_t*>(sb + 4 * ib));
        const uint32_t qh = __ldg(reinterpret_cast<const uint32_t*>(sb + 32 + 4 * (ib >> 1))) >> (16 * (ib & 1));
        const float d = __half2float(__ushort_as_half(iq1m_d_bits(sc.x, sc.y))) * 0.125f;
        s = d * float(2 * iq1m_sc(sc.x, sc.y, 2 * ib) + 1);
        s1 = d * float(2 * iq1m_sc(sc.x, sc.y, 2 * ib + 1) + 1);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            bool neg;
            const unsigned g = iq1m_run(tab, (qs >> (8 * l)) & 255u, (qh >> (8 * (l >> 1))) & 255u, l, neg);
            const unsigned dl = neg ? 0x09090909u : 0x07070707u;
            q[2 * l] = int(__vsub4((g & 0x0f0f0f0fu) << 3, dl));
            q[2 * l + 1] = int(__vsub4(((g >> 4) & 0x0f0f0f0fu) << 3, dl));
        }
        return;
    } else if constexpr (F == F_IQ1S) {
        const uint8_t* sb = Wr + size_t(b >> 3) * 50;
        const int ib = b & 7;
        const float all = __half2float(__ushort_as_half(ghalf(gw(sb), sb)));
        const unsigned qh = ghalf(gw(sb + 34 + 2 * ib), sb + 34 + 2 * ib);
        s = all * float(2 * ((qh >> 12) & 7u) + 1) * 0.125f;
        const unsigned dl = (qh & 0x8000u) ? 0x09090909u : 0x07070707u;
        const uint32_t qs = gquad(gw(sb + 2 + 4 * ib), gw(sb + 4 + 4 * ib), sb + 2 + 4 * ib);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const unsigned g = tab.grid[((qs >> (8 * l)) & 255u) | (((qh >> (3 * l)) & 7u) << 8)];
            q[2 * l] = int(__vsub4((g & 0x0f0f0f0fu) << 3, dl));
            q[2 * l + 1] = int(__vsub4(((g >> 4) & 0x0f0f0f0fu) << 3, dl));
        }
    } else if constexpr (F == F_IQ4XS) {
        const uint8_t* sb = Wr + size_t(b >> 3) * 136;
        const int ib = b & 7;
        const uint2 h = __ldg(reinterpret_cast<const uint2*>(sb));
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(sb + 8 + 16 * ib)), c1 = __ldg(reinterpret_cast<const uint2*>(sb + 16 + 16 * ib));
        const int ls = int(((h.y >> (4 * ib)) & 15u) | (((h.x >> (16 + 2 * ib)) & 3u) << 4));
        s = __half2float(__ushort_as_half((unsigned short)(h.x & 0xffffu))) * float(ls - 32);
        const uint32_t q4[4] = {c0.x, c0.y, c1.x, c1.y};
        iq4_codes(q4, tv, q);
    } else {
        const uint8_t* p = Wr + size_t(b) * 34;
        const uint32_t* a = reinterpret_cast<const uint32_t*>(reinterpret_cast<size_t>(p) & ~size_t(3));
        const bool odd = (reinterpret_cast<size_t>(p) & 2) != 0;
        uint32_t w[9];
#pragma unroll
        for (int i = 0; i < 9; i++) w[i] = __ldg(a + i);
        s = __half2float(__ushort_as_half((unsigned short)(odd ? w[0] >> 16 : w[0] & 0xffffu)));
#pragma unroll
        for (int j = 0; j < 8; j++) q[j] = int(odd ? w[j + 1] : __funnelshift_r(w[j], w[j + 1], 16));
    }
    s1 = s;
}

// A K-quant decode lane's chunk: the units a lane decodes from one load of code bytes, so every byte
// it loads is used.
// - Q4_K / Q5_K: 16 code bytes of a 64-column pair of sub-blocks (low nibbles the first's 16 columns,
//   high the second's), with the superblock's header word quad (d, dmin, the twelve scale bytes) and
//   Q5_K's 16 high-bit bytes: two units, 32 columns.
// - Q6_K: 16 low-nibble bytes (quarters a and a + 2 of a half) and their 16 high-bit bytes: two units.
// - Q3_K / Q2_K: 16 code bytes hold the four quarters of a half (2 bits each; Q3_K's third bit in 16
//   high-mask bytes): four units, 64 columns.
template <int F> struct KChunk {
    static constexpr int cols = F == F_Q3K || F == F_Q2K ? 64 : 32, units = cols / 16;
};
// N words at a 2-byte-aligned address, loaded as aligned words (N + 1 when the address is not 4-byte
// aligned) and funnel-shifted.
template <int N>
__device__ __forceinline__ void ldw_a2(const uint8_t* p, unsigned w[N]) {
    const unsigned* a = reinterpret_cast<const unsigned*>(reinterpret_cast<size_t>(p) & ~size_t(3));
    if (reinterpret_cast<size_t>(p) & 2) {
        unsigned v[N + 1];
#pragma unroll
        for (int i = 0; i <= N; i++) v[i] = __ldg(a + i);
#pragma unroll
        for (int i = 0; i < N; i++) w[i] = __funnelshift_r(v[i], v[i + 1], 16);
    } else {
#pragma unroll
        for (int i = 0; i < N; i++) w[i] = __ldg(a + i);
    }
}
// Chunk t of row Wr: its units' codes (signed bytes in column order), scales, offsets and first columns.
template <int F>
__device__ __forceinline__ void kq_chunk(const uint8_t* __restrict__ Wr, int t, int q[KChunk<F>::units][4], float s[KChunk<F>::units],
                                         float o[KChunk<F>::units], int col[KChunk<F>::units]) {
    if constexpr (F == F_Q4K || F == F_Q5K) {
        const int sbk = t >> 3, p = (t >> 1) & 3, hh = t & 1;
        const uint8_t* b = Wr + size_t(sbk) * Super<F>::bytes;
        const uint4 h = __ldg(reinterpret_cast<const uint4*>(b));
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(b + (F == F_Q5K ? 48 : 16) + 32 * p + 16 * hh));
        const unsigned qw[4] = {qv.x, qv.y, qv.z, qv.w};
        unsigned hw[4] = {0, 0, 0, 0};
        if constexpr (F == F_Q5K) {
            const uint4 hv = __ldg(reinterpret_cast<const uint4*>(b + 16 + 16 * hh));
            hw[0] = hv.x; hw[1] = hv.y; hw[2] = hv.z; hw[3] = hv.w;
        }
        const float d = __half2float(__ushort_as_half((unsigned short)(h.x & 0xffffu)));
        const float dm = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int sb = 2 * p + u;
            int sc, mn;
            k4_scale_min_w(h.y, h.z, h.w, sb, sc, mn);
            s[u] = d * float(sc);
            o[u] = -dm * float(mn);
            col[u] = 256 * sbk + 32 * sb + 16 * hh;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned v = (qw[k] >> (4 * u)) & 0x0f0f0f0fu;
                if constexpr (F == F_Q5K) {
                    v |= ((hw[k] >> sb) & 0x01010101u) << 4;
                }
                q[u][k] = int(v);
            }
        }
    } else if constexpr (F == F_Q6K) {
        const int sbk = t >> 3, n = (t >> 2) & 1, a = (t >> 1) & 1, hh = t & 1;
        const uint8_t* b = Wr + size_t(sbk) * Super<F>::bytes;
        unsigned lw[4], hw[4];
        ldw_a2<4>(b + 64 * n + 32 * a + 16 * hh, lw);
        ldw_a2<4>(b + 128 + 32 * n + 16 * hh, hw);
        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 208))));
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192 + 8 * n + 2 * a + hh);
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int j = a + 2 * u;
            s[u] = d * float(__ldg(sc + 4 * u));
            o[u] = 0.f;
            col[u] = 256 * sbk + 128 * n + 32 * j + 16 * hh;
#pragma unroll
            for (int k = 0; k < 4; k++)
                q[u][k] = int(__vsub4(((lw[k] >> (4 * u)) & 0x0f0f0f0fu) | (((hw[k] >> (2 * j)) & 0x03030303u) << 4), 0x20202020u));
        }
    } else {
        const int sbk = t >> 2, n = (t >> 1) & 1, hh = t & 1;
        const uint8_t* b = Wr + size_t(sbk) * Super<F>::bytes;
        unsigned qw[4];
        if constexpr (F == F_Q3K) {
            unsigned hw[4], sw[4];
            // 16-byte chunks (the superblock is 2-byte aligned): the codes, the high bits, the
            // twelve scale bytes and d
            unsigned cq[8], ch[8], cs[8];
            gchunks(b + 32 + 32 * n + 16 * hh, 16, cq);
            gchunks(b + 16 * hh, 16, ch);
            gchunks(b + 96, 14, cs);
            gextract<4>(cq, b + 32 + 32 * n + 16 * hh, qw);
            gextract<4>(ch, b + 16 * hh, hw);
            gextract<4>(cs, b + 96, sw);
            const float d = __half2float(__ushort_as_half((unsigned short)(sw[3] & 0xffffu)));
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int u = 8 * n + 2 * j + hh;
                const unsigned lo = ((u < 8 ? sw[u >> 2] >> (8 * (u & 3)) : sw[(u - 8) >> 2] >> (8 * ((u - 8) & 3) + 4)) & 15u);
                const unsigned hi = (sw[2] >> (8 * (u & 3) + 2 * (u >> 2))) & 3u;
                s[j] = d * float(int(lo | (hi << 4)) - 32);
                o[j] = 0.f;
                col[j] = 256 * sbk + 128 * n + 32 * j + 16 * hh;
#pragma unroll
                for (int k = 0; k < 4; k++)
                    q[j][k] = int(__vsub4(((qw[k] >> (2 * j)) & 0x03030303u) | (((hw[k] >> (4 * n + j)) & 0x01010101u) << 2), 0x04040404u));
            }
        } else {
            const unsigned* qs = reinterpret_cast<const unsigned*>(b + 16 + 32 * n + 16 * hh);
#pragma unroll
            for (int k = 0; k < 4; k++) qw[k] = __ldg(qs + k);
            const unsigned dd = __ldg(reinterpret_cast<const unsigned*>(b + 80));
            const float d = __half2float(__ushort_as_half((unsigned short)(dd & 0xffffu)));
            const float dm = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned scb = __ldg(b + 8 * n + 2 * j + hh);
                s[j] = d * float(scb & 15u);
                o[j] = -dm * float(scb >> 4);
                col[j] = 256 * sbk + 128 * n + 32 * j + 16 * hh;
#pragma unroll
                for (int k = 0; k < 4; k++) q[j][k] = int((qw[k] >> (2 * j)) & 0x03030303u);
            }
        }
    }
}

}  // namespace gguf_codes
