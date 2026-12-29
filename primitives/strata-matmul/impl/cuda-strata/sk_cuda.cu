// SPDX-License-Identifier: MIT
// Products and routed experts with Strata's S_K weights: see sk_cuda.h.
//
// Ported from Strata (https://github.com/Niko1221/Strata), engine/src/kernels/cuda/q4s_expert.cu at commit
// 464a7bde8c67caf98a65a971fa8bc9856720941c. impl.json says what was changed.
//
// MIT License
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "sk_cuda.h"

#include <cuda_fp16.h>

#define SK_TABLE static const __device__
#include "sk_tables.h"

namespace strata_sk {
namespace {

constexpr int kTileRows = 64;    // of a tensor-core block: outputs
constexpr int kTileTokens = 32;  // and tokens
constexpr int kTilesFrom = 9, kTilesFromA8 = 4;            // tokens from which the tensor-core kernels run
constexpr int kPlacesFrom = 32, kPlacesFromA8 = 16;        // and places of tokens at experts
constexpr int kApartFrom = 64;   // places for each expert from which the float32 kernels of several formats are launched apart
constexpr int kRun = 4096;       // columns whose products one float32 adds up; the sums of longer rows are added in y
constexpr int kColumns = 2048;   // of 8-bit activations that the kernel for few tokens keeps in shared memory at a time

enum Activations { kFloat, kA8, kSplit };

// What a product kernel computes: entries (a token's activations) by the matrices they meet. With null tables there is one matrix and
// entry i is token i.
struct Job {
    const uint8_t* W;
    const int64_t* at;       // matrix e begins at W + at[2 e]
    const int32_t* codes;    // and has format codes[2 e]
    int code;                // the format of the one matrix
    const int32_t* start;    // the entries of matrix e are start[e] .. start[e + 1]
    const int32_t* group;    // the matrices that have entries
    const int32_t* n_groups;
    const int32_t* of;       // or, without `start`: the matrix of each entry
    int per;                 // and how many of them share a row of x, or 0
    const int2* tile;        // {matrix, number of the tile among its own}
    const int32_t* n_tiles;
    const int32_t* from;     // the row of x of an entry
    const int32_t* to;       // the row of y of an entry
    int entries, rows, k;
    float* y;
    const float* x;          // for tiles, or null: activations [entries][k] of which some are not in the pairs of float16,
    const float* from_size;  // and for each 64 of them the magnitude from which on: see take_large
};

__host__ __device__ constexpr bool is_signed(int code) { return code < 2 || code > 6; }

__device__ __forceinline__ float half_at(const uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (p[1] << 8))));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// u / 255, correctly rounded for a byte u.
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    return fmaf(fmaf(-q, 255.0f, uf), rcp, q);
}

// The scale of group g of a block.
__device__ __forceinline__ float group_scale(int code, const uint8_t* blk, int g) {
    const float scale = half_at(blk) * div255(blk[2 + g]);
    return code == 0 ? scale * (0.5f + ((blk[46 + (g >> 1)] >> (4 * (g & 1))) & 15) * (1.0f / 15.0f)) : scale;
}

// An integer of up to 22 bits and a sign, without the slow conversion instruction.
__device__ __forceinline__ float i2f_fast(int32_t v) { return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f; }

// Eight weights of a table: words of the shared copy of the table of a format.
__host__ __device__ constexpr int table_words(int code) { return code == 1 || code == 7 ? 512 : code == 0 ? 32 : 0; }

__device__ __forceinline__ void fill_table(int code, uint32_t* tab, int tid, int threads) {
    if (code == 7) {
        for (int i = tid; i < 512; i += threads) tab[i] = static_cast<uint32_t>(E8P_TABLE[i >> 1] >> (32 * (i & 1)));
    } else if (code == 1) {
        for (int i = tid; i < 486; i += threads) {  // the five digits of a byte to base 3, less one each
            const uint32_t b = i >> 1;
            const uint32_t b3 = b / 3, b9 = b / 9, b27 = b / 27, b81 = b / 81;
            tab[i] = i & 1 ? (b81 + 255u) & 255u
                           : swar_sub4((b - 3 * b3) | ((b3 - 3 * b9) << 8) | ((b9 - 3 * b27) << 16) | ((b27 - 3 * b81) << 24), 0x01010101u);
        }
    } else if (code == 0) {
        for (int i = tid; i < 32; i += threads) tab[i] = S125_TABLE[i];
    }
}

// Weights 8 * lane .. 8 * lane + 7 of a block as bytes, the first in the lowest: signed integers for the formats with a table and
// S8_K, otherwise the bits.
template <int C>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    const uint8_t* pl = blk + 6;
    if constexpr (C == 7) {
        const uint32_t idx = pl[2 * lane], sg = pl[2 * lane + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = (((sg >> 4) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(tab[idx * 2] ^ n0, n0);
        w1 = swar_sub4(tab[idx * 2 + 1] ^ n1, n1);
    } else if constexpr (C == 1) {
        const int k0 = 8 * lane / 5;
        const int o = 8 * lane - 5 * k0;
        // The last lane needs bytes 49 to 51: there is always a third.
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
        const uint64_t u0 = tab[2 * b0] | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = tab[2 * b1] | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = tab[2 * b2] | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);
        const uint64_t hi = (u1 >> 24) | (u2 << 16);
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else if constexpr (C == 0) {
        const int bit = 10 * lane;
        const uint32_t v = (pl[bit >> 3] | (static_cast<uint32_t>(pl[(bit >> 3) + 1]) << 8)) >> (bit & 7);
        w0 = tab[v & 31u];
        w1 = tab[(v >> 5) & 31u];
    } else if constexpr (C == 8) {
        const uint8_t* p = pl + lane * 8;
        w0 = p[0] | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        w1 = p[4] | (static_cast<uint32_t>(p[5]) << 8) | (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
    } else if constexpr (C == 2 || C == 3) {
        const uint32_t c0 = pl[lane * 2], c1 = pl[lane * 2 + 1];
        w0 = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        w1 = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if constexpr (C == 3) {
            const uint32_t hb = pl[64 + lane];
            w0 |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            w1 |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
    } else {
        const uint32_t b0 = pl[lane * 4], b1 = pl[lane * 4 + 1], b2 = pl[lane * 4 + 2], b3 = pl[lane * 4 + 3];
        w0 = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
        w1 = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
        if constexpr (C == 5) {
            const uint32_t hb = pl[128 + lane];
            w0 |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            w1 |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        } else if constexpr (C == 6) {
            const uint32_t h0 = pl[128 + lane * 2], h1 = pl[128 + lane * 2 + 1];
            w0 |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
            w1 |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
        }
    }
}

__device__ __forceinline__ void unpack8_dyn(int code, const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    switch (code) {
    case 0: unpack8<0>(blk, lane, tab, w0, w1); break;
    case 1: unpack8<1>(blk, lane, tab, w0, w1); break;
    case 2: unpack8<2>(blk, lane, tab, w0, w1); break;
    case 3: unpack8<3>(blk, lane, tab, w0, w1); break;
    case 4: unpack8<4>(blk, lane, tab, w0, w1); break;
    case 5: unpack8<5>(blk, lane, tab, w0, w1); break;
    case 6: unpack8<6>(blk, lane, tab, w0, w1); break;
    case 7: unpack8<7>(blk, lane, tab, w0, w1); break;
    default: unpack8<8>(blk, lane, tab, w0, w1); break;
    }
}

// The words of unpack8 as signed bytes: q, or 2 q for S2_K to S6_K, whose q are halves. q_unit() is what one of them is worth.
__device__ __forceinline__ uint32_t whole(int code, uint32_t w) {
    return is_signed(code) ? w : swar_sub4(w << 1, ((1u << code) - 1u) * 0x01010101u);
}
__host__ __device__ constexpr float q_unit(int code) { return is_signed(code) ? 1.0f : 0.5f; }

// The byte at `shift` of w as a float, for bytes with their sign bits flipped.
__device__ __forceinline__ float flipped(uint32_t w, int shift) { return __uint_as_float(((w >> shift) & 0xFFu) | 0x4B000000u) - 8388736.0f; }

// Matrix `e` of the job, its format and its entries.
struct Matrix {
    const uint8_t* W;
    int code, first, end;
};
__device__ __forceinline__ Matrix matrix(const Job& j, int e) {
    if (!j.start) return {j.W, j.code, 0, j.entries};
    return {j.W + j.at[2 * e], j.codes[2 * e], j.start[e], j.start[e + 1]};
}

// The matrix that a row of blocks of a kernel for few tokens has, if any is left.
__device__ __forceinline__ bool own_matrix(const Job& j, int number, Matrix& a) {
    if (j.of) {
        const int e = j.of[number];
        a = {j.W + j.at[2 * e], j.codes[2 * e], number, number + 1};
        return true;
    }
    if (number >= (j.start ? j.n_groups[0] : 1)) return false;
    a = matrix(j, j.start ? j.group[number] : 0);
    return true;
}

// Where a lane of a warp that covers 256 columns of a row finds its weights. In a matrix of rows of k % 256 = 128, every other row begins
// in the middle of a block: its lanes read the second half of one block and the first half of the next. The last step of such a row
// has work for the first 16 lanes only.
struct RowPart {
    const uint8_t* blk;
    int lane, steps;
};
__device__ __forceinline__ RowPart row_part(const uint8_t* W, int bytes, int row, int k, int lane) {
    const size_t at = static_cast<size_t>(row) * (k >> 7) * 16 + lane;  // in units of 8 weights
    return {W + (at >> 5) * bytes, static_cast<int>(at & 31), (k >> 8) + ((k & 128) && lane < 16)};
}

// sum + eff * (eight weights times eight activations)
__device__ __forceinline__ float dot8(uint32_t w0, uint32_t w1, float eff, const float* x, float sum) {
    const float4 a = *reinterpret_cast<const float4*>(x), b = *reinterpret_cast<const float4*>(x + 4);
    float s = flipped(w0, 0) * a.x;
    s = fmaf(flipped(w0, 8), a.y, s);
    s = fmaf(flipped(w0, 16), a.z, s);
    s = fmaf(flipped(w0, 24), a.w, s);
    s = fmaf(flipped(w1, 0), b.x, s);
    s = fmaf(flipped(w1, 8), b.y, s);
    s = fmaf(flipped(w1, 16), b.z, s);
    s = fmaf(flipped(w1, 24), b.w, s);
    return fmaf(eff, s, sum);
}

__device__ __forceinline__ void put(const Job& j, int entry, int row, float v) {
    j.y[static_cast<size_t>(j.to ? j.to[entry] : entry) * j.rows + row] = v;
}
__device__ __forceinline__ void put(const Job& j, int entry, int row, float v, bool add) {
    float* to = j.y + static_cast<size_t>(j.to ? j.to[entry] : entry) * j.rows + row;
    *to = add ? *to + v : v;
}
__device__ __forceinline__ size_t source(const Job& j, int entry) { return j.from ? j.from[entry] : j.per ? entry / j.per : entry; }

// Few tokens, float32 activations: a warp computes a row for up to four entries at a time.
__global__ void __launch_bounds__(128, 6) k_few(const Job j, const float* __restrict__ x) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tid = threadIdx.x, lane = tid & 31;
    const int row = blockIdx.x * 4 + (tid >> 5);
    Matrix a;
    if (!own_matrix(j, blockIdx.y, a)) return;
    if (table_words(a.code)) {
        fill_table(a.code, s_tab, tid, 128);
        __syncthreads();
    }
    if (row >= j.rows) return;
    const int bytes = block_bytes(a.code);
    const RowPart part = row_part(a.W, bytes, row, j.k, lane);
    const float unit = q_unit(a.code);

    for (int e = a.first; e < a.end; e += 4) {
        const int cnt = min(4, a.end - e);
        const float* x0 = x + source(j, e) * j.k + lane * 8;
        const float* x1 = cnt > 1 ? x + source(j, e + 1) * j.k + lane * 8 : x0;
        const float* x2 = cnt > 2 ? x + source(j, e + 2) * j.k + lane * 8 : x0;
        const float* x3 = cnt > 3 ? x + source(j, e + 3) * j.k + lane * 8 : x0;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll 1
        for (int b = 0; b < part.steps; ++b) {
            const uint8_t* blk = part.blk + static_cast<size_t>(b) * bytes;
            const float eff = group_scale(a.code, blk, part.lane >> 3) * unit;
            uint32_t w0, w1;
            unpack8_dyn(a.code, blk, part.lane, s_tab, w0, w1);
            w0 = whole(a.code, w0) ^ 0x80808080u, w1 = whole(a.code, w1) ^ 0x80808080u;
            s0 = dot8(w0, w1, eff, x0 + b * 256, s0);
            if (cnt > 1) s1 = dot8(w0, w1, eff, x1 + b * 256, s1);
            if (cnt > 2) s2 = dot8(w0, w1, eff, x2 + b * 256, s2);
            if (cnt > 3) s3 = dot8(w0, w1, eff, x3 + b * 256, s3);
        }
        s0 = warp_sum(s0);
        if (cnt > 1) s1 = warp_sum(s1);
        if (cnt > 2) s2 = warp_sum(s2);
        if (cnt > 3) s3 = warp_sum(s3);
        if (lane == 0) {
            put(j, e, row, s0);
            if (cnt > 1) put(j, e + 1, row, s1);
            if (cnt > 2) put(j, e + 2, row, s2);
            if (cnt > 3) put(j, e + 3, row, s3);
        }
    }
}

// The code of an activation: the product with 127 / (the largest of its 64) rounded, halves to even.
__device__ __forceinline__ uint32_t code8(float v, float inverse) {
    return static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v * inverse)))) & 255u;
}

// Eight products of bytes with the accumulator of a float: 2^23 * 1.5 as its bits.
__device__ __forceinline__ float dp8(uint32_t w0, uint32_t w1, uint32_t x0, uint32_t x1, float scale, float sum) {
    int v = __dp4a(static_cast<int>(w0), static_cast<int>(x0), 0x4B400000);
    v = __dp4a(static_cast<int>(w1), static_cast<int>(x1), v);
    return fmaf(scale, __uint_as_float(static_cast<uint32_t>(v)) - 12582912.0f, sum);
}

// Few tokens, 8-bit activations: a warp computes two rows for up to four entries at a time. ROUND: x is float32 and rounded here; otherwise
// it is codes, with their scales in xs.
template <bool ROUND>
__global__ void __launch_bounds__(128, 4) k_few_a8(const Job j, const void* __restrict__ x, const float* __restrict__ xs) {
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ __align__(16) uint32_t s_xq[4][kColumns / 4];
    __shared__ __align__(16) float s_xs[4][kColumns / 64];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    Matrix a;
    if (!own_matrix(j, blockIdx.y, a)) return;
    fill_table(a.code, s_tab, tid, 128);

    const int row0 = blockIdx.x * 8 + warp * 2, row1 = row0 + 1;
    const bool ok0 = row0 < j.rows, ok1 = row1 < j.rows;
    const int bytes = block_bytes(a.code);
    const RowPart part0 = row_part(a.W, bytes, ok0 ? row0 : 0, j.k, lane), part1 = row_part(a.W, bytes, ok1 ? row1 : 0, j.k, lane);
    const float unit = q_unit(a.code);

    for (int e = a.first; e < a.end; e += 4) {
        const int cnt = min(4, a.end - e);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (int from = 0; from < j.k; from += kColumns) {
            const int columns = min(kColumns, j.k - from), groups = columns >> 6;
            __syncthreads();  // the last columns are read
            if constexpr (ROUND) {
                for (int i = warp; i < cnt * groups; i += 4) {
                    const int t = i / groups, g = i - t * groups;
                    const float2 v = reinterpret_cast<const float2*>(static_cast<const float*>(x) + source(j, e + t) * j.k + from + g * 64)[lane];
                    float top = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, off));
                    const float inverse = top > 0.0f ? 127.0f / top : 0.0f;
                    const uint32_t two = code8(v.x, inverse) | (code8(v.y, inverse) << 8);
                    const uint32_t next = __shfl_xor_sync(0xffffffffu, two, 1);
                    if (!(lane & 1)) s_xq[t][g * 16 + (lane >> 1)] = two | (next << 16);
                    if (lane == 0) s_xs[t][g] = top * (1.0f / 127.0f);
                }
            } else {
                for (int i = tid; i < cnt * (columns >> 2); i += 128) {
                    const int t = i / (columns >> 2), c = i - t * (columns >> 2);
                    s_xq[t][c] = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(x) + source(j, e + t) * j.k + from)[c];
                }
                for (int i = tid; i < cnt * groups; i += 128) {
                    const int t = i / groups, g = i - t * groups;
                    s_xs[t][g] = xs[source(j, e + t) * (j.k >> 6) + (from >> 6) + g];
                }
            }
            __syncthreads();
            if (!ok0) continue;
            const int b_from = from >> 8, b_end = min(part0.steps, b_from + (kColumns >> 8));
#pragma unroll 1
            for (int b = b_from; b < b_end; ++b) {
                const uint8_t* blk0 = part0.blk + static_cast<size_t>(b) * bytes;
                const uint8_t* blk1 = part1.blk + static_cast<size_t>(b) * bytes;
                const float eff0 = group_scale(a.code, blk0, part0.lane >> 3) * unit, eff1 = group_scale(a.code, blk1, part1.lane >> 3) * unit;
                uint32_t w0, w1, v0, v1;
                unpack8_dyn(a.code, blk0, part0.lane, s_tab, w0, w1);
                unpack8_dyn(a.code, blk1, part1.lane, s_tab, v0, v1);
                w0 = whole(a.code, w0), w1 = whole(a.code, w1), v0 = whole(a.code, v0), v1 = whole(a.code, v1);
                const int g = (b - b_from) * 4 + (lane >> 3), c = (b - b_from) * 64 + lane * 2;
                {
                    const uint32_t x0 = s_xq[0][c], x1 = s_xq[0][c + 1];
                    a0 = dp8(w0, w1, x0, x1, eff0 * s_xs[0][g], a0);
                    b0 = dp8(v0, v1, x0, x1, eff1 * s_xs[0][g], b0);
                }
                if (cnt > 1) {
                    const uint32_t x0 = s_xq[1][c], x1 = s_xq[1][c + 1];
                    a1 = dp8(w0, w1, x0, x1, eff0 * s_xs[1][g], a1);
                    b1 = dp8(v0, v1, x0, x1, eff1 * s_xs[1][g], b1);
                }
                if (cnt > 2) {
                    const uint32_t x0 = s_xq[2][c], x1 = s_xq[2][c + 1];
                    a2 = dp8(w0, w1, x0, x1, eff0 * s_xs[2][g], a2);
                    b2 = dp8(v0, v1, x0, x1, eff1 * s_xs[2][g], b2);
                }
                if (cnt > 3) {
                    const uint32_t x0 = s_xq[3][c], x1 = s_xq[3][c + 1];
                    a3 = dp8(w0, w1, x0, x1, eff0 * s_xs[3][g], a3);
                    b3 = dp8(v0, v1, x0, x1, eff1 * s_xs[3][g], b3);
                }
            }
        }
        a0 = warp_sum(a0), b0 = warp_sum(b0);
        if (cnt > 1) a1 = warp_sum(a1), b1 = warp_sum(b1);
        if (cnt > 2) a2 = warp_sum(a2), b2 = warp_sum(b2);
        if (cnt > 3) a3 = warp_sum(a3), b3 = warp_sum(b3);
        if (lane == 0 && ok0) {
            put(j, e, row0, a0);
            if (cnt > 1) put(j, e + 1, row0, a1);
            if (cnt > 2) put(j, e + 2, row0, a2);
            if (cnt > 3) put(j, e + 3, row0, a3);
        }
        if (lane == 0 && ok1) {
            put(j, e, row1, b0);
            if (cnt > 1) put(j, e + 1, row1, b1);
            if (cnt > 2) put(j, e + 2, row1, b2);
            if (cnt > 3) put(j, e + 3, row1, b3);
        }
    }
}

// ---- Tensor-core kernels ----

__device__ __forceinline__ void cp_async4(void* to, const void* from) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(to))), "l"(from));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

struct Four {
    uint32_t a, b, c, d;
};
__device__ __forceinline__ Four ldsm_x4(const void* p) {
    Four r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.a), "=r"(r.b), "=r"(r.c), "=r"(r.d)
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p))));
    return r;
}
// 16 rows by 8 tokens by 16 columns of float16, and by 32 columns of bytes.
__device__ __forceinline__ void mma(float4& c, const Four& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a.a), "r"(a.b), "r"(a.c), "r"(a.d), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma(int4& c, const Four& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w)
                 : "r"(a.a), "r"(a.b), "r"(a.c), "r"(a.d), "r"(b0), "r"(b1));
}

// Two bytes with their sign bits flipped as float16: 0x64xx is 1024 + xx.
__device__ __forceinline__ uint32_t two_halves(uint32_t w, uint32_t pick) {
    constexpr uint32_t k1152 = 0x64806480u;
    const uint32_t v = __byte_perm(w, 0x64646464u, pick);
    const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&v), *reinterpret_cast<const __half2*>(&k1152));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Activations of a tile and what the tensor cores add up, for the two kinds of kernel.
template <bool A8>
struct Kind;
template <>
struct Kind<true> {
    using Sum = int4;
    static constexpr int kPitch = 80;  // bytes from row to row: 64 columns and 16 so that rows start in different banks
    static constexpr int kParts = 1;
    static constexpr int kColumnsOfMma = 32;
    __device__ static float value(int v) { return i2f_fast(v); }
};
template <>
struct Kind<false> {
    using Sum = float4;
    static constexpr int kPitch = 144;
    static constexpr int kParts = 2;  // the upper and the lower eleven bits
    static constexpr int kColumnsOfMma = 16;
    __device__ static float value(float v) { return v; }
};

// Shared memory of a tile: the blocks of two steps, 64 columns of weights, 64 columns of activations and their scales. At the end the
// results take its place.
template <int C, bool A8>
struct Tile {
    static constexpr int kWords = (block_bytes(C) + 6) / 4;  // of a block that begins at any even byte
    static constexpr int kStage = (kTileRows * kWords * 4 + 127) / 128 * 128;
    static constexpr int kW = 2 * kStage;
    static constexpr int kX = kW + kTileRows * Kind<A8>::kPitch;
    static constexpr int kTable = kX + Kind<A8>::kParts * kTileTokens * Kind<A8>::kPitch;
    static constexpr int kScale = kTable + table_words(C) * 4;
    static constexpr int kEnd = kScale + kTileTokens * 4;
    static constexpr int kSums = kTileTokens * (kTileRows + 4) * 4;
    static constexpr int kBytes = kEnd > kSums ? kEnd : kSums;
};

// Adds the products of the activations that were taken out to y, in float32. Most tiles have none and only look.
template <int C>
__device__ __noinline__ void add_large(const Job& j, const uint8_t* W, int first, int cnt, const uint32_t* tab, uint32_t* part) {
    const int tid = threadIdx.x, groups = j.k >> 6, row = blockIdx.x * kTileRows + tid;
    uint32_t which = 0;  // the groups of 64 columns, one bit each
    for (int i = tid; i < cnt * groups / 2; i += 128) {
        const float2 from = reinterpret_cast<const float2*>(j.from_size + static_cast<size_t>(first) * groups)[i];
        const int g = 2 * i % groups;
        which |= static_cast<uint32_t>(from.x < INFINITY) << (g & 31) | static_cast<uint32_t>(from.y < INFINITY) << ((g + 1) & 31);
    }
    if (!__syncthreads_or(which)) return;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) which |= __shfl_xor_sync(0xffffffffu, which, off);
    if (!(tid & 31)) part[tid >> 5] = which;
    __syncthreads();
    which = part[0] | part[1] | part[2] | part[3];
    if (tid >= kTileRows || row >= j.rows) return;
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        if (!(which >> (g & 31) & 1)) continue;
        const size_t at = static_cast<size_t>(row) * groups + g;
        const uint8_t* blk = W + (at >> 2) * block_bytes(C);
        const float eff = group_scale(C, blk, at & 3) * q_unit(C);
#pragma unroll 1
        for (int e = first; e < first + cnt; ++e) {
            const float from = j.from_size[static_cast<size_t>(e) * groups + g];
            if (!(from < INFINITY)) continue;
            float sum = 0;
#pragma unroll 1
            for (int c = 0; c < 64; ++c) {
                const float v = j.x[static_cast<size_t>(e) * j.k + g * 64 + c];
                if (!(fabsf(v) >= from)) continue;
                uint32_t w0, w1;
                unpack8<C>(blk, (at & 3) * 8 + (c >> 3), tab, w0, w1);
                sum = fmaf(flipped(whole(C, c & 4 ? w1 : w0) ^ 0x80808080u, (c & 3) * 8) * eff, v, sum);
            }
            put(j, e, row, sum, true);
        }
    }
}

// 64 rows by up to 32 entries. Every warp has 16 rows. x: codes with their scales, or pairs of float16 (all upper parts, then
// all lower ones) with theirs.
template <int C, bool A8>
__device__ __forceinline__ void tile_of(const Job& j, const void* __restrict__ x, const float* __restrict__ xs, int e, int number, uint8_t* smem) {
    using T = Tile<C, A8>;
    using K = Kind<A8>;
    using Sum = typename K::Sum;
    const Matrix a = matrix(j, e);
    const int first = a.first + number * kTileTokens;
    const int cnt = min(kTileTokens, a.end - first);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTileRows;
    const int groups = j.k >> 6;
    // Rows that begin in the middle of a block have the first group of a step in either half: such matrices take steps of 128 columns.
    const int per_step = (j.k & 128) ? 2 : 4;
    const int steps = groups / per_step;
    constexpr int kBytes = block_bytes(C);

    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + T::kTable);
    float* s_xs = reinterpret_cast<float*>(smem + T::kScale);
    fill_table(C, s_tab, tid, 128);

    const auto group_of = [&](int r, int step) {  // counted through the matrix; rows past the end stand for the first
        return static_cast<size_t>(row0 + r < j.rows ? row0 + r : row0) * groups + step * per_step;
    };
    const auto block_at = [&](int r, int step) { return a.W + (group_of(r, step) >> 2) * kBytes; };
    const auto stage = [&](int step) {
        uint8_t* to = smem + (step & 1) * T::kStage;
        for (int i = tid; i < kTileRows * T::kWords; i += 128) {
            const int r = i / T::kWords, w = i - r * T::kWords;
            const uint64_t at = reinterpret_cast<uint64_t>(block_at(r, step));
            if (w * 4 < static_cast<int>(at & 3) + kBytes) cp_async4(to + i * 4, reinterpret_cast<const void*>((at & ~3ull) + 4u * w));
        }
        cp_async_commit();
    };
    const auto staged = [&](int r, int step) {
        return smem + (step & 1) * T::kStage + r * T::kWords * 4 + (reinterpret_cast<uint64_t>(block_at(r, step)) & 3);
    };

    // Of the activations a thread copies 16 bytes of a row of codes, or 16 of the upper and 16 of the lower parts of two rows.
    constexpr int kWide = A8 ? 4 : 8;  // threads to a row
    const int x_row = tid / kWide, x_byte = tid % kWide * 16;
    const size_t x_pitch = static_cast<size_t>(j.k) * (A8 ? 1 : 4);
    const uint8_t* xa = x_row < cnt ? static_cast<const uint8_t*>(x) + source(j, first + x_row) * x_pitch + x_byte : nullptr;
    const uint8_t* xb = !A8 && x_row + 16 < cnt ? static_cast<const uint8_t*>(x) + source(j, first + x_row + 16) * x_pitch + x_byte : nullptr;
    const float* scale = tid < cnt ? xs + source(j, first + tid) * groups : nullptr;
    uint4 a_high = make_uint4(0, 0, 0, 0), a_low = a_high, b_high = a_high, b_low = a_high;
    float x_scale = 0;
    const auto fetch = [&](int g) {
        const size_t at = static_cast<size_t>(g) * (A8 ? 64 : 256);
        if (xa) {
            a_high = *reinterpret_cast<const uint4*>(xa + at);
            if constexpr (!A8) {
                a_low = *reinterpret_cast<const uint4*>(xa + at + 128);
            }
        }
        if (xb) {
            b_high = *reinterpret_cast<const uint4*>(xb + at);
            b_low = *reinterpret_cast<const uint4*>(xb + at + 128);
        }
        if (scale) x_scale = scale[g];
    };
    uint8_t* to_x = smem + T::kX + x_row * K::kPitch + x_byte;
    const auto store = [&] {
        *reinterpret_cast<uint4*>(to_x) = a_high;
        if constexpr (!A8) {
            *reinterpret_cast<uint4*>(to_x + 16 * K::kPitch) = b_high;
            *reinterpret_cast<uint4*>(to_x + 32 * K::kPitch) = a_low;
            *reinterpret_cast<uint4*>(to_x + 48 * K::kPitch) = b_low;
        }
        if (tid < kTileTokens) s_xs[tid] = x_scale;
    };

    // A thread decodes 32 weights of a row. Of the results it has those of rows `ra` and ra + 8 for eight tokens.
    const int w_row = tid >> 1;
    uint8_t* to_w = smem + T::kW + w_row * K::kPitch + (tid & 1) * (K::kPitch - 16) / 2;
    const int ra = warp * 16 + (lane >> 2), rb = ra + 8, tq = 2 * (lane & 3);
    const uint8_t* mma_w = smem + T::kW + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * K::kPitch + (lane >> 4) * 16;
    const uint8_t* mma_x = smem + T::kX + ((lane >> 4) * 8 + (lane & 7)) * K::kPitch + ((lane >> 3) & 1) * 16;
    for (int begin = 0; begin < steps; begin += kRun / 64 / per_step) {
        const int end = min(steps, begin + kRun / 64 / per_step);
        float4 t0 = make_float4(0, 0, 0, 0), t1 = t0, t2 = t0, t3 = t0;
        stage(begin);
        fetch(begin * per_step);
        store();
#pragma unroll 1
        for (int step = begin; step < end; ++step) {
            if (step + 1 < end) {
                stage(step + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            const uint8_t *blk = staged(w_row, step), *blk_a = staged(ra, step), *blk_b = staged(rb, step);
            const int g_w = group_of(w_row, step) & 3, g_a = group_of(ra, step) & 3, g_b = group_of(rb, step) & 3;
#pragma unroll 1
            for (int i = 0; i < per_step; ++i) {
                const int g = step * per_step + i;
                if (g + 1 < end * per_step) fetch(g + 1);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t w0, w1;
                    unpack8<C>(blk, (g_w + i) * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                    w0 = whole(C, w0), w1 = whole(C, w1);
                    if constexpr (A8) {
                        reinterpret_cast<uint2*>(to_w)[c] = make_uint2(w0, w1);
                    } else {
                        w0 ^= 0x80808080u, w1 ^= 0x80808080u;
                        reinterpret_cast<uint4*>(to_w)[c] =
                            make_uint4(two_halves(w0, 0x5140), two_halves(w0, 0x5342), two_halves(w1, 0x5140), two_halves(w1, 0x5342));
                    }
                }
                __syncthreads();

                Sum c0{}, c1{}, c2{}, c3{};
#pragma unroll
                for (int part = 0; part < 64 / K::kColumnsOfMma; ++part) {
                    const Four w = ldsm_x4(mma_w + part * 32);
#pragma unroll
                    for (int low = 0; low < K::kParts; ++low) {
                        const uint8_t* at = mma_x + part * 32 + low * 32 * K::kPitch;
                        const Four u = ldsm_x4(at);
                        mma(c0, w, u.a, u.b);
                        mma(c1, w, u.c, u.d);
                        if (cnt > 16) {
                            const Four v = ldsm_x4(at + 16 * K::kPitch);
                            mma(c2, w, v.a, v.b);
                            mma(c3, w, v.c, v.d);
                        }
                    }
                }
                const float eff_a = group_scale(C, blk_a, g_a + i) * q_unit(C), eff_b = group_scale(C, blk_b, g_b + i) * q_unit(C);
                const auto add = [&](float4& t, const Sum& c, int token) {
                    const float s0 = s_xs[token + tq], s1 = s_xs[token + tq + 1];
                    t.x = fmaf(eff_a * s0, K::value(c.x), t.x);
                    t.y = fmaf(eff_a * s1, K::value(c.y), t.y);
                    t.z = fmaf(eff_b * s0, K::value(c.z), t.z);
                    t.w = fmaf(eff_b * s1, K::value(c.w), t.w);
                };
                add(t0, c0, 0);
                add(t1, c1, 8);
                if (cnt > 16) {
                    add(t2, c2, 16);
                    add(t3, c3, 24);
                }
                __syncthreads();
                if (g + 1 < end * per_step) store();
            }
        }

        constexpr int kPitch = kTileRows + 4;
        float* sums = reinterpret_cast<float*>(smem);
        __syncthreads();
        const auto keep = [&](const float4& t, int token) {
            sums[(token + tq) * kPitch + ra] = t.x;
            sums[(token + tq + 1) * kPitch + ra] = t.y;
            sums[(token + tq) * kPitch + rb] = t.z;
            sums[(token + tq + 1) * kPitch + rb] = t.w;
        };
        keep(t0, 0), keep(t1, 8), keep(t2, 16), keep(t3, 24);
        __syncthreads();
        for (int i = tid; i < cnt * kTileRows; i += 128) {
            const int t = i / kTileRows, r = i % kTileRows;
            if (row0 + r < j.rows) put(j, first + t, row0 + r, sums[t * kPitch + r], begin > 0);
        }
        __syncthreads();
    }
    if constexpr (!A8) {
        static_assert(T::kSums <= T::kTable, "the table is still there");
        if (j.from_size) add_large<C>(j, a.W, first, cnt, s_tab, reinterpret_cast<uint32_t*>(smem));
    }
}

// One matrix, or the experts of one format.
template <int C, bool A8>
__global__ void __launch_bounds__(128) k_tile(const Job j, const void* __restrict__ x, const float* __restrict__ xs) {
    extern __shared__ __align__(128) uint8_t smem[];
    int2 t = make_int2(0, blockIdx.y);
    if (j.tile) {
        if (t.y >= j.n_tiles[0]) return;
        t = j.tile[t.y];
        if (j.codes[2 * t.x] != C) return;
    }
    tile_of<C, A8>(j, x, xs, t.x, t.y, smem);
}
// Experts of several formats: tiles of all of them run side by side.
template <bool A8>
__global__ void __launch_bounds__(128) k_tile_any(const Job j, const void* __restrict__ x, const float* __restrict__ xs) {
    extern __shared__ __align__(128) uint8_t smem[];
    if (static_cast<int>(blockIdx.y) >= j.n_tiles[0]) return;
    const int2 t = j.tile[blockIdx.y];
    switch (j.codes[2 * t.x]) {
    case 0: tile_of<0, A8>(j, x, xs, t.x, t.y, smem); break;
    case 1: tile_of<1, A8>(j, x, xs, t.x, t.y, smem); break;
    case 2: tile_of<2, A8>(j, x, xs, t.x, t.y, smem); break;
    case 3: tile_of<3, A8>(j, x, xs, t.x, t.y, smem); break;
    case 4: tile_of<4, A8>(j, x, xs, t.x, t.y, smem); break;
    case 5: tile_of<5, A8>(j, x, xs, t.x, t.y, smem); break;
    case 6: tile_of<6, A8>(j, x, xs, t.x, t.y, smem); break;
    case 7: tile_of<7, A8>(j, x, xs, t.x, t.y, smem); break;
    default: tile_of<8, A8>(j, x, xs, t.x, t.y, smem); break;
    }
}

// ---- Activations ----

// One warp is 128 numbers, four to a lane, times the Hadamard matrix and 1 / sqrt(128). The order of the additions is that of SPEC.md.
__device__ __forceinline__ void hadamard(float4& v, int lane) {
    const float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    v = make_float4(a + c, b + d, a - c, b - d);
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = lane & mask;
        const float4 p = make_float4(__shfl_xor_sync(0xffffffffu, v.x, mask), __shfl_xor_sync(0xffffffffu, v.y, mask),
                                     __shfl_xor_sync(0xffffffffu, v.z, mask), __shfl_xor_sync(0xffffffffu, v.w, mask));
        v.x = upper ? p.x - v.x : v.x + p.x;
        v.y = upper ? p.y - v.y : v.y + p.y;
        v.z = upper ? p.z - v.z : v.z + p.z;
        v.w = upper ? p.w - v.w : v.w + p.w;
    }
    constexpr float kNorm = 0.08838834764831845f;
    v = make_float4(v.x * kNorm, v.y * kNorm, v.z * kNorm, v.w * kNorm);
}

// The few of 64 activations beside which the others would lose digits, for their float16 pairs hold those down to about 2^-15 of the largest. It
// shows where a huge activation meets only zeros. While more than half of those that are not 0 are smaller than that, the largest is taken
// out with what is close to it: 0 in `v`, and add_large multiplies them. Returns the smallest of them, from which on all were, or infinity.
// Only if no more than 8 of the 64 reach a 32nd of the largest: beside numbers that are nearly nothing the ordinary ones are no outliers.
// A warp has two times 64.
__device__ __forceinline__ float take_large(float4& v) {
    const auto of_half = [](float s, auto op) {
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) s = op(s, __shfl_xor_sync(0xffffffffu, s, off));
        return s;
    };
    const auto most = [](float a, float b) { return fmaxf(a, b); };
    const auto add = [](float a, float b) { return a + b; };
    float from = INFINITY, some = 0;
    for (bool first = true;; first = false) {
        const float top = of_half(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))), most), low = top * 0x1p-15f;
        const auto small = [&](float a) { return a != 0.0f && fabsf(a) < low ? 1.0f : 0.0f; };
        float less = small(v.x) + small(v.y) + small(v.z) + small(v.w);
        if (first && !__any_sync(0xffffffffu, less != 0.0f)) return from;
        if (first) some = of_half((v.x != 0.0f) + (v.y != 0.0f) + (v.z != 0.0f) + (v.w != 0.0f), add);
        less = of_half(less, add);
        const float near = top * 0x1p-5f;
        const float beside = of_half((fabsf(v.x) >= near) + (fabsf(v.y) >= near) + (fabsf(v.z) >= near) + (fabsf(v.w) >= near), add);
        const bool again = top <= 3.4e38f && 2 * less > some && beside <= 8;
        if (!__any_sync(0xffffffffu, again)) return from;
        if (again) {
            from = top * 0.125f;
            v.x = fabsf(v.x) >= from ? 0.0f : v.x, v.y = fabsf(v.y) >= from ? 0.0f : v.y;
            v.z = fabsf(v.z) >= from ? 0.0f : v.z, v.w = fabsf(v.w) >= from ? 0.0f : v.w;
        }
    }
}

// Writes the lane's four of the 128 numbers of block `block` in the form a product kernel reads. kA8: codes, a scale for 64. kSplit: for each 64
// their upper parts as float16 and then the lower ones, after a power of two that brings the largest to 1024 .. 2048.
template <Activations FORM>
__device__ __forceinline__ void write_x(float4 v, size_t block, int lane, void* to, float* scales) {
    const size_t at = block * 128 + lane * 4;
    if constexpr (FORM == kFloat) {
        *reinterpret_cast<float4*>(static_cast<float*>(to) + at) = v;
    } else {
        float top = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, off));
        if constexpr (FORM == kA8) {
            const float inverse = top > 0.0f ? 127.0f / top : 0.0f;
            *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(to) + at) =
                code8(v.x, inverse) | (code8(v.y, inverse) << 8) | (code8(v.z, inverse) << 16) | (code8(v.w, inverse) << 24);
            if (!(lane & 15)) scales[block * 2 + (lane >> 4)] = top * (1.0f / 127.0f);
        } else {
            const int e = min(max(static_cast<int>(__float_as_uint(top) >> 23) - 127, -100), 100);
            const float up = __uint_as_float(static_cast<uint32_t>(127 + 10 - e) << 23);
            const auto split = [](float a, float b, uint32_t* high, uint32_t* low) {
                const __half2 h = __float22half2_rn(make_float2(a, b));
                const float2 f = __half22float2(h);
                const __half2 l = __float22half2_rn(make_float2(a - f.x, b - f.y));
                *high = *reinterpret_cast<const uint32_t*>(&h), *low = *reinterpret_cast<const uint32_t*>(&l);
            };
            uint2 high, low;
            split(v.x * up, v.y * up, &high.x, &low.x);
            split(v.z * up, v.w * up, &high.y, &low.y);
            uint2* p = reinterpret_cast<uint2*>(static_cast<uint8_t*>(to) + (block * 2 + (lane >> 4)) * 256) + (lane & 15);
            p[0] = high, p[16] = low;
            if (!(lane & 15)) scales[block * 2 + (lane >> 4)] = __uint_as_float(static_cast<uint32_t>(127 + e - 10) << 23);
        }
    }
}

// x of a product or, if ROTATE, of the experts' first one. A warp has 128 numbers. from_size: of kSplit without ROTATE, see take_large. (The
// rotation spreads a huge activation over all 128, which are about as large then.)
template <Activations FORM, bool ROTATE>
__global__ void __launch_bounds__(128) k_activations(const float* __restrict__ x, size_t blocks, void* __restrict__ to, float* __restrict__ scales,
                                                          float* __restrict__ from_size) {
    const int lane = threadIdx.x & 31;
    const size_t block = static_cast<size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (block >= blocks) return;
    float4 v = reinterpret_cast<const float4*>(x)[block * 32 + lane];
    if (ROTATE) hadamard(v, lane);
    if constexpr (FORM == kSplit && !ROTATE) {
        const float from = take_large(v);
        if (!(lane & 15)) from_size[block * 2 + (lane >> 4)] = from;
    }
    write_x<FORM>(v, block, lane, to, scales);
}

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }

// Between the experts' two products: gu has gate and up of each entry.
template <Activations FORM>
__global__ void __launch_bounds__(128)
    k_between(const float* __restrict__ gu, const int32_t* __restrict__ expert, const uint16_t* __restrict__ s, int ffn, size_t blocks,
              void* __restrict__ to, float* __restrict__ scales) {
    const int lane = threadIdx.x & 31;
    const size_t block = static_cast<size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (block >= blocks) return;
    const int entry = block / (ffn >> 7), at = (block % (ffn >> 7)) * 128 + lane * 4;
    const float* row = gu + static_cast<size_t>(entry) * 2 * ffn + at;
    const float4 g = *reinterpret_cast<const float4*>(row), u = *reinterpret_cast<const float4*>(row + ffn);
    float4 v = make_float4(silu(g.x) * u.x, silu(g.y) * u.y, silu(g.z) * u.z, silu(g.w) * u.w);
    if (s) {
        const ushort4 d = *reinterpret_cast<const ushort4*>(s + static_cast<size_t>(expert[entry]) * ffn + at);
        v.x /= __half2float(__ushort_as_half(d.x));
        v.y /= __half2float(__ushort_as_half(d.y));
        v.z /= __half2float(__ushort_as_half(d.z));
        v.w /= __half2float(__ushort_as_half(d.w));
    }
    hadamard(v, lane);
    write_x<FORM>(v, block, lane, to, scales);
}

// y of a token: its experts' results times their weights.
__global__ void __launch_bounds__(128)
    k_combine(const float* __restrict__ parts, const float* __restrict__ weight, int k, int h, size_t quads, float* __restrict__ y) {
    const size_t q = static_cast<size_t>(blockIdx.x) * 128 + threadIdx.x;
    if (q >= quads) return;
    const size_t token = q / (h >> 2), at = q % (h >> 2);
    float4 sum = make_float4(0, 0, 0, 0);
    for (int i = 0; i < k; ++i) {
        const float w = weight[token * k + i];
        const float4 v = reinterpret_cast<const float4*>(parts)[(token * k + i) * (h >> 2) + at];
        sum.x = fmaf(w, v.x, sum.x), sum.y = fmaf(w, v.y, sum.y), sum.z = fmaf(w, v.z, sum.z), sum.w = fmaf(w, v.w, sum.w);
    }
    reinterpret_cast<float4*>(y)[q] = sum;
}

// ---- Which entries meet which expert ----

struct Grouping {
    int32_t *start, *group, *n_groups, *from, *to, *expert, *n_tiles;
    int2* tile;
};

// One block. Counts the places of each expert, sums the counts up, puts every place into its expert's range and, if `tiles`, lists the
// ranges in pieces of 32.
__global__ void __launch_bounds__(256)
    k_group(const int32_t* __restrict__ idx, int entries, int k, int n, bool tiles, const Grouping g) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x;
    int *count = reinterpret_cast<int*>(smem), *next = count + n, *sum = next + n, *spare = sum + n;
    // sum[i] becomes sum[0] + .. + sum[i]
    const auto scan = [&] {
        for (int d = 1; d < n; d *= 2) {
            for (int i = tid; i < n; i += 256) spare[i] = sum[i] + (i >= d ? sum[i - d] : 0);
            int* t = sum;
            sum = spare, spare = t;
            __syncthreads();
        }
    };
    for (int i = tid; i < n; i += 256) count[i] = 0;
    __syncthreads();
    for (int i = tid; i < entries; i += 256) atomicAdd(count + idx[i], 1);
    __syncthreads();
    for (int i = tid; i < n; i += 256) sum[i] = count[i];
    __syncthreads();
    scan();
    if (tid == 0) g.start[0] = 0;
    for (int i = tid; i < n; i += 256) g.start[i + 1] = sum[i], next[i] = sum[i] - count[i];
    __syncthreads();
    for (int i = tid; i < entries; i += 256) {
        const int e = idx[i], at = atomicAdd(next + e, 1);
        g.from[at] = i / k, g.to[at] = i, g.expert[at] = e;
    }
    __syncthreads();
    for (int i = tid; i < n; i += 256) sum[i] = count[i] > 0;
    __syncthreads();
    scan();
    for (int i = tid; i < n; i += 256)
        if (count[i]) g.group[sum[i] - 1] = i;
    if (tid == 0) g.n_groups[0] = sum[n - 1];
    if (!tiles) return;
    __syncthreads();
    for (int i = tid; i < n; i += 256) sum[i] = (count[i] + kTileTokens - 1) / kTileTokens;
    __syncthreads();
    scan();
    for (int i = tid; i < n; i += 256) {
        const int many = (count[i] + kTileTokens - 1) / kTileTokens;
        for (int t = 0; t < many; ++t) g.tile[sum[i] - many + t] = make_int2(i, t);
    }
    if (tid == 0) g.n_tiles[0] = sum[n - 1];
}

template <int... C>
struct Codes {};
using AllCodes = Codes<0, 1, 2, 3, 4, 5, 6, 7, 8>;

constexpr size_t larger(size_t a, size_t b) { return a > b ? a : b; }
template <bool A8, int... C>
constexpr size_t bytes_of_all(Codes<C...>) {
    size_t most = 0;
    ((most = larger(most, Tile<C, A8>::kBytes)), ...);
    return most;
}

template <class K>
cudaError_t allow(K kernel, size_t bytes) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
}
template <bool A8, int... C>
cudaError_t allow_tiles(Codes<C...> all) {
    cudaError_t e = allow(k_tile_any<A8>, bytes_of_all<A8>(all));
    ((e = e ? e : allow(k_tile<C, A8>, Tile<C, A8>::kBytes)), ...);
    return e;
}

// `count` tiles, or fewer: blocks without one, or with one of another format, return at once. `formats`: bit c is set if a matrix has format c.
// One launch for all formats or, if `apart`, one for each: their kernels need fewer registers than the common one.
template <bool A8, int... C>
void tiles(const Job& j, const void* x, const float* xs, uint32_t formats, bool apart, int count, cudaStream_t stream,
           Codes<C...> all) {
    const dim3 grid((j.rows + kTileRows - 1) / kTileRows, count);
    if ((formats & (formats - 1)) && !apart) return (void)(k_tile_any<A8><<<grid, 128, bytes_of_all<A8>(all), stream>>>(j, x, xs));
    ((formats >> C & 1 ? (void)(k_tile<C, A8><<<grid, 128, Tile<C, A8>::kBytes, stream>>>(j, x, xs)) : (void)0), ...);
}

template <bool ROTATE>
void activations(const float* x, size_t blocks, Activations form, void* to, float* scales, float* from_size, cudaStream_t stream) {
    const int grid = static_cast<int>((blocks + 3) / 4);
    if (form == kFloat) k_activations<kFloat, ROTATE><<<grid, 128, 0, stream>>>(x, blocks, to, scales, from_size);
    else if (form == kA8) k_activations<kA8, ROTATE><<<grid, 128, 0, stream>>>(x, blocks, to, scales, from_size);
    else k_activations<kSplit, ROTATE><<<grid, 128, 0, stream>>>(x, blocks, to, scales, from_size);
}

struct Scratch {
    uint8_t* base;
    size_t used = 0;
    template <class T>
    T* take(size_t count) {
        T* p = reinterpret_cast<T*>(base + used);
        used += (count * sizeof(T) + 255) & ~size_t(255);
        return p;
    }
};

struct ExpertsScratch {
    void* x;
    float *xs, *gu, *parts, *as;
    void* a;
    Grouping g;
    size_t bytes;
    ExpertsScratch(void* base, const Experts& e, int m, int k) {
        Scratch s{static_cast<uint8_t*>(base)};
        const size_t entries = static_cast<size_t>(m) * k, tiles = entries / kTileTokens + min(static_cast<size_t>(e.n), entries);
        x = s.take<float>(static_cast<size_t>(m) * e.h), xs = s.take<float>(static_cast<size_t>(m) * e.h / 64);
        gu = s.take<float>(entries * 2 * e.ffn);
        a = s.take<float>(entries * e.ffn), as = s.take<float>(entries * e.ffn / 64);
        parts = s.take<float>(entries * e.h);
        g.start = s.take<int32_t>(e.n + 1), g.group = s.take<int32_t>(e.n), g.n_groups = s.take<int32_t>(1);
        g.from = s.take<int32_t>(entries), g.to = s.take<int32_t>(entries), g.expert = s.take<int32_t>(entries);
        g.tile = s.take<int2>(tiles), g.n_tiles = s.take<int32_t>(1);
        bytes = s.used;
    }
};

}  // namespace

cudaError_t prepare() {
    cudaError_t e = allow_tiles<false>(AllCodes());
    e = e ? e : allow_tiles<true>(AllCodes());
    return e ? e : allow(k_group, kMaxExperts * 16);
}

size_t mul_scratch_bytes(int k, int m) {
    Scratch s{nullptr};
    s.take<float>(static_cast<size_t>(m) * k), s.take<float>(static_cast<size_t>(m) * k / 64), s.take<float>(static_cast<size_t>(m) * k / 64);
    return s.used;
}

cudaError_t mul(int code, const uint8_t* W, int n, int k, const float* x, int m, float* y, bool a8, void* scratch, cudaStream_t stream) {
    Job j{};
    j.W = W, j.code = code, j.entries = m, j.rows = n, j.k = k, j.y = y;
    if (m >= (a8 ? kTilesFromA8 : kTilesFrom)) {
        Scratch s{static_cast<uint8_t*>(scratch)};
        float* to = s.take<float>(static_cast<size_t>(m) * k);
        float* scales = s.take<float>(static_cast<size_t>(m) * k / 64);
        float* from_size = s.take<float>(static_cast<size_t>(m) * k / 64);
        activations<false>(x, static_cast<size_t>(m) * k / 128, a8 ? kA8 : kSplit, to, scales, from_size, stream);
        if (!a8) j.x = x, j.from_size = from_size;
        const int count = (m + kTileTokens - 1) / kTileTokens;
        if (a8) tiles<true>(j, to, scales, 1u << code, false, count, stream, AllCodes());
        else tiles<false>(j, to, scales, 1u << code, false, count, stream, AllCodes());
    } else if (a8) {
        k_few_a8<true><<<(n + 7) / 8, 128, 0, stream>>>(j, x, nullptr);
    } else {
        k_few<<<(n + 3) / 4, 128, 0, stream>>>(j, x);
    }
    return cudaGetLastError();
}

size_t experts_scratch_bytes(const Experts& e, int m, int k) { return ExpertsScratch(nullptr, e, m, k).bytes; }

cudaError_t experts(const Experts& e, const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, bool a8, void* scratch,
                    cudaStream_t stream) {
    const ExpertsScratch s(scratch, e, m, k);
    const int entries = m * k, groups = min(e.n, entries);
    // Tiles of several formats take longer to become worth it in float32: until an expert has more than two places on average.
    const bool one_format = !(e.formats[0] & (e.formats[0] - 1)) && !(e.formats[1] & (e.formats[1] - 1));
    const bool tiled = a8 ? entries >= kPlacesFromA8 : entries >= kPlacesFrom && (one_format || entries > 2 * e.n);
    const bool grouped = tiled || (m > 1 && 3 * entries > e.n);  // otherwise few entries would share an expert
    const Activations form = a8 ? kA8 : tiled ? kSplit : kFloat;
    if (grouped) k_group<<<1, 256, static_cast<size_t>(e.n) * 16, stream>>>(idx, entries, k, e.n, tiled, s.g);
    activations<true>(x, static_cast<size_t>(m) * e.h / 128, form, s.x, s.xs, nullptr, stream);

    Job j{};
    j.W = e.W, j.entries = entries;
    if (grouped) j.tile = s.g.tile, j.n_tiles = s.g.n_tiles, j.start = s.g.start, j.group = s.g.group, j.n_groups = s.g.n_groups;
    else j.of = idx;
    const int32_t* expert = grouped ? s.g.expert : idx;
    const int matrices = grouped ? groups : entries;
    const auto product = [&](int side, const void* from, const float* scales) {
        j.at = e.at + side, j.codes = e.codes + side;
        if (tiled) {
            const int count = entries / kTileTokens + groups;
            if (a8) tiles<true>(j, from, scales, e.formats[side], false, count, stream, AllCodes());
            else tiles<false>(j, from, scales, e.formats[side], entries >= kApartFrom * e.n, count, stream, AllCodes());
        } else if (a8) {
            k_few_a8<false><<<dim3((j.rows + 7) / 8, matrices), 128, 0, stream>>>(j, from, scales);
        } else {
            k_few<<<dim3((j.rows + 3) / 4, matrices), 128, 0, stream>>>(j, static_cast<const float*>(from));
        }
    };
    j.rows = 2 * e.ffn, j.k = e.h, j.from = grouped ? s.g.from : nullptr, j.per = k, j.to = nullptr, j.y = s.gu;
    product(0, s.x, s.xs);

    const size_t blocks = static_cast<size_t>(entries) * e.ffn / 128;
    const int grid = static_cast<int>((blocks + 3) / 4);
    if (form == kFloat) k_between<kFloat><<<grid, 128, 0, stream>>>(s.gu, expert, e.s, e.ffn, blocks, s.a, s.as);
    else if (form == kA8) k_between<kA8><<<grid, 128, 0, stream>>>(s.gu, expert, e.s, e.ffn, blocks, s.a, s.as);
    else k_between<kSplit><<<grid, 128, 0, stream>>>(s.gu, expert, e.s, e.ffn, blocks, s.a, s.as);

    j.rows = e.h, j.k = e.ffn, j.from = nullptr, j.per = 0, j.to = grouped ? s.g.to : nullptr, j.y = s.parts;
    product(1, s.a, s.as);
    const size_t quads = static_cast<size_t>(m) * e.h / 4;
    k_combine<<<static_cast<int>((quads + 127) / 128), 128, 0, stream>>>(s.parts, weight, k, e.h, quads, y);
    return cudaGetLastError();
}

}  // namespace strata_sk
