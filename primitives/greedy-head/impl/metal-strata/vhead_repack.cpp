// vhead_repack.cpp - the 4-bit copy of the matrix for vhead_bitplane.metal, made on the processor.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67: the order of the copy and the threads are vhead_init's
// (engine/metal/src/engine/window.cpp), which made a copy of 8-bit codes; the 4-bit codes and their residual norms are those of
// repack_*_tiled_kernel (engine/src/kernels/cuda/vhead_bitplane.cu). scale_min follows ggml (MIT, notice in LICENSE).
#include "vhead_bitplane_metal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace {

enum { Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14 };

using half = __fp16;  // Arm's float16; converting to it rounds to nearest, ties to even

float half_at(const uint8_t* p) {
    half h;
    std::memcpy(&h, p, 2);
    return h;
}
uint16_t bits(half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
// Scales beyond float16 are cut to its range; what that leaves out is counted in the residual norm like any other error.
half to_half(double v) { return half(float(std::max(-65504.0, std::min(65504.0, v)))); }

uint16_t round_up(double v) {
    if (!(v > 0)) return 0;
    if (v >= 65504) return 0x7C00;
    const half h = half(float(v));
    const uint16_t u = bits(h);
    return double(h) < v && u < 0x7BFF ? uint16_t(u + 1) : u;
}

// Scale and minimum of a sub-block of Q4_K or Q5_K, 6 bits each (as ggml's get_scale_min_k4).
void scale_min(int sub, const uint8_t* h, int& scale, int& minimum) {
    if (sub < 4) {
        scale = h[sub] & 63;
        minimum = h[sub + 4] & 63;
    } else {
        scale = (h[sub + 4] & 15) | (h[sub - 4] >> 6) << 4;
        minimum = h[sub + 4] >> 4 | (h[sub] >> 6) << 4;
    }
}

struct Piece {  // 32 columns of a row in the copy
    int8_t code[32];
    half scale, offset;
    double left_out;  // sum of squares of what the copy leaves out
};

Piece repack(int type, const uint8_t* row, uint32_t b) {
    Piece p = {};
    if (type == Q8_0) {
        const uint8_t* blk = row + size_t(b) * 34;
        const float d = half_at(blk);
        std::memcpy(&p.scale, blk, 2);
        int sq = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = int8_t(blk[2 + j]), low = (q & 15) - 8;  // q = 16 * code + 8 + low
            p.code[j] = int8_t(q >> 4);
            sq += low * low;
        }
        p.left_out = double(d) * d * sq;
    } else if (type == Q6_K) {
        const uint8_t* blk = row + size_t(b >> 3) * 210;
        const int part = (b >> 2) & 1, quarter = b & 3;
        const uint8_t *lo = blk + 64 * part + 32 * (quarter & 1), *hi = blk + 128 + 32 * part;
        const float d = half_at(blk + 208);
        double w[32], least = 0, most = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = ((lo[j] >> 4 * (quarter >> 1)) & 15) | ((hi[j] >> 2 * quarter) & 3) << 4;
            w[j] = double(d) * int8_t(blk[192 + 2 * (b & 7) + (j >> 4)]) * (q - 32);
            least = std::min(least, w[j]);
            most = std::max(most, w[j]);
        }
        p.scale = to_half(std::max(-least / 8, most / 7));
        const double s = p.scale;
        for (int j = 0; j < 32; ++j) {
            p.code[j] = int8_t(s > 0 ? std::max(-8.0, std::min(7.0, std::nearbyint(w[j] / s))) : 0);
            const double e = w[j] - s * p.code[j];
            p.left_out += e * e;
        }
    } else {
        const bool five = type == Q5_K;
        const uint8_t* blk = row + size_t(b >> 3) * (five ? 176 : 144);
        const int sub = b & 7;
        int sc, mn;
        scale_min(sub, blk + 4, sc, mn);
        const double d = double(half_at(blk)) * sc, m = double(half_at(blk + 2)) * mn;
        const double scale = five ? 2 * d : d, offset = (five ? 16.5 : 8.0) * d - m;
        p.scale = to_half(scale);
        p.offset = to_half(offset);
        const uint8_t* q4 = blk + (five ? 48 : 16) + 32 * (sub >> 1);
        for (int j = 0; j < 32; ++j) {
            const int q = (q4[j] >> 4 * (sub & 1)) & 15, bit = five ? (blk[16 + j] >> sub) & 1 : 0;
            // Q5_K: d * (q + 16 * bit) = scale * code + 16.5 * d + d * (+-0.5)
            const int v = q + 16 * bit - 16;
            p.code[j] = int8_t(five ? v >> 1 : q - 8);
            const double e = (scale - double(p.scale)) * p.code[j] + (offset - double(p.offset)) + (five ? (v & 1 ? 0.5 : -0.5) * d : 0);
            p.left_out += e * e;
        }
    }
    return p;
}

}  // namespace

uint vhead_row_bytes(int type, uint n_in) {
    const uint block = type == Q8_0 ? 8 * 34 : type == Q4_K ? 144 : type == Q5_K ? 176 : type == Q6_K ? 210 : 0;
    return n_in % 256 ? 0 : n_in / 256 * block;
}

VheadArgs vhead_args(int type, uint n_in, uint n_out, uint m) {
    const uint tiles = (n_out + VHEAD_ROWS - 1) / VHEAD_ROWS;
    return {n_in, n_out, m, tiles, vhead_row_bytes(type, n_in), std::min(640u, (tiles + 3) / 4)};
}

size_t vhead_buffer_bytes(int index, int type, const VheadArgs& a) {
    const size_t nb = a.n_in / 32, scales = a.n_tiles * nb * VHEAD_ROWS, m = a.m;
    switch (index) {
        case VHEAD_ARGS: return sizeof(VheadArgs);
        case VHEAD_W: return size_t(a.n_out) * a.row_bytes;
        case VHEAD_XQ: return m * a.n_in;
        case VHEAD_XD: return m * nb * 2;
        case VHEAD_ROW: case VHEAD_LO: return m * 4;
        case VHEAD_CODES: return scales * 16;
        case VHEAD_SCALE: return scales * 2;
        case VHEAD_OFFSET: return type == Q4_K || type == Q5_K ? scales * 2 : 4;
        case VHEAD_RHO: return size_t(a.n_out) * VHEAD_GROUPS * 2;
        case VHEAD_ROW_HI: return m * a.n_out * 4;
        case VHEAD_XH: return m * a.n_in * 2;
        case VHEAD_XS: return m * nb * 8;
        case VHEAD_XNORM: return m * VHEAD_GROUPS * 4;
        case VHEAD_TILE_HI: case VHEAD_TILE_LO: case VHEAD_TILE_VAL: case VHEAD_TILE_ROW: return m * a.n_tiles * 4;
        case VHEAD_S2_VAL: case VHEAD_S2_ROW: return m * (a.s2_tgs + 1) * 4;
    }
    return 0;
}

void vhead_repack(int type, const uint8_t* w, const VheadArgs& a, uint8_t* codes, uint16_t* scale, uint16_t* offset, uint16_t* rho) {
    const uint nb = a.n_in / 32, per = nb / VHEAD_GROUPS;
    const bool offsets = type == Q4_K || type == Q5_K;
    std::atomic<uint> next{0};
    const auto work = [&] {
        for (uint first; (first = next.fetch_add(64)) < a.n_tiles;)
            for (uint tile = first; tile < std::min(first + 64, a.n_tiles); ++tile) {
                double left_out[VHEAD_ROWS][VHEAD_GROUPS] = {};
                for (uint b = 0; b < nb; ++b)
                    for (uint i = 0; i < VHEAD_ROWS; ++i) {
                        const size_t row = size_t(tile) * VHEAD_ROWS + i, at = (size_t(tile) * nb + b) * VHEAD_ROWS + i;
                        const Piece p = row < a.n_out ? repack(type, w + row * a.row_bytes, b) : Piece{};
                        left_out[i][b / per] += p.left_out;
                        scale[at] = bits(p.scale);
                        if (offsets) offset[at] = bits(p.offset);
                        for (int j = 0; j < 16; ++j) codes[at * 16 + j] = uint8_t((p.code[2 * j] & 15) | (p.code[2 * j + 1] & 15) << 4);
                    }
                for (uint i = 0; i < VHEAD_ROWS; ++i)
                    if (size_t(tile) * VHEAD_ROWS + i < a.n_out)
                        for (int g = 0; g < VHEAD_GROUPS; ++g)
                            rho[(size_t(tile) * VHEAD_ROWS + i) * VHEAD_GROUPS + g] = round_up(std::sqrt(left_out[i][g]) * 1.005);
            }
    };
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < std::max(1u, std::thread::hardware_concurrency()); ++i) threads.emplace_back(work);
    work();
    for (auto& t : threads) t.join();
}
