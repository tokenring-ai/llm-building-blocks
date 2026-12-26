// vhead_bitplane.metal - lossless 2-stage Cauchy-Schwarz bit-plane LM head for Metal. See vhead_bitplane_metal.h.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
//   - The copy: each 32 columns of a row as codes of -8 to 7 with a float16 scale (Q4_K and Q5_K: and an offset). For each eighth
//     of the columns the L2 norm of what the copy leaves out is kept, rounded up.
//   - Stage 1 multiplies the whole copy by all tokens: a few with float32 dot products, more with the tensor operations of the
//     M5. By Cauchy-Schwarz a row's exact product differs from this one by at most the sum over the eighths of (norm left out) *
//     (norm of the token). It writes the upper bound of each row and of each tile of 32 rows, the tile's best lower bound, and
//     its row with the largest approximate product.
//   - The seed: the exact product of the best of those rows is a better lower bound.
//   - Stage 2 computes the exact products of the rows whose upper bound reaches it. The lowest row of equal ones wins.
// Codes are whole numbers, so the products of 32 columns are exact in float32 and in int32.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "vhead_bitplane_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

enum { Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14 };

static inline bool vh_better(float va, uint ra, float vb, uint rb) { return va > vb || (va == vb && ra < rb); }

// Stage 0: an eighth of a token's columns. VHEAD_XH gets the codes as half, VHEAD_XS gets the scale and the sum of the codes of each 32 columns.
kernel void vhead_prep(constant VheadArgs& a [[buffer(VHEAD_ARGS)]],
                       device const packed_char4* xq [[buffer(VHEAD_XQ)]],
                       device const half* xd [[buffer(VHEAD_XD)]],
                       device half4* xh [[buffer(VHEAD_XH)]],
                       device float2* xs [[buffer(VHEAD_XS)]],
                       device float* xnorm [[buffer(VHEAD_XNORM)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint nb = a.n_in / 32, per = nb / VHEAD_GROUPS;
    float sq = 0.0f;
    for (uint i = lane; i < per; i += 32) {
        const uint b = tg.y * nb + tg.x * per + i;
        const float d = xd[b];
        int s = 0, q2 = 0;
        for (uint j = 0; j < 8; ++j) {
            const int4 v = int4(char4(xq[b * 8 + j]));
            xh[b * 8 + j] = half4(v);
            s += v.x + v.y + v.z + v.w;
            q2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        xs[b] = float2(d, float(s));
        sq += d * d * float(q2);
    }
    xnorm[tg.y * VHEAD_GROUPS + tg.x] = sqrt(simd_sum(sq));
}

// 32 columns in the copy, times a token: `c` is the sum of the products of the codes, a whole number.
template <int TYPE>
static inline float add_copy(float scale, float offset, float2 xs, float c, float sum) {
    if (TYPE == Q8_0) return fma(scale * xs.x, 16.0f * c + 8.0f * xs.y, sum);
    if (TYPE == Q6_K) return fma(scale * xs.x, c, sum);
    return fma(scale * xs.x, c, fma(offset * xs.x, xs.y, sum));
}

// The end of stage 1: a tile's approximate products with 16 tokens become bounds.
static inline void bounds(constant VheadArgs& a, threadgroup const float (&ap)[16][VHEAD_ROWS], device const half4* rho, device const float* xnorm,
                          device float* row_hi, device float* tile_hi, device float* tile_lo, device float* tile_val, device uint* tile_row,
                          uint tile, uint t0, uint nt, ushort lane) {
    // A lane has a row, and passes over the tokens
    const uint row = tile * VHEAD_ROWS + lane;
    const bool there = row < a.n_out;
    const half4 r0 = there ? rho[ulong(row) * 2] : half4(0.0h), r1 = there ? rho[ulong(row) * 2 + 1] : half4(0.0h);
    for (uint t = 0; t < 16; ++t) {
        if (t >= nt) break;
        device const float4* xn = (device const float4*)(xnorm + (t0 + t) * VHEAD_GROUPS);
        float hi = -1e38f, lo = -1e30f, v = -INFINITY;
        if (there) {
            v = ap[t][lane];
            float rad = dot(float4(r0), xn[0]) + dot(float4(r1), xn[1]);
            rad += 1e-3f * fabs(v) + 1e-4f;     // for the rounding of the sums
            if (!(rad <= 1e30f)) rad = 1e30f;  // an infinite norm, also times zero: the row stays
            hi = v + rad;
            lo = v - rad;
            row_hi[ulong(row) * a.m + t0 + t] = hi;
        }
        hi = simd_max(hi);
        lo = simd_max(lo);
        const float best = simd_max(v);
        const uint first = simd_min(v == best ? row : 0xFFFFFFFFu);
        if (lane == 0) {
            const ulong at = ulong(tile) * a.m + t0 + t;
            tile_hi[at] = hi;
            tile_lo[at] = lo;
            tile_val[at] = best;
            tile_row[at] = first;
        }
    }
}

// Stage 1 for a few tokens: a lane has a row of the tile.
template <int TYPE>
kernel void vhead_few(constant VheadArgs& a [[buffer(VHEAD_ARGS)]],
                      device const half4* xh [[buffer(VHEAD_XH)]],
                      device const uint4* codes [[buffer(VHEAD_CODES)]],
                      device const half* scale [[buffer(VHEAD_SCALE)]],
                      device const half* offset [[buffer(VHEAD_OFFSET)]],
                      device const half4* rho [[buffer(VHEAD_RHO)]],
                      device const float2* xs [[buffer(VHEAD_XS)]],
                      device const float* xnorm [[buffer(VHEAD_XNORM)]],
                      device float* row_hi [[buffer(VHEAD_ROW_HI)]],
                      device float* tile_hi [[buffer(VHEAD_TILE_HI)]],
                      device float* tile_lo [[buffer(VHEAD_TILE_LO)]],
                      device float* tile_val [[buffer(VHEAD_TILE_VAL)]],
                      device uint* tile_row [[buffer(VHEAD_TILE_ROW)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint nb = a.n_in / 32, tile = tg.x;
    const ulong base = ulong(tile) * nb;
    threadgroup float ap[16][VHEAD_ROWS];
    float sum[VHEAD_FEW];
    for (int t = 0; t < VHEAD_FEW; ++t) sum[t] = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        const ulong at = (base + b) * 32 + lane;
        const uint4 w = codes[at] ^ 0x88888888u;  // the codes plus 8
        const float d = scale[at], o = TYPE == Q4_K || TYPE == Q5_K ? float(offset[at]) : 0.0f;
        for (uint t = 0; t < VHEAD_FEW; ++t) {
            if (t >= a.m) break;
            device const half4* x = xh + (ulong(t) * nb + b) * 8;
            float c = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float4 even = float4(as_type<uchar4>(w[i] & 0x0F0F0F0Fu)), odd = float4(as_type<uchar4>((w[i] >> 4) & 0x0F0F0F0Fu));
                const float4 u = float4(x[2 * i]), v = float4(x[2 * i + 1]);
                c += dot(even, float4(u.xz, v.xz)) + dot(odd, float4(u.yw, v.yw));
            }
            const float2 s = xs[ulong(t) * nb + b];
            sum[t] = add_copy<TYPE>(d, o, s, c - 8.0f * s.y, sum[t]);
        }
    }
    for (int t = 0; t < VHEAD_FEW; ++t) ap[t][lane] = sum[t];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bounds(a, ap, rho, xnorm, row_hi, tile_hi, tile_lo, tile_val, tile_row, tile, 0, a.m, lane);
}

// Stage 1 for up to 16 tokens at a time, on the tensor operations: int8 by int4, 32 columns a product.
template <int TYPE>
kernel void vhead_many(constant VheadArgs& a [[buffer(VHEAD_ARGS)]],
                       device int8_t* xq [[buffer(VHEAD_XQ)]],
                       device uchar* codes [[buffer(VHEAD_CODES)]],
                       device const half* scale [[buffer(VHEAD_SCALE)]],
                       device const half* offset [[buffer(VHEAD_OFFSET)]],
                       device const half4* rho [[buffer(VHEAD_RHO)]],
                       device const float2* xs [[buffer(VHEAD_XS)]],
                       device const float* xnorm [[buffer(VHEAD_XNORM)]],
                       device float* row_hi [[buffer(VHEAD_ROW_HI)]],
                       device float* tile_hi [[buffer(VHEAD_TILE_HI)]],
                       device float* tile_lo [[buffer(VHEAD_TILE_LO)]],
                       device float* tile_val [[buffer(VHEAD_TILE_VAL)]],
                       device uint* tile_row [[buffer(VHEAD_TILE_ROW)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int T = 16, R = VHEAD_ROWS, MINE = T * R / 32;
    const uint nb = a.n_in / 32, tile = tg.x, t0 = tg.y * T, nt = min(uint(T), a.m - t0);
    const ulong base = ulong(tile) * nb;
    constexpr auto shape = matmul2d_descriptor(T, R, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<device int4b_format, dextents<int, 2>, tensor_inline> Right;
    auto dots = product.template get_destination_cooperative_tensor<Left, Right, int>();
    float sum[MINE];
    for (int i = 0; i < MINE; ++i) sum[i] = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        Left left(xq + ulong(t0) * a.n_in + b * 32, dextents<int, 2>(32, int(nt)), array<int, 2>({1, int(a.n_in)}));
        Right right(codes + (base + b) * 32 * 16, dextents<int, 2>(32, R));
        product.run(left, right, dots);
        const ulong at = (base + b) * 32;
        for (ushort i = 0; i < MINE; ++i) {
            const auto place = dots.get_multidimensional_index(i);
            const uint t = min(uint(place[1]), nt - 1);
            const float o = TYPE == Q4_K || TYPE == Q5_K ? float(offset[at + place[0]]) : 0.0f;
            sum[i] = add_copy<TYPE>(scale[at + place[0]], o, xs[ulong(t0 + t) * nb + b], float(dots[i]), sum[i]);
        }
    }
    threadgroup float ap[16][VHEAD_ROWS];
    for (ushort i = 0; i < MINE; ++i) {
        const auto place = dots.get_multidimensional_index(i);
        ap[place[1]][place[0]] = sum[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bounds(a, ap, rho, xnorm, row_hi, tile_hi, tile_lo, tile_val, tile_row, tile, t0, nt, lane);
}

// ---- Exact products ----

// 32 columns of a row: their codes, and what turns sums of products into the row's value.
struct Piece {
    half4 w[8];
    float scale[2];  // Q6_K has one for each 16 columns, the others twice the same
    float minus;     // Q4_K, Q5_K: times the sum of the columns
};

static inline ushort u16_at(device const uchar* p) { return *(device const ushort*)p; }
static inline float half_at(device const uchar* p) { return float(as_type<half>(u16_at(p))); }
static inline uint2 words_at(device const uchar* p, int i) { return as_type<uint2>(ushort4(((device const packed_ushort4*)p)[i])); }

template <int TYPE>
static inline Piece read_piece(device const uchar* row, uint b) {
    Piece p;
    uint2 w[4];
    p.minus = 0.0f;
    if (TYPE == Q8_0) {
        device const uchar* blk = row + b * 34;
        p.scale[0] = p.scale[1] = half_at(blk);
        for (int j = 0; j < 4; ++j) w[j] = words_at(blk + 2, j);
    } else if (TYPE == Q6_K) {
        device const uchar* blk = row + (b >> 3) * 210;
        const uint part = (b >> 2) & 1, quarter = b & 3;  // of 128 and of 32 columns
        const char2 sc = as_type<char2>(u16_at(blk + 192 + 2 * (b & 7)));
        const float d = half_at(blk + 208);
        p.scale[0] = d * float(sc.x);
        p.scale[1] = d * float(sc.y);
        for (int j = 0; j < 4; ++j) {
            const uint2 lo = words_at(blk + 64 * part + 32 * (quarter & 1), j) >> (4 * (quarter >> 1));
            const uint2 hi = words_at(blk + 128 + 32 * part, j) >> (2 * quarter);
            w[j] = (((lo & 0x0F0F0F0Fu) | (hi & 0x03030303u) << 4) + 0x60606060u) ^ 0x80808080u;  // q - 32 in every byte
        }
    } else {
        device const uchar* blk = row + (b >> 3) * (TYPE == Q5_K ? 176 : 144);
        const uint sub = b & 7;
        // Scale and minimum of the sub-block, 6 bits each (as ggml's get_scale_min_k4)
        device const uchar* h = blk + 4;
        const uint sc = sub < 4 ? h[sub] & 63 : (h[sub + 4] & 15) | (h[sub - 4] >> 6) << 4;
        const uint mn = sub < 4 ? h[sub + 4] & 63 : h[sub + 4] >> 4 | (h[sub] >> 6) << 4;
        p.scale[0] = p.scale[1] = half_at(blk) * float(sc);
        p.minus = half_at(blk + 2) * float(mn);
        for (int j = 0; j < 4; ++j) {
            w[j] = (words_at(blk + (TYPE == Q5_K ? 48 : 16) + 32 * (sub >> 1), j) >> (4 * (sub & 1))) & 0x0F0F0F0Fu;
            if (TYPE == Q5_K) w[j] |= ((words_at(blk + 16, j) >> sub) & 0x01010101u) << 4;
        }
    }
    for (int j = 0; j < 4; ++j) {
        p.w[2 * j] = half4(as_type<char4>(w[j].x));
        p.w[2 * j + 1] = half4(as_type<char4>(w[j].y));
    }
    return p;
}

// sum + (these 32 columns of the row) * (the token's). The sums of products are whole numbers below 2^24.
template <int TYPE>
static inline float add_piece(thread const Piece& p, device const half4* x, float2 xs, float sum) {
    float dot0 = 0.0f, dot1 = 0.0f;
    for (int j = 0; j < 4; ++j) {
        dot0 += dot(float4(p.w[j]), float4(x[j]));
        dot1 += dot(float4(p.w[4 + j]), float4(x[4 + j]));
    }
    if (TYPE == Q6_K) return fma(xs.x, fma(p.scale[0], dot0, p.scale[1] * dot1), sum);
    sum = fma(p.scale[0] * xs.x, dot0 + dot1, sum);
    return TYPE == Q8_0 ? sum : fma(-p.minus * xs.x, xs.y, sum);
}

// The best row of stage 1, its exact product, and with it the lower bound. The row is the last entry of the token in VHEAD_S2_*.
template <int TYPE>
kernel void vhead_seed(constant VheadArgs& a [[buffer(VHEAD_ARGS)]],
                       device const uchar* W [[buffer(VHEAD_W)]],
                       device const half4* xh [[buffer(VHEAD_XH)]],
                       device const float2* xs [[buffer(VHEAD_XS)]],
                       device const float* tile_lo [[buffer(VHEAD_TILE_LO)]],
                       device const float* tile_val [[buffer(VHEAD_TILE_VAL)]],
                       device const uint* tile_row [[buffer(VHEAD_TILE_ROW)]],
                       device float* lower [[buffer(VHEAD_LO)]],
                       device float* s2_val [[buffer(VHEAD_S2_VAL)]],
                       device uint* s2_row [[buffer(VHEAD_S2_ROW)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x, nb = a.n_in / 32;
    threadgroup float red_lo[8], red_val[8];
    threadgroup uint red_row[8];
    float lo = -1e30f, val = -INFINITY;
    uint row = 0xFFFFFFFFu;
    for (uint tile = tid; tile < a.n_tiles; tile += 256) {
        const ulong at = ulong(tile) * a.m + t;
        lo = max(lo, tile_lo[at]);
        if (vh_better(tile_val[at], tile_row[at], val, row)) { val = tile_val[at]; row = tile_row[at]; }
    }
    lo = simd_max(lo);
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(val, o);
        const uint orow = simd_shuffle_xor(row, o);
        if (vh_better(ov, orow, val, row)) { val = ov; row = orow; }
    }
    if (lane == 0) { red_lo[sg] = lo; red_val[sg] = val; red_row[sg] = row; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    lo = red_lo[0], val = red_val[0], row = red_row[0];
    for (int i = 1; i < 8; ++i) {
        lo = max(lo, red_lo[i]);
        if (vh_better(red_val[i], red_row[i], val, row)) { val = red_val[i]; row = red_row[i]; }
    }
    row = min(row, a.n_out - 1);
    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        const Piece p = read_piece<TYPE>(W + ulong(row) * a.row_bytes, b);
        sum = add_piece<TYPE>(p, xh + (ulong(t) * nb + b) * 8, xs[ulong(t) * nb + b], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        lower[t] = max(lo, sum);
        s2_val[ulong(t) * (a.s2_tgs + 1) + a.s2_tgs] = sum;
        s2_row[ulong(t) * (a.s2_tgs + 1) + a.s2_tgs] = row;
    }
}

// Stage 2. A simdgroup takes every (4 * s2_tgs)-th tile, with all of its 16 tokens that need it: a row is unpacked once.
template <int TYPE>
kernel void vhead_stage2(constant VheadArgs& a [[buffer(VHEAD_ARGS)]],
                         device const uchar* W [[buffer(VHEAD_W)]],
                         device const half4* xh [[buffer(VHEAD_XH)]],
                         device const float2* xs [[buffer(VHEAD_XS)]],
                         device const float* row_hi [[buffer(VHEAD_ROW_HI)]],
                         device const float* tile_hi [[buffer(VHEAD_TILE_HI)]],
                         device const float* lower [[buffer(VHEAD_LO)]],
                         device float* s2_val [[buffer(VHEAD_S2_VAL)]],
                         device uint* s2_row [[buffer(VHEAD_S2_ROW)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint t_base = tg.y * 16, nt = min(16u, a.m - t_base), nb = a.n_in / 32;
    threadgroup float best_val[4][16];
    threadgroup uint best_row[4][16];
    // Lane t looks after token t.
    const bool token = lane < nt;
    const float low = token ? lower[t_base + lane] : 0.0f;
    float bv = -INFINITY;
    uint br = 0xFFFFFFFFu;
    for (uint tile = tg.x * 4 + sg; tile < a.n_tiles; tile += a.s2_tgs * 4) {
        // !(<): a bound that is not a number keeps the row
        if (!simd_any(token && !(tile_hi[ulong(tile) * a.m + t_base + lane] < low))) continue;
        const uint end = min(tile * VHEAD_ROWS + VHEAD_ROWS, a.n_out);
        for (uint row = tile * VHEAD_ROWS; row < end; ++row) {
            const bool mine = token && !(row_hi[ulong(row) * a.m + t_base + lane] < low);
            const uint wanted = uint(ulong(simd_vote::vote_t(simd_ballot(mine))));
            if (wanted == 0) continue;
            float sum[16];
            for (int t = 0; t < 16; ++t) sum[t] = 0.0f;
            for (uint b = lane; b < nb; b += 32) {
                const Piece p = read_piece<TYPE>(W + ulong(row) * a.row_bytes, b);
                for (uint left = wanted; left; left &= left - 1) {
                    const uint t = ctz(left);
                    const ulong at = ulong(t_base + t) * nb + b;
                    sum[t & 15] = add_piece<TYPE>(p, xh + at * 8, xs[at], sum[t & 15]);
                }
            }
            for (uint left = wanted; left; left &= left - 1) {
                const uint t = ctz(left);
                const float v = simd_sum(sum[t & 15]);
                if (lane == t && vh_better(v, row, bv, br)) { bv = v; br = row; }
            }
        }
    }
    if (token) { best_val[sg][lane] = bv; best_row[sg][lane] = br; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        for (int i = 0; i < 4; ++i)
            if (vh_better(best_val[i][tid], best_row[i][tid], bv, br)) { bv = best_val[i][tid]; br = best_row[i][tid]; }
        s2_val[ulong(t_base + tid) * (a.s2_tgs + 1) + tg.x] = bv;
        s2_row[ulong(t_base + tid) * (a.s2_tgs + 1) + tg.x] = br;
    }
}

kernel void vhead_finish(constant VheadArgs& a [[buffer(VHEAD_ARGS)]],
                         device const float* s2_val [[buffer(VHEAD_S2_VAL)]],
                         device const uint* s2_row [[buffer(VHEAD_S2_ROW)]],
                         device int* out [[buffer(VHEAD_ROW)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    uint br = 0xFFFFFFFFu;
    for (uint i = lane; i <= a.s2_tgs; i += 32) {
        const ulong at = ulong(tg.x) * (a.s2_tgs + 1) + i;
        if (vh_better(s2_val[at], s2_row[at], bv, br)) { bv = s2_val[at]; br = s2_row[at]; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const uint orow = simd_shuffle_xor(br, o);
        if (vh_better(ov, orow, bv, br)) { bv = ov; br = orow; }
    }
    if (lane == 0) out[tg.x] = int(br);
}

#define VHEAD_FORMAT(T)                                                                                    \
    template [[host_name("vhead_few_" #T)]] kernel decltype(vhead_few<T>) vhead_few<T>;                   \
    template [[host_name("vhead_many_" #T)]] kernel decltype(vhead_many<T>) vhead_many<T>;                \
    template [[host_name("vhead_seed_" #T)]] kernel decltype(vhead_seed<T>) vhead_seed<T>;                \
    template [[host_name("vhead_stage2_" #T)]] kernel decltype(vhead_stage2<T>) vhead_stage2<T>;
VHEAD_FORMAT(8)
VHEAD_FORMAT(12)
VHEAD_FORMAT(13)
VHEAD_FORMAT(14)
