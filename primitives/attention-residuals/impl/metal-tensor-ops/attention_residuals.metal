// Block attention residuals on Metal. Formulas and layouts: ../../SPEC.md. How to dispatch: attention_residuals_metal.h.
//
// ar_read does a read with all that depends on whole rows: the slots, the queries and the merge's `dest` are gone through
// once, and stay in registers over the sums that everybody waits for. The merge has three more kernels: ar_down and ar_gate multiply on
// the tensor operations of the M5, and ar_round adds up and rounds what the first one gives.
//
// Compile with -fmetal-math-mode=relaxed.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "attention_residuals_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant uint N [[function_constant(0)]];      // sources, 1 to 16
constant uint R [[function_constant(1)]];      // reads, 1 to 4
constant uint V [[function_constant(2)]];      // float4 columns a thread owns, 1 to 8
constant bool ODD [[function_constant(3)]];    // h is no multiple of 4
constant uint THEN [[function_constant(4)]];   // what follows a read: 0 nothing, 1 read_norm, 2 merge_bf16
constant bool KEYS [[function_constant(5)]];   // normalize_values
constant uint DESTS [[function_constant(6)]];  // merge_bf16: 1 or R
constant uint TOKENS [[function_constant(7)]];  // ar_gate_few: 1 to 8 for a threadgroup
constant bool KEEP = N * V <= 16;              // a thread's slots fit in its registers; if not, they are read twice

constant uint D = THEN == 2 ? DESTS : 0;
constant uint OF_DEST = N + R * N;
constant uint SUMS = OF_DEST + D;  // squares of the sources, dots with the queries, squares of dest
constant uint SUMS4 = (SUMS + 3) / 4;

// Loops end at a constant of the compiler and skip what the function constants rule out: that way arrays stay in registers.
#define EACH(i, n, most) for (uint i = 0; i < most; ++i) if (i < n)
#define UNROLL _Pragma("clang loop unroll(full)")

// Columns d to d + 3 of a row of n numbers; those past its end are 0 and are not written.
inline float4 load4(device const float* p, uint d, uint n) {
    if (!ODD) return *(device const packed_float4*)(p + d);
    float4 v = 0.0f;
    for (uint i = 0; i < 4; ++i)
        if (d + i < n) v[i] = p[d + i];
    return v;
}
inline void store4(device float* p, uint d, uint n, float4 v) {
    if (!ODD) *(device packed_float4*)(p + d) = v;
    else
        for (uint i = 0; i < 4; ++i)
            if (d + i < n) p[d + i] = v[i];
}
// The bits of the nearest bfloat16, halves to even.
template <typename U>
inline U nearest(U bits) { return (bits + 0x7fff + (bits >> 16 & 1)) >> 16; }
inline void store4(device ushort* p, uint d, uint n, float4 v) {
    const ushort4 r = ushort4(nearest(as_type<uint4>(v)));
    if (!ODD) *(device packed_ushort4*)(p + d) = r;
    else
        for (uint i = 0; i < 4; ++i)
            if (d + i < n) p[d + i] = r[i];
}

// A threadgroup a token.
kernel void ar_read(constant ArArgs& a [[buffer(0)]],
                    device const float* slots0 [[buffer(1)]],  // [m][slots][h]
                    device const float* q [[buffer(2)]],       // [reads][h]
                    device const float* norm [[buffer(3)]],    // [reads][h], read_norm
                    device const float* dest [[buffer(4)]],    // [dests][m][h], merge_bf16
                    device float* out [[buffer(5)]],           // [reads][m][h]: the result, or merge_bf16's message
                    device ushort* pair [[buffer(6)]],         // [reads][m][2 h], merge_bf16
                    uint t [[threadgroup_position_in_grid]],
                    threadgroup float4* shared [[threadgroup(0)]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sgs [[simdgroups_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint h = a.h, width = 32 * sgs;
    device const float* slots = slots0 + size_t(t) * a.slots * h;
    float4 x[16], sums[21];
    for (uint i = 0; i < 21; ++i) sums[i] = 0.0f;
    EACH(i, V, 8) {
        const uint d = 4 * (tid + i * width);
        if (d < h) {
            float4 v[16], w[4], to[4];
            EACH(s, N, 16) v[s] = load4(slots + size_t(a.src[s]) * h, d, h);
            EACH(r, R, 4) w[r] = load4(q + r * h, d, h);
            EACH(r, D, 4) to[r] = load4(dest + (size_t(r) * a.m + t) * h, d, h);
            EACH(s, N, 16) {
                sums[s / 4][s % 4] += dot(v[s], v[s]);
                EACH(r, R, 4) sums[((N + r * N + s) / 4) % 21][(N + r * N + s) % 4] += dot(v[s], w[r]);
                if (KEEP) x[(i * N + s) & 15] = v[s];
            }
            EACH(r, D, 4) sums[((OF_DEST + r) / 4) % 21][(OF_DEST + r) % 4] += dot(to[r], to[r]);
        }
    }
    EACH(i, SUMS4, 21) {
        const float4 v = simd_sum(sums[i]);
        if (lane == 0) shared[sg * SUMS4 + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    EACH(i, SUMS4, 21) sums[i] = simd_sum(lane < sgs ? shared[lane * SUMS4 + i] : 0.0f);

    // What each source counts in each read.
    float weight[4][16];
    EACH(r, R, 4) {
        float peak = -INFINITY, total = 0.0f;
        EACH(s, N, 16) {
            const float f = 1.0f / sqrt(sums[s / 4][s % 4] / float(h) + a.eps);
            weight[r][s] = sums[((N + r * N + s) / 4) % 21][(N + r * N + s) % 4] * f * a.scale;
            peak = max(peak, weight[r][s]);
        }
        EACH(s, N, 16) {
            weight[r][s] = exp(weight[r][s] - peak);
            total += weight[r][s];
        }
        EACH(s, N, 16) weight[r][s] *= (KEYS ? 1.0f / sqrt(sums[s / 4][s % 4] / float(h) + a.eps) : 1.0f) / total;
    }
    float4 u[32], squares = 0.0f;
    EACH(i, V, 8) {
        const uint d = 4 * (tid + i * width);
        if (d < h) {
            float4 v[16];
            EACH(s, N, 16) v[s] = KEEP ? x[(i * N + s) & 15] : load4(slots + size_t(a.src[s]) * h, d, h);
            EACH(r, R, 4) {
                float4 sum = 0.0f;
                EACH(s, N, 16) sum = fma(v[s], weight[r][s], sum);
                u[i * 4 + r] = sum;
                squares[r] += dot(sum, sum);
                if (THEN != 1) store4(out + (size_t(r) * a.m + t) * h, d, h, sum);
            }
        }
    }
    if (THEN == 0) return;
    threadgroup float4* last = shared + sgs * SUMS4;  // not where others may still be reading
    squares = simd_sum(squares);
    if (lane == 0) last[sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 f = 1.0f / sqrt(simd_sum(lane < sgs ? last[lane] : 0.0f) / float(h) + a.eps);
    EACH(i, V, 8) {
        const uint d = 4 * (tid + i * width);
        if (d < h) EACH(r, R, 4) {
            const size_t row = (size_t(r) * a.m + t) * h;
            if (THEN == 1) store4(out + row, d, h, u[i * 4 + r] * f[r] * load4(norm + r * h, d, h));
            else {
                const uint e = D == 1 ? 0 : r;
                // Reading dest again costs nothing, and of two kept in registers Metal 32023 lost one for some sizes.
                store4(pair + 2 * row, d, h, load4(dest + (size_t(e) * a.m + t) * h, d, h) * (1.0f / sqrt(sums[((OF_DEST + e) / 4) % 21][(OF_DEST + e) % 4] / float(h) + a.eps)));
                store4(pair + 2 * row + h, d, h, u[i * 4 + r] * f[r]);
            }
        }
    }
}

// ---- The merge's gate

// Not relaxed_precision (the last false). 32 rows of a matrix by 32 tokens.
constexpr constant auto TILE = matmul2d_descriptor(32, 32, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
typedef tensor<device bfloat, dextents<int, 2>, tensor_inline> Matrix;

// `down` times the pairs: 32 outputs of 32 tokens over a piece of the columns, a simdgroup.
kernel void ar_down(constant ArArgs& a [[buffer(0)]],
                    device bfloat* down [[buffer(1)]],  // [reads][rank][2 h]
                    device bfloat* pair [[buffer(2)]],  // [reads][m][2 h]
                    device float* parts [[buffer(3)]],  // [reads][pieces][m][rank]
                    uint3 at [[threadgroup_position_in_grid]]) {
    const int k = 2 * a.h, r0 = 32 * at.x, t0 = 32 * at.y, read = at.z / a.pieces, piece = at.z % a.pieces;
    const int rows = min(32, int(a.rank) - r0), tokens = min(32, int(a.m) - t0);
    const int begin = piece * a.piece, end = min(k, begin + int(a.piece));
    device bfloat* w = down + (size_t(read) * a.rank + r0) * k;
    device bfloat* x = pair + (size_t(read) * a.m + t0) * k;
    matmul2d<TILE, execution_simdgroup> product;
    auto sums = product.get_destination_cooperative_tensor<Matrix, Matrix, float>();
    float total[32];
    UNROLL for (ushort i = 0; i < 32; ++i) total[i] = 0.0f;
    for (int j = begin; j < end; j += AR_SUM) {
        const int columns = min(AR_SUM, end - j);
        UNROLL for (ushort i = 0; i < 32; ++i) sums[i] = 0.0f;
        Matrix left(x + j, dextents<int, 2>(columns, tokens), array<int, 2>({1, k}));
        Matrix right(w + j, dextents<int, 2>(columns, rows), array<int, 2>({1, k}));
        product.run(left, right, sums);
        UNROLL for (ushort i = 0; i < 32; ++i) total[i] += sums[i];
    }
    device float* to = parts + ((size_t(read) * a.pieces + piece) * a.m + t0) * a.rank + r0;
    UNROLL for (ushort i = 0; i < 32; ++i) {
        const auto p = sums.get_multidimensional_index(i);
        if (int(p[0]) < rows && int(p[1]) < tokens) to[size_t(p[1]) * a.rank + p[0]] = total[i];
    }
}

// One number of z: the sum over the pieces, PIECES at a time, for a thread that waits for each alone takes many times as long.
inline ushort rounded_sum(device const float* part, size_t size, uint pieces) {
    float s = 0.0f;
    for (uint p = 0; p < pieces; p += 16) {
        float v[16];
        UNROLL for (uint i = 0; i < 16; ++i) v[i] = p + i < pieces ? part[(p + i) * size] : 0.0f;
        UNROLL for (uint i = 0; i < 16; ++i) s += v[i];
    }
    return ushort(nearest(as_type<uint>(s)));
}

kernel void ar_round(constant ArArgs& a [[buffer(0)]],
                     device const float* parts [[buffer(1)]],
                     device ushort* z [[buffer(2)]],  // [reads][m][rank]
                     uint2 i [[thread_position_in_grid]]) {
    const size_t size = size_t(a.m) * a.rank;
    z[i.y * size + i.x] = rounded_sum(parts + i.y * a.pieces * size + i.x, size, a.pieces);
}

// Both other products and the mix: 32 channels of 32 tokens, a simdgroup.
kernel void ar_gate(constant ArArgs& a [[buffer(0)]],
                    device bfloat* forget [[buffer(1)]],      // [reads][h][rank]
                    device bfloat* gain [[buffer(2)]],        // [reads][h][rank]
                    device bfloat* z [[buffer(3)]],           // [reads][m][rank]
                    device const float* dest [[buffer(4)]],   // [dests][m][h]
                    device const float* msg [[buffer(5)]],    // [reads][m][h]
                    device float* merged [[buffer(6)]],       // [reads][m][h]
                    uint3 at [[threadgroup_position_in_grid]]) {
    const int rank = a.rank, c0 = 32 * at.x, t0 = 32 * at.y, read = at.z;
    const int rows = min(32, int(a.h) - c0), tokens = min(32, int(a.m) - t0);
    const size_t first = (size_t(read) * a.h + c0) * rank;
    device bfloat* x = z + (size_t(read) * a.m + t0) * rank;
    matmul2d<TILE, execution_simdgroup> product;
    auto f = product.get_destination_cooperative_tensor<Matrix, Matrix, float>();
    auto g = product.get_destination_cooperative_tensor<Matrix, Matrix, float>();
    float fs[32], gs[32];
    UNROLL for (ushort i = 0; i < 32; ++i) fs[i] = gs[i] = 0.0f;
    for (int j = 0; j < rank; j += AR_SUM) {
        const int columns = min(AR_SUM, rank - j);
        UNROLL for (ushort i = 0; i < 32; ++i) f[i] = g[i] = 0.0f;
        Matrix left(x + j, dextents<int, 2>(columns, tokens), array<int, 2>({1, rank}));
        Matrix to_f(forget + first + j, dextents<int, 2>(columns, rows), array<int, 2>({1, rank}));
        Matrix to_g(gain + first + j, dextents<int, 2>(columns, rows), array<int, 2>({1, rank}));
        product.run(left, to_f, f);
        product.run(left, to_g, g);
        UNROLL for (ushort i = 0; i < 32; ++i) fs[i] += f[i], gs[i] += g[i];
    }
    const size_t row = size_t(t0) * a.h + c0, all = size_t(a.m) * a.h;
    float to[32], add[32];
    UNROLL for (ushort i = 0; i < 32; ++i) {
        const auto p = f.get_multidimensional_index(i);
        const size_t e = row + size_t(min(int(p[1]), tokens - 1)) * a.h + min(int(p[0]), rows - 1);
        to[i] = dest[(DESTS == 1 ? 0 : read * all) + e];
        add[i] = msg[read * all + e];
    }
    UNROLL for (ushort i = 0; i < 32; ++i) {
        const auto p = f.get_multidimensional_index(i);
        if (int(p[0]) < rows && int(p[1]) < tokens) {
            const size_t e = row + size_t(p[1]) * a.h + p[0];
            const float2 fg = tanh(clamp(float2(fs[i], gs[i]), -16.0f, 16.0f));  // of large numbers tanh gives infinity
            merged[read * all + e] = (1.0f - fg.x) * to[i] + fg.y * add[i];
        }
    }
}

// The same for a few tokens, a channel a thread, a threadgroup for up to 256 channels of TOKENS tokens, which also adds up their z.
kernel void ar_gate_few(constant ArArgs& a [[buffer(0)]],
                        device const ushort* forget [[buffer(1)]],
                        device const ushort* gain [[buffer(2)]],
                        device const float* parts [[buffer(3)]],  // as in ar_round
                        device const float* dest [[buffer(4)]],
                        device const float* msg [[buffer(5)]],
                        device float* merged [[buffer(6)]],
                        threadgroup ushort* z [[threadgroup(0)]],  // [TOKENS][rank rounded up to a multiple of 16]
                        uint3 at [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint c = 256 * at.x + tid, near = min(c, a.h - 1), t0 = TOKENS * at.y, tokens = min(TOKENS, a.m - t0), read = at.z;
    const uint rank = a.rank, padded = (rank + 15) & ~15u;
    const size_t all = size_t(a.m) * a.h, size = size_t(a.m) * rank;
    float to[8], add[8];
    EACH(i, TOKENS, 8) {
        const size_t e = size_t(min(t0 + i, a.m - 1)) * a.h + near;
        to[i] = dest[(DESTS == 1 ? 0 : read * all) + e];
        add[i] = msg[read * all + e];
    }
    device const ushort *f = forget + (size_t(read) * a.h + near) * rank, *g = gain + (size_t(read) * a.h + near) * rank;
    float4 fw[4], gw[4];
    const auto columns = [&](uint j) {
        UNROLL for (uint i = 0; i < 4; ++i, j += 4) {
            if (rank % 16 == 0 || j + 4 <= rank) {
                fw[i] = as_type<float4>(uint4(*(device const packed_ushort4*)(f + j)) << 16);
                gw[i] = as_type<float4>(uint4(*(device const packed_ushort4*)(g + j)) << 16);
            } else UNROLL for (uint k = 0; k < 4; ++k) {
                fw[i][k] = j + k < rank ? as_type<float>(uint(f[j + k]) << 16) : 0.0f;
                gw[i][k] = j + k < rank ? as_type<float>(uint(g[j + k]) << 16) : 0.0f;
            }
        }
    };
    columns(0);  // on their way while z is added up
    for (uint n = tid; n < padded * tokens; n += 256) {
        const uint k = n % padded;
        z[n] = k < rank ? rounded_sum(parts + read * a.pieces * size + (t0 + n / padded) * rank + k, size, a.pieces) : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= a.h) return;
    float2 fg[8];
    EACH(i, TOKENS, 8) fg[i] = 0.0f;
    for (uint j = 0;;) {
        EACH(i, TOKENS, 8) UNROLL for (uint k = 0; k < 4; ++k) {
            const float4 x = as_type<float4>(uint4(*(threadgroup const packed_ushort4*)(z + i * padded + j + 4 * k)) << 16);
            fg[i] += float2(dot(fw[k], x), dot(gw[k], x));
        }
        j += 16;
        if (j >= rank) break;
        columns(j);
    }
    EACH(i, TOKENS, 8) if (i < tokens) {
        const float2 v = tanh(clamp(fg[i], -16.0f, 16.0f));
        merged[read * all + size_t(t0 + i) * a.h + c] = (1.0f - v.x) * to[i] + v.y * add[i];
    }
}
