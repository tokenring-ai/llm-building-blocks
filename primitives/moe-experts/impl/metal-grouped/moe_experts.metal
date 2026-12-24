// The mixture-of-experts step on Metal, from the GGUF bytes. Formulas and shapes: ../../SPEC.md, block layouts:
// ../../../quantized-matmul/SPEC.md. How to dispatch: moe_experts_metal.h.
//
// - A token or so, moe_pick_*: every pick by itself in float32. A row of gate and the same row of up are
//   multiplied together, so that x is read once for both; a row of down for all picks of a token.
// - A batch: moe_group sorts the pairs of a token and an expert by expert, moe_tiles cuts each expert's into tiles of
//   up to 32, and moe_tile_* multiply 32 rows of a matrix by a tile with the tensor operations of the M5, with
//   float32 activations and the codes for weights; the blocks' scales are applied to the sums. moe_combine
//   adds up a token's picks, in their order.
//
// The block layouts are ggml's (MIT, see LICENSE).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "moe_experts_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

// e^(s + rest) for a small rest; infinity from 2^128 and zero below 2^-126.
inline float exponential(float s, float rest = 0.0f) {
    s = clamp(s, -1000.0f, 1000.0f);
    const float k = rint(s * 1.44269504f);
    float f = fma(k, -0x1.62e4p-1f, s);  // ln 2 in two parts, the first with few bits
    f = fma(k, -0x1.7f7d1cp-20f, f) + rest;
    float p = 1.0f / 5040.0f;
    p = fma(p, f, 1.0f / 720.0f);
    p = fma(p, f, 1.0f / 120.0f);
    p = fma(p, f, 1.0f / 24.0f);
    p = fma(p, f, 1.0f / 6.0f);
    p = fma(p, f, 0.5f);
    p = fma(p, f, 1.0f);
    p = fma(p, f, 1.0f);
    const int e = int(k);
    if (e > 127) return INFINITY;
    return e < -126 ? 0.0f : p * as_type<float>(uint(e + 127) << 23);
}
inline float sigmoid(float v) { return 1.0f / (1.0f + exponential(-v)); }

// ---- route ----

// A simdgroup takes a token. Each pick is the largest that is left; of equal ones the larger logit, which a rounded
// score may hide, and then the lower index.
kernel void moe_route(constant MoeRoute& a [[buffer(0)]], device const float* logits_all [[buffer(1)]], device const float* bias [[buffer(2)]],
                      device int* idx_all [[buffer(3)]], device float* weight_all [[buffer(4)]],
                      uint token [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    threadgroup float score[MOE_POOL], choice[MOE_POOL];
    const int lane = lane_;
    device const float* logits = logits_all + size_t(token) * a.n;
    device int* idx = idx_all + size_t(token) * a.k;
    device float* weight = weight_all + size_t(token) * a.k;
    if (a.score == 0) {
        float top = -INFINITY, sum = 0.0f;
        for (int e = lane; e < a.n; e += 32) top = max(top, logits[e]);
        top = simd_max(top);
        for (int e = lane; e < a.n; e += 32) {
            const float l = logits[e], d = l - top, b = d - l;
            score[e] = l == -INFINITY ? 0.0f : exponential(d, (l - (d - b)) - (top + b));  // d and what it lost
            sum += score[e];
        }
        sum = simd_sum(sum);
        for (int e = lane; e < a.n; e += 32) score[e] /= sum;
    } else {
        for (int e = lane; e < a.n; e += 32) score[e] = sigmoid(logits[e]);
    }
    for (int e = lane; e < a.n; e += 32) choice[e] = logits[e] == -INFINITY ? -INFINITY : score[e] + bias[e];
    float sum = 0.0f;
    for (int j = 0; j < a.k; ++j) {
        float best = -INFINITY, logit = -INFINITY;
        int at = a.n;
        for (int e = lane; e < a.n; e += 32) {
            const float c = choice[e], l = logits[e];
            if (c > best || (c == best && l > logit)) best = c, logit = l, at = e;
        }
        const float top = simd_max(best), top_logit = simd_max(best == top ? logit : -INFINITY);
        const int pick = simd_min(best == top && logit == top_logit ? at : a.n);
        if (at == pick) {
            choice[pick] = -INFINITY;
            idx[j] = pick;
            weight[j] = score[pick];
            sum += score[pick];
        }
    }
    sum = simd_sum(sum);
    simdgroup_barrier(mem_flags::mem_device);
    for (int j = lane; j < a.k; j += 32) weight[j] = a.scale * (a.norm ? weight[j] / (sum + a.eps) : weight[j]);
}

// ---- Blocks ----

constant int Q8_0 = 8, Q4_K = 12;
template <int F> constexpr constant int COLUMNS = F == Q8_0 ? 32 : 256;  // of a block
template <int F> constexpr constant int BYTES = F == Q8_0 ? 34 : 144;
template <int F> inline size_t row_bytes(int columns) { return size_t(columns / COLUMNS<F>) * BYTES<F>; }

// Scale and minimum of sub-block i of a Q4_K block, from its first 16 bytes.
inline float2 q4k_scale(uint4 head, uint i) {
    const uint sh = (i & 3) * 8, a = head.y >> sh, b = head.z >> sh, c = head.w >> sh;
    const uint s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    return float2(as_type<half2>(head.x)) * float2(s, m);
}

// A block of Q8_0: its 32 codes, and returns d. Blocks have 34 bytes, so either d or the codes are at a multiple of
// 4; whichever it is, two loads of 16 bytes and one of 2 fetch it.
inline float q8_block(device const uchar* block, thread uint4* code) {
    const bool codes_aligned = reinterpret_cast<ulong>(block) & 2;
    device const packed_uint4* p = (device const packed_uint4*)(block + (codes_aligned ? 2 : 0));
    const uint4 a = uint4(p[0]), b = uint4(p[1]);
    const ushort rest = *(device const ushort*)(block + (codes_aligned ? 0 : 32));
    code[0] = codes_aligned ? a : a >> 16 | uint4(a.yzw, b.x) << 16;
    code[1] = codes_aligned ? b : b >> 16 | uint4(b.yzw, rest) << 16;
    return float(as_type<half>(codes_aligned ? rest : ushort(a.x)));
}

inline bool exists(constant MoeArgs& a, int expert) { return expert >= 0 && expert < a.n; }

// ---- Every pick by itself ----

// What a lane takes at a time: of Q8_0 a block, of Q4_K the two sub-blocks that share their bytes. So it unpacks
// a scale once for all of its columns.
template <int F> constexpr constant int ITEM = F == Q8_0 ? 32 : 64;  // columns
template <int F>
struct Columns {
    float4 v[ITEM<F> / 4];
    float2 sums;  // Q4_K: of each sub-block
};
template <int F>
inline Columns<F> columns_of(device const float* x, int item) {
    Columns<F> c;
    device const packed_float4* from = (device const packed_float4*)(x + item * ITEM<F>);
    UNROLL
    for (int i = 0; i < ITEM<F> / 4; ++i) c.v[i] = float4(from[i]);
    if (F == Q4_K) {
        float4 low = 0.0f, high = 0.0f;
        UNROLL
        for (int i = 0; i < 8; ++i) low += c.v[i], high += c.v[(8 + i) % (ITEM<F> / 4)];
        c.sums = float2(dot(low, 1.0f), dot(high, 1.0f));
    }
    return c;
}
template <int F>
inline float dots(device const uchar* row, int item, thread const Columns<F>& x) {
    if (F == Q8_0) {
        uint4 code[2];
        const float scale = q8_block(row + item * 34, code);
        float d = 0.0f;
        UNROLL
        for (int i = 0; i < 8; ++i) d += dot(float4(as_type<char4>(code[i / 4][i % 4])), x.v[i]);
        return scale * d;
    }
    device const uchar* block = row + item / 4 * 144;
    const uint4 head = uint4(*(device const packed_uint4*)block);
    float2 d = 0.0f;
    UNROLL
    for (int i = 0; i < 8; i += 4) {
        const uint4 word = uint4(*(device const packed_uint4*)(block + 16 + item % 4 * 32 + 4 * i));
        UNROLL
        for (int w = 0; w < 4; ++w) {
            d.x += dot(float4(as_type<uchar4>(word[w] & 0x0f0f0f0f)), x.v[i + w]);
            d.y += dot(float4(as_type<uchar4>(word[w] >> 4 & 0x0f0f0f0f)), x.v[(8 + i + w) % (ITEM<F> / 4)]);
        }
    }
    const float2 s = q4k_scale(head, item % 4 * 2), t = q4k_scale(head, item % 4 * 2 + 1);
    return dot(float2(s.x, t.x), d) - dot(float2(s.y, t.y), x.sums);
}

template <int F>
kernel void moe_pick_gate_up(constant MoeArgs& a [[buffer(0)]], device const uchar* gate [[buffer(1)]], device const uchar* up [[buffer(2)]],
                             device const int* idx [[buffer(4)]], device const float* x_all [[buffer(6)]], device float* f [[buffer(8)]],
                             uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int ROWS = MOE_ROWS_GATE_UP;
    const int pair = at.y, expert = idx[pair], r0 = at.x * ROWS, rows = min(ROWS, a.ffn - r0);
    if (!exists(a, expert)) return;
    const size_t stride = row_bytes<F>(a.h), first = (size_t(expert) * a.ffn + r0) * stride;
    device const float* x = x_all + size_t(pair / a.k) * a.h;
    float2 sum[ROWS];
    UNROLL
    for (int r = 0; r < ROWS; ++r) sum[r] = 0.0f;
    for (int i = lane; i < a.h / ITEM<F>; i += 32) {
        const Columns<F> v = columns_of<F>(x, i);
        UNROLL
        for (int r = 0; r < ROWS; ++r)
            if (r < rows) sum[r] += float2(dots<F>(gate + first + r * stride, i, v), dots<F>(up + first + r * stride, i, v));
    }
    UNROLL
    for (int r = 0; r < ROWS; ++r) {
        const float2 s = simd_sum(sum[r]);
        if (int(lane) == r && r < rows) f[size_t(pair) * a.ffn + r0 + r] = s.x * sigmoid(s.x) * s.y;
    }
}

template <int F>
kernel void moe_pick_down(constant MoeArgs& a [[buffer(0)]], device const uchar* down [[buffer(3)]], device const int* idx [[buffer(4)]],
                          device const float* weight [[buffer(5)]], device float* y [[buffer(7)]], device const float* f [[buffer(8)]],
                          uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int ROWS = MOE_ROWS_DOWN;
    const int token = at.y, r0 = at.x * ROWS, rows = min(ROWS, a.h - r0), items = a.ffn / ITEM<F>;
    const size_t stride = row_bytes<F>(a.ffn);
    float sum[ROWS];
    UNROLL
    for (int r = 0; r < ROWS; ++r) sum[r] = 0.0f;
    for (int i = lane; i < a.k * items; i += 32) {  // the lanes share the columns of all picks
        const int pair = token * a.k + i / items, item = i % items, expert = idx[pair];
        if (!exists(a, expert)) continue;
        const Columns<F> v = columns_of<F>(f + size_t(pair) * a.ffn, item);
        const float w = weight[pair];
        UNROLL
        for (int r = 0; r < ROWS; ++r)
            if (r < rows) sum[r] = fma(w, dots<F>(down + (size_t(expert) * a.h + r0 + r) * stride, item, v), sum[r]);
    }
    UNROLL
    for (int r = 0; r < ROWS; ++r) {
        const float s = simd_sum(sum[r]);
        if (int(lane) == r && r < rows) y[size_t(token) * a.h + r0 + r] = s;
    }
}

// ---- A batch ----

// An expert finds its pairs: pair_of [slot], slot_of [pair]; the slots go by expert and then by pair.
kernel void moe_group(constant MoeArgs& a [[buffer(0)]], device const int* idx [[buffer(4)]], device int* pair_of [[buffer(13)]],
                      device int* slot_of [[buffer(14)]], device int2* groups [[buffer(15)]],
                      uint expert_ [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int pairs = a.m * a.k, expert = expert_;
    int before = 0, count = 0;
    for (int p = lane; p < pairs; p += 32) {
        before += idx[p] >= 0 && idx[p] < expert;
        count += idx[p] == expert;
    }
    before = simd_sum(before), count = simd_sum(count);
    if (lane == 0) groups[expert] = int2(before, count);
    if (count == 0) return;
    int slot = before;
    for (int p0 = 0; p0 < pairs; p0 += 32) {
        const int p = p0 + lane, mine = p < pairs && idx[p] == expert, at = slot + simd_prefix_exclusive_sum(mine);
        if (mine) pair_of[at] = p, slot_of[p] = at;
        slot += simd_sum(mine);
    }
}

constant int T = 32;  // tokens of a tile at most

// tiles: {expert, first slot, tokens}
kernel void moe_tiles(constant MoeArgs& a [[buffer(0)]], device const int2* groups [[buffer(15)]], device int4* tiles [[buffer(16)]],
                      device MoeGrids& grids [[buffer(17)]], uint lane [[thread_index_in_simdgroup]]) {
    int total = 0;
    for (int e0 = 0; e0 < a.n; e0 += 32) {
        const int e = e0 + lane;
        const int2 group = e < a.n ? groups[e] : int2(0);
        const int count = (group.y + T - 1) / T, first = total + simd_prefix_exclusive_sum(count);
        for (int i = 0; i < count; ++i) tiles[first + i] = int4(e, group.x + i * T, min(T, group.y - i * T), 0);
        total += simd_sum(count);
    }
    if (lane == 0) grids = {{uint((a.ffn + 31) / 32), uint(total), 1}, {uint((a.h + 31) / 32), uint(total), 1}};
}

// The x of a slot, so that a tile's lie behind one another, and the sums of 32 columns, which Q4_K needs.
kernel void moe_pack(constant MoeArgs& a [[buffer(0)]], device const float* x [[buffer(6)]], device float* packed [[buffer(10)]],
                     device float* sums [[buffer(11)]], device const int* pair_of [[buffer(13)]],
                     device const int2* groups [[buffer(15)]], uint2 at [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const int2 last = groups[a.n - 1];
    const int slot = at.y, c = at.x * 256 + lane * 8;
    if (slot >= last.x + last.y || c >= a.h) return;
    device const packed_float4* from = (device const packed_float4*)(x + size_t(pair_of[slot] / a.k) * a.h + c);
    device packed_float4* to = (device packed_float4*)(packed + size_t(slot) * a.h + c);
    const float4 low = float4(from[0]), high = float4(from[1]);
    to[0] = low, to[1] = high;
    const float sum = quad_sum(dot(low + high, 1.0f));
    if (lane % 4 == 0) sums[size_t(slot) * (a.h / 32) + c / 32] = sum;
}

typedef dextents<int, 2> Size;
typedef array<int, 2> Stride;
typedef tensor<device float, Size, tensor_inline> Left;
constant int R = 32;  // rows of a tile

// Not relaxed_precision (the last false): it takes float32 activations at about float16's precision.
#define PRODUCT(name, K, E, SPACE, result)                                                                                    \
    constexpr auto name##_shape = matmul2d_descriptor(TOKENS, R, K, false, true, false, matmul2d_descriptor::mode::multiply); \
    matmul2d<name##_shape, execution_simdgroup> name;                                                                         \
    typedef tensor<SPACE E, Size, tensor_inline> name##_right;                                                                \
    auto result = name.template get_destination_cooperative_tensor<Left, name##_right, float>();

// 32 rows of one or two matrices (gate and up) times a tile's activations. done(token, row, sums [matrix]) is called
// for each result, by the lane that has it. A specialisation has the threadgroup memory it needs as Memory.
template <int F, int MATRICES>
struct Tile;

// The codes are multiplied where they lie, 32 columns a product, and then each block's scale applied.
template <int MATRICES>
struct Tile<Q8_0, MATRICES> {
    struct Memory {
        float of_row[MATRICES][8][R];
    };
    template <int TOKENS, typename Done>
    static void run(threadgroup Memory& memory, device uchar* const thread* W, int columns, int rows, int tokens, device float* x,
                    device float*, int lane, Done done) {
        const int groups = columns / 32;
        const size_t stride = row_bytes<Q8_0>(columns);
        PRODUCT(product, 32, int8_t, device, dots)
        float total[MATRICES][TOKENS];
        UNROLL
        for (int i = 0; i < MATRICES * TOKENS; ++i) total[i / TOKENS][i % TOKENS] = 0.0f;
        for (int g0 = 0; g0 < groups; g0 += 8) {
            if (lane < rows)
                UNROLL
                for (int i = 0; i < MATRICES * 8; ++i)
                    if (g0 + i % 8 < groups)
                        memory.of_row[i / 8][i % 8][lane] = float(*(device const half*)(W[i / 8] + lane * stride + (g0 + i % 8) * 34));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL
            for (int w = 0; w < MATRICES; ++w) {
                float part[TOKENS];
                UNROLL
                for (int i = 0; i < TOKENS; ++i) part[i] = 0.0f;
                for (int g = 0; g < 8; ++g) {
                    if (g0 + g >= groups) break;
                    Left left(x + (g0 + g) * 32, Size(32, tokens), Stride({1, columns}));
                    product_right right((device int8_t*)W[w] + (g0 + g) * 34 + 2, Size(32, rows), Stride({1, int(stride)}));
                    product.run(left, right, dots);
                    UNROLL
                    for (ushort i = 0; i < TOKENS; ++i)
                        part[i] = fma(memory.of_row[w][g][dots.get_multidimensional_index(i)[0]], dots[i], part[i]);
                }
                UNROLL
                for (int i = 0; i < TOKENS; ++i) total[w][i] += part[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        UNROLL
        for (ushort i = 0; i < TOKENS; ++i) {
            const auto place = dots.get_multidimensional_index(i);
            float s[MATRICES];
            UNROLL
            for (int w = 0; w < MATRICES; ++w) s[w] = total[w][i];
            done(int(place[1]), int(place[0]), s);
        }
    }
};

// 256 columns at a time are unpacked to bytes, and multiplied 32 columns a product. The minimums take the sums of
// the tokens' activations over each 32 columns.
template <int MATRICES>
struct Tile<Q4_K, MATRICES> {
    struct Memory {
        uint4 codes[MATRICES][R][16];
        float2 of_row[MATRICES][8][R];
        float of_token[8][T];
    };
    template <int TOKENS, typename Done>
    static void run(threadgroup Memory& memory, device uchar* const thread* W, int columns, int rows, int tokens, device float* x,
                    device float* sums, int lane, Done done) {
        const int groups = columns / 32;
        const size_t offset = lane * row_bytes<Q4_K>(columns);
        PRODUCT(product, 32, int8_t, threadgroup, dots)
        float total[MATRICES][TOKENS];
        UNROLL
        for (int i = 0; i < MATRICES * TOKENS; ++i) total[i / TOKENS][i % TOKENS] = 0.0f;
        for (int g0 = 0; g0 < groups; g0 += 8) {
            if (lane < rows)
                UNROLL
                for (int w = 0; w < MATRICES; ++w) {
                    device const packed_uint4* block = (device const packed_uint4*)(W[w] + offset + g0 / 8 * 144);
                    const uint4 head = uint4(block[0]);
                    UNROLL
                    for (int g = 0; g < 8; ++g) memory.of_row[w][g][lane] = q4k_scale(head, g);
                    UNROLL
                    for (int i = 0; i < 8; ++i) {
                        const uint4 word = uint4(block[1 + i]);
                        memory.codes[w][lane][i / 2 * 4 + i % 2] = word & 0x0f0f0f0f;
                        memory.codes[w][lane][i / 2 * 4 + i % 2 + 2] = word >> 4 & 0x0f0f0f0f;
                    }
                }
            if (lane < tokens)
                UNROLL
                for (int g = 0; g < 8; ++g) memory.of_token[g][lane] = sums[size_t(lane) * groups + g0 + g];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL
            for (int w = 0; w < MATRICES; ++w) {
                float part[TOKENS];
                UNROLL
                for (int i = 0; i < TOKENS; ++i) part[i] = 0.0f;
                for (int g = 0; g < 8; ++g) {
                    Left left(x + (g0 + g) * 32, Size(32, tokens), Stride({1, columns}));
                    product_right right((threadgroup int8_t*)memory.codes[w] + g * 32, Size(32, rows), Stride({1, 256}));
                    product.run(left, right, dots);
                    UNROLL
                    for (ushort i = 0; i < TOKENS; ++i) {
                        const auto place = dots.get_multidimensional_index(i);
                        const float2 of_row = memory.of_row[w][g][place[0]];
                        part[i] = fma(-of_row.y, memory.of_token[g][place[1]], fma(of_row.x, dots[i], part[i]));
                    }
                }
                UNROLL
                for (int i = 0; i < TOKENS; ++i) total[w][i] += part[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        UNROLL
        for (ushort i = 0; i < TOKENS; ++i) {
            const auto place = dots.get_multidimensional_index(i);
            float s[MATRICES];
            UNROLL
            for (int w = 0; w < MATRICES; ++w) s[w] = total[w][i];
            done(int(place[1]), int(place[0]), s);
        }
    }
};

template <int F>
kernel void moe_tile_gate_up(constant MoeArgs& a [[buffer(0)]], device uchar* gate [[buffer(1)]], device uchar* up [[buffer(2)]],
                             device float* f_all [[buffer(8)]], device float* f_sums [[buffer(9)]], device float* x_all [[buffer(10)]],
                             device float* x_sums [[buffer(11)]], device const int4* tiles [[buffer(16)]],
                             uint2 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    threadgroup typename Tile<F, 2>::Memory memory;
    threadgroup float out[T][R];
    const int4 t = tiles[at.y];
    const int lane = lane_, r0 = at.x * R, rows = min(R, a.ffn - r0), tokens = t.z;
    const size_t first = (size_t(t.x) * a.ffn + r0) * row_bytes<F>(a.h);
    device uchar* const W[2] = {gate + first, up + first};
    device float* x = x_all + size_t(t.y) * a.h;
    device float* sums = x_sums + size_t(t.y) * (a.h / 32);
    const auto keep = [&](int token, int row, thread float (&s)[2]) { out[token][row] = s[0] * sigmoid(s[0]) * s[1]; };
    if (tokens <= 8) Tile<F, 2>::template run<8>(memory, W, a.h, rows, tokens, x, sums, lane, keep);
    else if (tokens <= 16) Tile<F, 2>::template run<16>(memory, W, a.h, rows, tokens, x, sums, lane, keep);
    else Tile<F, 2>::template run<32>(memory, W, a.h, rows, tokens, x, sums, lane, keep);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= tokens) return;
    device float* f = f_all + size_t(t.y + lane) * a.ffn + r0;
    float sum = 0.0f;
    for (int i = 0; i < R; i += 4) {
        const float4 v = *(threadgroup float4*)(out[lane] + i);
        *(device packed_float4*)(f + i) = v;
        sum += dot(v, 1.0f);
    }
    f_sums[size_t(t.y + lane) * (a.ffn / 32) + at.x] = sum;
}

template <int F>
kernel void moe_tile_down(constant MoeArgs& a [[buffer(0)]], device uchar* down [[buffer(3)]], device float* f_all [[buffer(8)]],
                          device float* f_sums [[buffer(9)]], device float* out_all [[buffer(12)]], device const int4* tiles [[buffer(16)]],
                          uint2 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    threadgroup typename Tile<F, 1>::Memory memory;
    const int4 t = tiles[at.y];
    const int lane = lane_, r0 = at.x * R, rows = min(R, a.h - r0), tokens = t.z;
    device uchar* const W[1] = {down + (size_t(t.x) * a.h + r0) * row_bytes<F>(a.ffn)};
    device float* f = f_all + size_t(t.y) * a.ffn;
    device float* sums = f_sums + size_t(t.y) * (a.ffn / 32);
    device float* out = out_all + size_t(t.y) * a.h + r0;
    const auto keep = [&](int token, int row, thread float (&s)[1]) {
        if (token < tokens) out[size_t(token) * a.h + row] = s[0];
    };
    if (tokens <= 8) Tile<F, 1>::template run<8>(memory, W, a.ffn, rows, tokens, f, sums, lane, keep);
    else if (tokens <= 16) Tile<F, 1>::template run<16>(memory, W, a.ffn, rows, tokens, f, sums, lane, keep);
    else Tile<F, 1>::template run<32>(memory, W, a.ffn, rows, tokens, f, sums, lane, keep);
}

kernel void moe_combine(constant MoeArgs& a [[buffer(0)]], device const int* idx [[buffer(4)]], device const float* weight [[buffer(5)]],
                        device float* y [[buffer(7)]], device const float* out [[buffer(12)]], device const int* slot_of [[buffer(14)]],
                        uint2 at [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (int p = at.y * a.k; p < int(at.y + 1) * a.k; ++p)
        if (exists(a, idx[p])) s = fma(weight[p], out[size_t(slot_of[p]) * a.h + at.x], s);
    y[size_t(at.y) * a.h + at.x] = s;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define FORMAT(F)                                           \
    KERNEL("moe_pick_gate_up_" #F, moe_pick_gate_up<F>)     \
    KERNEL("moe_pick_down_" #F, moe_pick_down<F>)           \
    KERNEL("moe_tile_gate_up_" #F, moe_tile_gate_up<F>)     \
    KERNEL("moe_tile_down_" #F, moe_tile_down<F>)
FORMAT(8)
FORMAT(12)
