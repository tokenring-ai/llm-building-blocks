// A GGUF matrix in strips of 16 rows times float32 activations on Metal. Formulas: ../../SPEC.md. The strips: gguf_strips.h. How to
// dispatch: gguf_strips_metal.h.
//
// - mul, a few tokens, gs_few: each code becomes a float32 weight in registers and goes into a multiply-add. Lanes side by side
//   take the rows of a strip, whose codes lie side by side.
// - mul, gs_tile: 32 rows are decoded into threadgroup memory, 64 or 128 columns at a time, and multiplied with 16 or 32 tokens a
//   simdgroup by the tensor operations of the M5, which multiply float16 several times as fast as float32. A weight is a whole
//   number that float16 holds exactly, a code or, in most of the K formats, a code times its small scale; the scales in float16
//   are applied to the sums. An activation is a sum of two float16, after a power of two that brings its token's largest between
//   2^13 and 2^14: they are as close to it as a float32 is, down to 2^-16 of the largest, and closer than 2^-38 of the largest
//   below that. Activations so large that most others of their token would lose digits by this are left out and
//   multiplied apart, in float32 (gs_peak). What a group of columns has as an offset goes into the whole numbers as far as those can
//   take it, and the rest is multiplied with the sum of the group's activations.
// - mul_f16: the same with weights and activations rounded to one float16 each.
//
// Compile with -fmetal-math-mode=safe: mul_f16 defines its roundings, and the split needs its differences exact.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "gguf_strips_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant int STEP [[function_constant(6)]];      // columns of a product
constant int SUMS [[function_constant(7)]];      // columns of a sum of activations, 0 without
constant bool ROUNDED [[function_constant(8)]];  // mul_f16
constant bool LARGE_APART [[function_constant(9)]];  // see gs_peak
constant bool FOLDED = TWO_PARTS && STEP == GS_COLUMNS && !ROUNDED;  // the small scale is in the weight

// ---- Activations ----

inline float power(int e) { return as_type<float>(uint(e + 127) << 23); }  // 2^e, for -126 .. 127
// 2^e v, for e that two factors can reach
inline float4 times_power(float4 v, int e) { return v * power(e / 2) * power(e - e / 2); }

// Each token's p: 2^13 <= 2^-p * largest < 2^14, or 0. While more than three quarters of a token's activations that are not zero are
// less than 2^-18 of the largest, too few digits would be left to them. So the largest ones are left out here and in gs_prepare,
// and gs_tile multiplies them in float32.
kernel void gs_peak(constant GsArgs& a [[buffer(0)]], device const float* x [[buffer(2)]], device GsToken* info [[buffer(5)]],
                    uint token [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 all[32];
    device const float* from = x + size_t(token) * a.k;
    float high = 0.0f, low = INFINITY;  // the largest number, and the smallest of the largest of each four but 0
    for (uint j = 4 * t; j < uint(a.k); j += 4096) {
        const float4 v = abs(float4(*(device const packed_float4*)(from + j)));
        const float most = max(max(v.x, v.y), max(v.z, v.w));
        high = max(high, most);
        if (LARGE_APART && most > 0.0f) low = min(low, most);
    }
    const float2 part(simd_max(high), LARGE_APART ? simd_min(low) : 0.0f);
    if (lane == 0) all[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float peak = simd_max(all[lane].x), large = 0.0f;
    // Were more than three quarters small, there would be four with nothing else: nearly always this saves counting them
    if (LARGE_APART && simd_min(all[lane].y) < peak * 0x1p-18f && peak < INFINITY)
        for (;;) {
            int2 count = 0;  // of numbers that are not zero, and of small ones
            float rest = 0.0f;
            for (uint j = 4 * lane; j < uint(a.k); j += 128) {
                const float4 v = abs(float4(*(device const packed_float4*)(from + j))), r = select(v, 0.0f, v >= peak * 0.125f);
                const int4 there = int4(v > 0.0f), small = there & int4(v < peak * 0x1p-18f);
                count += int2(there.x + there.y + there.z + there.w, small.x + small.y + small.z + small.w);
                rest = max(rest, max(max(r.x, r.y), max(r.z, r.w)));
            }
            count = simd_sum(count);
            if (4 * count.y <= 3 * count.x) break;
            large = peak * 0.125f, peak = simd_max(rest);
        }
    if (lane == 0) info[token] = {peak > 0.0f ? int(as_type<uint>(peak) >> 23) - 127 - 13 : 0, large};
}

// A simdgroup takes 128 activations of a token. Behind those of all tokens come the sums of each SUMS of them.
kernel void gs_prepare(constant GsArgs& a [[buffer(0)]], device const float* x [[buffer(2)]], device half* out [[buffer(4)]],
                       device GsToken* info [[buffer(5)]], uint2 at [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const int j = at.x * 128 + 4 * lane, e = info[at.y].exponent;
    if (j >= a.k) return;  // k is a multiple of 32, so every group of 8 lanes is here or not
    const size_t i = size_t(at.y) * a.k + j, plane = size_t(a.m) * a.k;
    float4 v = float4(*(device const packed_float4*)(x + i));
    if (LARGE_APART && info[at.y].large > 0.0f) {
        const bool4 large = abs(v) >= info[at.y].large;
        const uint steps = simd_or(any(large) ? 1u << lane / 4 : 0u);
        if (lane == 0) ((device uint*)(info + a.m))[size_t(at.y) * GS_MASKS(a.k) + at.x] = steps;
        v = select(v, 0.0f, large);
    }
    v = times_power(v, -e);
    const half4 first = half4(v);
    *(device packed_half4*)(out + i) = first;
    if (ROUNDED) return;
    *(device packed_half4*)(out + plane + i) = half4(v - float4(first));  // the difference is exact
    if (SUMS == 0) return;
    float s = quad_sum(dot(v, 1.0f));
    if (SUMS == 32) s += simd_shuffle_xor(s, ushort(4));
    if (4 * lane % SUMS == 0) ((device float*)(out + 2 * plane))[i / SUMS] = s;
}

// ---- A few tokens ----

// Four simdgroups share the columns of R rows, 8 or 16 of a strip; R lanes have a row each, and 16 columns at a time.
template <int M, int R>
kernel void gs_few(constant GsArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]],
                   device float* y [[buffer(3)]], uint at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr int TURNS = 32 / R;  // of 16 columns, that a simdgroup takes at once
    threadgroup float parts[4][M][R];
    const uint r = at * R + lane % R, strip = r / 16, row = r % 16;
    float sum[M];
    UNROLL
    for (int i = 0; i < M; ++i) sum[i] = 0.0f;
    device const uchar* codes = w + a.w.codes + size_t(strip) * a.w.steps * (32 * BITS);
    for (int s = TURNS * sg + lane / R; s < a.w.steps; s += 4 * TURNS) {
        const Group g = group_of(w, a.w, strip, row, s);
        const uint4 q = load_codes(codes + s * (32 * BITS), row);
        float4 v[4];
        UNROLL
        for (int c = 0; c < 4; ++c) v[c] = weigh(g, whole<float4>(q[c]));
        UNROLL
        for (int i = 0; i < M; ++i) {
            device const packed_float4* from = (device const packed_float4*)(x + size_t(i) * a.k + s * 16);
            sum[i] += (dot(v[0], float4(from[0])) + dot(v[1], float4(from[1]))) + (dot(v[2], float4(from[2])) + dot(v[3], float4(from[3])));
        }
    }
    UNROLL
    for (int i = 0; i < M; ++i) {
        float s = sum[i] + simd_shuffle_xor(sum[i], ushort(16));
        if (R == 8) s += simd_shuffle_xor(s, ushort(8));
        if (lane < uint(R)) parts[sg][i][lane] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < uint(R) && int(r) < a.n)
        UNROLL
        for (int i = 0; i < M; ++i)
            y[size_t(i) * a.n + r] = (parts[0][i][lane] + parts[1][i][lane]) + (parts[2][i][lane] + parts[3][i][lane]);
}

// ---- Tiles ----

typedef dextents<int, 2> Size;
typedef array<int, 2> Stride;
typedef tensor<device half, Size, tensor_inline> Left;
typedef tensor<threadgroup half, Size, tensor_inline> Right;

// G simdgroups decode 32 rows by C columns together, and each multiplies them with T tokens.
template <int G, int T, int C>
kernel void gs_tile(constant GsArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x_float [[buffer(2)]],
                    device float* y [[buffer(3)]], device half* x_all [[buffer(4)]], device const GsToken* info [[buffer(5)]],
                    uint3 at [[threadgroup_position_in_grid]],
                    uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int R = 32, UNITS = C / 16;
    const int sg = sg_, lane = lane_, r0 = at.x * R, rows = min(R, a.n - r0), t0 = (at.y * G + sg) * T, tokens = min(T, a.m - t0);
    const int begin = at.z * a.piece, end = min(a.k, begin + a.piece);
    const size_t strip = at.x * 2 + lane / 16;
    const uint row = lane % 16;
    const int width = min(STEP, C);
    threadgroup half4 weights[R][C / 4];
    threadgroup float of_row[UNITS][R];      // the scale of each product
    threadgroup float rests[UNITS][R];       // the offset of each SUMS columns
    threadgroup float of_token[G][UNITS][T];  // the sums of these columns' activations
    device half* x = x_all + size_t(t0) * a.k;
    device const uchar* codes = w + a.w.codes + strip * a.w.steps * (32 * BITS);
    const size_t plane = size_t(a.m) * a.k;
    device const float* x_sums = (device const float*)(x_all + 2 * plane) + t0 * size_t(a.k / max(SUMS, 1));

    constexpr auto shape =
        matmul2d_descriptor(T, R, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    auto sums = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[T];
    UNROLL
    for (ushort i = 0; i < T; ++i) total[i] = 0.0f;
#define BARRIER                                                   \
    if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);   \
    else simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j0 = begin; j0 < end; j0 += C) {
        const int columns = min(C, end - j0);
        if (lane < rows) {
            UNROLL
            for (int u = sg; u < UNITS; u += G) {  // 16 columns of a row
                if (16 * u >= columns) break;
                const int step = j0 / 16 + u;
                const uint4 q = load_codes(codes + step * (32 * BITS), row);
                Group g = group_of(w, a.w, strip, row, step);
                if (ROUNDED) {
                    g.scale = float(half(g.scale)), g.bias = float(half(g.bias));
                    UNROLL
                    for (int c = 0; c < 4; ++c) weights[lane][4 * u + c] = half4(weigh(g, whole<float4>(q[c])));
                    continue;
                }
                g = centred(g);
                const half zero = half(g.zero), small = half(g.small);
                UNROLL
                for (int c = 0; c < 4; ++c) {
                    const half4 v = whole<half4>(q[c]) - zero;
                    weights[lane][4 * u + c] = FOLDED ? small * v : v;
                }
                if (16 * u % width == 0) of_row[16 * u / width][lane] = FOLDED ? g.large : g.scale;
                if (SUMS != 0 && 16 * u % max(SUMS, 16) == 0) rests[16 * u / max(SUMS, 16)][lane] = g.bias;
            }
        }
        if (SUMS != 0 && lane < tokens)
            UNROLL
            for (int i = 0; i < UNITS; ++i)
                if (i * SUMS < columns) of_token[sg][i][lane] = x_sums[lane * size_t(a.k / max(SUMS, 1)) + j0 / max(SUMS, 1) + i];
        BARRIER
        if (tokens > 0) {
            for (int c = 0; c < columns; c += width) {
                const Size size(min(width, columns - c), tokens);
                Right right((threadgroup half*)weights + c, Size(size.extent(0), rows), Stride({1, C}));
                UNROLL
                for (ushort i = 0; i < T; ++i) sums[i] = 0.0f;
                Left first(x + j0 + c, size, Stride({1, a.k}));
                product.run(first, right, sums);
                if (!ROUNDED) {
                    Left second(x + plane + j0 + c, size, Stride({1, a.k}));
                    product.run(second, right, sums);
                }
                UNROLL
                for (ushort i = 0; i < T; ++i) {
                    const float scale = ROUNDED ? 1.0f : of_row[c / width][sums.get_multidimensional_index(i)[0]];
                    total[i] = fma(scale, sums[i], total[i]);
                }
            }
            if (SUMS != 0)
                UNROLL
                for (int g = 0; g < UNITS; ++g) {
                    if (g * SUMS >= columns) break;
                    UNROLL
                    for (ushort i = 0; i < T; ++i) {
                        const auto place = sums.get_multidimensional_index(i);
                        total[i] = fma(rests[g][place[0]], of_token[sg][g][place[1]], total[i]);
                    }
                }
        }
        BARRIER
    }
    float apart[T];  // the products with the largest activations
    UNROLL
    for (ushort i = 0; i < T; ++i) apart[i] = 0.0f;
    if (LARGE_APART) {
        for (uint marked = simd_or(lane < tokens && info[t0 + lane].large > 0.0f ? 1u << lane : 0u); marked != 0; marked &= marked - 1) {
            const int token = ctz(marked);
            const float large = info[t0 + token].large;
            device const float* activations = x_float + size_t(t0 + token) * a.k;
            device const uint* masks = (device const uint*)(info + a.m) + size_t(t0 + token) * GS_MASKS(a.k);
            float sum = 0.0f;
            for (int c0 = begin / 128; c0 < GS_MASKS(end); c0 += 32) {  // each lane has the mask of 128 columns
                const uint mask = c0 + lane < GS_MASKS(end) ? masks[c0 + lane] : 0;
                for (uint lanes = simd_or(mask != 0 ? 1u << lane : 0u); lanes != 0; lanes &= lanes - 1) {
                    const uint from = ctz(lanes);
                    for (uint steps = simd_shuffle(mask, ushort(from)); steps != 0 && lane < rows; steps &= steps - 1) {
                        const int step = (c0 + from) * 8 + ctz(steps);
                        device const packed_float4* v = (device const packed_float4*)(activations + step * 16);
                        const Group g = group_of(w, a.w, strip, row, step);
                        const uint4 q = load_codes(codes + step * (32 * BITS), row);
                        UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const float4 u = float4(v[c]);
                            sum += dot(weigh(g, whole<float4>(q[c])), select(0.0f, u, abs(u) >= large));
                        }
                    }
                }
            }
            threadgroup float* shared = of_token[sg][0];  // no longer needed for the sums
            shared[lane] = sum;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL
            for (ushort i = 0; i < T; ++i) {
                const auto place = sums.get_multidimensional_index(i);
                if (int(place[1]) == token) apart[i] = shared[place[0]];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device float* out = y + (at.z * size_t(a.m) + t0) * a.n + r0;
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = sums.get_multidimensional_index(i);
        if (int(place[0]) >= rows || int(place[1]) >= tokens) continue;
        const int e = info[t0 + place[1]].exponent;
        out[size_t(place[1]) * a.n + place[0]] = total[i] * power(e / 2) * power(e - e / 2) + apart[i];
    }
}

kernel void gs_add(constant GsArgs& a [[buffer(0)]], device float* y [[buffer(3)]], device const float* parts [[buffer(6)]],
                   uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (int p = 0; p < a.pieces; ++p) s += parts[p * (size_t(a.m) * a.n) + i];
    y[i] = s;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define FEW(m) KERNEL("gs_few_" #m "_8", gs_few<m, 8>) KERNEL("gs_few_" #m "_16", gs_few<m, 16>)
FEW(1) FEW(2) FEW(3) FEW(4) FEW(5) FEW(6) FEW(7) FEW(8)
#define TILE(g, t, c) KERNEL("gs_tile_" #g "_" #t, gs_tile<g, t, c>)
TILE(1, 16, 64) TILE(1, 32, 64) TILE(2, 32, 128) TILE(4, 32, 128)
