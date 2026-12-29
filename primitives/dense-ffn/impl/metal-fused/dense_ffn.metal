// The gated feed-forward block on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch: dense_ffn_metal.h.
//
// - A few tokens: gate and up in one dispatch, which reads x once for both, norms it on the way and ends with the activation;
//   down in a second one, which ends with the residual. The norm's factor comes after the products: they are linear. For 4 to 8
//   tokens a dispatch before these that norms x is mostly faster than norming it on the way.
// - More: tiles, with gate and up in one again. The norm and the split of the activations are one dispatch, and so are the sum of
//   the pieces of a row, the activation and its split.
//
// Compile with -fmetal-math-mode=safe: the split needs its differences exact, and ffn_bf16 defines its roundings.
#include "dense_ffn_metal.h"

constant int ACT [[function_constant(1)]];
constant bool NORM [[function_constant(2)]];
constant bool GATED [[function_constant(3)]];
constant bool ADD [[function_constant(4)]];
constant bool ROUNDED [[function_constant(5)]];  // ffn_bf16
constant bool NORMED [[function_constant(7)]];   // a dispatch of its own has normed x for a few tokens
constant int H [[function_constant(8)]];
constant int FFN [[function_constant(9)]];
constant float EPS [[function_constant(10)]];
constant float LIMIT [[function_constant(11)]];
// Pieces of a row. If the compiler did not know their number, adding them up would take up to a third of the time for few tokens
constant int IN_PIECES [[function_constant(12)]];
constant int DOWN_PIECES [[function_constant(13)]];
constant int IN_PIECE = ffn_piece(H, IN_PIECES), DOWN_PIECE = ffn_piece(FFN, DOWN_PIECES);  // their columns
constant bool TOKENS_FIRST = ffn_tokens_first(TYPE, H, FFN);
inline MatrixAt at_in() { return matrix_at(TYPE, FFN, H); }  // gate and up
inline MatrixAt at_down() { return matrix_at(TYPE, H, FFN); }
enum { SILU, GELU, GELU_TANH, SILU_CLAMPED, SILU_CLAMPED_AFTER, SWIGLU_OAI };

// ---- Between the products ----

// e^s, infinity from 2^128 and zero below 2^-126. V: float or float4.
template <typename V>
inline V exponential(V s) {
    typedef conditional_t<is_same_v<V, float>, int, vec<int, 4>> I;
    s = clamp(s, -1000.0f, 1000.0f);
    const V k = rint(s * 1.44269504f);
    V f = fma(k, V(-0x1.62e4p-1f), s);  // ln 2 in two parts, the first with few bits
    f = fma(k, V(-0x1.7f7d1cp-20f), f);
    V p = 1.0f / 5040.0f;
    p = fma(p, f, V(1.0f / 720.0f));
    p = fma(p, f, V(1.0f / 120.0f));
    p = fma(p, f, V(1.0f / 24.0f));
    p = fma(p, f, V(1.0f / 6.0f));
    p = fma(p, f, V(0.5f));
    p = fma(p, f, V(1.0f));
    p = fma(p, f, V(1.0f));
    const I e = I(k);
    p *= as_type<V>((clamp(e, -126, 127) + 127) << 23);
    p = select(p, V(INFINITY), e > 127);
    return select(p, V(0.0f), e < -126);
}
template <typename V>
inline V sigmoid(V v) { return 1.0f / (1.0f + exponential(-v)); }

// The probability that a normal number is below v, with all its digits also far below 0: e^(-z^2) f(z) / 2 for z = |v| / sqrt(2)
// and f = e^(z^2) erfc(z); (1 + 2 z) f is a polynomial of (z - 2) / (z + 2), fitted for 0 <= z < 14.5.
template <typename V>
inline V normal_cdf(V v) {
    const V a = min(abs(v), 20.0f), z = a * 0.707106781f, q = (z - 2.0f) / (z + 2.0f);
    constexpr float c[11] = {1.2769783735275269f,     -0.09276380389928818f,   -0.16603216528892517f,   0.16405026614665985f,     -0.054197270423173904f, -0.008020716719329357f,
                             0.0086186733096838f, 0.0012000622227787971f, -0.0012573242420330644f, -0.00028997877961955965f, 6.554174615303054e-05f};
    V p = c[10];
    UNROLL
    for (int i = 9; i >= 0; --i) p = fma(p, q, V(c[i]));
    p /= fma(z, V(2.0f), V(1.0f));
    const V square = a * a, rest = fma(a, a, -square);  // a^2 exactly
    V e = exponential(square * -0.5f);
    e = fma(-e, rest * 0.5f, e);
    const V below = p * e * 0.5f;
    return select(below, 1.0f - below, v > 0.0f);
}
// Not min and clamp: of a NaN those make a number, and the result would not show it
template <typename V>
inline V at_most(V v, float limit) { return select(v, V(limit), v > limit); }
template <typename V>
inline V activation(V g, V u) {
    if (ACT >= SILU_CLAMPED) u = -at_most(-at_most(u, LIMIT), LIMIT);
    if (ACT == SILU_CLAMPED || ACT == SWIGLU_OAI) g = at_most(g, LIMIT);
    if (ACT == GELU) return g * normal_cdf(g) * u;
    if (ACT == GELU_TANH) return g * sigmoid(1.5957691216057308f * (g + 0.044715f * g * g * g)) * u;
    if (ACT == SWIGLU_OAI) return g * sigmoid(1.702f * g) * (u + 1.0f);
    const V s = g * sigmoid(g);
    return (ACT == SILU_CLAMPED_AFTER ? at_most(s, LIMIT) : s) * u;
}
// From the sums of gate and up. `factor`: that of the token.
template <typename V>
inline V between(constant FfnArgs& a, V g, V u, float factor) {
    if (ROUNDED) return nearest_bf16(activation(nearest_bf16(g), nearest_bf16(u)));
    return activation(g * (a.factors[0] * factor), u * (a.factors[1] * factor));
}
// y, from the sum of down. token: {what the sum is multiplied with, sigmoid of the token's gate}
template <typename V>
inline V last(constant FfnArgs& a, V d, V r, float2 token) {
    d = ROUNDED ? nearest_bf16(d) : d * (a.factors[2] * token.x);
    if (GATED) d *= token.y;
    return ADD ? r + d : d;
}
inline float of_norm(float squares) { return NORM ? 1.0f / sqrt(squares / float(H) + EPS) : 1.0f; }

#define BINDINGS                                                                                                                          \
    constant FfnArgs &a [[buffer(0)]], device const uchar *gate [[buffer(1)]], device const uchar *up [[buffer(2)]],                      \
        device const uchar *down [[buffer(3)]], device const float *x [[buffer(4)]], device const float *norm [[buffer(5)]],              \
        device const float *token_gate [[buffer(6)]], device const float *r_all [[buffer(7)]], device float *y [[buffer(8)]],             \
        device float *f [[buffer(9)]], device half *split [[buffer(10)]], device float2 *of_token [[buffer(11)]],                         \
        device float *parts [[buffer(12)]]

// ---- A few tokens ----

// The tokens' gates; one simdgroup is enough
template <int M>
inline void gates(constant FfnArgs& a, device const float* x, device const float* norm, device const float* token_gate, device float2* of_token, int lane) {
    UNROLL
    for (int i = 0; i < M; ++i) {
        float s = 0.0f, squares = 0.0f;
        for (int j = 4 * lane; j < H; j += 128) {
            float4 v = load4(x + size_t(i) * H + j);
            if (NORM) squares += dot(v, v), v *= load4(norm + j);
            s += dot(v, load4(token_gate + j));
        }
        s = simd_sum(s), squares = simd_sum(squares);
        if (lane == 0) of_token[i] = float2(1.0f, sigmoid(s * of_norm(squares)));
    }
}
inline float2 token_of(device const float2* of_token, int i) { return GATED ? of_token[i] : float2(1.0f); }

template <int M, int R>
kernel void ffn_few_in_strips(BINDINGS, uint at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shares<2, M, R, 4> shares;
    const int r0 = at * R;
    if (r0 >= FFN) {
        if (sg == 0) gates<M>(a, x, norm, token_gate, of_token, lane);
        return;
    }
    device const uchar* const W[2] = {gate, up};
    if (NORMED) few_strips<2, M, R, 4, false>(W, at_in(), r0, (device const float*)split, norm, shares, sg, lane);
    else if (NORM) few_strips<2, M, R, 4, true>(W, at_in(), r0, x, norm, shares, sg, lane);
    else few_strips<2, M, R, 4, false>(W, at_in(), r0, x, norm, shares, sg, lane);
    const int i = lane / (R / 4), four = lane % (R / 4);
    if (sg == 0 && i < M)
        *(device float4*)(f + size_t(i) * FFN + r0 + 4 * four) = between(a, shares.sum(0, i, four), shares.sum(1, i, four), NORMED ? 1.0f : of_norm(shares.square(i)));
}
template <int M, int R>
kernel void ffn_few_down_strips(BINDINGS, uint at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shares<1, M, R, 4> shares;
    const int r0 = at * R;
    device const uchar* const W[1] = {down};
    few_strips<1, M, R, 4, false>(W, at_down(), r0, f, norm, shares, sg, lane);
    const int i = lane / (R / 4), four = lane % (R / 4);
    if (sg != 0 || i >= M) return;
    const size_t to = size_t(i) * H + r0 + 4 * four;
    *(device float4*)(y + to) = last(a, shares.sum(0, i, four), ADD ? *(device const float4*)(r_all + to) : 0.0f, token_of(of_token, i));
}

template <int R>
inline void store(device float* to, float4 v) {
    if (R == 4) *(device float4*)to = v;
    else *(device float2*)to = v.xy;
}
template <int M, int R>
kernel void ffn_few_in_rows(BINDINGS, uint at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shares<2, M, 4, 4> shares;
    const int r0 = at * R;
    if (r0 >= FFN) {
        if (sg == 0) gates<M>(a, x, norm, token_gate, of_token, lane);
        return;
    }
    device const uchar* const W[2] = {gate, up};
    if (NORMED) few_rows<2, M, R, 4, false>(W, at_in(), r0, (device const float*)split, norm, shares, sg, lane);
    else if (NORM) few_rows<2, M, R, 4, true>(W, at_in(), r0, x, norm, shares, sg, lane);
    else few_rows<2, M, R, 4, false>(W, at_in(), r0, x, norm, shares, sg, lane);
    if (sg == 0 && lane < M) store<R>(f + size_t(lane) * FFN + r0, between(a, shares.sum(0, lane, 0), shares.sum(1, lane, 0), NORMED ? 1.0f : of_norm(shares.square(lane))));
}
template <int M, int R>
kernel void ffn_few_down_rows(BINDINGS, uint at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shares<1, M, 4, 4> shares;
    const int r0 = at * R;
    device const uchar* const W[1] = {down};
    few_rows<1, M, R, 4, false>(W, at_down(), r0, f, norm, shares, sg, lane);
    if (sg != 0 || lane >= M) return;
    const size_t to = size_t(lane) * H + r0;
    const float4 r = !ADD ? 0.0f : R == 4 ? load4(r_all + to) : float4(r_all[to], r_all[to + 1], 0.0f, 0.0f);
    store<R>(y + to, last(a, shares.sum(0, lane, 0), r, token_of(of_token, lane)));
}

// v[lane], without an address that would send the array to memory
template <int M>
inline float of_lane(thread const float (&v)[M], int lane) {
    float s = 0.0f;
    UNROLL
    for (int i = 0; i < M; ++i) s = lane == i ? v[i] : s;
    return s;
}
// Four simdgroups, two rows each, one after the other
template <int M>
kernel void ffn_few_in_bf16(BINDINGS, uint at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (int(at) * 8 >= FFN) {
        if (sg == 0) gates<M>(a, x, norm, token_gate, of_token, lane);
        return;
    }
    device const uchar* const W[2] = {gate, up};
    for (int row = at * 8 + sg; row < min(FFN, int(at) * 8 + 8); row += 4) {
        float sum[2][M], squares[M];
        if (ROUNDED) few_bf16<2, M, false, true>(W, at_in(), row, x, norm, lane, sum, squares);
        else if (NORMED) few_bf16<2, M, false, false>(W, at_in(), row, (device const float*)split, norm, lane, sum, squares);
        else if (NORM) few_bf16<2, M, true, false>(W, at_in(), row, x, norm, lane, sum, squares);
        else few_bf16<2, M, false, false>(W, at_in(), row, x, norm, lane, sum, squares);
        if (lane < M) f[size_t(lane) * FFN + row] = between(a, of_lane(sum[0], lane), of_lane(sum[1], lane), NORMED ? 1.0f : of_norm(of_lane(squares, lane)));
    }
}
template <int M>
kernel void ffn_few_down_bf16(BINDINGS, uint at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    device const uchar* const W[1] = {down};
    for (int row = at * 8 + sg; row < min(H, int(at) * 8 + 8); row += 4) {
        float sum[1][M], squares[M];
        few_bf16<1, M, false, false>(W, at_down(), row, f, norm, lane, sum, squares);
        const size_t to = size_t(lane) * H + row;
        if (lane < M) y[to] = last(a, of_lane(sum[0], lane), ADD ? r_all[to] : 0.0f, token_of(of_token, lane));
    }
}

// ---- More tokens ----

// A threadgroup takes a token: first its largest activation, the sum of squares for the norm and the token's gate, then the split.
// X: from x; else from the activation of the sums of gate and up.
template <bool X>
kernel void ffn_prepare(BINDINGS, uint token [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float3 all[32];
    const int columns = X ? H : FFN;
    const size_t row = size_t(token) * columns;
    const Split to(split, a.m, columns);
    float peak = 0.0f, squares = 0.0f, s = 0.0f;
    for (int j = 4 * t; j < columns; j += 4096) {
        float4 v;
        if (!X) {
            const size_t piece = size_t(a.m) * FFN;
            float4 g = 0.0f, u = 0.0f;
            for (int p = 0; p < IN_PIECES; ++p) {
                g += load4(parts + p * piece + row + j);
                u += load4(parts + (IN_PIECES + p) * piece + row + j);
            }
            v = between(a, g, u, of_token[token].x);
            if (!ROUNDED) *(device float4*)(f + row + j) = v;
        } else {
            v = load4(x + row + j);
            if (NORM) squares += dot(v, v), v *= load4(norm + j);
            if (GATED) s += dot(v, load4(token_gate + j));
        }
        if (ROUNDED) *(device ushort4*)((device ushort*)split + row + j) = ushort4(as_type<uint4>(nearest_bf16(v)) >> 16);
        const float4 size = abs(v);
        peak = max(peak, max(max(size.x, size.y), max(size.z, size.w)));
    }
    if (!ROUNDED && !(X && NORMED) && t == 0) to.again[token] = 0.0f;
    const float3 mine(simd_max(peak), simd_sum(squares), simd_sum(s));
    if (lane == 0) all[sg] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const float3 one = all[lane];
    peak = simd_max(one.x);
    const int e = ROUNDED ? 0 : exponent_of(peak);
    if (X) {
        const float inverse = of_norm(simd_sum(one.y)), gate_sum = simd_sum(one.z);
        if (t == 0) of_token[token] = float2(power(e) * inverse, GATED ? sigmoid(gate_sum * inverse) : 1.0f);
    } else if (t == 0) {
        of_token[token].x = power(e);
    }
    if (ROUNDED) return;
    if (X && NORMED) {
        const float inverse = of_norm(simd_sum(one.y));
        for (int j = 4 * t; j < columns; j += 4096) *(device float4*)((device float*)split + row + j) = load4(x + row + j) * inverse * load4(norm + j);
        return;
    }
    const float down_by = power(-e);
    float2 count = 0.0f;
    for (int j0 = 128 * sg; j0 < columns; j0 += 4096) {
        const int j = j0 + 4 * lane;
        float4 v = 0.0f;
        if (j < columns) {
            v = load4((X ? x : f) + row + j) * down_by;
            if (X && NORM) v *= load4(norm + j);
        }
        if (j < columns) count += split4(v, to, token, j);  // Q4_K: every group of 8 lanes is here or not
    }
    check(count, to, token, e, lane);
}

// E: of the weights; X: of the activations. The first IN_PIECES threadgroups in z are gate's, the others up's.
template <typename E, typename X, int G, int T, int C>
kernel void ffn_tile_in(BINDINGS, uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint3 at = TOKENS_FIRST ? group.yxz : group;  // rows, tokens, pieces
    threadgroup TileMemory<E, G, T, C> memory;
    const int t0 = (at.y * G + sg) * T, piece = int(at.z) % IN_PIECES, begin = piece * IN_PIECE, end = min(H, begin + IN_PIECE);
    device float* out = parts + at.z * size_t(a.m) * FFN;
    tile<E, X, G, T, C>(memory, int(at.z) < IN_PIECES ? gate : up, at_in(), at.x * 32, begin, end, t0, min(T, a.m - t0), Split(split, a.m, H, x, NORM ? norm : nullptr), sg, lane,
                         [&](int token, int row, float sum) { out[size_t(token) * FFN + row] = sum; });
}
template <typename E, typename X, int G, int T, int C>
kernel void ffn_tile_down(BINDINGS, uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint3 at = TOKENS_FIRST ? group.yxz : group;  // rows, tokens, pieces
    threadgroup TileMemory<E, G, T, C> memory;
    const int t0 = (at.y * G + sg) * T, begin = at.z * DOWN_PIECE, end = min(FFN, begin + DOWN_PIECE);
    tile<E, X, G, T, C>(memory, down, at_down(), at.x * 32, begin, end, t0, min(T, a.m - t0), Split(split, a.m, FFN, f), sg, lane, [&](int token, int row, float sum) {
        const size_t to = size_t(token) * H + row;
        if (DOWN_PIECES > 1) parts[at.z * (size_t(a.m) * H) + to] = sum;
        else y[to] = last(a, sum, ADD ? r_all[to] : 0.0f, of_token[token]);
    });
}
kernel void ffn_join(BINDINGS, uint2 at [[thread_position_in_grid]]) {
    const size_t to = size_t(at.y) * H + at.x;
    float s = 0.0f;
    for (int p = 0; p < DOWN_PIECES; ++p) s += parts[p * (size_t(a.m) * H) + to];
    y[to] = last(a, s, ADD ? r_all[to] : 0.0f, of_token[at.y]);
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define FEW_STRIPS(m, r) KERNEL("ffn_few_in_strips_" #m "_" #r, ffn_few_in_strips<m, r>) KERNEL("ffn_few_down_strips_" #m "_" #r, ffn_few_down_strips<m, r>)
#define FEW(m) FEW_STRIPS(m, 4) FEW_STRIPS(m, 8)
#define FEW_BF16(m) KERNEL("ffn_few_in_bf16_" #m "_8", ffn_few_in_bf16<m>) KERNEL("ffn_few_down_bf16_" #m "_8", ffn_few_down_bf16<m>)
#define FEW_ROWS(m, r) KERNEL("ffn_few_in_rows_" #m "_" #r, ffn_few_in_rows<m, r>) KERNEL("ffn_few_down_rows_" #m "_" #r, ffn_few_down_rows<m, r>)
FEW(1) FEW(2) FEW(3) FEW(4) FEW(5) FEW(6) FEW(7) FEW(8)
FEW_ROWS(1, 4) FEW_ROWS(2, 4) FEW_ROWS(3, 2) FEW_ROWS(4, 2) FEW_ROWS(5, 2) FEW_ROWS(6, 2) FEW_ROWS(7, 2) FEW_ROWS(8, 2)
FEW_BF16(1) FEW_BF16(2) FEW_BF16(3) FEW_BF16(4) FEW_BF16(5) FEW_BF16(6) FEW_BF16(7) FEW_BF16(8)
KERNEL("ffn_prepare_x", ffn_prepare<true>)
KERNEL("ffn_prepare_f", ffn_prepare<false>)
#define TILE(kind, e, x, g, t, c)                                                    \
    KERNEL("ffn_tile_in_" kind "_" #g "_" #t, ffn_tile_in<e, x, g, t, c>)     \
    KERNEL("ffn_tile_down_" kind "_" #g "_" #t, ffn_tile_down<e, x, g, t, c>)
#define TILES(kind, e, x) TILE(kind, e, x, 2, 16, 64) TILE(kind, e, x, 4, 16, 64) TILE(kind, e, x, 2, 32, 64) TILE(kind, e, x, 4, 32, 64)
TILES("strips", half, half)
TILE("bf16", bfloat, half, 1, 16, 64) TILE("bf16", bfloat, half, 1, 32, 64) TILE("bf16", bfloat, half, 4, 32, 64)
TILE("rounded", bfloat, bfloat, 1, 16, 64) TILE("rounded", bfloat, bfloat, 1, 32, 64) TILE("rounded", bfloat, bfloat, 4, 32, 64)
