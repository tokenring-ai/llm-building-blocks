// From hidden states to queries, keys and values on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// attention_input_metal.h.
//
// - A few tokens: one dispatch, whose threadgroups share out the rows of all three matrices. It norms x on the way; the norm's
//   factor comes after the products, which are linear. A threadgroup has two groups of rows: those that turn together, so that it
//   turns them itself. Norms of heads need a second dispatch, and from 3 to 6 tokens on x is mostly normed in one before.
// - More: the norm and the split of the activations; tiles, of all three matrices in one dispatch again; the heads.
//
// Compile with -fmetal-math-mode=safe: the split needs its differences exact.
#include "attention_input_metal.h"

constant bool BIAS [[function_constant(1)]];
constant bool HEAD_NORM [[function_constant(2)]];
constant int TURN [[function_constant(3)]];
constant bool LATER [[function_constant(4)]];
constant bool NORMED [[function_constant(5)]];  // a dispatch of its own has normed x for a few tokens
constant int H [[function_constant(8)]];
constant int HEADS [[function_constant(9)]];
constant int KV_HEADS [[function_constant(10)]];
constant int DIM [[function_constant(11)]];
constant int ROT [[function_constant(12)]];
constant float EPS [[function_constant(13)]];
constant float HEAD_EPS [[function_constant(14)]];
// Pieces of a row. If the compiler did not know their number, adding them up would take up to a third of the time for few tokens
constant int PIECES [[function_constant(15)]];
constant int PIECE = qkv_piece(H, PIECES);
constant int STRIDE = (H + 31) / 32 * 32;  // of the activations taken apart
constant int ROWS = (HEADS + 2 * KV_HEADS) * DIM;
enum { NOTHING, HALVES, NEIGHBOURS };

#define BINDINGS                                                                                                                             \
    constant QkvArgs &a [[buffer(0)]], device const uchar *wq [[buffer(1)]], device const uchar *wk [[buffer(2)]],                           \
        device const uchar *wv [[buffer(3)]], device const float *x [[buffer(4)]], device const float *norm [[buffer(5)]],                   \
        device const float *bq [[buffer(6)]], device const float *bk [[buffer(7)]], device const float *bv [[buffer(8)]],                    \
        device const float *q_norm [[buffer(9)]], device const float *k_norm [[buffer(10)]], device const int *pos [[buffer(11)]],           \
        device const float2 *rope [[buffer(12)]], device float *q [[buffer(13)]], device float *k [[buffer(14)]],                            \
        device float *v [[buffer(15)]], device half *split [[buffer(16)]], device float2 *of_token [[buffer(17)]],                           \
        device float *parts [[buffer(18)]]

inline float of_norm(float squares) { return 1.0f / sqrt(squares / float(H) + EPS); }

// One of the three matrices, and a group of `size` rows of it
struct Which {
    int w, group, rows, before;  // `before`: rows of the matrices before it
};
inline Which which_of(int group, int size) {
    const int of_q = HEADS * DIM, of_kv = KV_HEADS * DIM, first = qkv_up(of_q, size), other = qkv_up(of_kv, size);
    if (group < first) return {0, group, of_q, 0};
    group -= first;
    return group < other ? Which{1, group, of_kv, of_q} : Which{2, group - other, of_kv, of_q + of_kv};
}
#define PICK(w, first, second, third) ((w) == 0 ? (first) : (w) == 1 ? (second) : (third))

// ---- A few tokens ----

// Two groups of R rows. If rows turn by halves, the second is half a head behind the first.
inline void rows_of(Which at, int R, thread int (&r0)[2]) {
    if (TURN == HALVES && !LATER && at.w < 2) {
        const int half_ = ROT / 2, in_half = half_ / R;
        r0[0] = at.group / in_half * DIM + at.group % in_half * R, r0[1] = r0[0] + half_;
    } else {
        r0[0] = at.group * 2 * R, r0[1] = r0[0] + R;
    }
}
// The sums of R rows, 1, 2 or 4, from r0[0] and from r0[1] on, already times the norm's factor
template <int R>
inline void finish(Which at, thread const int (&r0)[2], thread float4 (&s)[2], int token, device const float* bias, device const int* pos,
                   device const float2* rope, device float* out, device float* parts) {
    if (BIAS)
        UNROLL
        for (int g = 0; g < 2; ++g)
            UNROLL
            for (int r = 0; r < R; ++r)
                if (r0[g] + r < at.rows) s[g][r] += bias[r0[g] + r];
    const bool later = LATER && at.w < 2;
    device float* to = later ? parts + size_t(token) * ROWS + at.before : out + size_t(token) * at.rows;
    device const float2* angles = rope + (TURN != NOTHING && !later && at.w < 2 ? size_t(pos[token]) * (ROT / 2) : 0);
    UNROLL
    for (int g = 0; g < 2; ++g)
        UNROLL
        for (int r = 0; r < R; ++r) {
            const int row = r0[g] + r;
            if (row >= at.rows) continue;
            float mine = s[g][r];
            if (TURN != NOTHING && !later && at.w < 2) {
                const int c = row % DIM;
                if (c < ROT) {
                    const float2 angle = angles[TURN == HALVES ? c % (ROT / 2) : c / 2];
                    const float other = TURN == HALVES ? s[1 - g][r] : s[g][r ^ 1];  // not for R = 1
                    const bool first = TURN == HALVES ? g == 0 : r % 2 == 0;
                    mine = first ? mine * angle.x - other * angle.y : other * angle.y + mine * angle.x;
                }
            }
            to[row] = mine;
        }
}
#define FINISH(R, s, token) finish<R>(at, from, s, token, PICK(at.w, bq, bk, bv), pos, rope, PICK(at.w, q, k, v), parts)

template <int M, int R>
kernel void qkv_few_strips(BINDINGS, uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shares<2, M, R, 4> shares;
    const Which at = which_of(group, 2 * R);
    int r0[2];
    rows_of(at, R, r0);
    device const uchar* const w = PICK(at.w, wq, wk, wv);
    device const uchar* const W[2] = {w, w};
    if (NORMED) few_strips<2, M, R, 4, false>(W, matrix_at(TYPE, at.rows, H), r0, (device const float*)split, norm, shares, sg, lane);
    else few_strips<2, M, R, 4, true>(W, matrix_at(TYPE, at.rows, H), r0, x, norm, shares, sg, lane);
    const int i = lane / (R / 4), four = lane % (R / 4);
    if (sg != 0 || i >= M) return;
    const float factor = NORMED ? a.factors[at.w] : a.factors[at.w] * of_norm(shares.square(i));
    float4 s[2] = {shares.sum(0, i, four) * factor, shares.sum(1, i, four) * factor};
    const int from[2] = {r0[0] + 4 * four, r0[1] + 4 * four};
    FINISH(4, s, i);
}
template <int M, int R>
kernel void qkv_few_rows(BINDINGS, uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shares<2, M, 4, 4> shares;
    const Which at = which_of(group, 2 * R);
    int from[2];
    rows_of(at, R, from);
    device const uchar* const w = PICK(at.w, wq, wk, wv);
    device const uchar* const W[2] = {w, w};
    if (NORMED) few_rows<2, M, R, 4, false>(W, matrix_at(TYPE, at.rows, H), from, (device const float*)split, norm, shares, sg, lane);
    else few_rows<2, M, R, 4, true>(W, matrix_at(TYPE, at.rows, H), from, x, norm, shares, sg, lane);
    if (sg != 0 || int(lane) >= M) return;
    const float factor = NORMED ? 1.0f : of_norm(shares.square(lane));
    float4 s[2] = {shares.sum(0, lane, 0) * factor, shares.sum(1, lane, 0) * factor};
    FINISH(R, s, lane);
}

// v[lane], without an address that would send the array to memory
template <int M>
inline float of_lane(thread const float (&v)[M], int lane) {
    float s = 0.0f;
    UNROLL
    for (int i = 0; i < M; ++i) s = lane == i ? v[i] : s;
    return s;
}
// Four simdgroups; each takes two rows of both groups, side by side in the two groups and one after the other in one
template <int M>
kernel void qkv_few_bf16(BINDINGS, uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const Which at = which_of(group, 16);
    int r0[2];
    rows_of(at, 8, r0);
    device const uchar* const w = PICK(at.w, wq, wk, wv);
    device const uchar* const W[2] = {w, w};
    float4 s[2] = {0.0f, 0.0f};
    UNROLL
    for (int pair = 0; pair < 2; ++pair) {
        const int row[2] = {min(r0[0] + int(sg) * 2 + pair, at.rows - 1), min(r0[1] + int(sg) * 2 + pair, at.rows - 1)};
        float sum[2][M], squares[M];
        if (NORMED) few_bf16<2, M, false>(W, matrix_at(TYPE, at.rows, H), row, (device const float*)split, norm, lane, sum, squares);
        else few_bf16<2, M, true>(W, matrix_at(TYPE, at.rows, H), row, x, norm, lane, sum, squares);
        const float factor = NORMED ? 1.0f : of_norm(of_lane(squares, lane));
        s[0][pair] = of_lane(sum[0], lane) * factor, s[1][pair] = of_lane(sum[1], lane) * factor;
    }
    const int from[2] = {r0[0] + int(sg) * 2, r0[1] + int(sg) * 2};
    if (int(lane) < M) FINISH(2, s, lane);
}

// ---- More tokens ----

inline float4 load_of(device const float* p, int there) {  // 4 numbers, zeros behind the first `there`
    if (there >= 4) return load4(p);
    float4 s = 0.0f;
    UNROLL
    for (int c = 0; c < 3; ++c)
        if (c < there) s[c] = p[c];
    return s;
}
// A threadgroup takes a token: first its largest activation and the sum of squares, then the split, or for a few tokens the norm.
kernel void qkv_prepare(BINDINGS, uint token [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 all[32];
    device const float* row = x + size_t(token) * H;
    float peak = 0.0f, squares = 0.0f;
    for (int j = 4 * t; j < H; j += 4096) {
        float4 s = load_of(row + j, H - j);
        squares += dot(s, s);
        s = abs(s * load_of(norm + j, H - j));
        peak = max(peak, max(max(s.x, s.y), max(s.z, s.w)));
    }
    const Split to(split, a.m, STRIDE);
    if (!NORMED && t == 0) to.again[token] = 0.0f;
    const float2 mine(simd_max(peak), simd_sum(squares));
    if (lane == 0) all[sg] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const float2 one = all[lane];
    const int e = exponent_of(simd_max(one.x));
    const float inverse = of_norm(simd_sum(one.y)), down_by = power(-e);
    if (t == 0) of_token[token] = float2(power(e) * inverse, 0.0f);
    if (NORMED) {
        for (int j = 4 * t; j < H; j += 4096) {
            const float4 v = load_of(row + j, H - j) * inverse * load_of(norm + j, H - j);
            device float* out = (device float*)split + size_t(token) * H + j;
            if (j + 4 <= H) *(device packed_float4*)out = v;
            else
                UNROLL
                for (int c = 0; c < 3; ++c)
                    if (j + c < H) out[c] = v[c];
        }
        return;
    }
    float2 count = 0.0f;
    for (int j0 = 128 * sg; j0 < STRIDE; j0 += 4096) {
        const int j = j0 + 4 * lane, there = max(H - j, 0);
        const float4 v = load_of(row + j, there) * down_by * load_of(norm + j, there);
        if (j < STRIDE) count += split4(v, to, token, j);  // Q4_K: every group of 8 lanes is here or not
    }
    check(count, to, token, e, lane);
}

// E: of the weights
template <typename E, int G, int T, int C>
kernel void qkv_tile(BINDINGS, uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup TileMemory<E, G, T, C> memory;
    const Which at = which_of(group.x, 32);
    const int t0 = (group.y * G + sg) * T, begin = group.z * PIECE, end = min(H, begin + PIECE);
    const bool later = LATER && (PIECES > 1 || at.w < 2);
    const size_t all = ROWS;
    device float* to = later ? parts + group.z * size_t(a.m) * all + at.before : PICK(at.w, q, k, v);
    const size_t next = later ? all : at.rows;
    device const float* bias = PICK(at.w, bq, bk, bv);
    tile<E, half, G, T, C>(memory, PICK(at.w, wq, wk, wv), matrix_at(TYPE, at.rows, H), at.group * 32, begin, end, t0, min(T, a.m - t0),
                            Split(split, a.m, STRIDE, x, norm), sg, lane, [&](int token, int row, float sum) {
        sum *= a.factors[at.w] * of_token[token].x;
        if (BIAS && begin == 0) sum += bias[row];
        to[token * next + row] = sum;
    });
}

// A simdgroup finishes a head of a token: the sum of its pieces, the norm and the rotation. The last heads, if any, are the values'.
kernel void qkv_heads(BINDINGS, uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int head = at.x, w = head < HEADS ? 0 : head < HEADS + KV_HEADS ? 1 : 2, first = PICK(w, 0, HEADS, HEADS + KV_HEADS);
    const size_t all = ROWS;
    device const float* from = parts + at.y * all + head * size_t(DIM);
    const auto sum_of = [&](int c) {
        float s = from[c];
        for (int p = 1; p < PIECES; ++p) s += from[p * (a.m * all) + c];
        return s;
    };
    device const float* scale = w == 0 ? q_norm : k_norm;
    float factor = 1.0f;
    if (HEAD_NORM && w < 2) {
        float squares = 0.0f;
        for (int c = lane; c < DIM; c += 32) {
            const float s = sum_of(c);
            squares += s * s;
        }
        factor = 1.0f / sqrt(simd_sum(squares) / float(DIM) + HEAD_EPS);
    }
    const auto normed = [&](int c) { return HEAD_NORM && w < 2 ? sum_of(c) * factor * scale[c] : sum_of(c); };
    device float* to = PICK(w, q, k, v) + (size_t(at.y) * PICK(w, HEADS, KV_HEADS, KV_HEADS) + head - first) * DIM;
    for (int c = lane; c < DIM; c += 32) {
        float s = normed(c);
        if (TURN != NOTHING && w < 2 && c < ROT) {
            const int half_ = ROT / 2, pair = TURN == HALVES ? c % half_ : c / 2;
            const bool one = TURN == HALVES ? c < half_ : c % 2 == 0;
            const float2 angle = rope[size_t(pos[at.y]) * half_ + pair];
            const float other = normed(TURN == HALVES ? (one ? c + half_ : c - half_) : c ^ 1);
            s = one ? s * angle.x - other * angle.y : other * angle.y + s * angle.x;
        }
        to[c] = s;
    }
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define FEW(m) KERNEL("qkv_few_strips_" #m "_4", qkv_few_strips<m, 4>) KERNEL("qkv_few_strips_" #m "_8", qkv_few_strips<m, 8>) KERNEL("qkv_few_bf16_" #m "_8", qkv_few_bf16<m>)
#define FEW_ROWS(m, r) KERNEL("qkv_few_rows_" #m "_" #r, qkv_few_rows<m, r>)
FEW(1) FEW(2) FEW(3) FEW(4) FEW(5) FEW(6) FEW(7) FEW(8)
FEW_ROWS(3, 1) FEW_ROWS(4, 1) FEW_ROWS(5, 1) FEW_ROWS(6, 1) FEW_ROWS(7, 1) FEW_ROWS(8, 1)
FEW_ROWS(1, 4) FEW_ROWS(2, 4) FEW_ROWS(3, 2) FEW_ROWS(4, 2) FEW_ROWS(5, 2) FEW_ROWS(6, 2) FEW_ROWS(7, 2) FEW_ROWS(8, 2)
#define TILE(kind, e, g, t) KERNEL("qkv_tile_" kind "_" #g "_" #t, qkv_tile<e, g, t, 64>)
#define TILES(kind, e) TILE(kind, e, 2, 16) TILE(kind, e, 4, 16) TILE(kind, e, 2, 32) TILE(kind, e, 4, 32)
TILES("strips", half)
TILE("bf16", bfloat, 1, 16) TILE("bf16", bfloat, 1, 32) TILE("bf16", bfloat, 4, 16) TILE("bf16", bfloat, 4, 32)
