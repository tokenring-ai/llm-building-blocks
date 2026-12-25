// Attention with Transformer-XL's relative positions on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// transformer_xl_attention_metal.h.
//
// tx_queries adds the two biases to the queries. Then a simdgroup takes 16 rows of a head as queries, and a piece of the keys. It walks
// over them, 32 at a time, with the tensor operations of the M5, which read everything where it lies, all in float32. tx_merge adds the pieces
// up; with a single piece the walk writes the output.
//
// The 32 keys of a step lie at 32 + T - 1 distances from T queries. All but 32 of them came up in the step before: so a step multiplies the
// queries with 32 rows of `pos`, uses each result where its key is, and keeps those that belong to keys of the next step.
//
// An exponential is kept as e^s = 2^i e^f. The sums of a row have a power of two in front, which grows with the largest i seen so
// far; growing it multiplies by a power of two, which is exact. So neither the order in which logits rise nor the pieces cost any
// accuracy. The values of each 32 keys are added up apart and then join the others, which keeps sums over thousands of keys from drifting.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "transformer_xl_attention_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int DIM [[function_constant(0)]];
constant int T = TX_TILE;           // rows of a tile
constant int STEP = 32;             // keys taken together
constant int NOTHING = -(1 << 28);  // the exponent of a sum that has seen nothing yet

// 2^e for e <= 0; zero where float32 has no normal number for it
inline float power(int e) { return e < -126 ? 0.0f : as_type<float>(uint(e + 127) << 23); }

// e^s = 2^i * the result, which is between 0.7 and 1.42. |s| up to a million. The hardware's exp2 is accurate enough for |f| <= 0.5.
inline float exponential(float s, thread int& i) {
    const float k = rint(s * 0x1.715476p+0f);
    i = int(k);
    return fast::exp2(fma(s, 0x1.4ae0c0p-26f, fma(s, 0x1.715476p+0f, -k)));  // s log2(e) - k, the logarithm in two parts
}

kernel void tx_queries(constant TxArgs& a [[buffer(0)]], device const float* q [[buffer(1)]], device const float* u [[buffer(5)]],
                       device const float* v_bias [[buffer(6)]], device float* biased [[buffer(8)]], uint2 at [[thread_position_in_grid]]) {
    const size_t width = size_t(a.heads) * a.dim, i = at.y * width + at.x;
    if (int(at.y) >= a.valid) return;
    biased[i] = q[i] + u[at.x];
    biased[a.n * width + i] = q[i] + v_bias[at.x];
}

typedef tensor<device float, dextents<int, 2>, tensor_inline> Matrix;
typedef tensor<threadgroup float, dextents<int, 2>, tensor_inline> Weights;

// N columns of a tile's sums, of which a lane has T N / 32. The last columns of a row get a product of their size: one of 32 columns would
// take as long for 8.
constant int LAST = (DIM - 1) % 32 / 8 * 8 + 8;
template <int N>
struct Columns {
    static constexpr constant matmul2d_descriptor shape = matmul2d_descriptor(T, N, int(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);

    // sums = down * sums + weights * values
    static void add(threadgroup float* weights, int keys, device float* values, int columns, int stride, threadgroup const float* down, thread float* sums) {
        matmul2d<shape, execution_simdgroup> product;
        auto s = product.template get_destination_cooperative_tensor<Weights, Matrix, float>();
        Weights left(weights, dextents<int, 2>(keys, T), array<int, 2>({1, STEP}));
        Matrix right(values, dextents<int, 2>(columns, keys), array<int, 2>({1, stride}));
        product.run(left, right, s);
        UNROLL
        for (ushort i = 0; i < T * N / 32; ++i) sums[i] = fma(sums[i], down[s.get_multidimensional_index(i)[1]], s[i]);
    }
    // Writes them, times `by`, to the first `rows` rows of `to`.
    static void store(thread const float* sums, threadgroup const float* by, int rows, device float* to, int columns, int stride) {
        matmul2d<shape, execution_simdgroup> product;
        auto s = product.template get_destination_cooperative_tensor<Weights, Matrix, float>();
        UNROLL
        for (ushort i = 0; i < T * N / 32; ++i) {
            const auto place = s.get_multidimensional_index(i);
            const int c = place[0], row = place[1];
            if (row < rows && c < columns) to[size_t(row) * stride + c] = sums[i] * by[row];
        }
    }
};
// For the 32 columns from 32 j on, or as many as there are.
#define COLUMNS(call) (j + 1 < J || LAST == 32 ? Columns<32>::call : LAST == 8 ? Columns<8>::call : LAST == 16 ? Columns<16>::call : Columns<24>::call)

// A simdgroup computes T rows of a head over one piece. DIM is at most 32 J.
template <int J>
kernel void tx_tile(constant TxArgs& a [[buffer(0)]], device float* k_all [[buffer(2)]], device float* v_all [[buffer(3)]],
                    device float* pos [[buffer(4)]], device float* y [[buffer(7)]], device float* biased [[buffer(8)]],
                    device float* part [[buffer(9)]], device TxHead* part_head [[buffer(10)]],
                    uint3 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int KEYS = T * STEP / 32;  // what a lane has of T x STEP logits
    threadgroup float logits[T][STEP], next[T][STEP], down[T];  // the logits become the weights in the same place
    const int lane = lane_, head = at.z, r0 = at.y * T, rows = min(T, a.valid - r0), stride = a.heads * DIM;
    if (at.x == 0 && rows < T)  // padding
        for (int i = max(rows, 0) * DIM + lane; i < T * DIM && r0 + i / DIM < a.n; i += 32)
            y[size_t(r0 + i / DIM) * stride + head * DIM + i % DIM] = 0.0f;
    if (rows <= 0) return;
    // A lane has KEYS of the logits of one row.
    const int own = lane % T, first_key = lane / T * KEYS;
    const int begin = at.x * a.piece, end = min(begin + a.piece, a.valid);

    constexpr auto for_logits = matmul2d_descriptor(T, STEP, 32 * J, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<for_logits, execution_simdgroup> times_rows;

    const array<int, 2> strides({1, stride});
    device float* mine = biased + size_t(r0) * stride + head * DIM;
    Matrix with_u(mine, dextents<int, 2>(DIM, rows), strides);
    Matrix with_v(mine + size_t(a.n) * stride, dextents<int, 2>(DIM, rows), strides);

    // The products with the 32 rows of `pos` from d0 on. Seen from row i of the tile, the first of them belongs to key i of the
    // step (`now`: added to its logit), and those from key 32 on to the next step.
    const auto positions = [&](int d0, bool now) {
        const int skip = clamp(-d0, 0, STEP), count = min(STEP, 2 * a.n - 1 - d0) - skip;
        auto s = times_rows.template get_destination_cooperative_tensor<Matrix, Matrix, float>();
        if (count > 0) {
            Matrix right(pos + size_t(d0 + skip) * stride + head * DIM, dextents<int, 2>(DIM, count), strides);
            times_rows.run(with_v, right, s);
        }
        UNROLL
        for (ushort i = 0; i < KEYS; ++i) {
            const auto place = s.get_multidimensional_index(i);  // all are written: those that are no distance get 0
            const int c = place[0], row = place[1], key = (c + skip) % STEP + row;
            const float b = c < count ? s[i] : 0.0f;
            if (key >= STEP) next[row][key - STEP] = b;
            else if (now) logits[row][key] += b;
        }
    };
    float sums[J][T];
    UNROLL
    for (int j = 0; j < J; ++j)
        UNROLL
        for (int i = 0; i < T; ++i) sums[j][i] = 0.0f;
    int exponent = NOTHING;
    float sum = 0.0f;

    const int zero = a.n - 1 - r0;  // the row of `pos` for the tile's first row and key 0
    if (begin < end) positions(zero + begin - STEP, false);
    for (int j0 = begin; j0 < end; j0 += STEP) {
        const int keys = min(STEP, end - j0);
        const size_t first = size_t(j0) * stride + head * DIM;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            Matrix right(k_all + first, dextents<int, 2>(DIM, keys), strides);
            auto s = times_rows.template get_destination_cooperative_tensor<Matrix, Matrix, float>();
            times_rows.run(with_u, right, s);
            UNROLL
            for (ushort i = 0; i < KEYS; ++i) {
                const auto place = s.get_multidimensional_index(i);
                const int key = place[0], row = place[1];
                logits[row][key] = s[i] + (row > 0 && key < row ? next[row][key] : 0.0f);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        positions(zero + j0, true);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float w[KEYS];
        int e[KEYS], most = NOTHING;
        UNROLL
        for (int i = 0; i < KEYS; ++i) {
            const int key = first_key + i;
            w[i] = exponential(logits[own][key] * a.scale, e[i]);
            if (own >= rows || key >= keys) w[i] = 0.0f, e[i] = NOTHING;
            most = max(most, e[i]);
        }
        for (int h = T; h < 32; h *= 2) most = max(most, simd_shuffle_xor(most, ushort(h)));
        const float shrink = most > exponent ? power(exponent - most) : 1.0f;
        exponent = max(exponent, most);
        float s = 0.0f;
        UNROLL
        for (int i = 0; i < KEYS; ++i) {
            w[i] *= power(e[i] - exponent);
            s += w[i];
            logits[own][first_key + i] = w[i];
        }
        sum = fma(sum, shrink, s);
        if (lane < T) down[lane] = shrink;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = 0; j < J; ++j)
            COLUMNS(add((threadgroup float*)logits, keys, v_all + first + 32 * j, min(32, DIM - 32 * j), stride, down, sums[j]));
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = T; h < 32; h *= 2) sum += simd_shuffle_xor(sum, ushort(h));
    const size_t piece = size_t(at.x) * a.n * a.heads;  // the heads of earlier pieces
    device float* to = a.pieces == 1 ? y : part + piece * DIM;
    if (lane < T) down[lane] = a.pieces > 1 ? 1.0f : 1.0f / sum;
    if (lane < rows && a.pieces > 1) part_head[piece + size_t(r0 + lane) * a.heads + head] = {exponent, sum};
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < J; ++j)
        COLUMNS(store(sums[j], down, rows, to + size_t(r0) * stride + head * DIM + 32 * j, min(32, DIM - 32 * j), stride));
}

kernel void tx_merge(constant TxArgs& a [[buffer(0)]], device float* y [[buffer(7)]], device const float* part [[buffer(9)]],
                     device const TxHead* part_head [[buffer(10)]], uint3 at [[thread_position_in_grid]]) {
    const size_t all = size_t(a.n) * a.heads, out = size_t(at.z) * a.heads + at.y;
    if (int(at.z) >= a.valid) return;
    int most = NOTHING;
    for (int p = 0; p < a.pieces; ++p) most = max(most, part_head[p * all + out].exponent);
    float sum = 0.0f, s = 0.0f;
    for (int p = 0; p < a.pieces; ++p) {
        const TxHead h = part_head[p * all + out];
        const float f = power(h.exponent - most);
        sum = fma(h.sum, f, sum);
        s = fma(part[(p * all + out) * a.dim + at.x], f, s);
    }
    y[out * a.dim + at.x] = s / sum;
}

#define WIDTH_OF(J) template [[host_name("tx_tile_" #J)]] kernel decltype(tx_tile<J>) tx_tile<J>;
WIDTH_OF(1) WIDTH_OF(2) WIDTH_OF(3) WIDTH_OF(4) WIDTH_OF(5) WIDTH_OF(6) WIDTH_OF(7) WIDTH_OF(8)
