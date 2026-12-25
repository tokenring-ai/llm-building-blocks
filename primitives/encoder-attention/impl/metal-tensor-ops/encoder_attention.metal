// Attention of a vision encoder on Metal: 2D rotary positions, and attention without a causal mask. Formulas and shapes: ../../SPEC.md.
// How to dispatch: encoder_attention_metal.h.
//
// rotate: a thread takes up to four pairs of channels of a row. The angle is the same for all heads, so it goes over them with one sine
// and cosine.
//
// attend: a simdgroup takes 16 rows of a head as queries, and a piece of the keys. It walks over them, 32 at a time, with the
// tensor operations of the M5, which read queries, keys and values where they lie, all in float32. ea_merge adds the pieces up; with a
// single piece the walk writes the output.
//
// An exponential is kept as e^s = 2^i e^f. The sums of a row have a power of two in front, which grows with the largest i seen so
// far; growing it multiplies by a power of two, which is exact. So neither the order in which logits rise nor the pieces cost any
// accuracy. The values of each 32 keys are added up apart and then join the others, which keeps sums over thousands of keys from drifting.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "encoder_attention_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

// ---- rotate ----

constant uint HEADS [[function_constant(0)]];
constant uint PAIRS [[function_constant(1)]];  // of a head
constant uint HALF [[function_constant(2)]];   // pairs of a section
constant bool ADJACENT [[function_constant(3)]];
constant bool FOUR = HALF % 4 == 0;  // pairs a thread takes: 4, or 1

// Sine and cosine of t, up to 2^24 or so: t less a multiple k of pi / 2, in three parts, and two polynomials for what is left.
inline float4 sincos4(float4 t, thread float4& cosine) {
    const float4 k = rint(t * 0x1.45f306p-1f);
    float4 r = fma(k, -0x1.921fb4p+0f, t);
    r = fma(k, -0x1.4442d0p-24f, r);
    r = fma(k, -0x1.846988p-48f, r);
    const float4 r2 = r * r;
    float4 s = fma(r2, 2.86567956e-6f, -1.98559923e-4f);
    s = fma(s, r2, 8.33338592e-3f);
    s = fma(s, r2, -1.66666672e-1f);
    s = fma(s * r2, r, r);
    float4 c = fma(r2, 2.44677067e-5f, -1.38877297e-3f);
    c = fma(c, r2, 4.16666567e-2f);
    c = fma(c, r2, -0.5f);
    c = fma(c, r2, 1.0f);
    const int4 quarter = int4(k);
    const bool4 odd = (quarter & 1) != 0;
    const uint4 flip_s = uint4(quarter & 2) << 30, flip_c = uint4((quarter + 1) & 2) << 30;
    cosine = as_type<float4>(as_type<uint4>(select(c, s, odd)) ^ flip_c);
    return as_type<float4>(as_type<uint4>(select(s, c, odd)) ^ flip_s);
}

kernel void ea_rotate(constant EaRotation& a [[buffer(0)]], device float* x [[buffer(1)]], device const packed_int2* pos [[buffer(2)]],
                      device const float* freq [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    const uint j = at.x * (FOUR ? 4 : 1), section = j / HALF * HALF;  // pairs before this section
    const uint4 pair = FOUR ? j + uint4(0, 1, 2, 3) : j;
    const float2 p = float2(int2(pos[at.y]));
    const float4 f = FOUR ? float4(*(device const packed_float4*)(freq + j)) : float4(freq[j]);
    float4 cosine;
    const float4 sine = sincos4(f * select(float4(p.y), float4(p.x), pair < a.split), cosine);
    device float* row = x + size_t(at.y) * HEADS * 2 * PAIRS;
    for (uint h = 0; h < HEADS; ++h, row += 2 * PAIRS) {
        if (ADJACENT) {
            if (FOUR) {
                device packed_float4* to = (device packed_float4*)(row + 2 * j);
                const float4 v0 = to[0], v1 = to[1];
                const float4 u = float4(v0.xz, v1.xz), v = float4(v0.yw, v1.yw);
                const float4 a0 = fma(u, cosine, -(v * sine)), b0 = fma(u, sine, v * cosine);
                to[0] = float4(a0.x, b0.x, a0.y, b0.y);
                to[1] = float4(a0.z, b0.z, a0.w, b0.w);
            } else {
                const float u = row[2 * j], v = row[2 * j + 1];
                row[2 * j] = fma(u, cosine.x, -(v * sine.x));
                row[2 * j + 1] = fma(u, sine.x, v * cosine.x);
            }
        } else {
            device float* first = row + section + j;  // section * width + i, where j counts `section` pairs, half as many channels, too
            if (FOUR) {
                device packed_float4* pa = (device packed_float4*)first;
                device packed_float4* pb = (device packed_float4*)(first + HALF);
                const float4 u = *pa, v = *pb;
                *pa = fma(u, cosine, -(v * sine));
                *pb = fma(u, sine, v * cosine);
            } else {
                const float u = first[0], v = first[HALF];
                first[0] = fma(u, cosine.x, -(v * sine.x));
                first[HALF] = fma(u, sine.x, v * cosine.x);
            }
        }
    }
}

// ---- attend ----

constant int DIM [[function_constant(4)]];
constant int T = EA_TILE;           // rows of a tile
constant int STEP = 32;              // keys taken together
constant int NOTHING = -(1 << 28);   // the exponent of a sum that has seen nothing yet

// 2^e for e <= 0; zero where float32 has no normal number for it
inline float power(int e) { return e < -126 ? 0.0f : as_type<float>(uint(e + 127) << 23); }

// e^s = 2^i * the result, which is between 0.7 and 1.42. |s| up to a million. The hardware's exp2 is accurate enough for |f| <= 0.5.
inline float exponential(float s, thread int& i) {
    const float k = rint(s * 0x1.715476p+0f);
    i = int(k);
    return fast::exp2(fma(s, 0x1.4ae0c0p-26f, fma(s, 0x1.715476p+0f, -k)));  // s log2(e) - k, the logarithm in two parts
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
kernel void ea_tile(constant EaAttend& a [[buffer(0)]], device float* q_all [[buffer(1)]], device float* k_all [[buffer(2)]],
                    device float* v_all [[buffer(3)]], device const int* begins [[buffer(4)]], device const int* ends [[buffer(5)]],
                    device float* y [[buffer(6)]], device float* part [[buffer(7)]], device EaHead* part_head [[buffer(8)]],
                    uint3 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int KEYS = T * STEP / 32;  // what a lane has of T x STEP logits
    threadgroup float logits[T][STEP], down[T];  // the logits become the weights in the same place
    const int lane = lane_, head = at.z, r0 = at.y * T, rows = min(T, a.n - r0);
    // A lane has KEYS of the logits of one row.
    const int own = lane % T, first_key = lane / T * KEYS;
    int own_begin = own < rows ? 0 : a.n, own_end = own < rows ? a.n : 0, begin = 0, end = a.n;
    if (a.ranges) {
        if (own < rows) own_begin = begins[r0 + own], own_end = ends[r0 + own];
        if (own_begin >= own_end) own_begin = a.n, own_end = 0;
        begin = simd_min(own_begin), end = simd_max(own_end);
    }
    begin += int(at.x) * a.piece;
    end = min(end, begin + a.piece);

    constexpr auto for_logits = matmul2d_descriptor(T, STEP, 32 * J, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<for_logits, execution_simdgroup> times_keys;

    const int stride = a.heads * DIM;
    const array<int, 2> strides({1, stride});
    Matrix queries(q_all + size_t(r0) * stride + head * DIM, dextents<int, 2>(DIM, rows), strides);
    float sums[J][T];
    UNROLL
    for (int j = 0; j < J; ++j)
        UNROLL
        for (int i = 0; i < T; ++i) sums[j][i] = 0.0f;
    int exponent = NOTHING;
    float sum = 0.0f;

    for (int j0 = begin; j0 < end; j0 += STEP) {
        const int keys = min(STEP, end - j0);
        const size_t first = size_t(j0) * stride + head * DIM;
        {
            Matrix right(k_all + first, dextents<int, 2>(DIM, keys), strides);
            Weights out((threadgroup float*)logits, dextents<int, 2>(STEP, T), array<int, 2>({1, STEP}));
            auto s = times_keys.template get_destination_cooperative_tensor<Matrix, Matrix, float>();
            times_keys.run(queries, right, s);
            s.store(out);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float w[KEYS];
        int e[KEYS], most = NOTHING;
        UNROLL
        for (int i = 0; i < KEYS; ++i) {
            const int key = j0 + first_key + i;
            w[i] = exponential(logits[own][first_key + i] * a.scale, e[i]);
            if (key < own_begin || key >= min(own_end, end)) w[i] = 0.0f, e[i] = NOTHING;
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
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int h = T; h < 32; h *= 2) sum += simd_shuffle_xor(sum, ushort(h));
    const size_t piece = size_t(at.x) * a.n * a.heads;  // the heads of earlier pieces
    device float* to = a.pieces == 1 ? y : part + piece * DIM;
    if (lane < T) down[lane] = a.pieces > 1 ? 1.0f : sum > 0.0f ? 1.0f / sum : 0.0f;
    if (lane < rows && a.pieces > 1) part_head[piece + size_t(r0 + lane) * a.heads + head] = {exponent, sum};
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < J; ++j)
        COLUMNS(store(sums[j], down, rows, to + size_t(r0) * stride + head * DIM + 32 * j, min(32, DIM - 32 * j), stride));
}

kernel void ea_merge(constant EaAttend& a [[buffer(0)]], device float* y [[buffer(6)]], device const float* part [[buffer(7)]],
                     device const EaHead* part_head [[buffer(8)]], uint3 at [[thread_position_in_grid]]) {
    const size_t all = size_t(a.n) * a.heads, out = size_t(at.z) * a.heads + at.y;
    int most = NOTHING;
    for (int p = 0; p < a.pieces; ++p) most = max(most, part_head[p * all + out].exponent);
    float sum = 0.0f, s = 0.0f;
    for (int p = 0; p < a.pieces; ++p) {
        const EaHead h = part_head[p * all + out];
        const float f = power(h.exponent - most);
        sum = fma(h.sum, f, sum);
        s = fma(part[(p * all + out) * a.dim + at.x], f, s);
    }
    y[out * a.dim + at.x] = sum > 0.0f ? s / sum : 0.0f;
}

#define WIDTH_OF(J) template [[host_name("ea_tile_" #J)]] kernel decltype(ea_tile<J>) ea_tile<J>;
WIDTH_OF(1) WIDTH_OF(2) WIDTH_OF(3) WIDTH_OF(4) WIDTH_OF(5) WIDTH_OF(6) WIDTH_OF(7) WIDTH_OF(8)
