// Attention over a key/value cache on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// kv_attention_metal.h.
//
// The positions are cut into pieces. A threadgroup takes some queries and one piece, and computes the logits,
// their exponentials and the weighted sum of the values in one walk over it. kva_merge adds the pieces up; with
// a single piece the walk writes the output.
// - Few queries, kva_scan: the heads of a group read each key and value once. float32 multiply-adds.
// - Many, kva_tile: 32 positions by up to 32 tokens of a head at a time with the tensor operations of the M5,
//   which read queries, keys and values where they lie, all in float32.
//
// An exponential is kept as e^s = 2^i e^f. The sums of a query have a power of two in front, which grows with
// the largest i seen so far; growing it multiplies by a power of two, which is exact. So neither the order in
// which logits rise nor the pieces cost any accuracy.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "kv_attention_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int K_TYPE [[function_constant(0)]];
constant int V_TYPE [[function_constant(1)]];
constant int NOTHING = -(1 << 28);  // the exponent of a sum that has seen nothing yet

// Of token i: its own position, and the first it sees.
inline int position(constant KvaArgs& a, int i) { return a.n - a.m + i; }
inline int from(constant KvaArgs& a, int i) { return a.window ? max(0, position(a, i) - a.window + 1) : 0; }

// 2^e for e <= 0; zero where float32 has no normal number for it
inline float power(int e) { return e < -126 ? 0.0f : as_type<float>(uint(e + 127) << 23); }

// e^s = 2^i * the result, which is between 0.7 and 1.42. |s| up to a million.
inline float exponential(float s, thread int& i) {
    const float k = rint(s * 1.44269504f);
    float f = fma(k, -0x1.62e4p-1f, s);  // ln 2 in two parts, the first with few bits
    f = fma(k, -0x1.7f7d1cp-20f, f);
    i = int(k);
    float p = 1.0f / 5040.0f;
    p = fma(p, f, 1.0f / 720.0f);
    p = fma(p, f, 1.0f / 120.0f);
    p = fma(p, f, 1.0f / 24.0f);
    p = fma(p, f, 1.0f / 6.0f);
    p = fma(p, f, 0.5f);
    p = fma(p, f, 1.0f);
    return fma(p, f, 1.0f);
}

// ---- Few queries ----

constant int GROUPS = 4;  // simdgroups in a threadgroup

// The lane's J channels of row `row` = position * kv_heads + head: J consecutive ones, two or four of them a
// load where J allows it.
template <int J, typename E, typename E2, typename E4>
inline void fetch(device const E* p, thread E* x) {
    if (J % 4 == 0) {
        UNROLL
        for (int j = 0; j < J; j += 4) {
            const E4 four = *(device const E4*)(p + j);
            x[j] = four.x, x[(j + 1) % J] = four.y, x[(j + 2) % J] = four.z, x[(j + 3) % J] = four.w;
        }
    } else if (J % 2 == 0) {
        UNROLL
        for (int j = 0; j < J; j += 2) {
            const E2 two = *(device const E2*)(p + j);
            x[j] = two.x, x[(j + 1) % J] = two.y;
        }
    } else {
        UNROLL
        for (int j = 0; j < J; ++j) x[j] = p[j];
    }
}
template <int TYPE, int J>
inline void load(device const uchar* data, device const half* scales, size_t row, int lane, thread float* x) {
    const size_t at = row * (32 * J) + lane * J;
    if (TYPE == KVA_F32) {
        fetch<J, float, float2, float4>((device const float*)data + at, x);
    } else if (TYPE == KVA_F16) {
        half h[J];
        fetch<J, half, half2, half4>((device const half*)data + at, h);
        UNROLL
        for (int j = 0; j < J; ++j) x[j] = float(h[j]);
    } else if (TYPE == KVA_BF16) {
        ushort b[J];
        fetch<J, ushort, ushort2, ushort4>((device const ushort*)data + at, b);
        UNROLL
        for (int j = 0; j < J; ++j) x[j] = as_type<float>(uint(b[j]) << 16);
    } else {
        char c[J];
        fetch<J, char, char2, char4>((device const char*)data + at, c);
        const float d = float(scales[row * J + lane * J / 32]);
        UNROLL
        for (int j = 0; j < J; ++j) x[j] = float(c[j]) * (32 % J == 0 ? d : float(scales[row * J + (lane * J + j) / 32]));
    }
}
template <int J>
inline void load(int type, device const uchar* data, device const half* scales, size_t row, int lane, thread float* x) {
    if (type == KVA_F32) load<KVA_F32, J>(data, scales, row, lane, x);
    else if (type == KVA_F16) load<KVA_F16, J>(data, scales, row, lane, x);
    else if (type == KVA_BF16) load<KVA_BF16, J>(data, scales, row, lane, x);
    else load<KVA_Q8_0, J>(data, scales, row, lane, x);
}

// Every lane has a term of each of N sums, N a power of two up to 32 -> the sum number lane / (32 / N).
template <int N, int H = 16>
inline float reduce(thread const float* v, int lane) {
    if constexpr (H == 0) {
        return v[0];
    } else if constexpr (N == 1) {
        const float one = v[0] + simd_shuffle_xor(v[0], ushort(H));
        return reduce<1, H / 2>(&one, lane);
    } else {
        const bool upper = lane & H;
        float w[N / 2];
        UNROLL
        for (int i = 0; i < N / 2; ++i) {
            const float give = upper ? v[i] : v[i + N / 2], keep = upper ? v[i + N / 2] : v[i];
            w[i] = keep + simd_shuffle_xor(give, ushort(H));
        }
        return reduce<N / 2, H / 2>(w, lane);
    }
}

// Queries are numbered within a head of the cache: the heads of the first token that use it, those of the next ...
template <int J, int R>
kernel void kva_scan(constant KvaArgs& a [[buffer(0)]], device const float* q_all [[buffer(1)]], device const uchar* k_data [[buffer(2)]],
                     device const half* k_scales [[buffer(3)]], device const uchar* v_data [[buffer(4)]],
                     device const half* v_scales [[buffer(5)]], device float* y [[buffer(6)]], device float* part [[buffer(7)]],
                     device KvaHead* part_head [[buffer(8)]], uint3 at [[threadgroup_position_in_grid]],
                     uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int KEYS = J > 4 ? 4 : 8, N = KEYS * R, SETS = N > 32 ? N / 32 : 1, EACH = N / SETS, WIDTH = 32 * J;
    constexpr int SAME = 32 / EACH;  // lanes with the same logit
    threadgroup float sums[GROUPS][R][WIDTH];
    threadgroup KvaHead heads[GROUPS][R];
    const int sg = sg_, lane = lane_, kv = at.z, group = a.heads / a.kv_heads;
    const int r0 = at.y * R, rows = min(R, a.m * group - r0);
    const int begin = max(a.first + int(at.x) * a.piece, from(a, r0 / group));
    const int end = min(a.first + int(at.x + 1) * a.piece, position(a, (r0 + rows - 1) / group) + 1);

    float q[R][J], acc[R][J];
    UNROLL
    for (int r = 0; r < R; ++r) {
        const int token = (r0 + r) / group, head = kv * group + (r0 + r) % group;
        device const float* p = q_all + (size_t(token) * a.heads + head) * WIDTH + lane * J;
        UNROLL
        for (int j = 0; j < J; ++j) {
            q[r][j] = r < rows ? p[j] * a.scale : 0.0f;
            acc[r][j] = 0.0f;
        }
    }
    // The lane's own logits: [set][number], number = key * R + query within the set.
    const int number = lane / SAME, own = number % R, token = (r0 + own) / group;
    const int own_from = own < rows ? from(a, token) : 0, own_to = own < rows ? position(a, token) : -1;
    int exponent = NOTHING;  // of the lane's own query; its other lanes have the same
    float sum = 0.0f;

    for (int j0 = begin + sg * KEYS; j0 < end; j0 += GROUPS * KEYS) {
        float k[KEYS][J], v[KEYS][J];
        UNROLL
        for (int i = 0; i < KEYS; ++i) {  // past the end the last row once more, whose weight will be zero
            const size_t row = size_t(min(j0 + i, end - 1)) * a.kv_heads + kv;
            load<J>(K_TYPE, k_data, k_scales, row, lane, k[i]);
            load<J>(V_TYPE, v_data, v_scales, row, lane, v[i]);
        }
        float w[SETS];
        int e[SETS], most = NOTHING;
        UNROLL
        for (int set = 0; set < SETS; ++set) {
            float term[EACH];
            UNROLL
            for (int i = 0; i < EACH; ++i) {
                term[i] = 0.0f;
                UNROLL
                for (int j = 0; j < J; ++j) term[i] = fma(q[i % R][j], k[set * (EACH / R) + i / R][j], term[i]);
            }
            const int key = j0 + set * (EACH / R) + number / R;
            w[set] = exponential(reduce<EACH>(term, lane), e[set]);
            if (key < own_from || key > own_to || key >= end) w[set] = 0.0f, e[set] = NOTHING;
            most = max(most, e[set]);
        }
        for (int h = SAME * R; h < 32; h *= 2) most = max(most, simd_shuffle_xor(most, ushort(h)));
        const float shrink = most > exponent ? power(exponent - most) : 1.0f;
        exponent = max(exponent, most);
        sum *= shrink;
        UNROLL
        for (int r = 0; r < R; ++r) {
            const float d = simd_shuffle(shrink, ushort(r * SAME));
            UNROLL
            for (int j = 0; j < J; ++j) acc[r][j] *= d;
        }
        UNROLL
        for (int set = 0; set < SETS; ++set) {
            w[set] *= power(e[set] - exponent);
            sum += w[set];
            UNROLL
            for (int i = 0; i < EACH; ++i) {
                const float x = simd_shuffle(w[set], ushort(i * SAME));
                UNROLL
                for (int j = 0; j < J; ++j) acc[i % R][j] = fma(x, v[set * (EACH / R) + i / R][j], acc[i % R][j]);
            }
        }
    }

    for (int h = SAME * R; h < 32; h *= 2) sum += simd_shuffle_xor(sum, ushort(h));
    if (number < R && lane % SAME == 0) heads[sg][own] = {exponent, sum};
    UNROLL
    for (int r = 0; r < R; ++r)
        UNROLL
        for (int j = 0; j < J; ++j) sums[sg][r][lane * J + j] = acc[r][j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = sg; r < rows; r += GROUPS) {
        KvaHead all = {NOTHING, 0.0f};
        UNROLL
        for (int g = 0; g < GROUPS; ++g) all.exponent = max(all.exponent, heads[g][r].exponent);
        float f[GROUPS];
        UNROLL
        for (int g = 0; g < GROUPS; ++g) f[g] = power(heads[g][r].exponent - all.exponent), all.sum += heads[g][r].sum * f[g];
        const size_t out = size_t((r0 + r) / group) * a.heads + kv * group + (r0 + r) % group;
        const size_t place = size_t(at.x) * a.m * a.heads + out;
        for (int c = lane; c < WIDTH; c += 32) {
            float s = 0.0f;
            UNROLL
            for (int g = 0; g < GROUPS; ++g) s += sums[g][r][c] * f[g];
            if (a.pieces == 1) y[out * WIDTH + c] = s / all.sum;
            else part[place * WIDTH + c] = s;
        }
        if (lane == 0 && a.pieces > 1) part_head[place] = all;
    }
}

// ---- Many queries ----

constant int STEP = 32;  // positions taken together

template <typename E>
using Matrix = tensor<device E, dextents<int, 2>, tensor_inline>;
typedef tensor<threadgroup float, dextents<int, 2>, tensor_inline> Weights;

// A simdgroup computes T tokens of a head over one piece.
template <int J, int T>
kernel void kva_tile(constant KvaArgs& a [[buffer(0)]], device float* q_all [[buffer(1)]], device uchar* k_data [[buffer(2)]],
                     device const half* k_scales [[buffer(3)]], device uchar* v_data [[buffer(4)]],
                     device const half* v_scales [[buffer(5)]], device float* y [[buffer(6)]], device float* part [[buffer(7)]],
                     device KvaHead* part_head [[buffer(8)]], uint3 at [[threadgroup_position_in_grid]],
                     uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int WIDTH = 32 * J, ELEMENTS = T, KEYS = T * STEP / 32;  // what a lane has of T sums of 32 channels, and of T x STEP logits
    constexpr int NK = dynamic_extent;
    threadgroup float logits[T][STEP], weights[T][STEP], down[T];
    threadgroup KvaHead head_of[T];
    const int lane = lane_, head = at.z, kv = head / (a.heads / a.kv_heads);
    const int t0 = at.y * T, tokens = min(T, a.m - t0);
    const int begin = max(a.first + int(at.x) * a.piece, from(a, t0));
    const int end = min(a.first + int(at.x + 1) * a.piece, position(a, t0 + tokens - 1) + 1);

    // T by 32 results: logits, and 32 channels of the sums
    constexpr auto for_logits = matmul2d_descriptor(T, STEP, WIDTH, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto for_codes = matmul2d_descriptor(T, STEP, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto for_values = matmul2d_descriptor(T, 32, NK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<for_logits, execution_simdgroup> times_keys;
    matmul2d<for_codes, execution_simdgroup> times_codes;
    matmul2d<for_values, execution_simdgroup> times_values;

    const int row_stride = a.kv_heads * WIDTH;  // of the caches
    device float* q = q_all + (size_t(t0) * a.heads + head) * WIDTH;
    float acc[J][ELEMENTS];
    UNROLL
    for (int j = 0; j < J; ++j)
        UNROLL
        for (int i = 0; i < ELEMENTS; ++i) acc[j][i] = 0.0f;
    // A lane has KEYS of the logits of one token.
    const int own = lane % T, first_key = lane / T * KEYS;
    const int own_from = own < tokens ? from(a, t0 + own) : 0, own_to = own < tokens ? min(position(a, t0 + own), end - 1) : -1;
    int exponent = NOTHING;
    float sum = 0.0f;

    for (int j0 = begin; j0 < end; j0 += STEP) {
        const int keys = min(STEP, end - j0);
        const size_t row = size_t(j0) * a.kv_heads + kv;
        const array<int, 2> stride({1, row_stride});
        Weights out((threadgroup float*)logits, dextents<int, 2>(STEP, T), array<int, 2>({1, STEP}));
        if (K_TYPE == KVA_Q8_0) {
            auto s = times_codes.template get_destination_cooperative_tensor<Matrix<float>, Matrix<int8_t>, float>();
            float total[KEYS];
            UNROLL
            for (int i = 0; i < KEYS; ++i) total[i] = 0.0f;
            for (int j = 0; j < J; ++j) {
                Matrix<float> left(q + 32 * j, dextents<int, 2>(32, tokens), array<int, 2>({1, a.heads * WIDTH}));
                Matrix<int8_t> right((device int8_t*)k_data + row * WIDTH + 32 * j, dextents<int, 2>(32, keys), stride);
                times_codes.run(left, right, s);
                UNROLL
                for (ushort i = 0; i < KEYS; ++i) {
                    const int key = min(int(s.get_multidimensional_index(i)[0]), keys - 1);
                    total[i] = fma(float(k_scales[(row + size_t(key) * a.kv_heads) * J + j]), s[i], total[i]);
                }
            }
            UNROLL
            for (ushort i = 0; i < KEYS; ++i) {
                const auto place = s.get_multidimensional_index(i);
                logits[place[1]][place[0]] = total[i];
            }
        } else {
            Matrix<float> left(q, dextents<int, 2>(WIDTH, tokens), array<int, 2>({1, a.heads * WIDTH}));
            const dextents<int, 2> size(WIDTH, keys);
#define TIMES_KEYS(E)                                                                                            \
    {                                                                                                            \
        Matrix<E> right((device E*)k_data + row * WIDTH, size, stride);                                          \
        auto s = times_keys.template get_destination_cooperative_tensor<Matrix<float>, Matrix<E>, float>();      \
        times_keys.run(left, right, s);                                                                          \
        s.store(out);                                                                                            \
    }
            if (K_TYPE == KVA_F32) TIMES_KEYS(float)
            else if (K_TYPE == KVA_F16) TIMES_KEYS(half)
            else TIMES_KEYS(bfloat)
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float w[KEYS];
        int e[KEYS], most = NOTHING;
        UNROLL
        for (int i = 0; i < KEYS; ++i) {
            const int key = j0 + first_key + i;
            w[i] = exponential(logits[own][first_key + i] * a.scale, e[i]);
            if (key < own_from || key > own_to) w[i] = 0.0f, e[i] = NOTHING;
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
            weights[own][first_key + i] = w[i];
        }
        sum = fma(sum, shrink, s);
        if (lane < T) down[lane] = shrink;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        Weights left((threadgroup float*)weights, dextents<int, 2>(keys, T), array<int, 2>({1, STEP}));
#define TIMES_VALUES(E)                                                                                          \
    {                                                                                                            \
        auto s = times_values.template get_destination_cooperative_tensor<Weights, Matrix<E>, float>();          \
        for (int j = 0; j < J; ++j) {                                                                            \
            Matrix<E> right((device E*)v_data + row * WIDTH + 32 * j, dextents<int, 2>(32, keys), stride);       \
            times_values.run(left, right, s);                                                                    \
            for (ushort i = 0; i < ELEMENTS; ++i) acc[j][i] = fma(acc[j][i], down[s.get_multidimensional_index(i)[1]], s[i]); \
        }                                                                                                        \
    }
        if (V_TYPE == KVA_F32) TIMES_VALUES(float)
        else if (V_TYPE == KVA_F16) TIMES_VALUES(half)
        else if (V_TYPE == KVA_BF16) TIMES_VALUES(bfloat)
        else {
            auto s = times_values.template get_destination_cooperative_tensor<Weights, Matrix<int8_t>, float>();
            for (int j = 0; j < J; ++j) {
                UNROLL
                for (int i = 0; i < KEYS; ++i) {
                    const int key = min(first_key + i, keys - 1);
                    weights[own][first_key + i] = w[i] * float(v_scales[(row + size_t(key) * a.kv_heads) * J + j]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                Matrix<int8_t> right((device int8_t*)v_data + row * WIDTH + 32 * j, dextents<int, 2>(32, keys), stride);
                times_values.run(left, right, s);
                UNROLL
                for (ushort i = 0; i < ELEMENTS; ++i) acc[j][i] = fma(acc[j][i], down[s.get_multidimensional_index(i)[1]], s[i]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int h = T; h < 32; h *= 2) sum += simd_shuffle_xor(sum, ushort(h));
    if (lane < T) head_of[lane] = {exponent, sum};
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const size_t before = size_t(at.x) * a.m * a.heads;  // the queries of earlier pieces
    auto s = times_values.template get_destination_cooperative_tensor<Weights, Matrix<half>, float>();
    UNROLL
    for (ushort i = 0; i < ELEMENTS; ++i) {
        const auto place = s.get_multidimensional_index(i);
        const int token = place[1];
        if (token >= tokens) continue;
        const size_t out = (size_t(t0 + token) * a.heads + head) * WIDTH + place[0];
        UNROLL
        for (int j = 0; j < J; ++j) {
            if (a.pieces == 1) y[out + 32 * j] = acc[j][i] / head_of[token].sum;
            else part[before * WIDTH + out + 32 * j] = acc[j][i];
        }
    }
    if (a.pieces > 1 && lane < tokens) part_head[before + size_t(t0 + lane) * a.heads + head] = head_of[lane];
}

// ---- The sum of the pieces ----

kernel void kva_merge(constant KvaArgs& a [[buffer(0)]], device float* y [[buffer(6)]], device const float* part [[buffer(7)]],
                      device const KvaHead* part_head [[buffer(8)]], uint3 at [[thread_position_in_grid]]) {
    const size_t all = size_t(a.m) * a.heads, out = size_t(at.z) * a.heads + at.y;
    int most = NOTHING;
    for (int p = 0; p < a.pieces; ++p) most = max(most, part_head[p * all + out].exponent);
    float sum = 0.0f, s = 0.0f;
    for (int p = 0; p < a.pieces; ++p) {
        const KvaHead h = part_head[p * all + out];
        const float f = power(h.exponent - most);
        sum = fma(h.sum, f, sum);
        s = fma(part[(p * all + out) * a.dim + at.x], f, s);
    }
    y[out * a.dim + at.x] = s / sum;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define WIDTH_OF(J)                                                                 \
    KERNEL("kva_scan_" #J "_1", kva_scan<J, 1>) KERNEL("kva_scan_" #J "_2", kva_scan<J, 2>) \
    KERNEL("kva_scan_" #J "_4", kva_scan<J, 4>) \
    KERNEL("kva_tile_" #J "_16", kva_tile<J, 16>) KERNEL("kva_tile_" #J "_32", kva_tile<J, 32>)
#define EIGHT_ROWS(J) KERNEL("kva_scan_" #J "_8", kva_scan<J, 8>)
EIGHT_ROWS(1) EIGHT_ROWS(2) EIGHT_ROWS(3) EIGHT_ROWS(4) EIGHT_ROWS(5) EIGHT_ROWS(6) EIGHT_ROWS(7)
WIDTH_OF(1) WIDTH_OF(2) WIDTH_OF(3) WIDTH_OF(4) WIDTH_OF(5) WIDTH_OF(6) WIDTH_OF(7) WIDTH_OF(8)
