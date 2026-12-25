// Attention with relative positions, a sink and a gate on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// relative_attention_metal.h.
//
// The positions are cut into pieces. A threadgroup takes some queries and one piece, and computes the logits with their
// bias, their exponentials and the weighted sum of the values in one walk over it. ra_merge adds the pieces up and does
// what comes once for each query, the sink and the gate; with a single piece the walk does that too.
// - Few tokens, ra_scan: the heads of a group read each key, value and column of the table once. float32 multiply-adds.
// - Many, ra_tile: 32 positions by up to 16 tokens of a head at a time with the tensor operations of the M5, which read
//   everything where it lies, all in float32. The distances are 47 then, of which 32 are new at each step.
//
// An exponential is kept as e^s = 2^i e^f. The sums of a query have a power of two in front, which grows with
// the largest i seen so far; growing it multiplies by a power of two, which is exact. So neither the order in
// which logits rise nor the pieces cost any accuracy.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "relative_attention_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int K_TYPE [[function_constant(0)]];
constant int V_TYPE [[function_constant(1)]];
constant int DIM [[function_constant(2)]];    // channels of a head
constant int REL [[function_constant(3)]];    // rows of the table, up to 32
constant int GROUP [[function_constant(4)]];  // heads that share keys and values
constant int NOTHING = -(1 << 28);  // the exponent of a sum that has seen nothing yet

// Of token i: its own position, and the first it sees.
inline int position(constant RaArgs& a, int i) { return a.n - a.m + i; }
inline int from(constant RaArgs& a, int i) { return a.window ? max(0, position(a, i) - a.window + 1) : 0; }
// The cache's row of a position from a.first on.
inline int row_of(constant RaArgs& a, int p) { return p < a.lap ? p - a.lap + a.cap : p - a.lap; }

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

// What the sums of a query are to be multiplied by, once the sink is in.
inline float last_factor(RaHead h, float sink) {
    int i = NOTHING;
    const float e = sink > -1e6f ? exponential(sink, i) : 0.0f;
    const int most = max(h.exponent, i);
    const float f = power(h.exponent - most);
    return f / fma(h.sum, f, e * power(i - most));
}

// ---- Few tokens ----

constant int GROUPS = 8;  // simdgroups in a threadgroup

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
    const size_t at = row * DIM + lane * J;
    if (DIM % 32) {  // the last lanes have none
        UNROLL
        for (int j = 0; j < J; ++j) {
            const size_t c = row * DIM + min(lane * J + j, DIM - 1);
            const float one = TYPE == RA_F32 ? ((device const float*)data)[c] : TYPE == RA_F16 ? float(((device const half*)data)[c])
                                             : as_type<float>(uint(((device const ushort*)data)[c]) << 16);
            x[j] = lane * J + j < DIM ? one : 0.0f;
        }
    } else if (TYPE == RA_F32) {
        fetch<J, float, float2, float4>((device const float*)data + at, x);
    } else if (TYPE == RA_F16) {
        half h[J];
        fetch<J, half, half2, half4>((device const half*)data + at, h);
        UNROLL
        for (int j = 0; j < J; ++j) x[j] = float(h[j]);
    } else if (TYPE == RA_BF16) {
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
    if (type == RA_F32) load<RA_F32, J>(data, scales, row, lane, x);
    else if (type == RA_F16) load<RA_F16, J>(data, scales, row, lane, x);
    else if (type == RA_BF16) load<RA_BF16, J>(data, scales, row, lane, x);
    else load<RA_Q8_0, J>(data, scales, row, lane, x);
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

// A threadgroup has R queries of one head of the cache: the GROUP heads of R / GROUP tokens, or R heads of one token.
template <int J, int R>
kernel void ra_scan(constant RaArgs& a [[buffer(0)]], device const float* q_all [[buffer(1)]], device const uchar* k_data [[buffer(2)]],
                    device const half* k_scales [[buffer(3)]], device const uchar* v_data [[buffer(4)]],
                    device const half* v_scales [[buffer(5)]], device float* y [[buffer(6)]], device const float* r_all [[buffer(7)]],
                    device const float* table [[buffer(8)]], device const float* sink [[buffer(9)]],
                    device const float* gate [[buffer(10)]], device float* part [[buffer(11)]], device RaHead* part_head [[buffer(12)]],
                    uint3 at [[threadgroup_position_in_grid]], uint sg_ [[simdgroup_index_in_threadgroup]],
                    uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int KEYS = J > 4 ? 4 : 8, N = KEYS * R, SETS = N > 32 ? N / 32 : 1, EACH = N / SETS, WIDTH = 32 * J;
    constexpr int SAME = 32 / EACH;  // lanes with the same logit
    threadgroup float sums[GROUPS][R][WIDTH];
    threadgroup RaHead heads[GROUPS][R];
    const int sg = sg_, lane = lane_, kv = at.z;
    const bool whole = GROUP <= R;  // tokens
    const int per = whole ? GROUP : R, chunks = whole ? 1 : (GROUP + R - 1) / R, most_tokens = whole ? R / GROUP : 1;
    const int t0 = whole ? int(at.y) * most_tokens : int(at.y) / chunks, h0 = whole ? 0 : int(at.y) % chunks * R;
    const int tokens = min(most_tokens, a.m - t0);
    const auto lives = [&](int r) { return r / per < tokens && h0 + r % per < GROUP; };
    const auto query = [&](int r) { return size_t(t0 + r / per) * a.heads + kv * GROUP + h0 + r % per; };
    const int begin = max(a.base + int(at.x) * a.piece, from(a, t0));
    const int end = min(a.base + int(at.x + 1) * a.piece, position(a, t0 + tokens - 1) + 1);

    float q[R][J], acc[R][J], rel[R];
    UNROLL
    for (int r = 0; r < R; ++r) {
        const bool live = lives(r);
        const size_t i = live ? query(r) : 0;
        rel[r] = live && lane < REL ? r_all[i * REL + min(lane, REL - 1)] : 0.0f;
        UNROLL
        for (int j = 0; j < J; ++j) {
            const int c = lane * J + j;
            q[r][j] = live && c < DIM ? q_all[i * DIM + min(c, DIM - 1)] * a.scale : 0.0f;
            acc[r][j] = 0.0f;
        }
    }
    // The lane's own logits: [set][number], number = key * R + query within the set.
    const int number = lane / SAME, own = number % R, token = t0 + own / per;
    const int own_from = lives(own) ? from(a, token) : 0, own_to = lives(own) ? position(a, token) : -1;
    int exponent = NOTHING;  // of the lane's own query; its other lanes have the same
    float sum = 0.0f;
    device const float* column = table + size_t(min(lane, REL - 1)) * a.extent;

    for (int j0 = begin + sg * KEYS; j0 < end; j0 += GROUPS * KEYS) {
        float k[KEYS][J], v[KEYS][J], bias[R][KEYS];
        UNROLL
        for (int i = 0; i < KEYS; ++i) {  // past the end the last row once more, whose weight will be zero
            const size_t row = size_t(row_of(a, min(j0 + i, end - 1))) * a.kv_heads + kv;
            load<J>(K_TYPE, k_data, k_scales, row, lane, k[i]);
            load<J>(V_TYPE, v_data, v_scales, row, lane, v[i]);
            UNROLL
            for (int b = 0; b < R; ++b) {
                if (b >= most_tokens) continue;
                const int d = position(a, t0 + b) - (j0 + i);
                bias[b][i] = lane < REL && d >= 0 && d < a.extent ? column[d] : 0.0f;
            }
        }
        float w[SETS];
        int e[SETS], most = NOTHING;
        UNROLL
        for (int set = 0; set < SETS; ++set) {
            float term[EACH];
            UNROLL
            for (int i = 0; i < EACH; ++i) {
                term[i] = rel[i % R] * bias[i % R / per][set * (EACH / R) + i / R];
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
    for (int r = sg; r < R; r += GROUPS) {
        if (!lives(r)) continue;
        RaHead all = {NOTHING, 0.0f};
        UNROLL
        for (int g = 0; g < GROUPS; ++g) all.exponent = max(all.exponent, heads[g][r].exponent);
        float f[GROUPS];
        UNROLL
        for (int g = 0; g < GROUPS; ++g) f[g] = power(heads[g][r].exponent - all.exponent), all.sum += heads[g][r].sum * f[g];
        const size_t out = query(r), place = size_t(at.x) * a.m * a.heads + out;
        const float factor = a.pieces == 1 ? last_factor(all, sink[out]) : 0.0f;
        for (int c = lane; c < DIM; c += 32) {
            float s = 0.0f;
            UNROLL
            for (int g = 0; g < GROUPS; ++g) s += sums[g][r][c] * f[g];
            if (a.pieces == 1) y[out * DIM + c] = s * factor * gate[out * DIM + c];
            else part[place * DIM + c] = s;
        }
        if (lane == 0 && a.pieces > 1) part_head[place] = all;
    }
}

// ---- Many tokens ----

constant int STEP = 32;  // positions taken together

template <typename E>
using Matrix = tensor<device E, dextents<int, 2>, tensor_inline>;
typedef tensor<threadgroup float, dextents<int, 2>, tensor_inline> Weights;

// A simdgroup computes T tokens of a head over one piece.
template <int J>
kernel void ra_tile(constant RaArgs& a [[buffer(0)]], device float* q_all [[buffer(1)]], device uchar* k_data [[buffer(2)]],
                     device const half* k_scales [[buffer(3)]], device uchar* v_data [[buffer(4)]],
                     device const half* v_scales [[buffer(5)]], device float* y [[buffer(6)]], device float* r_all [[buffer(7)]],
                     device float* table [[buffer(8)]], device const float* sink [[buffer(9)]], device const float* gate [[buffer(10)]],
                     device float* part [[buffer(11)]], device RaHead* part_head [[buffer(12)]], uint3 at [[threadgroup_position_in_grid]],
                     uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int T = RA_TOKENS, WIDTH = 32 * J, ELEMENTS = T, KEYS = T * STEP / 32;  // what a lane has of T sums of 32 channels, and of T x STEP logits
    constexpr int NK = int(dynamic_extent);
    // The logits become the weights in the same place: with twice the memory a GPU core holds half as many threadgroups.
    threadgroup float logits[T][STEP], next_bias[T][STEP], down[T];
    threadgroup auto& weights = logits;
    threadgroup RaHead head_of[T];
    const int lane = lane_, head = at.z, kv = head / GROUP;
    const int t0 = at.y * T, tokens = min(T, a.m - t0);
    const int begin = max(a.base + int(at.x) * a.piece, from(a, t0));
    const int end = min(a.base + int(at.x + 1) * a.piece, position(a, t0 + tokens - 1) + 1);

    // T by 32 results: logits, and 32 channels of the sums
    constexpr auto for_logits = matmul2d_descriptor(T, STEP, WIDTH, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto for_codes = matmul2d_descriptor(T, STEP, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto for_values = matmul2d_descriptor(T, 32, NK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<for_logits, execution_simdgroup> times_keys;
    matmul2d<for_codes, execution_simdgroup> times_codes;
    matmul2d<for_values, execution_simdgroup> times_values;

    const int row_stride = a.kv_heads * DIM;  // of the caches
    device float* q = q_all + (size_t(t0) * a.heads + head) * DIM;

    // Adds the bias of the 32 distances from zero - 31 on, where `zero` is the distance of the step's first key from the first token.
    // For token i these are the keys i to i + 31 of the step: those from 32 on are for the next one.
    constexpr auto for_bias = matmul2d_descriptor(T, STEP, NK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<for_bias, execution_simdgroup> times_table;
    const auto distances = [&](int zero, bool now) {
        const int d0 = zero - 31, c0 = clamp(-d0, 0, STEP), count = min(STEP, a.extent - d0) - c0;
        auto s = times_table.template get_destination_cooperative_tensor<Matrix<float>, Matrix<float>, float>();
        if (count > 0) {
            Matrix<float> left(r_all + (size_t(t0) * a.heads + head) * REL, dextents<int, 2>(REL, tokens), array<int, 2>({1, a.heads * REL}));
            Matrix<float> right(table + d0 + c0, dextents<int, 2>(count, REL), array<int, 2>({1, a.extent}));
            times_table.run(left, right, s);
        }
        UNROLL
        for (ushort i = 0; i < KEYS; ++i) {
            const auto place = s.get_multidimensional_index(i);  // all are written: those that are no distance get 0
            const int c = place[0], token = place[1];
            const int key = token + 31 - (c + c0) % STEP;
            const float b = c < count ? s[i] : 0.0f;
            if (key >= STEP) next_bias[token][key - STEP] = b;
            else if (now) logits[token][key] += b;
        }
    };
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

    // Steps begin at a.base + 32 i, where rows that follow each other in the cache do; the first may begin later.
    const int start = begin - (begin - a.base) % STEP;
    if (begin < end) distances(position(a, t0) - start + STEP, false);
    for (int step = start; step < end; step += STEP) {
        const int j0 = max(step, begin), keys = min(step + STEP, end) - j0, skip = j0 - step;
        const size_t row = size_t(row_of(a, j0)) * a.kv_heads + kv;
        const array<int, 2> stride({1, row_stride});
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const auto put = [&](int token, int key, float x) {
            key = (key + skip) % STEP;
            logits[token][key] = fma(x, a.scale, next_bias[token][key]);
        };
        if (K_TYPE == RA_Q8_0) {
            auto s = times_codes.template get_destination_cooperative_tensor<Matrix<float>, Matrix<int8_t>, float>();
            float total[KEYS];
            UNROLL
            for (int i = 0; i < KEYS; ++i) total[i] = 0.0f;
            for (int j = 0; j < J; ++j) {
                Matrix<float> left(q + 32 * j, dextents<int, 2>(32, tokens), array<int, 2>({1, a.heads * DIM}));
                Matrix<int8_t> right((device int8_t*)k_data + row * DIM + 32 * j, dextents<int, 2>(32, keys), stride);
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
                put(place[1], place[0], total[i]);
            }
        } else {
            Matrix<float> left(q, dextents<int, 2>(DIM, tokens), array<int, 2>({1, a.heads * DIM}));
            const dextents<int, 2> size(DIM, keys);
#define TIMES_KEYS(E)                                                                                            \
    {                                                                                                            \
        Matrix<E> right((device E*)k_data + row * DIM, size, stride);                                            \
        auto s = times_keys.template get_destination_cooperative_tensor<Matrix<float>, Matrix<E>, float>();      \
        times_keys.run(left, right, s);                                                                          \
        UNROLL                                                                                                   \
        for (ushort i = 0; i < KEYS; ++i) {                                                                      \
            const auto place = s.get_multidimensional_index(i);                                                  \
            put(place[1], place[0], s[i]);                                                                       \
        }                                                                                                        \
    }
            if (K_TYPE == RA_F32) TIMES_KEYS(float)
            else if (K_TYPE == RA_F16) TIMES_KEYS(half)
            else TIMES_KEYS(bfloat)
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        distances(position(a, t0) - step, true);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float w[KEYS];
        int e[KEYS], most = NOTHING;
        UNROLL
        for (int i = 0; i < KEYS; ++i) {
            const int key = step + first_key + i;
            w[i] = exponential(logits[own][first_key + i], e[i]);
            if (key < own_from || key > min(own_to, j0 + keys - 1)) w[i] = 0.0f, e[i] = NOTHING;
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

        Weights left((threadgroup float*)weights + skip, dextents<int, 2>(keys, T), array<int, 2>({1, STEP}));
#define TIMES_VALUES(E)                                                                                          \
    {                                                                                                            \
        auto s = times_values.template get_destination_cooperative_tensor<Weights, Matrix<E>, float>();          \
        for (int j = 0; j < J; ++j) {                                                                            \
            Matrix<E> right((device E*)v_data + row * DIM + 32 * j, dextents<int, 2>(min(32, DIM - 32 * j), keys), stride); \
            times_values.run(left, right, s);                                                                    \
            for (ushort i = 0; i < ELEMENTS; ++i) acc[j][i] = fma(acc[j][i], down[s.get_multidimensional_index(i)[1]], s[i]); \
        }                                                                                                        \
    }
        if (V_TYPE == RA_F32) TIMES_VALUES(float)
        else if (V_TYPE == RA_F16) TIMES_VALUES(half)
        else if (V_TYPE == RA_BF16) TIMES_VALUES(bfloat)
        else {
            auto s = times_values.template get_destination_cooperative_tensor<Weights, Matrix<int8_t>, float>();
            for (int j = 0; j < J; ++j) {
                UNROLL
                for (int i = 0; i < KEYS; ++i) {
                    const int key = clamp(first_key + i - skip, 0, keys - 1);
                    weights[own][first_key + i] = w[i] * float(v_scales[(row + size_t(key) * a.kv_heads) * J + j]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                Matrix<int8_t> right((device int8_t*)v_data + row * DIM + 32 * j, dextents<int, 2>(32, keys), stride);
                times_values.run(left, right, s);
                UNROLL
                for (ushort i = 0; i < ELEMENTS; ++i) acc[j][i] = fma(acc[j][i], down[s.get_multidimensional_index(i)[1]], s[i]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int h = T; h < 32; h *= 2) sum += simd_shuffle_xor(sum, ushort(h));
    if (lane < T) {
        head_of[lane] = {exponent, sum};
        if (lane < tokens) down[lane] = last_factor({exponent, sum}, sink[size_t(t0 + lane) * a.heads + head]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const size_t before = size_t(at.x) * a.m * a.heads;  // the queries of earlier pieces
    auto s = times_values.template get_destination_cooperative_tensor<Weights, Matrix<half>, float>();
    UNROLL
    for (ushort i = 0; i < ELEMENTS; ++i) {
        const auto place = s.get_multidimensional_index(i);
        const int token = place[1];
        if (token >= tokens) continue;
        const size_t row = size_t(t0 + token) * a.heads + head;
        UNROLL
        for (int j = 0; j < J; ++j) {
            const int c = place[0] + 32 * j;
            if (c >= DIM) continue;
            if (a.pieces == 1) y[row * DIM + c] = acc[j][i] * down[token] * gate[row * DIM + c];
            else part[(before + row) * DIM + c] = acc[j][i];
        }
    }
    if (a.pieces > 1 && lane < tokens) part_head[before + size_t(t0 + lane) * a.heads + head] = head_of[lane];
}

// ---- The sum of the pieces ----

kernel void ra_merge(constant RaArgs& a [[buffer(0)]], device float* y [[buffer(6)]], device const float* sink [[buffer(9)]],
                     device const float* gate [[buffer(10)]], device const float* part [[buffer(11)]],
                     device const RaHead* part_head [[buffer(12)]], uint3 at [[thread_position_in_grid]]) {
    const size_t all = size_t(a.m) * a.heads, out = size_t(at.z) * a.heads + at.y;
    RaHead total = {NOTHING, 0.0f};
    for (int p = 0; p < a.pieces; ++p) total.exponent = max(total.exponent, part_head[p * all + out].exponent);
    float s = 0.0f;
    for (int p = 0; p < a.pieces; ++p) {
        const RaHead h = part_head[p * all + out];
        const float f = power(h.exponent - total.exponent);
        total.sum = fma(h.sum, f, total.sum);
        s = fma(part[(p * all + out) * a.dim + at.x], f, s);
    }
    y[out * a.dim + at.x] = s * last_factor(total, sink[out]) * gate[out * a.dim + at.x];
}

// ---- prepare ----

// A number as the cache's type holds it; halves to even.
inline void store(device uchar* data, int type, size_t i, float x) {
    if (type == RA_F32) ((device float*)data)[i] = x;
    else if (type == RA_F16) ((device half*)data)[i] = half(x);
    else ((device ushort*)data)[i] = ushort((as_type<uint>(x) + 0x7fff + (as_type<uint>(x) >> 16 & 1)) >> 16);
}

inline float sigmoid(float x) {
    int i;
    const float e = exponential(clamp(-x, -200.0f, 200.0f), i);
    return i > 0 ? power(-i) / (power(-i) + e) : 1.0f / (1.0f + e * power(i));
}

// A lane has up to 8 channels.
#define EACH_CHANNEL(n) UNROLL for (int j = 0; j < 8; ++j) if (32 * j + lane < n)

// Normalises to `most` (clip) or to a mean square of 1, then stores: a vector of keys or values.
inline void put(device const float* from, device uchar* data, device half* scales, int type, size_t row, bool clip, float most, float eps, int lane) {
    float x[8], sum = 0.0f;
    EACH_CHANNEL(DIM) x[j] = from[32 * j + lane], sum += x[j] * x[j];
    sum = simd_sum(sum);
    const float f = clip ? min(1.0f, most / (sqrt(sum) + 1e-6f)) : 1.0f / sqrt(sum / float(DIM) + eps);
    EACH_CHANNEL(DIM) {
        const float v = x[j] * f;
        if (type != RA_Q8_0) store(data, type, row * DIM + 32 * j + lane, v);
        else {
            const float d = simd_max(abs(v)) / 127.0f;
            const float c = d >= 0x1p-126f ? v / d : 0.0f;
            ((device char*)data)[row * DIM + 32 * j + lane] = char(round(c));  // halves away from zero
            if (lane == 0) scales[row * (DIM / 32) + j] = half(d);
        }
    }
}

// A simdgroup for each query head, with its q, r and gate, and one for each head of keys and values.
kernel void ra_prepare(constant RaPrepare& a [[buffer(0)]], device const float* q [[buffer(1)]], device const float* q_scale [[buffer(2)]],
                       device const float* r [[buffer(3)]], device const float* r_scale [[buffer(4)]], device const float* gate [[buffer(5)]],
                       device const float* k_new [[buffer(6)]], device const float* v_new [[buffer(7)]],
                       device float* q_out [[buffer(8)]], device float* r_out [[buffer(9)]], device float* gate_out [[buffer(10)]],
                       device uchar* k_data [[buffer(11)]], device half* k_scales [[buffer(12)]],
                       device uchar* v_data [[buffer(13)]], device half* v_scales [[buffer(14)]],
                       uint2 at [[threadgroup_position_in_grid]],
                       uint lane_ [[thread_index_in_simdgroup]]) {
    const int lane = lane_, head = at.x, t = at.y, p = a.n - a.m + t;
    if (head >= a.heads) {
        const int h = head - a.heads;
        if (h >= a.kv_heads) return;
        const size_t from = (size_t(t) * a.kv_heads + h) * DIM, row = size_t(p % a.cap) * a.kv_heads + h;
        put(k_new + from, k_data, k_scales, K_TYPE, row, true, a.qk_max, 0.0f, lane);
        put(v_new + from, v_data, v_scales, V_TYPE, row, false, 0.0f, a.norm_eps, lane);
        return;
    }
    const size_t i = size_t(t) * a.heads + head;
    float x[8], z[8], g[8], xx = 0.0f, zz = 0.0f;
    EACH_CHANNEL(DIM) {
        x[j] = q[i * DIM + 32 * j + lane] * q_scale[head * DIM + 32 * j + lane];
        g[j] = gate[i * DIM + 32 * j + lane];
        xx += x[j] * x[j];
    }
    EACH_CHANNEL(REL) {
        z[j] = r[i * REL + 32 * j + lane] * r_scale[head * REL + 32 * j + lane];
        zz += z[j] * z[j];
    }
    const float tau = 1.0f + a.log_alpha * log(max(1.0f, float(p + 1) / a.log_floor));
    const float2 f = tau * min(1.0f, float2(a.qk_max, a.rel_max) / (sqrt(simd_sum(float2(xx, zz))) + 1e-6f));
    EACH_CHANNEL(DIM) {
        q_out[i * DIM + 32 * j + lane] = x[j] * f.x;
        gate_out[i * DIM + 32 * j + lane] = sigmoid(g[j]);
    }
    EACH_CHANNEL(REL) r_out[i * REL + 32 * j + lane] = z[j] * f.y;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define ROWS(J, R) KERNEL("ra_scan_" #J "_" #R, ra_scan<J, R>)
#define WIDTH_OF(J) ROWS(J, 1) ROWS(J, 2) KERNEL("ra_tile_" #J, ra_tile<J>)
WIDTH_OF(1) WIDTH_OF(2) WIDTH_OF(3) WIDTH_OF(4) WIDTH_OF(5) WIDTH_OF(6) WIDTH_OF(7) WIDTH_OF(8)
ROWS(1, 4) ROWS(2, 4) ROWS(3, 4) ROWS(4, 4) ROWS(5, 4) ROWS(6, 4) ROWS(7, 4) ROWS(1, 8) ROWS(2, 8) ROWS(3, 8)
