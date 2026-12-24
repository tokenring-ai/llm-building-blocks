// Qwen's sparse attention on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// qwen_sparse_attention_metal.h.
//
// - Scores: for a few tokens a simdgroup takes 8 keys and 4 heads in registers; for many, 32 queries by 32 keys with the
//   tensor operations of the M5, on float32 or bfloat16 numbers where they lie.
// - Choice: a radix select in one threadgroup a token, on digits of 11 bits of what is left of the scores' range.
// - Attention: the list is cut into pieces. A simdgroup keeps its queries and sums in registers and walks over a piece,
//   some rows at a time, with float32 multiply-adds; it reads a row once for the heads it has. qsa_merge adds the pieces up.
//   Tensor operations were slower: they want the rows of a list gathered in threadgroup memory first.
//
// Compile with -fmetal-math-mode=safe: scores of -infinity have a meaning, and score_bf16 defines a rounding.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "qwen_sparse_attention_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

template <typename E>
using Matrix = tensor<device E, dextents<int, 2>, tensor_inline>;
template <typename E>
using Tile = tensor<threadgroup E, dextents<int, 2>, tensor_inline>;

// ---- Scores ----

constant bool ROUND [[function_constant(0)]];  // score_bf16: round queries and keys here

inline uint to_bf16(float x) {
    const uint u = as_type<uint>(x);
    return (u + 0x7fff + (u >> 16 & 1)) >> 16;
}
inline float rounded(float x) { return ROUND ? as_type<float>(to_bf16(x) << 16) : x; }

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

// A few tokens: a simdgroup takes 8 keys and 4 heads of a token at a time; a lane has J neighbouring channels.
template <int J>
kernel void qsa_score_few(constant QsaScore& a [[buffer(0)]], device const float* q [[buffer(1)]], device const float* keys [[buffer(2)]],
                          device const int* visible [[buffer(3)]], device float* scores [[buffer(4)]],
                          uint2 at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int KEYS = 8, HEADS = 4, WIDTH = 32 * J;
    const int lane = lane_, b0 = (at.x * 4 + sg) * KEYS, t = at.y, whole = visible[t] / a.ratio;
    if (b0 >= a.blocks) return;
    float s = 0.0f;
    if (b0 < whole) {
        float key[KEYS][J];
        UNROLL
        for (int i = 0; i < KEYS; ++i) {
            device const float* p = keys + size_t(min(b0 + i, whole - 1)) * WIDTH + lane * J;
            UNROLL
            for (int j = 0; j < J; ++j) key[i][j] = rounded(p[j]);
        }
        for (int h0 = 0; h0 < a.heads; h0 += HEADS) {
            float term[KEYS * HEADS];
            UNROLL
            for (int h = 0; h < HEADS; ++h) {
                device const float* p = q + (size_t(t) * a.heads + min(h0 + h, a.heads - 1)) * WIDTH + lane * J;
                float x[J];
                UNROLL
                for (int j = 0; j < J; ++j) x[j] = h0 + h < a.heads ? rounded(p[j]) : 0.0f;
                UNROLL
                for (int i = 0; i < KEYS; ++i) {
                    float dot = x[0] * key[i][0];
                    UNROLL
                    for (int j = 1; j < J; ++j) dot = fma(x[j], key[i][j], dot);
                    term[i * HEADS + h] = dot;
                }
            }
            s += max(reduce<32>(term, lane), 0.0f);
        }
        s = quad_sum(s);
    }
    const int b = b0 + lane / HEADS;
    if (lane % HEADS == 0 && b < a.blocks) scores[size_t(t) * a.blocks + b] = b < whole ? s : -INFINITY;
}

// Many tokens: 32 queries, all heads of some tokens, by 32 keys with the tensor operations.
template <int J, typename E>
kernel void qsa_score_many(constant QsaScore& a [[buffer(0)]], device E* q [[buffer(1)]], device E* keys [[buffer(2)]],
                           device const int* visible [[buffer(3)]], device float* scores [[buffer(4)]],
                           uint2 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int ROWS = 32, KEYS = 32, WIDTH = 32 * J;
    threadgroup float dots[ROWS][KEYS];
    const int lane = lane_, b0 = at.x * KEYS, t0 = at.y * a.tokens, tokens = min(a.tokens, a.m - t0);
    const int count = min(KEYS, a.blocks - b0), b = b0 + lane;
    constexpr auto shape = matmul2d_descriptor(ROWS, KEYS, WIDTH, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    Matrix<E> right(keys + size_t(b0) * WIDTH, dextents<int, 2>(WIDTH, count), array<int, 2>({1, WIDTH}));
    Tile<float> out((threadgroup float*)dots, dextents<int, 2>(KEYS, ROWS), array<int, 2>({1, KEYS}));
    int most = 0;
    for (int t = t0; t < t0 + tokens; ++t) most = max(most, visible[t] / a.ratio);
    // Either one step with all heads of several tokens, or 32 heads of one token at a time.
    float s = 0.0f;
    for (int h0 = 0; h0 < a.heads; h0 += ROWS) {
        const int rows = min(ROWS, tokens * a.heads - h0), heads = min(a.heads, ROWS);
        if (b0 < most) {
            Matrix<E> left(q + (size_t(t0) * a.heads + h0) * WIDTH, dextents<int, 2>(WIDTH, rows), array<int, 2>({1, WIDTH}));
            auto part = product.template get_destination_cooperative_tensor<Matrix<E>, Matrix<E>, float>();
            product.run(left, right, part);
            part.store(out);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int i = 0; i < tokens; ++i) {
            if (a.tokens > 1) s = 0.0f;
            const bool seen = b < visible[t0 + i] / a.ratio;
            if (seen)
                for (int h = 0; h < heads && i * heads + h < rows; ++h) s += max(dots[i * heads + h][lane], 0.0f);
            if (lane < count && h0 + ROWS >= a.heads) scores[size_t(t0 + i) * a.blocks + b] = seen ? s : -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Rounds queries or keys for score_bf16 with many tokens.
kernel void qsa_round(device const packed_float4* x [[buffer(0)]], device packed_ushort4* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const uint4 u = as_type<uint4>(float4(x[i]));
    out[i] = ushort4((u + 0x7fff + (u >> 16 & 1)) >> 16);
}

// ---- Choice ----

constant int THREADS = 1024, BINS = 2048, BIN_BITS = 11, LIST = 256;
struct Shared {
    atomic_uint bins[BINS];
    uint list[LIST];
    uint part[32];
    atomic_uint listed;
    uint found[3];
};

inline uint least(uint v, uint sg, uint lane, threadgroup Shared& s) {
    v = simd_min(v);
    if (lane == 0) s.part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = simd_min(s.part[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}
// The sum of v over the threads before this one.
inline uint before(uint v, uint sg, uint lane, threadgroup Shared& s) {
    uint sum = simd_prefix_exclusive_sum(v);
    if (lane == 31) s.part[sg] = sum + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum += simd_sum(lane < sg ? s.part[lane] : 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

// Keys w .. w + 7 of a row: scores are at least 0, so their bits have their order, and -0 is 0.
inline void eight(device const uint* row, int w, int blocks, thread uint* key) {
    if (w + 8 <= blocks) {
        const uint4 a = uint4(*(device const packed_uint4*)(row + w)), b = uint4(*(device const packed_uint4*)(row + w + 4));
        UNROLL
        for (int i = 0; i < 4; ++i) key[i] = a[i] & 0x7fffffff, key[i + 4] = b[i] & 0x7fffffff;
    } else {
        UNROLL
        for (int i = 0; i < 8; ++i) key[i] = w + i < blocks ? row[w + i] & 0x7fffffff : 0;
    }
}
// The loop over the blocks b of a thread and their keys v. Up to 8 of them stay in registers.
#define FOR_BLOCKS(...)                                                  \
    for (int w = first; w < end; w += 8) {                               \
        if (per > 8) eight(row, w, a.blocks, key);                       \
        UNROLL                                                           \
        for (int i = 0; i < 8; ++i) {                                    \
            const int b = w + i;                                         \
            const uint v = key[i];                                       \
            if (b < end) __VA_ARGS__                                     \
        }                                                                \
    }

// One threadgroup of 1024 threads a token.
kernel void qsa_select(constant QsaSelect& a [[buffer(0)]], device const uint* scores [[buffer(1)]], device const int* visible [[buffer(2)]],
                       device int* idx [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shared s;
    const int seen = visible[t], width = a.k + a.ratio - 1;
    device int* out = idx + size_t(t) * width;
    if (seen <= width) {
        for (int i = tid; i < width; i += THREADS) out[i] = i < seen ? i : -1;
        return;
    }
    const int blocks = seen / a.ratio, tail = seen % a.ratio, places = a.fill ? width - tail : a.k;
    const int partial = places % a.ratio;  // positions of the last block chosen, if not all
    uint want = places / a.ratio + (partial > 0);
    device const uint* row = scores + size_t(t) * a.blocks;
    // A thread has neighbouring blocks, so that lists come out in order.
    const int per = (blocks + THREADS - 1) / THREADS, first = min(int(tid) * per, blocks), end = min(first + per, blocks);
    uint key[8];
    if (per <= 8) eight(row, first, a.blocks, key);

    // The cut lies between lo and hi. Digits of 11 bits of what is left of the range, the best first.
    uint lo = 0xffffffff, hi = 0;
    FOR_BLOCKS({
        lo = min(lo, v);
        hi = max(hi, v);
    })
    lo = least(lo, sg, lane, s);
    hi = ~least(~hi, sg, lane, s);
    while (lo < hi) {
        const uint shift = uint(max(0, 32 - int(clz(hi - lo)) - BIN_BITS));
        atomic_store_explicit(&s.bins[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&s.bins[THREADS + tid], 0, memory_order_relaxed);
        if (tid == 0) atomic_store_explicit(&s.listed, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_BLOCKS({
            if (v >= lo && v <= hi) atomic_fetch_add_explicit(&s.bins[(hi - v) >> shift], 1, memory_order_relaxed);
        })
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint2 mine(atomic_load_explicit(&s.bins[2 * tid], memory_order_relaxed), atomic_load_explicit(&s.bins[2 * tid + 1], memory_order_relaxed));
        const uint sum = before(mine.x + mine.y, sg, lane, s);
        if (sum < want && sum + mine.x + mine.y >= want) {
            const bool second = sum + mine.x < want;
            s.found[0] = 2 * tid + second;
            s.found[1] = want - sum - (second ? mine.x : 0);
            s.found[2] = second ? mine.y : mine.x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        want = s.found[1];
        const uint population = s.found[2];
        hi -= s.found[0] << shift;
        lo = max(lo, hi - min(hi, (1u << shift) - 1));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shift > 0 && population <= uint(LIST)) {  // few enough to compare each with each
            FOR_BLOCKS({
                if (v >= lo && v <= hi) s.list[atomic_fetch_add_explicit(&s.listed, 1, memory_order_relaxed)] = v;
            })
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < population) {
                const uint v = s.list[tid];
                uint above = 0, same = 0;
                for (uint i = 0; i < population; ++i) {
                    above += s.list[i] > v;
                    same += s.list[i] == v;
                }
                if (above < want && above + same >= want) {  // all that get here write the same
                    s.found[0] = v;
                    s.found[1] = want - above;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            lo = hi = s.found[0];
            want = s.found[1];
        }
    }
    // Chosen are the blocks above the cut and the first `want` of those at it.
    uint equal = 0;
    FOR_BLOCKS({ equal += v == lo; })
    const uint rank0 = before(equal, sg, lane, s);
    uint rank = rank0, count = 0;
    FOR_BLOCKS({
        rank += v == lo;
        if (v == lo && rank == want && partial) count += partial;
        else if (v > lo || (v == lo && rank <= want)) count += a.ratio;
    })
    uint to = before(count, sg, lane, s);
    rank = rank0;
    FOR_BLOCKS({
        rank += v == lo;
        int take = v > lo ? a.ratio : 0;
        if (v == lo && rank <= want) take = rank == want && partial ? partial : a.ratio;
        for (int c = 0; c < take; ++c) out[to++] = b * a.ratio + c;
    })
    for (int i = tid; i < width - places; i += THREADS) out[places + i] = i < tail ? blocks * a.ratio + i : -1;
}

// ---- Attention over the lists ----

constant int K_TYPE [[function_constant(1)]];
constant int V_TYPE [[function_constant(2)]];
constant bool WHOLE_SLABS [[function_constant(3)]];  // dim is a multiple of 32
constant int NOTHING = -(1 << 28);  // the exponent of a sum that has seen nothing yet

// 2^e for e <= 0; zero where float32 has no normal number for it
inline float power(int e) { return e < -126 ? 0.0f : as_type<float>(uint(e + 127) << 23); }

inline float exp_small(float f) {  // e^f for |f| <= 0.36
    float p = 1.0f / 5040.0f;
    p = fma(p, f, 1.0f / 720.0f);
    p = fma(p, f, 1.0f / 120.0f);
    p = fma(p, f, 1.0f / 24.0f);
    p = fma(p, f, 1.0f / 6.0f);
    p = fma(p, f, 0.5f);
    p = fma(p, f, 1.0f);
    return fma(p, f, 1.0f);
}
// e^s = 2^i * the result, which is between 0.7 and 1.42. |s| up to a million.
inline float exponential(float s, thread int& i) {
    const float k = rint(s * 1.44269504f);
    float f = fma(k, -0x1.62e4p-1f, s);  // ln 2 in two parts, the first with few bits
    f = fma(k, -0x1.7f7d1cp-20f, f);
    i = int(k);
    return exp_small(f);
}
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
    if (TYPE == QSA_F32) {
        fetch<J, float, float2, float4>((device const float*)data + at, x);
    } else if (TYPE == QSA_F16) {
        half h[J];
        fetch<J, half, half2, half4>((device const half*)data + at, h);
        UNROLL
        for (int j = 0; j < J; ++j) x[j] = float(h[j]);
    } else if (TYPE == QSA_BF16) {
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
// The same for a head of `dim` channels, not always a multiple of 32: zeros beyond them.
template <int J>
inline void load(int type, device const uchar* data, device const half* scales, size_t row, int dim, int lane, thread float* x) {
    if (WHOLE_SLABS) {
        if (type == QSA_F32) load<QSA_F32, J>(data, scales, row, lane, x);
        else if (type == QSA_F16) load<QSA_F16, J>(data, scales, row, lane, x);
        else if (type == QSA_BF16) load<QSA_BF16, J>(data, scales, row, lane, x);
        else load<QSA_Q8_0, J>(data, scales, row, lane, x);
        return;
    }
    UNROLL
    for (int j = 0; j < J; ++j) {
        const int c = lane * J + j;
        const size_t at = row * dim + c;
        x[j] = 0.0f;
        if (c >= dim) continue;
        if (type == QSA_F32) x[j] = ((device const float*)data)[at];
        else if (type == QSA_F16) x[j] = float(((device const half*)data)[at]);
        else x[j] = as_type<float>(uint(((device const ushort*)data)[at]) << 16);
    }
}

// A simdgroup computes R heads of a token that share a head of the cache. It takes KEYS places of a piece of its list at a
// time and leaves the next ones to the other simdgroups of its threadgroup. All in registers: a lane has J neighbouring
// channels of each row. An exponential is kept as e^s = 2^i e^f, and the sums of a query have a power of two in front, which
// grows with the largest i so far: multiplying by a power of two is exact, so neither the order of the logits nor the pieces
// cost any accuracy.
constant int GROUPS = QSA_SHARE;  // simdgroups in a threadgroup

template <int J, int R>
kernel void qsa_scan(constant QsaAttend& a [[buffer(0)]], device const float* q_all [[buffer(1)]], device const uchar* k_data [[buffer(2)]],
                     device const half* k_scales [[buffer(3)]], device const uchar* v_data [[buffer(4)]],
                     device const half* v_scales [[buffer(5)]], device const int* idx [[buffer(6)]], device float* y [[buffer(7)]],
                     device float* part [[buffer(8)]], device QsaHead* part_head [[buffer(9)]], uint3 at [[threadgroup_position_in_grid]],
                     uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int KEYS = J > 4 ? 4 : 8, N = KEYS * R, SETS = N > 32 ? N / 32 : 1, EACH = N / SETS, WIDTH = 32 * J;
    constexpr int SAME = 32 / EACH;  // lanes with the same logit
    threadgroup float sums[GROUPS][R][WIDTH];
    threadgroup QsaHead heads[GROUPS][R];
    const int sg = sg_, lane = lane_, group = a.heads / a.kv_heads, t = at.z;
    const int kv = at.y / a.tiles, h0 = at.y % a.tiles * R, rows = min(R, group - h0);
    const size_t row0 = size_t(t) * a.heads + kv * group + h0;
    const int begin = at.x * a.piece, end = min(a.k, begin + a.piece);
    device const int* list = idx + size_t(t) * a.k;

    float q[R][J], acc[R][J];
    UNROLL
    for (int r = 0; r < R; ++r) {
        device const float* p = q_all + (row0 + min(r, rows - 1)) * a.dim + lane * J;
        UNROLL
        for (int j = 0; j < J; ++j) {
            q[r][j] = r < rows && (WHOLE_SLABS || lane * J + j < a.dim) ? p[j] * a.scale : 0.0f;
            acc[r][j] = 0.0f;
        }
    }
    // The lane's own logits: [set][number], number = key * R + query within the set.
    const int number = lane / SAME, own = number % R;
    int exponent = NOTHING;  // of the lane's own query; its other lanes have the same
    float sum = 0.0f;

    for (int j0 = begin + sg * KEYS; j0 < end; j0 += GROUPS * KEYS) {
        int place[KEYS];
        UNROLL
        for (int i = 0; i < KEYS; ++i) place[i] = j0 + i < end ? list[j0 + i] : -1;
        if (place[0] < 0) break;
        float k[KEYS][J], v[KEYS][J];
        UNROLL
        for (int i = 0; i < KEYS; ++i) {  // past the end a row once more, whose weight will be zero
            const size_t row = size_t(max(place[i], place[0])) * a.kv_heads + kv;
            load<J>(K_TYPE, k_data, k_scales, row, a.dim, lane, k[i]);
            load<J>(V_TYPE, v_data, v_scales, row, a.dim, lane, v[i]);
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
            w[set] = exponential(reduce<EACH>(term, lane), e[set]);
            if (own >= rows || place[set * (EACH / R) + number / R] < 0) w[set] = 0.0f, e[set] = NOTHING;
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
        QsaHead all = {NOTHING, 0.0f};
        UNROLL
        for (int g = 0; g < GROUPS; ++g) all.exponent = max(all.exponent, heads[g][r].exponent);
        float f[GROUPS];
        UNROLL
        for (int g = 0; g < GROUPS; ++g) f[g] = power(heads[g][r].exponent - all.exponent), all.sum += heads[g][r].sum * f[g];
        const size_t out = row0 + r, place = size_t(at.x) * a.m * a.heads + out;
        for (int c = lane; c < a.dim; c += 32) {
            float s = 0.0f;
            UNROLL
            for (int g = 0; g < GROUPS; ++g) s += sums[g][r][c] * f[g];
            if (a.pieces == 1) y[out * a.dim + c] = all.sum > 0.0f ? s / all.sum : 0.0f;
            else part[place * a.dim + c] = s;
        }
        if (lane == 0 && a.pieces > 1) part_head[place] = all;
    }
}

// The sum of the pieces: a simdgroup has 32 channels of a query head, and a lane also the power of two of every
// 32nd piece, which it hands to the others.
kernel void qsa_merge(constant QsaAttend& a [[buffer(0)]], device float* y [[buffer(7)]], device const float* part [[buffer(8)]],
                      device const QsaHead* part_head [[buffer(9)]], uint2 at [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr int TURNS = QSA_PIECES / 32;
    const size_t all = size_t(a.m) * a.heads, row = at.y;
    const int c = at.x * 32 + lane;
    QsaHead head[TURNS];
    int most = NOTHING;
    UNROLL
    for (int i = 0; i < TURNS; ++i) {
        const int p = 32 * i + lane;
        head[i] = {NOTHING, 0.0f};
        if (p < a.pieces) head[i] = part_head[p * all + row];
        most = max(most, head[i].exponent);
    }
    most = simd_max(most);
    float sum = 0.0f, s = 0.0f;
    UNROLL
    for (int i = 0; i < TURNS; ++i) {
        const float f = power(head[i].exponent - most);
        sum = fma(head[i].sum, f, sum);
        for (int p = 32 * i; p < min(a.pieces, 32 * i + 32); p += 4) {
            float x[4];
            UNROLL
            for (int j = 0; j < 4; ++j) x[j] = p + j < a.pieces && c < a.dim ? part[((p + j) * all + row) * a.dim + c] : 0.0f;
            UNROLL
            for (int j = 0; j < 4; ++j) s = fma(x[j], simd_shuffle(f, ushort(p % 32 + j)), s);
        }
    }
    sum = simd_sum(sum);
    if (c < a.dim) y[row * a.dim + c] = sum > 0.0f ? s / sum : 0.0f;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define SCORES(J)                                                 \
    KERNEL("qsa_score_few_" #J, qsa_score_few<J>)                 \
    KERNEL("qsa_score_many_" #J, qsa_score_many<J, float>)        \
    KERNEL("qsa_score_many_bf16_" #J, qsa_score_many<J, bfloat>)
#define SCAN(J)                                     \
    KERNEL("qsa_scan_" #J "_1", qsa_scan<J, 1>)     \
    KERNEL("qsa_scan_" #J "_2", qsa_scan<J, 2>)     \
    KERNEL("qsa_scan_" #J "_4", qsa_scan<J, 4>)
#define SCAN8(J) KERNEL("qsa_scan_" #J "_8", qsa_scan<J, 8>)
SCORES(1) SCORES(2) SCORES(3) SCORES(4) SCORES(5) SCORES(6) SCORES(7) SCORES(8)
SCAN(1) SCAN(2) SCAN(3) SCAN(4) SCAN(5) SCAN(6) SCAN(7) SCAN(8) SCAN(9) SCAN(10)
SCAN8(1) SCAN8(2) SCAN8(3) SCAN8(4) SCAN8(5) SCAN8(6) SCAN8(7)
