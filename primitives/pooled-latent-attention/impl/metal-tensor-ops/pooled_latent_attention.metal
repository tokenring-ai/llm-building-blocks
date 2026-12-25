// Attention over a shared latent cache with sinks, and the choice of its pooled index, on Metal. Formulas and shapes:
// ../../SPEC.md. How to dispatch: pooled_latent_attention_metal.h.
//
// - pla_gather brings the rows that a list names, or a window that the cache's end cuts in two, or rows of a type that the
//   tensor operations do not take, next to each other. Other windows are read where they are.
// - pla_weigh computes the logits of 32 heads of a token for 32 of the rows it reads.
// - pla_share finds what each such chunk is worth beside a head's others and the sink.
// - pla_sum adds up the rows, 32 columns at a time.
// The products run on the tensor operations of the M5: float32 queries and weights for attend; float16 for attend_fp8, which
// holds every E4M3 number.
//
// In attend an exponential is kept as e^s = 2^i e^f. The weights of a chunk have the largest i among them in front, and
// pla_share turns that into a factor. So logits of any size keep the accuracy of float32. attend_fp8 is defined as a walk
// along the chunks with a running maximum. It scales a chunk's weights and the unit they are rounded in alike, so a chunk's
// own maximum gives the same numbers, `parts` makes no difference, and all chunks are computed and rounded side by side.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "pooled_latent_attention_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int TYPE [[function_constant(0)]];
constant bool ROUNDED [[function_constant(1)]];  // attend_fp8

constant int NOTHING = -(1 << 28);  // the exponent of a chunk without a row
constant int T = PLA_HEADS;
constant int CHUNK = PLA_ROWS;
constant int PIECE = 128;  // columns of a product: longer sums lose accuracy

typedef dextents<int, 2> Size;
typedef array<int, 2> Stride;
template <typename E>
using Matrix = tensor<device E, dextents<int, 2>, tensor_inline>;

// ---- Numbers ----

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
inline float exp_down(float s) {  // e^s for s <= 0
    int i;
    const float f = exponential(max(s, -200.0f), i);
    return f * power(i);
}

// The bits of an E4M3 number in the places of float16's: the exponent's bias differs by 8, for subnormal ones as well.
inline half4 e4m3(uchar4 code) {
    const ushort4 c = ushort4(code);
    return as_type<half4>((c & 127) << 7 | (c & 128) << 8) * 256.0h;
}
// The nearest E4M3 number, halves to even, at most 448.
inline float to_e4m3(float v) {
    v = clamp(v, -448.0f, 448.0f);
    const int e = max(int(as_type<uint>(v) >> 23 & 255) - 127, -6) - 3;
    return rint(v * as_type<float>(uint(127 - e) << 23)) * as_type<float>(uint(127 + e) << 23);
}

// ---- Choice ----

constant int THREADS = PLA_THREADS, BINS = 1024, BIN_BITS = 10, LIST = 256;  // two bins a thread
struct Shared {
    atomic_uint bins[BINS];
    uint list[LIST];
    uint part[THREADS / 32];
    atomic_uint listed;
    uint found[3];
};

// The sum of v over the threads before this one.
inline uint before(uint v, uint sg, uint lane, threadgroup Shared& s) {
    uint sum = simd_prefix_exclusive_sum(v);
    if (lane == 31) s.part[sg] = sum + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum += simd_sum(lane < sg ? s.part[lane] : 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

// A number with the order of the score whose bits these are; -0 is 0.
inline uint4 order_of(uint4 v) {
    v = select(v, uint4(0), v == 0x80000000);
    return select(v | 0x80000000, ~v, v >= 0x80000000);
}
// Keys w .. w + 7 of a row.
inline void eight(device const uint* row, int w, int groups, thread uint* key) {
    if (w + 8 <= groups) {
        const uint4 a = order_of(uint4(*(device const packed_uint4*)(row + w))), b = order_of(uint4(*(device const packed_uint4*)(row + w + 4)));
        UNROLL
        for (int i = 0; i < 4; ++i) key[i] = a[i], key[i + 4] = b[i];
    } else {
        UNROLL
        for (int i = 0; i < 8; ++i) key[i] = w + i < groups ? order_of(uint4(row[w + i])).x : 0;
    }
}
// The loop over the groups b of a thread and their keys v. Up to 8 of them stay in registers.
#define FOR_GROUPS(...)                                                  \
    for (int w = first; w < end; w += 8) {                               \
        if (per > 8) eight(row, w, groups, key);                       \
        UNROLL                                                           \
        for (int i = 0; i < 8; ++i) {                                    \
            const int b = w + i;                                         \
            const uint v = key[i];                                       \
            if (b < end) __VA_ARGS__                                     \
        }                                                                \
    }

// One threadgroup of PLA_THREADS threads a token.
kernel void pla_select(constant PlaSelect& a [[buffer(0)]], device const uint* scores [[buffer(1)]], device const int* pos [[buffer(2)]],
                       device int* idx [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shared s;
    const int groups = pos[t] / a.ratio, tail = pos[t] % a.ratio + 1, width = (a.top + 1) * a.ratio, places = a.top * a.ratio;
    device int* out = idx + size_t(t) * width;
    if (groups <= a.top) {
        for (int i = tid; i < width; i += THREADS) out[i] = i <= pos[t] ? i : -1;
        return;
    }
    uint want = a.top;
    device const uint* row = scores + size_t(t) * a.n;
    // A thread has neighbouring groups, so that lists come out in order.
    const int per = (groups + THREADS - 1) / THREADS, first = min(int(tid) * per, groups), end = min(first + per, groups);
    uint key[8];
    if (per <= 8) eight(row, first, groups, key);

    // The cut lies between lo and hi. Digits of 10 bits of what is left of the range, the best first. To find the smallest
    // and the largest key first saves time only if all scores are nearly equal; for others it costs some.
    uint lo = 0, hi = 0xffffffff;
    while (lo < hi) {
        const uint shift = uint(max(0, 32 - int(clz(hi - lo)) - BIN_BITS));
        atomic_store_explicit(&s.bins[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&s.bins[THREADS + tid], 0, memory_order_relaxed);
        if (tid == 0) atomic_store_explicit(&s.listed, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_GROUPS({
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
            FOR_GROUPS({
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
    // Chosen are the groups above the cut and the first `want` of those at it.
    uint equal = 0;
    FOR_GROUPS({ equal += v == lo; })
    const uint rank0 = before(equal, sg, lane, s);
    uint rank = rank0, count = 0;
    FOR_GROUPS({
        rank += v == lo;
        count += v > lo || (v == lo && rank <= want);
    })
    int to = before(count, sg, lane, s) * a.ratio;
    rank = rank0;
    FOR_GROUPS({
        rank += v == lo;
        if (v > lo || (v == lo && rank <= want))
            for (int c = 0; c < a.ratio; ++c) out[to++] = b * a.ratio + c;
    })
    for (int i = tid; i < width - places; i += THREADS) out[places + i] = i < tail ? groups * a.ratio + i : -1;
}

// ---- Rows ----

// The rows of a batch lie next to each other, in the cache or where pla_gather has put them. The place there of number i of
// those the token reads, or -1.
inline int place_of(constant PlaArgs& a, device const int* reads, int token, int i) {
    if (a.k) return i < a.k && reads[size_t(a.token + token) * a.k + i] >= 0 ? token * a.k + i : -1;
    const int first = reads[2 * (a.token + token)], last = reads[2 * (a.token + token) + 1];
    return i <= last - first ? first - a.base + i : -1;
}

// Columns j .. j + 3 of a row of the cache, j a multiple of 4; for attend_fp8 codes without their scale.
inline float4 load(constant PlaArgs& a, device const uchar* c, device const uchar* scales, int row, int j) {
    const size_t at = size_t(row) * a.latent + j;
    if (TYPE == PLA_F32) return *(device const float4*)((device const float*)c + at);
    if (TYPE == PLA_Q8_0) return float4(*(device const char4*)(c + at)) * float(((device const half*)scales)[at / 32]);
    const float4 v = float4(e4m3(*(device const uchar4*)(c + at)));
    return ROUNDED ? v : v * ((device const float*)scales)[row];
}

// Threadgroup i brings the row at place i, columns of c and kr and for attend_fp8 the row's scale.
kernel void pla_gather(constant PlaArgs& a [[buffer(0)]], device const uchar* c [[buffer(4)]], device const uchar* c_scales [[buffer(5)]],
                       device const float4* kr [[buffer(6)]], device const int* reads [[buffer(7)]], device uchar* rows [[buffer(14)]],
                       device float4* keys [[buffer(15)]], device float* scales [[buffer(16)]], uint i [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const int row = a.k ? reads[size_t(a.token) * a.k + i] : (a.base + int(i)) % a.cap;
    if (row < 0) return;
    for (int j = lane * 4; j < a.latent; j += 128) {
        const size_t to = size_t(i) * a.latent + j;
        if (TYPE == PLA_F16 || TYPE == PLA_BF16) *(device ushort4*)((device ushort*)rows + to) = *(device const ushort4*)((device const ushort*)c + size_t(row) * a.latent + j);
        else if (ROUNDED) *(device half4*)((device half*)rows + to) = half4(load(a, c, c_scales, row, j));
        else *(device float4*)((device float*)rows + to) = load(a, c, c_scales, row, j);
    }
    for (int j = lane; j < a.rope / 4; j += 32) keys[size_t(i) * (a.rope / 4) + j] = kr[size_t(row) * (a.rope / 4) + j];
    if (ROUNDED && lane == 0) scales[i] = ((device const float*)c_scales)[row];
}

// ---- Queries of attend_fp8 ----

kernel void pla_quantize(constant PlaArgs& a [[buffer(0)]], device const float4* ql [[buffer(1)]], device half4* codes [[buffer(12)]],
                         device float* scales [[buffer(13)]], uint query [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const int width = a.latent / 4;
    const size_t at = size_t(query) * width;
    float most = 0.0f;
    for (int j = lane; j < width; j += 32) {
        const float4 v = abs(ql[at + j]);
        most = max(most, max(max(v.x, v.y), max(v.z, v.w)));
    }
    const float scale = simd_max(most) / 448.0f, inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int j = lane; j < width; j += 32) {
        float4 v = ql[at + j] * inverse;
        UNROLL
        for (int e = 0; e < 4; ++e) v[e] = to_e4m3(v[e]);
        codes[at + j] = half4(v);
    }
    if (lane == 0) scales[query] = scale;
}

// ---- Weights ----

// Adds the product of a tile of queries with a chunk of rows, both of so many columns, to a lane's logits.
template <typename Q, typename E, typename Op>
inline void add_logits(Op op, device Q* queries, device E* rows, int width, int count, int height, thread float* total) {
    auto s = op.template get_destination_cooperative_tensor<Matrix<Q>, Matrix<E>, float>();
    for (int j = 0; j < width; j += PIECE) {
        const int columns = min(PIECE, width - j);
        Matrix<Q> left(queries + j, Size(columns, count), Stride({1, width}));
        Matrix<E> right(rows + j, Size(columns, height), Stride({1, width}));
        op.run(left, right, s);
        UNROLL
        for (ushort i = 0; i < CHUNK; ++i) total[i] += s[i];
    }
}

// The logits of a tile of heads for a chunk of rows. In attend the lane's head then takes its exponentials.
kernel void pla_weigh(constant PlaArgs& a [[buffer(0)]], device float* ql [[buffer(1)]], device float* qr [[buffer(2)]],
                      device uchar* c [[buffer(4)]], device float* kr [[buffer(6)]], device const int* reads [[buffer(7)]],
                      device float* weights [[buffer(9)]], device PlaShare* shares [[buffer(10)]], device half* q_codes [[buffer(12)]],
                      device const float* q_scales [[buffer(13)]], device const float* scales [[buffer(16)]],
                      uint2 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    threadgroup float logits[T][CHUNK], key_scale[CHUNK];
    const int lane = lane_, chunk = at.x, token = at.y / a.tiles, h0 = at.y % a.tiles * T, count = min(T, a.heads - h0);
    const int row = place_of(a, reads, token, chunk * CHUNK + lane), row0 = simd_broadcast(row, 0);
    const int rows = simd_sum(int(row >= 0));  // the others come after them
    const size_t own = size_t(token) * a.heads + h0 + lane, query = size_t(a.token + token) * a.heads + h0;
    device PlaShare* share = shares + own * a.chunks + chunk;
    if (rows == 0) {
        if (lane < count) *share = {NOTHING, -INFINITY, 0.0f, 0.0f};
        return;
    }
    float total[CHUNK];
    UNROLL
    for (int i = 0; i < CHUNK; ++i) total[i] = 0.0f;
    constexpr auto shape = matmul2d_descriptor(T, CHUNK, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;
    const size_t first = size_t(row0) * a.latent;

    if (ROUNDED) {
        add_logits(op, q_codes + query * a.latent, (device half*)c + first, a.latent, count, rows, total);
        threadgroup float* q_scale = logits[0];
        key_scale[lane] = row >= 0 ? scales[row] : 0.0f;
        q_scale[lane] = lane < count ? q_scales[query + lane] : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto codes = op.get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>();
        UNROLL
        for (ushort i = 0; i < CHUNK; ++i) {
            const auto place = codes.get_multidimensional_index(i);
            total[i] = total[i] * key_scale[place[0]] * q_scale[place[1]];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL
        for (ushort i = 0; i < CHUNK; ++i) {
            const auto place = codes.get_multidimensional_index(i);
            logits[place[1]][place[0]] = total[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The results of two float16 operands lie in other lanes than those of a float32 one with any other.
        auto then = op.get_destination_cooperative_tensor<Matrix<float>, Matrix<float>, float>();
        UNROLL
        for (ushort i = 0; i < CHUNK; ++i) {
            const auto place = then.get_multidimensional_index(i);
            total[i] = logits[place[1]][place[0]];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else if (TYPE == PLA_F16) {
        add_logits(op, ql + query * a.latent, (device half*)c + first, a.latent, count, rows, total);
    } else if (TYPE == PLA_BF16) {
        add_logits(op, ql + query * a.latent, (device bfloat*)c + first, a.latent, count, rows, total);
    } else {
        add_logits(op, ql + query * a.latent, (device float*)c + first, a.latent, count, rows, total);
    }
    add_logits(op, qr + query * a.rope, kr + size_t(row0) * a.rope, a.rope, count, rows, total);
    auto s = op.get_destination_cooperative_tensor<Matrix<float>, Matrix<float>, float>();
    UNROLL
    for (ushort i = 0; i < CHUNK; ++i) {
        const auto place = s.get_multidimensional_index(i);
        logits[place[1]][place[0]] = total[i] * a.scale;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= count) return;

    device float* out = weights + (own * a.chunks + chunk) * CHUNK;
    if (ROUNDED) {
        float w[CHUNK], top = -INFINITY, sum = 0.0f, largest = 0.0f;
        UNROLL
        for (int i = 0; i < CHUNK; ++i) {
            w[i] = i < rows ? logits[lane][i] : -INFINITY;
            top = max(top, w[i]);
        }
        UNROLL
        for (int i = 0; i < CHUNK; ++i) {
            const float e = i < rows ? exp_down(w[i] - top) : 0.0f;
            sum += e;
            w[i] = i < rows ? e * key_scale[i] : 0.0f;
            largest = max(largest, w[i]);
        }
        const float unit = largest / 448.0f;
        UNROLL
        for (int i = 0; i < CHUNK; ++i) ((device half*)out)[i] = unit > 0.0f ? half(to_e4m3(w[i] / unit)) : 0.0h;  // half of the place
        *share = {0, top, sum, unit};
        return;
    }
    float w[CHUNK], sum = 0.0f;
    int e[CHUNK], most = NOTHING;
    UNROLL
    for (int i = 0; i < CHUNK; ++i) {
        w[i] = exponential(logits[lane][i], e[i]);
        if (i >= rows) w[i] = 0.0f, e[i] = NOTHING;
        most = max(most, e[i]);
    }
    UNROLL
    for (int i = 0; i < CHUNK; ++i) {
        w[i] *= power(e[i] - most);
        sum += w[i];
        out[i] = w[i];
    }
    *share = {most, 0.0f, sum, 0.0f};
}

// attend: from a chunk's sum to the factor of its weights, 2^(its exponent - the largest) / the sum over all chunks and the sink.
kernel void pla_share(constant PlaArgs& a [[buffer(0)]], device const float* sinks [[buffer(3)]], device PlaShare* shares [[buffer(10)]],
                      uint query [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device PlaShare* s = shares + size_t(query) * a.chunks;
    const float sink = sinks[query % a.heads];
    int most = NOTHING, sink_exponent = NOTHING;
    float sink_weight = 0.0f;
    if (sink > -INFINITY) sink_weight = exponential(sink, sink_exponent);
    for (int i = lane; i < a.chunks; i += 32) most = max(most, s[i].exponent);
    most = max(simd_max(most), sink_exponent);
    float sum = 0.0f;
    for (int i = lane; i < a.chunks; i += 32) sum += s[i].factor * power(s[i].exponent - most);
    sum = simd_sum(sum) + sink_weight * power(sink_exponent - most);
    for (int i = lane; i < a.chunks; i += 32) s[i].factor = sum > 0.0f ? power(s[i].exponent - most) / sum : 0.0f;
}

// The same for attend_fp8.
kernel void pla_share_fp8(constant PlaArgs& a [[buffer(0)]], device const float* sinks [[buffer(3)]], device PlaShare* shares [[buffer(10)]],
                          uint query [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device PlaShare* s = shares + size_t(query) * a.chunks;
    const float sink = sinks[query % a.heads];
    float most = sink, sum = 0.0f;
    for (int i = lane; i < a.chunks; i += 32) most = max(most, s[i].top);
    most = simd_max(most);
    for (int i = lane; i < a.chunks; i += 32)
        if (s[i].top > -INFINITY) sum += s[i].factor * exp_down(s[i].top - most);
    sum = simd_sum(sum) + (sink > -INFINITY ? exp_down(sink - most) : 0.0f);
    for (int i = lane; i < a.chunks; i += 32) s[i].factor = s[i].top > -INFINITY ? exp_down(s[i].top - most) / sum * s[i].unit : 0.0f;
}

// ---- Sums ----

constant int C = 32;  // columns of a tile

// The chunks from `first` to `end` for a tile of heads whose first query is `query`. W: the weights' type.
template <typename W, typename E>
inline void sum_rows(constant PlaArgs& a, device W* weights, device E* c, device const int* reads, device const PlaShare* shares,
                     device float* out, int token, size_t query, int count, int c0, int first, int end, int lane,
                     threadgroup float* factor) {
    constexpr auto shape = matmul2d_descriptor(T, C, int(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;
    auto s = op.template get_destination_cooperative_tensor<Matrix<W>, Matrix<E>, float>();
    const int columns = min(C, a.latent - c0);
    float acc[T];
    UNROLL
    for (int i = 0; i < T; ++i) acc[i] = 0.0f;
    for (int chunk = first; chunk < end; ++chunk) {
        const float f = lane < count ? shares[(query + lane) * a.chunks + chunk].factor : 0.0f;
        if (simd_all(f == 0.0f)) continue;  // no row of it is read, or none matters
        factor[lane] = f;
        const int row = place_of(a, reads, token, chunk * CHUNK + lane), rows = simd_sum(int(row >= 0));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Matrix<W> left(weights + (query * a.chunks + chunk) * CHUNK * (4 / sizeof(W)), Size(rows, count), Stride({1, a.chunks * CHUNK * int(4 / sizeof(W))}));
        Matrix<E> right(c + size_t(simd_broadcast(row, 0)) * a.latent + c0, Size(columns, rows), Stride({1, a.latent}));
        op.run(left, right, s);
        UNROLL
        for (ushort i = 0; i < T; ++i) acc[i] = fma(factor[s.get_multidimensional_index(i)[1]], s[i], acc[i]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = s.get_multidimensional_index(i);
        if (int(place[0]) < columns && int(place[1]) < count) out[(query + place[1]) * a.latent + c0 + place[0]] = acc[i];
    }
}

kernel void pla_sum(constant PlaArgs& a [[buffer(0)]], device uchar* c [[buffer(4)]], device const int* reads [[buffer(7)]],
                    device float* y [[buffer(8)]], device float* weights [[buffer(9)]], device const PlaShare* shares [[buffer(10)]],
                    device float* parts [[buffer(11)]], uint3 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float factor[T];
    const int token = at.y / a.tiles, h0 = at.y % a.tiles * T, count = min(T, a.heads - h0), c0 = at.x * C;
    const int first = int(at.z) * a.chunks / a.splits, end = int(at.z + 1) * a.chunks / a.splits;
    const size_t query = size_t(token) * a.heads + h0, before = size_t(at.z) * a.batch * a.heads * a.latent;  // earlier splits
    device float* out = a.splits > 1 ? parts + before : y + size_t(a.token) * a.heads * a.latent;
#define SUM(W, E) sum_rows(a, (device W*)weights, (device E*)c, reads, shares, out, token, query, count, c0, first, end, lane, factor)
    if (ROUNDED) SUM(half, half);
    else if (TYPE == PLA_F16) SUM(float, half);
    else if (TYPE == PLA_BF16) SUM(float, bfloat);
    else SUM(float, float);
}

kernel void pla_add(constant PlaArgs& a [[buffer(0)]], device float* y [[buffer(8)]], device const float* parts [[buffer(11)]],
                    uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (int p = 0; p < a.splits; ++p) s += parts[p * (size_t(a.batch) * a.heads * a.latent) + i];
    y[size_t(a.token) * a.heads * a.latent + i] = s;
}
