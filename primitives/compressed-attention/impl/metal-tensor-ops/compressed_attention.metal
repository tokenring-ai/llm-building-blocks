// Attention over a window and compressed blocks (DeepSeek-V4 and V4.1) on Metal. Formulas and shapes: ../../SPEC.md. How to
// dispatch: compressed_attention_metal.h.
//
// - Pooling: a threadgroup a block, a thread four columns; long blocks split their rows too.
// - Choice: the best score of each group, then a radix select in one threadgroup a token.
// - Scores: 32 queries by 32 keys with the tensor operations of the M5 on bfloat16 numbers.
// - Attention: a token's rows are cut into pieces. A simdgroup keeps 2 heads and their sums in registers and walks over a piece
//   that all heads of its threadgroup read together. csa_combine adds the pieces up and turns the last columns back.
//   attend_bf16 has 16 heads by 16 rows on the tensor operations in place of the walk. With float32 numbers they were slower.
//
// Compile with -fmetal-math-mode=safe: scores of -infinity have a meaning, and rows that no token reads may hold NaN.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "compressed_attention_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

// ---- pool ----

constant int POOL_THREADS = CSA_POOL_THREADS;

// Four columns from `c` on, of which those from `dim` on are zero.
inline float4 four(device const float* x, int c, int dim) {
    if (c + 4 <= dim) return float4(*(device const packed_float4*)(x + c));
    float4 v = 0.0f;
    UNROLL
    for (int i = 0; i < 4; ++i)
        if (c + i < dim) v[i] = x[c + i];
    return v;
}

// A threadgroup a block, a thread four columns. Long blocks have their rows split among the threads that are left.
kernel void csa_pool(constant CsaPool& a [[buffer(0)]], device const float* v [[buffer(1)]], device const float* g [[buffer(2)]],
                     device const float* norm [[buffer(3)]], device const float* turn [[buffer(4)]], device float* out [[buffer(5)]],
                     uint block_ [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 pooled[POOL_THREADS], sums[POOL_THREADS];  // of a part of the rows, then of all
    threadgroup float squares[POOL_THREADS / 32];
    const int block = block_, dim = a.dim, width = dim * (1 + a.overlap), own = a.before + block;
    // The rows: with overlap, the first half of the block before's, if there is one, and the second half of its own.
    const int rows = a.ratio * (a.overlap && own > 0 ? 2 : 1), first = own * a.ratio - (rows - a.ratio);
    const int columns = (dim + 3) / 4, parts = rows < 16 ? 1 : min(rows / 8, POOL_THREADS / columns);
    const int at = int(tid) % columns, part = int(tid) / columns, c = at * 4;
    const int begin = rows * part / parts, end = rows * (part + 1) / parts;
    float square = 0.0f;
    if (part < parts) {
        float4 most = -INFINITY;
#define OF(r) (size_t(first + (r)) * width + (a.overlap && (r) >= rows - a.ratio ? dim : 0))
        for (int r = begin; r < end; ++r) most = max(most, four(g + OF(r), c, dim));
        pooled[tid] = most;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 sum = 0.0f, x = 0.0f;
    if (part < parts) {
        float4 most = pooled[at];
        for (int p = 1; p < parts; ++p) most = max(most, pooled[at + p * columns]);
        for (int r0 = begin; r0 < end; r0 += 8) {  // small sums first: 128 weights may all be equal
            float4 some = 0.0f, few = 0.0f;
            for (int r = r0; r < min(end, r0 + 8); ++r) {
                const float4 w = precise::exp(four(g + OF(r), c, dim) - most);
                some += w;
                few = fma(w, four(v + OF(r), c, dim), few);
            }
            sum += some;
            x += few;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part < parts) pooled[tid] = x, sums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        for (int p = 1; p < parts; ++p) x += pooled[at + p * columns], sum += sums[at + p * columns];
        x /= sum;
        square = dot(x, x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) pooled[at] = x;
    square = simd_sum(square);
    if (lane == 0) squares[sg] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    square = 0.0f;
    UNROLL
    for (int i = 0; i < POOL_THREADS / 32; ++i) square += squares[i];
    const float scale = 1.0f / precise::sqrt(square / float(dim) + a.eps);
    threadgroup const float* all = (threadgroup const float*)pooled;
    if (part == 0)
        UNROLL
        for (int i = c; i < c + 4; ++i) {
            if (i >= dim) break;
            float y = all[i] * scale * norm[i];
            const int turned = i - (dim - a.rot);
            if (turned >= 0) {
                device const float* t = turn + (size_t(block) * (a.rot / 2) + turned / 2) * 2;
                const int other = turned & 1 ? i - 1 : i + 1;
                const float z = all[other] * scale * norm[other];
                y = turned & 1 ? fma(z, t[1], y * t[0]) : fma(y, t[0], -(z * t[1]));
            }
            out[size_t(block) * dim + i] = y;
        }
}

// ---- candidates ----

// Order of the scores as that of unsigned integers; 0 for -infinity and NaN.
inline uint order_of(uint bits) {
    const uint size = bits & 0x7fffffff;
    if (size > 0x7f800000 || bits == 0xff800000) return 0;
    if (size == 0) return 0x80000000;
    return bits >> 31 ? ~bits : bits | 0x80000000;
}

// The best score of each group, a thread a group.
kernel void csa_groups(constant CsaCandidates& a [[buffer(0)]], device const uint* scores [[buffer(1)]], device const int* visible [[buffer(2)]],
                       device uint* best [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    const int first = at.x * a.size, seen = visible[at.y], end = min(first + a.size, seen);
    device const uint* row = scores + size_t(at.y) * a.n;
    uint most = 0;
    for (int j = first; j < end; ++j) most = max(most, order_of(row[j]));
    if (first < seen && first + a.size >= seen) most = 0xffffffff;  // the newest
    best[size_t(at.y) * a.groups + at.x] = most;
}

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

// The loop over the values v of a thread's groups. Up to 8 of them stay in registers.
#define FOR_GROUPS(...)                                                                            \
    for (int w = first; w < end; w += 8) {                                                         \
        if (per > 8) {                                                                             \
            UNROLL                                                                                 \
            for (int i = 0; i < 8; ++i) key[i] = w + i < end ? row[w + i] : 0;                     \
        }                                                                                          \
        UNROLL                                                                                     \
        for (int i = 0; i < 8; ++i) {                                                              \
            const uint v = key[i];                                                                 \
            if (v > 0) __VA_ARGS__                                                                 \
        }                                                                                          \
    }

// One threadgroup of 1024 threads a token: finds the cut among the groups' values, and marks the groups above it and as many of
// those at it as there is room for.
kernel void csa_choose(constant CsaCandidates& a [[buffer(0)]], device const int* visible [[buffer(2)]], device const uint* best [[buffer(3)]],
                       device uchar* taken [[buffer(4)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shared s;
    const int groups = (visible[t] + a.size - 1) / a.size;
    device const uint* row = best + size_t(t) * a.groups;
    const int per = (groups + THREADS - 1) / THREADS, first = min(int(tid) * per, groups), end = min(first + per, groups);
    uint key[8];
    UNROLL
    for (int i = 0; i < 8; ++i) key[i] = first + i < end ? row[first + i] : 0;
    // The cut lies between lo and hi. Digits of 11 bits of what is left of the range, the best first.
    uint lo = 0xffffffff, hi = 0, count = 0;
    FOR_GROUPS({
        lo = min(lo, v);
        hi = max(hi, v);
        ++count;
    })
    lo = least(lo, sg, lane, s);
    hi = ~least(~hi, sg, lane, s);
    count = simd_sum(count);
    if (lane == 0) s.part[sg] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    count = simd_sum(s.part[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint want = a.top;
    if (count <= want) hi = lo;  // all that have a value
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
    uint equal = 0;
    FOR_GROUPS({ equal += v == lo; })
    uint rank = before(equal, sg, lane, s);
    device uchar* mark = taken + size_t(t) * a.groups;
    for (int b = tid; b < a.groups; b += THREADS)
        if (b >= groups) mark[b] = 0;
    for (int w = first; w < end; w += 8) {
        if (per > 8) {
            UNROLL
            for (int i = 0; i < 8; ++i) key[i] = w + i < end ? row[w + i] : 0;
        }
        UNROLL
        for (int i = 0; i < 8; ++i) {
            if (w + i >= end) break;
            rank += key[i] == lo;
            mark[w + i] = key[i] > 0 && (key[i] > lo || (key[i] == lo && rank <= want));
        }
    }
}

// Marks of groups to a mask of rows, 16 rows a thread.
kernel void csa_mask(constant CsaCandidates& a [[buffer(0)]], device const int* visible [[buffer(2)]], device const uchar* taken [[buffer(4)]],
                     device uchar* mask [[buffer(5)]], uint2 at [[thread_position_in_grid]]) {
    const int seen = visible[at.y];
    device const uchar* mark = taken + size_t(at.y) * a.groups;
    device uchar* out = mask + size_t(at.y) * a.n;
    UNROLL
    for (int i = 0; i < 16; ++i) {
        const int j = int(at.x) * 16 + i;
        if (j < a.n) out[j] = j < seen ? mark[j / a.size] : 0;
    }
}

// ---- score_bf16 ----

inline uint to_bf16(float x) {
    const uint u = as_type<uint>(x);
    return (u + 0x7fff + (u >> 16 & 1)) >> 16;
}
kernel void csa_round(device const packed_float4* x [[buffer(0)]], device packed_ushort4* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const uint4 u = as_type<uint4>(float4(x[i]));
    out[i] = ushort4((u + 0x7fff + (u >> 16 & 1)) >> 16);
}

// A simdgroup rounds CSA_KEYS keys into threadgroup memory and multiplies them with 32 queries at a time, which are all heads
// of some tokens or 32 of one.
kernel void csa_score(constant CsaScore& a [[buffer(0)]], device bfloat* q [[buffer(1)]], device const float* w [[buffer(2)]],
                      device const float* keys [[buffer(3)]], device const int* visible [[buffer(4)]], device float* scores [[buffer(5)]],
                      uint2 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int KEYS = CSA_KEYS, ROWS = 32, MOST = 128, ANY = int(dynamic_extent);
    typedef tensor<device bfloat, dextents<int, 2>, tensor_inline> Queries;
    typedef tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> Keys;
    threadgroup ushort4 tile[KEYS * MOST / 4];
    threadgroup float dots[ROWS][KEYS];
    const int lane = lane_, b0 = at.x * KEYS, count = min(KEYS, a.n - b0);
    for (int i = lane; i < KEYS * a.dim / 4; i += 32) {
        uint4 u = 0;
        if (i < count * a.dim / 4) u = as_type<uint4>(((device const float4*)(keys + size_t(b0) * a.dim))[i]);
        tile[i] = ushort4((u + 0x7fff + (u >> 16 & 1)) >> 16);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto shape = matmul2d_descriptor(ROWS, KEYS, ANY, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    Keys right((threadgroup bfloat*)tile, dextents<int, 2>(a.dim, KEYS), array<int, 2>({1, a.dim}));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> out((threadgroup float*)dots, dextents<int, 2>(KEYS, ROWS), array<int, 2>({1, KEYS}));
    for (int i = 0; i < a.tiles; ++i) {
        const int t0 = (int(at.y) * a.tiles + i) * a.tokens, tokens = min(a.tokens, a.m - t0);
        if (tokens <= 0) break;
        int most = 0;
        for (int t = t0; t < t0 + tokens; ++t) most = max(most, visible[t]);
        float s[KEYS / 32];
        UNROLL
        for (int c = 0; c < KEYS / 32; ++c) s[c] = 0.0f;
        for (int h0 = 0; h0 < a.heads; h0 += ROWS) {
            const int rows = min(ROWS, tokens * a.heads - h0), heads = min(a.heads, ROWS);
            if (b0 < most) {
                Queries left(q + (size_t(t0) * a.heads + h0) * a.dim, dextents<int, 2>(a.dim, rows), array<int, 2>({1, a.dim}));
                auto part = product.template get_destination_cooperative_tensor<Queries, Keys, float>();
                product.run(left, right, part);
                part.store(out);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < tokens; ++e) {
                const int seen = visible[t0 + e];
                UNROLL
                for (int c = 0; c < KEYS / 32; ++c) {
                    const int j = 32 * c + lane;
                    if (a.tokens > 1) s[c] = 0.0f;
                    if (b0 + j < seen)
                        for (int h = 0; h < heads && e * heads + h < rows; ++h)
                            s[c] = fma(w[size_t(t0 + e) * a.heads + h0 + h], max(dots[e * heads + h][j], 0.0f), s[c]);
                    if (j < count && h0 + ROWS >= a.heads) scores[size_t(t0 + e) * a.n + b0 + j] = b0 + j < seen ? a.scale * s[c] : -INFINITY;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---- attend ----

constant int TYPE [[function_constant(0)]];
constant bool WHOLE_SLABS [[function_constant(1)]];  // dim is a multiple of 32
constant int NOTHING = -(1 << 28);                   // the exponent of a sum that has seen nothing yet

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
inline CsaHead sink_of(float sink) {
    CsaHead s = {NOTHING, 0.0f};
    if (sink > -INFINITY) s.sum = exponential(sink, s.exponent);
    return s;
}

// The lane's J neighbouring channels of a row, as float32.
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
template <int J>
inline void load(device const uchar* data, device const half* scales, size_t row, int dim, int lane, thread float* x) {
    const size_t at = row * dim + lane * J;
    if (!WHOLE_SLABS) {
        UNROLL
        for (int j = 0; j < J; ++j) {
            x[j] = 0.0f;
            if (lane * J + j >= dim) continue;
            if (TYPE == CSA_F32) x[j] = ((device const float*)data)[at + j];
            else if (TYPE == CSA_F16) x[j] = float(((device const half*)data)[at + j]);
            else x[j] = as_type<float>(uint(((device const ushort*)data)[at + j]) << 16);
        }
    } else if (TYPE == CSA_F32) {
        fetch<J, float, float2, float4>((device const float*)data + at, x);
    } else if (TYPE == CSA_F16) {
        half h[J];
        fetch<J, half, half2, half4>((device const half*)data + at, h);
        UNROLL
        for (int j = 0; j < J; ++j) x[j] = float(h[j]);
    } else if (TYPE == CSA_BF16) {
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

// Column c of a result, its last rot columns turned back; `other` is the other column of its pair.
inline float turned_back(constant CsaAttend& a, device const float* turn, int t, int c, float v, float other) {
    const int i = c - (a.dim - a.rot);
    if (i < 0) return v;
    device const float* p = turn + (size_t(t) * (a.rot / 2) + i / 2) * 2;
    return i & 1 ? fma(v, p[0], -(other * p[1])) : fma(v, p[0], other * p[1]);
}

// A threadgroup takes 16 heads of a token over a piece of its rows, a simdgroup 2 heads with J columns a lane. The simdgroups stage
// 8 rows in threadgroup memory, one each, and every head then goes through them one after another, so that a row is read once for
// its product with the query and for the sum of the results.
template <int J>
kernel void csa_attend(constant CsaAttend& a [[buffer(0)]], device const float* q_all [[buffer(1)]], device const uchar* kv [[buffer(3)]],
                       device const half* kv_scales [[buffer(4)]], device const uchar* ckv [[buffer(5)]],
                       device const half* ckv_scales [[buffer(6)]], device const int2* span [[buffer(7)]], device const int* picks [[buffer(8)]],
                       device const int* count [[buffer(9)]], device float* part [[buffer(12)]], device CsaHead* part_head [[buffer(13)]],
                       uint3 at [[threadgroup_position_in_grid]], uint sg_ [[simdgroup_index_in_threadgroup]],
                       uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int ROWS = 8, R = CSA_HEADS / ROWS, V = (J + 3) / 4;
    threadgroup float4 tile[ROWS][32 * V];  // by float4: scalars take twice as long
    const int sg = sg_, lane = lane_, t = at.z, h0 = at.y * CSA_HEADS + sg * R, heads = min(R, a.heads - h0);
    const int first = span[t].x, near = max(0, span[t].y - first + 1);  // rows of the window
    const int begin = at.x * a.piece, end = min(begin + a.piece, near + count[t]);
    device const int* pick = picks + size_t(t) * a.k;

    float4 q[R][V], acc[R][V];
    UNROLL
    for (int r = 0; r < R; ++r) {
        device const float* p = q_all + (size_t(t) * a.heads + h0 + r) * a.dim + lane * J;
        UNROLL
        for (int j = 0; j < 4 * V; ++j) q[r][j / 4][j % 4] = r < heads && j < J && (WHOLE_SLABS || lane * J + j < a.dim) ? p[j] : 0.0f;
        UNROLL
        for (int j = 0; j < V; ++j) acc[r][j] = 0.0f;
    }
    int exponent[R] = {NOTHING, NOTHING};
    float sum[R] = {0.0f, 0.0f};
    for (int r0 = begin; r0 < end; r0 += ROWS) {
        const int own = r0 + sg;
        if (own < end) {
            float x[J];
            if (own < near) load<J>(kv, kv_scales, (first + own) % a.cap, a.dim, lane, x);
            else load<J>(ckv, ckv_scales, pick[own - near], a.dim, lane, x);
            UNROLL
            for (int j = 0; j < V; ++j) {
                float4 v = 0.0f;
                UNROLL
                for (int c = 0; c < 4; ++c)
                    if (4 * j + c < J) v[c] = x[4 * j + c];
                tile[sg][lane * V + j] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int n = min(ROWS, end - r0);
        for (int i = 0; i < n; ++i) {
            float4 v[V];
            UNROLL
            for (int j = 0; j < V; ++j) v[j] = tile[i][lane * V + j];
            float2 s = 0.0f;
            UNROLL
            for (int j = 0; j < V; ++j) s += float2(dot(q[0][j], v[j]), dot(q[1][j], v[j]));
            s = simd_sum(s) * a.scale;
            UNROLL
            for (int r = 0; r < R; ++r) {
                int e;
                float w = exponential(s[r], e);
                const int most = max(exponent[r], e);
                const float shrink = power(exponent[r] - most);
                w *= power(e - most);
                exponent[r] = most;
                sum[r] = fma(sum[r], shrink, w);
                UNROLL
                for (int j = 0; j < V; ++j) acc[r][j] = fma(acc[r][j], shrink, w * v[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    UNROLL
    for (int r = 0; r < R; ++r) {
        if (r >= heads) break;
        const size_t place = (size_t(at.x) * a.m + t) * a.heads + h0 + r;
        UNROLL
        for (int j = 0; j < J; ++j)
            if (WHOLE_SLABS || lane * J + j < a.dim) part[place * a.dim + lane * J + j] = acc[r][j / 4][j % 4];
        if (lane == 0) part_head[place] = {exponent[r], sum[r]};
    }
}

// ---- attend_bf16 ----

// Queries times the scale, rounded, with zeros up to a multiple of 32 columns.
kernel void csa_round_queries(constant CsaAttend& a [[buffer(0)]], device const float* q [[buffer(1)]], device ushort* out [[buffer(14)]],
                              uint2 at [[thread_position_in_grid]]) {
    const int c = at.x;
    out[size_t(at.y) * ((a.dim + 31) / 32 * 32) + c] = c < a.dim ? to_bf16(q[size_t(at.y) * a.dim + c] * a.scale) : 0;
}

// A threadgroup takes 16 heads of a token over a part of its rows, 16 rows at a time, which its S simdgroups round into threadgroup
// memory together. Then each has a slice of the columns, for which it multiplies queries with rows and keeps the sums of the results,
// and between the two the softmax of 16 / S heads. Weights are rounded against the largest logit so far, as the definition wants.
// S is chosen for slices of a multiple of 16 columns: matmul2d took 40, and gave wrong products (Metal 4.0 compiler 32023).
template <int J, int S>
kernel void csa_attend_bf16(constant CsaAttend& a [[buffer(0)]], device const float* sink [[buffer(2)]], device const uchar* kv [[buffer(3)]],
                            device const half* kv_scales [[buffer(4)]], device const uchar* ckv [[buffer(5)]],
                            device const half* ckv_scales [[buffer(6)]], device const int2* span [[buffer(7)]],
                            device const int* picks [[buffer(8)]], device const int* count [[buffer(9)]], device float* part [[buffer(12)]],
                            device CsaHead* part_head [[buffer(13)]], device bfloat* q_all [[buffer(14)]],
                            uint3 at [[threadgroup_position_in_grid]], uint sg_ [[simdgroup_index_in_threadgroup]],
                            uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int ROWS = 16, WIDTH = 32 * J, C = WIDTH / S, EACH = ROWS / S, PER = 8 / S;  // PER: heads of a lane, with one row of each
    threadgroup ushort tile[ROWS][WIDTH];
    threadgroup float logits[S][CSA_HEADS][ROWS];
    threadgroup ushort weights[CSA_HEADS][ROWS];
    threadgroup float shrinks[CSA_HEADS];
    const int sg = sg_, lane = lane_, t = at.z, h0 = at.y * CSA_HEADS, heads = min(CSA_HEADS, a.heads - h0);
    const int first = span[t].x, near = max(0, span[t].y - first + 1), rows = near + count[t];
    const int piece = (((rows + ROWS - 1) / ROWS + a.pieces - 1) / a.pieces) * ROWS;
    const int begin = at.x * piece, end = min(begin + piece, rows);
    device const int* pick = picks + size_t(t) * a.k;

    typedef tensor<device bfloat, dextents<int, 2>, tensor_inline> Queries;
    typedef tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> Tile;
    typedef tensor<threadgroup float, dextents<int, 2>, tensor_inline> Logits;
    constexpr auto shape = matmul2d_descriptor(CSA_HEADS, ROWS, C, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto turned = matmul2d_descriptor(CSA_HEADS, C, ROWS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> dots;
    matmul2d<turned, execution_simdgroup> add;
    Queries q(q_all + (size_t(t) * a.heads + h0) * WIDTH + sg * C, dextents<int, 2>(C, heads), array<int, 2>({1, WIDTH}));
    Tile right((threadgroup bfloat*)tile + sg * C, dextents<int, 2>(C, ROWS), array<int, 2>({1, WIDTH}));
    Logits own((threadgroup float*)logits[sg], dextents<int, 2>(ROWS, CSA_HEADS), array<int, 2>({1, ROWS}));
    Tile left((threadgroup bfloat*)weights, dextents<int, 2>(ROWS, CSA_HEADS), array<int, 2>({1, ROWS}));
    auto acc = add.template get_destination_cooperative_tensor<Tile, Tile, float>();
    UNROLL
    for (ushort i = 0; i < C; ++i) acc[i] = 0.0f;

    float most[PER], sum[PER];
#define HEAD(n) ((n) * 2 * S + 2 * sg + lane / 16)
    UNROLL
    for (int n = 0; n < PER; ++n) {
        most[n] = a.walk && HEAD(n) < heads ? sink[h0 + HEAD(n)] : -INFINITY;
        sum[n] = 0.0f;
    }
    for (int r0 = begin; r0 < end; r0 += ROWS) {
        UNROLL
        for (int n = 0; n < EACH; ++n) {
            const int r = sg + n * S, i = r0 + r;
            float x[J];
            if (i < near) load<J>(kv, kv_scales, (first + i) % a.cap, a.dim, lane, x);
            else if (i < end) load<J>(ckv, ckv_scales, pick[i - near], a.dim, lane, x);
            UNROLL
            for (int j = 0; j < J; ++j) tile[r][lane * J + j] = i < end ? to_bf16(x[j]) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto s = dots.template get_destination_cooperative_tensor<Queries, Tile, float>();
            dots.run(q, right, s);
            s.store(own);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL
        for (int n = 0; n < PER; ++n) {
            const int head = HEAD(n), r = lane % 16;
            float s = 0.0f;
            UNROLL
            for (int i = 0; i < S; ++i) s += logits[i][head][r];
            const bool there = head < heads && r0 + r < end;
            float now = max(most[n], there ? s : -INFINITY);
            UNROLL
            for (int h = 1; h < 16; h *= 2) now = max(now, simd_shuffle_xor(now, ushort(h)));
            int i = 0;
            float w = there ? exponential(max(s - now, -200.0f), i) : 0.0f;
            w *= power(min(i, 0)) * (i > 0 ? 2.0f : 1.0f);
            float shrink = 1.0f;
            if (now > most[n]) {
                shrink = most[n] > -INFINITY ? exponential(max(most[n] - now, -200.0f), i) : 0.0f;
                if (most[n] > -INFINITY) shrink *= power(min(i, 0));
            }
            most[n] = now;
            sum[n] = fma(sum[n], shrink, w);
            weights[head][r] = to_bf16(w);
            if (r == 0) shrinks[head] = shrink;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL
        for (ushort i = 0; i < C; ++i) acc[i] *= shrinks[acc.get_multidimensional_index(i)[1] % CSA_HEADS];
        add.run(left, right, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t place = (size_t(at.x) * a.m + t) * a.heads + h0;
    UNROLL
    for (int n = 0; n < PER; ++n) {
        UNROLL
        for (int h = 1; h < 16; h *= 2) sum[n] += simd_shuffle_xor(sum[n], ushort(h));
        int i = NOTHING;  // e^most = 2^i * f
        const float f = begin < end && most[n] > -INFINITY ? exponential(most[n], i) : 0.0f;
        if (lane % 16 == 0) {
            shrinks[HEAD(n)] = f;
            if (HEAD(n) < heads) part_head[place + HEAD(n)] = {i, sum[n] * f};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL
    for (ushort i = 0; i < C; ++i) {
        const auto p = acc.get_multidimensional_index(i);
        const int c = sg * C + p[0];
        if (int(p[1]) < heads && c < a.dim) part[(place + p[1]) * a.dim + c] = acc[i] * shrinks[p[1]];
    }
}

// The sum of the pieces and the sink: a simdgroup has 32 channels of a head, and a lane also the power of two of every
// 32nd piece, which it hands to the others.
kernel void csa_combine(constant CsaAttend& a [[buffer(0)]], device const float* sink [[buffer(2)]], device const float* turn [[buffer(10)]],
                        device float* y [[buffer(11)]], device const float* part [[buffer(12)]], device const CsaHead* part_head [[buffer(13)]],
                        uint3 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int TURNS = CSA_PIECES / 32;
    const size_t all = size_t(a.m) * a.heads, row = size_t(at.z) * a.heads + at.y;
    const int c = at.x * 32 + lane;
    const CsaHead extra = sink_of(sink[at.y]);
    CsaHead head[TURNS];
    int most = extra.exponent;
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
    sum = simd_sum(sum) + extra.sum * power(extra.exponent - most);
    s = sum > 0.0f ? s / sum : 0.0f;
    const float other = simd_shuffle_xor(s, ushort(1));
    if (c < a.dim) y[row * a.dim + c] = turned_back(a, turn, at.z, c, s, other);
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define ATTEND(J) KERNEL("csa_attend_" #J, csa_attend<J>)
ATTEND(1) ATTEND(2) ATTEND(3) ATTEND(4) ATTEND(5) ATTEND(6) ATTEND(7) ATTEND(8)
ATTEND(9) ATTEND(10) ATTEND(11) ATTEND(12) ATTEND(13) ATTEND(14) ATTEND(15) ATTEND(16)
#define ATTEND_BF16(J, S) KERNEL("csa_attend_bf16_" #J, csa_attend_bf16<J, S>)
ATTEND_BF16(1, 2) ATTEND_BF16(2, 4) ATTEND_BF16(3, 2) ATTEND_BF16(4, 8) ATTEND_BF16(5, 2) ATTEND_BF16(6, 4) ATTEND_BF16(7, 2) ATTEND_BF16(8, 8)
ATTEND_BF16(9, 2) ATTEND_BF16(10, 4) ATTEND_BF16(11, 2) ATTEND_BF16(12, 8) ATTEND_BF16(13, 2) ATTEND_BF16(14, 4) ATTEND_BF16(15, 2) ATTEND_BF16(16, 8)
