// The sparse attention index on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// sparse_index_metal.h.
//
// Scores: a threadgroup holds a tile of 32 keys and multiplies it with the queries of several tokens in
// 8 x 8 matrices, so that a key is read from memory once for all of them.
//
// Choice: one threadgroup a token, or a part of its row. It counts the scores in 2048 bins of equal width, ranks the few in the
// bin of the k-th best, and writes the positions in order. If that bin has many scores, because they are
// tied or very uneven, it is split by the bits of its scores, 16 ways at a time.
//
// Compile with -fmetal-math-mode=safe: infinities and NaN have a meaning here, and the fast mode assumes
// that there are none.
#include <metal_stdlib>
#include "sparse_index_metal.h"
using namespace metal;

constant uint HEADS [[function_constant(0)]];
constant uint DIM [[function_constant(1)]];

kernel void index_score(constant IndexScore& a [[buffer(0)]],
                        device const float* q [[buffer(1)]],      // [m][heads][dim]
                        device const float* w [[buffer(2)]],      // [m][heads]
                        device const float* keys [[buffer(3)]],   // [n][dim]
                        device const int* visible [[buffer(4)]],  // [m]
                        device float* scores [[buffer(5)]],       // [m][n]
                        uint2 g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint KEYS = 32, WIDE = 128;
    threadgroup float4 tile[KEYS * WIDE / 4];
    threadgroup float dots[4][16 * KEYS], part[4][KEYS];
    const uint j0 = g.x * KEYS, count = min(KEYS, a.whole - j0), t0 = g.y * INDEX_TOKENS;
    // keys wider than WIDE stay in memory
    if (DIM <= WIDE)
        for (uint i = tid; i < KEYS * DIM / 4; i += 128)
            if (i < count * DIM / 4) tile[i] = ((device const float4*)(keys + size_t(j0) * DIM))[i];
    for (uint t = t0; t < min(a.m, t0 + INDEX_TOKENS); ++t) {
        const uint seen = uint(visible[t]);
        if (seen <= a.enough) {
            if (a.enough == 0 && sg == 0 && lane < count) scores[size_t(t) * a.n + j0 + lane] = -INFINITY;
            continue;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = 0.0f;
        if (j0 < seen)
            for (uint h0 = 16 * sg; h0 < HEADS; h0 += 64) {
                device const float* qs = q + (size_t(t) * HEADS + h0) * DIM;
                simdgroup_float8x8 acc[2][4];
                for (uint h = 0; h < 2; ++h)
                    for (uint j = 0; j < 4; ++j) acc[h][j] = simdgroup_float8x8(0.0f);
                for (uint d = 0; d < DIM; d += 8) {
                    simdgroup_float8x8 x[2], y;
                    for (uint h = 0; h < 2; ++h)
                        if (h0 + 8 * h < HEADS) simdgroup_load(x[h], qs + size_t(8 * h) * DIM + d, DIM);
                    for (uint j = 0; j < 4; ++j)
                        if (8 * j < count) {
                            if (DIM <= WIDE) simdgroup_load(y, (threadgroup const float*)tile + 8 * j * DIM + d, DIM, ulong2(0), true);
                            else simdgroup_load(y, keys + size_t(j0 + 8 * j) * DIM + d, DIM, ulong2(0), true);
                            for (uint h = 0; h < 2; ++h)
                                if (h0 + 8 * h < HEADS) simdgroup_multiply_accumulate(acc[h][j], x[h], y, acc[h][j]);
                        }
                }
                for (uint h = 0; h < 2; ++h)
                    for (uint j = 0; j < 4; ++j) simdgroup_store(acc[h][j], dots[sg] + 8 * h * KEYS + 8 * j, KEYS);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint h = 0; h < 16; ++h)
                    if (h0 + h < HEADS) s = fma(w[size_t(t) * HEADS + h0 + h], max(dots[sg][h * KEYS + lane], 0.0f), s);
            }
        part[sg][lane] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < count) {
            s = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]);
            scores[size_t(t) * a.n + j0 + lane] = j0 + lane < seen ? a.scale * s : -INFINITY;
        }
    }
}

// Any heads and dim: a simdgroup a score, a lane every 32nd head.
kernel void index_score_rest(constant IndexScore& a [[buffer(0)]],
                             device const float* q [[buffer(1)]],
                             device const float* w [[buffer(2)]],
                             device const float* keys [[buffer(3)]],
                             device const int* visible [[buffer(4)]],
                             device float* scores [[buffer(5)]],
                             uint2 g [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint j = a.whole + g.x, t = g.y, seen = uint(visible[t]);
    if (a.enough > 0 && seen <= a.enough) return;
    float s = 0.0f;
    if (j < seen) {
        device const float* key = keys + size_t(j) * DIM;
        for (uint h = lane; h < HEADS; h += 32) {
            device const float* x = q + (size_t(t) * HEADS + h) * DIM;
            float dot = 0.0f;
            for (uint d = 0; d < DIM; ++d) dot = fma(x[d], key[d], dot);
            s = fma(w[size_t(t) * HEADS + h], max(dot, 0.0f), s);
        }
        s = a.scale * simd_sum(s);
    } else {
        s = -INFINITY;
    }
    if (lane == 0) scores[size_t(t) * a.n + j] = s;
}

// The scores' order as that of unsigned integers; 0 for a position that is not available.
inline uint order_of(uint bits) {
    const uint size = bits & 0x7fffffff;
    if (size > 0x7f800000 || bits == 0xff800000) return 0;  // NaN, -infinity
    return bits >> 31 ? ~bits : bits | 0x80000000;
}

// One core reads a long row slowly. PARTS picks the best k of every part of a row, each on a core of its own,
// and MERGE the best k of those: the parts are in order, so what they leave is too.
constant uint STAGE [[function_constant(2)]];
constant bool PARTS = STAGE == INDEX_PARTS, MERGE = STAGE == INDEX_MERGE;

constant uint BINS = 2048, LIST = 256, GROUPS = 32;

struct Shared {
    atomic_uint bins[BINS];
    uint list[LIST];
    uint part[GROUPS][16];
    float2 range[GROUPS];
    atomic_uint listed;
    uint bin, need;
};

inline uint sum_all(uint v, uint sg, uint lane, threadgroup Shared& s) {
    v = simd_sum(v);
    if (lane == 0) s.part[sg][0] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = simd_sum(s.part[lane][0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

kernel void index_select(constant IndexSelect& a [[buffer(0)]],
                         device const uint* scores [[buffer(1)]],  // [m][n], the bits of float32
                         device const int* visible [[buffer(2)]],  // [m]
                         device int* idx [[buffer(3)]],            // [m][k]; PARTS: [m][parts][k]
                         device uint* best [[buffer(4), function_constant(PARTS)]],       // [m][parts][k], their scores
                         device const int* from [[buffer(5), function_constant(MERGE)]],  // idx of PARTS
                         uint2 g [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Shared s;
    const uint t = g.y, seen = uint(visible[t]), k = a.k, threads = 32 * GROUPS;
    if (a.trusted && seen <= k) {
        if (!PARTS)
            for (uint i = tid; i < k; i += threads) idx[size_t(t) * k + i] = i < seen ? int(i) : -1;
        return;
    }
    const uint parts = STAGE == INDEX_WHOLE ? 1 : (a.n + a.part - 1) / a.part, base = PARTS ? g.x * a.part : 0;
    const uint n = MERGE ? parts * k : PARTS ? min(max(seen, base) - base, a.part) : seen;
    const size_t place = (size_t(t) * (PARTS ? parts : 1) + g.x) * k;
    device const uint* row = scores + size_t(t) * (MERGE ? parts * k : a.n) + base;
    device int* out = idx + place;
    // Simdgroup sg has the positions from `first` on, a lane every 32nd: positions in order are rows of
    // lanes in order.
    const uint rows = (n + threads - 1) / threads, first = sg * rows * 32 + lane, end = min(n, (sg + 1) * rows * 32);
    float low = INFINITY, high = -INFINITY;
    uint available = 0;
    for (uint i = first; i < end; i += 32) {
        const uint bits = row[i];
        if (order_of(bits) == 0) continue;
        ++available;
        const float v = clamp(as_type<float>(bits), -1e37f, 1e37f);
        low = min(low, v);
        high = max(high, v);
    }
    available = sum_all(available, sg, lane, s);
    const uint chosen = min(k, available);
    for (uint i = tid; i < k; i += threads)
        if (i >= chosen) {
            out[i] = -1;
            if (PARTS) best[place + i] = 0xff800000;  // -infinity
        }
    if (chosen == 0) return;
    uint cut = 0, equal = 0;  // takes the scores above `cut` and the first `equal` of those that are it
    if (chosen < available) {
        const float2 r(simd_min(low), simd_max(high));
        if (lane == 0) s.range[sg] = r;
        for (uint i = tid; i < BINS; i += threads) atomic_store_explicit(&s.bins[i], 0, memory_order_relaxed);
        if (tid == 0) atomic_store_explicit(&s.listed, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        low = simd_min(s.range[lane].x);
        high = simd_max(s.range[lane].y);
        // The best score is in bin 0. Rounding cannot change the order of two scores' bins.
        const float scale = high > low ? float(BINS - 1) / (high - low) : 0.0f;
#define BIN(bits) min(uint((high - clamp(as_type<float>(bits), -1e37f, 1e37f)) * scale), BINS - 1)
        for (uint i = first; i < end; i += 32) {
            const uint bits = row[i];
            if (order_of(bits)) atomic_fetch_add_explicit(&s.bins[BIN(bits)], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // the bin with the last one chosen, and how many of it are
        constexpr uint EACH = BINS / (32 * GROUPS);
        uint mine[EACH], sum = 0;
        for (uint i = 0; i < EACH; ++i) sum += mine[i] = atomic_load_explicit(&s.bins[tid * EACH + i], memory_order_relaxed);
        uint before = simd_prefix_exclusive_sum(sum);
        if (lane == 31) s.part[sg][0] = before + sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        before += simd_sum(lane < sg ? s.part[lane][0] : 0);
        for (uint i = 0; i < EACH; ++i) {
            if (before < chosen && before + mine[i] >= chosen) {
                s.bin = tid * EACH + i;
                s.need = chosen - before;
            }
            before += mine[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bin = s.bin;
        uint need = s.need;
        const uint population = atomic_load_explicit(&s.bins[bin], memory_order_relaxed);
        if (population <= LIST) {
            for (uint i = first; i < end; i += 32) {
                const uint bits = row[i];
                if (order_of(bits) && BIN(bits) == bin)
                    s.list[atomic_fetch_add_explicit(&s.listed, 1, memory_order_relaxed)] = order_of(bits);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < population) {
                const uint v = s.list[tid];
                uint above = 0, same = 0;
                for (uint i = 0; i < population; ++i) {
                    above += s.list[i] > v;
                    same += s.list[i] == v;
                }
                if (above < need && above + same >= need) {  // all that get here write the same
                    s.part[0][0] = v;
                    s.part[0][1] = need - above;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cut = s.part[0][0];
            equal = s.part[0][1];
        } else {
            uint lo = 0xffffffff, hi = 0;
            for (uint i = first; i < end; i += 32) {
                const uint bits = row[i], v = order_of(bits);
                if (v && BIN(bits) == bin) {
                    lo = min(lo, v);
                    hi = max(hi, v);
                }
            }
            lo = simd_min(lo);
            hi = simd_max(hi);
            if (lane == 0) {
                s.part[sg][0] = lo;
                s.part[sg][1] = hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            lo = simd_min(s.part[lane][0]);
            hi = simd_max(s.part[lane][1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // the need-th best has a value in lo .. hi, and so have only scores of this bin
            while (lo < hi) {
                const uint shift = max(28u - min(28u, clz(hi - lo)), 0u);  // 16 parts or fewer
                uint4 count[4] = {0, 0, 0, 0};
                for (uint i = first; i < end; i += 32) {
                    const uint v = order_of(row[i]);
                    const uint part = v < lo || v > hi ? 16 : (v - lo) >> shift;
                    for (uint c = 0; c < 4; ++c) count[c] += uint4(part == 4 * c + uint4(0, 1, 2, 3));
                }
                for (uint c = 0; c < 4; ++c) {
                    count[c] = simd_sum(count[c]);
                    if (lane == 0)
                        for (uint e = 0; e < 4; ++e) s.part[sg][4 * c + e] = count[c][e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint c = 0; c < 4; ++c)
                    count[c] = simd_sum(uint4(s.part[lane][4 * c], s.part[lane][4 * c + 1], s.part[lane][4 * c + 2], s.part[lane][4 * c + 3]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint part = 15;
                for (; part > 0; --part) {
                    const uint c = count[part / 4][part % 4];
                    if (c >= need) break;
                    need -= c;
                }
                lo += part << shift;
                hi = min(hi, lo + ((1u << shift) - 1));
            }
            cut = lo;
            equal = need;
        }
    }
    // The positions in order: a simdgroup counts its own, then knows where to write.
    uint2 count = 0;
    for (uint i = first; i < end; i += 32) {
        const uint v = order_of(row[i]);
        count += uint2(v > cut, v == cut && cut > 0);
    }
    count = simd_sum(count);
    if (lane == 0) {
        s.part[sg][0] = count.x;
        s.part[sg][1] = count.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    count = simd_sum(lane < sg ? uint2(s.part[lane][0], s.part[lane][1]) : uint2(0));
    uint at = count.x + min(count.y, equal), same = count.y;
    for (uint i = sg * rows * 32; i < end; i += 32) {
        const uint v = i + lane < end ? order_of(row[i + lane]) : 0;
        const ulong ties = ulong(simd_vote::vote_t(simd_ballot(v == cut && cut > 0)));
        const uint before = (1u << lane) - 1;
        const bool take = v > cut || (v == cut && cut > 0 && same + popcount(uint(ties) & before) < equal);
        const uint taken = uint(ulong(simd_vote::vote_t(simd_ballot(take))));
        if (take) {
            const uint to = at + popcount(taken & before);
            out[to] = MERGE ? from[size_t(t) * n + i + lane] : int(base + i + lane);
            if (PARTS) best[place + to] = row[i + lane];
        }
        at += popcount(taken);
        same += popcount(uint(ties));
    }
}
