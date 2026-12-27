// See float_head_metal.h.
//
// The bound: a weight's high byte says which quarter of a power of two it lies in; v is the middle of it, or 0 for a weight without an
// exponent code. Then for a row w and a token x
//     w * x = v * x + (w - v) * x <= v * x + |w - v| |x|
// with the 2-norms (Cauchy and Schwarz). |w - v| is a number for each row, stored when the matrix is packed, with room for the
// rounding of all sums. For up to 8 tokens: `norm` takes |x|; `estimate` reads the high bytes, half of the matrix, for v * x; `bar`
// takes the exact product of the row with the largest estimate; `filter` lists the other rows whose bound is not below it; `refine`
// takes their products and `finish` the first of the largest.
#include <metal_stdlib>
using namespace metal;
#include "float_head_metal.h"

constant uint TILE = 64, THREADS = 256, GROUPS = 8;  // 8 simdgroups of 32
constant uint NONE = 0xffffffffu;

static inline uint twice(uint v) { return v | v << 16; }
static inline uint2 halves(uint v) { return uint2(v, v >> 16) & 0xff | (uint2(v, v >> 16) & 0xff00) << 8; }  // bytes 0 and 1, 2 and 3
// In each half, a byte's number: all ones where bits 2-6 are not all 0
static inline uint2 coded(uint2 h) { return (((h & 0x007c007cu) + 0x007c007cu & 0x00800080u) >> 7) * 0xffffu; }
// Two high bytes, in bits 0-7 and 16-23, to the bfloat16 in the middle of the numbers with them. middle = twice((base - 1) << 7 | 16)
static inline uint2 middle_of(uint2 h, uint middle) { return ((h & 0x00800080u) << 8 | ((h & 0x007f007fu) << 5) + middle) & coded(h); }
// With the low bytes: the numbers themselves. exponent = twice(base << 7)
static inline uint2 exact(uint2 h, uint2 l, uint exponent) {
    const uint2 escape = l & 0x00e000e0u, some = ((escape + 0x00e000e0u & 0x01000100u) >> 8) * 0xffffu, own = coded(h);
    const uint2 e = (((h & 0x007c007cu) << 5) + exponent - 0x00800080u & own) | (exponent - (escape << 2) & some & ~own);
    return (h & 0x00800080u) << 8 | e | (h & 0x00030003u) << 5 | (l & 0x001f001fu);
}
static inline float4 floats(uint2 v) { return as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u)); }

// Where row r's high bytes begin, in 16 bytes; and how far on its low bytes are.
static inline ulong high_at(uint r, uint k) { return ulong(r / TILE * TILE) * (k / 8) + r % TILE * (k / 16); }
static inline uint low_after(uint r, uint n, uint k) { return min(TILE, n - r / TILE * TILE) * (k / 16); }

static inline float add4(float4 a, float4 b, float sum) { return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, sum)))); }

// The exact product of a row, by a simdgroup.
static inline float product(device const uint4* W, device const uchar* base, constant HeadArgs& a, uint r, device const float4* x, uint lane) {
    device const uint4* high = W + high_at(r, a.k);
    device const uint4* low = high + low_after(r, a.n, a.k);
    const uint exponent = twice(uint(base[r / TILE]) << 7);
    float s = 0;
    for (uint c = lane; c < a.k / 16; c += 32) {
        const uint4 h = high[c], l = low[c];
        for (uint i = 0; i < 4; ++i) s = add4(floats(exact(halves(h[i]), halves(l[i]), exponent)), x[c * 4 + i], s);
    }
    return simd_sum(s);
}

struct Best {
    float value = 0;
    uint row = NONE;
    void offer(float v, uint r) thread {
        if (r != NONE && (row == NONE || v > value || (v == value && r < row))) value = v, row = r;
    }
};

// The best of `count` entries, for thread 0.
static inline Best best_of(device const float* values, device const uint* rows, uint count, threadgroup float* value, threadgroup uint* row, uint id) {
    Best best;
    for (uint i = id; i < count; i += THREADS) best.offer(values[i], rows[i]);
    value[id] = best.value, row[id] = best.row;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = THREADS / 2; s > 0; s >>= 1) {
        if (id < s) {
            best.offer(value[id + s], row[id + s]);
            value[id] = best.value, row[id] = best.row;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return best;
}

#define PLACE \
    uint3 group [[threadgroup_position_in_grid]], uint id [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]], uint3 groups [[threadgroups_per_grid]]

kernel void head_base(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device const ushort* W [[buffer(HEAD_W)]], device uchar* base [[buffer(HEAD_BASE)]],
                      device HeadToken* state [[buffer(HEAD_STATE)]], threadgroup atomic_uint* shared [[threadgroup(0)]], PLACE) {
    const uint tile = group.x;
    const uint count = min(TILE, a.n - tile * TILE) * a.k;
    device const ushort* w = W + ulong(tile * TILE) * a.k;
    if (id == 0) atomic_store_explicit(shared, 255, memory_order_relaxed), atomic_store_explicit(shared + 1, 0, memory_order_relaxed), atomic_store_explicit(shared + 2, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lo = 255, hi = 0, wrong = 0;
    for (uint i = id; i < count; i += THREADS) {
        const uint v = w[i] & 0x7fff, e = v >> 7;
        if (v) lo = min(lo, e), hi = max(hi, e), wrong |= e == 0 || e == 255;
    }
    atomic_fetch_min_explicit(shared, lo, memory_order_relaxed);
    atomic_fetch_max_explicit(shared + 1, hi, memory_order_relaxed);
    atomic_fetch_or_explicit(shared + 2, wrong, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id) return;
    const int least = atomic_load_explicit(shared, memory_order_relaxed), most = atomic_load_explicit(shared + 1, memory_order_relaxed);
    if (atomic_load_explicit(shared + 2, memory_order_relaxed) || most - least > 37) atomic_fetch_or_explicit(&state[0].count, 1, memory_order_relaxed);
    base[tile] = most ? max(least, most - 30) : 1;
}

// A simdgroup a row, tile after tile: a tile goes to `copy` and back.
kernel void head_pack(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device uint4* W [[buffer(HEAD_W)]], device const uchar* bases [[buffer(HEAD_BASE)]],
                      device float* rest [[buffer(HEAD_REST)]], device uint4* copy [[buffer(HEAD_COPY)]], PLACE) {
    const uint n = a.n, k = a.k;
    device uint4* own = copy + ulong(group.x) * TILE * (k / 8);
    for (uint tile = group.x; tile * TILE < n; tile += groups.x) {
        const uint first = tile * TILE, count = min(TILE, n - first), base = bases[tile], middle = twice((base - 1) << 7 | 16);
        device uint4* place = W + ulong(first) * (k / 8);
        // The squares are of weights over 2^(top - 127), which are below 4 and mostly above 2^-37: no float32 is too small or too large.
        const uint top = min(base + 30, 253u);
        const float scale = as_type<float>((254 - top) << 23);
        for (uint r = sg; r < count; r += GROUPS) {
            device const ushort* from = reinterpret_cast<device const ushort*>(place) + r * k;
            device uchar* high = reinterpret_cast<device uchar*>(own) + r * k;
            device uchar* low = high + count * k;
            float off = 0, all = 0;
            for (uint j = lane; j < k; j += 32) {
                const uint w = from[j], mantissa = w & 127;
                const int code = int(w >> 7 & 255) - int(base) + 1;
                uint h = w >> 8 & 0x80, l = 0;
                if (w & 0x7fff) h |= mantissa >> 5 | (code > 0 ? code << 2 : 0), l = (mantissa & 31) | (code > 0 ? 0 : (1 - code) << 5);
                high[j] = uchar(h), low[j] = uchar(l);
                const float v = as_type<float>(w << 16) * scale, d = v - as_type<float>(middle_of(uint2(h), middle).x << 16) * scale;
                off += d * d, all += v * v;
            }
            off = simd_sum(off), all = simd_sum(all);
            // An estimate has k / 32 + 5 roundings of 2^-24. For k >= 128 the second term is more than that and than what the bound's
            // own sums lose.
            if (lane == 0) rest[first + r] = (sqrt(off) * 1.001f + float(k) * 4 * 1.1920929e-7f * sqrt(all)) * as_type<float>(top << 23);
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint i = id; i < count * (k / 8); i += THREADS) place[i] = own[i];
        threadgroup_barrier(mem_flags::mem_device);
    }
}

kernel void head_rows(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device const uint4* W [[buffer(HEAD_W)]], device const uchar* base [[buffer(HEAD_BASE)]],
                      device const uint* list [[buffer(HEAD_LIST)]], device float* y [[buffer(HEAD_Y)]], PLACE) {
    const uint r = list[group.x];
    device const uchar* high = reinterpret_cast<device const uchar*>(W + high_at(r, a.k));
    device const uchar* low = high + low_after(r, a.n, a.k) * 16;
    for (uint j = id; j < a.k; j += THREADS)
        y[ulong(group.x) * a.k + j] = as_type<float>(exact(uint2(high[j]), uint2(low[j]), twice(uint(base[r / TILE]) << 7)).x << 16);
}

kernel void head_norm(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device const float4* X [[buffer(HEAD_X)]], device HeadToken* state [[buffer(HEAD_STATE)]],
                      threadgroup float* part [[threadgroup(0)]], PLACE) {
    device const float4* x = X + ulong(a.first + group.x) * (a.k / 4);
    float size = 0;
    for (uint c = id; c < a.k / 4; c += THREADS) size = max(size, max(max(fabs(x[c].x), fabs(x[c].y)), max(fabs(x[c].z), fabs(x[c].w))));
    size = simd_max(size);
    if (lane == 0) part[sg] = size;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    size = 0;
    for (uint i = 0; i < GROUPS; ++i) size = max(size, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    if (size > 0)
        for (uint c = id; c < a.k / 4; c += THREADS) sum += dot(x[c] / size, x[c] / size);
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id) return;
    sum = 0;
    for (uint i = 0; i < GROUPS; ++i) sum += part[i];
    state[group.x].norm = size * sqrt(sum) * 1.001f;
}

// For M tokens. A simdgroup takes two rows of a single token at once, which share the reads of x, or one row of several.
template <uint M>
kernel void head_estimate(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device const uint4* W [[buffer(HEAD_W)]], device const float4* X [[buffer(HEAD_X)]],
                          device const uchar* base [[buffer(HEAD_BASE)]], device float* y [[buffer(HEAD_Y)]], device float* values [[buffer(HEAD_VALUES)]],
                          device uint* rows [[buffer(HEAD_ROWS)]], threadgroup float* value [[threadgroup(0)]], threadgroup uint* row [[threadgroup(1)]], PLACE) {
    constexpr uint R = M == 1 ? 2 : 1;
    const uint n = a.n, k = a.k;
    device const float4* x = X + ulong(a.first) * (k / 4);
    Best best[M];
    for (uint r = (group.x * GROUPS + sg) * R; r < n; r += groups.x * GROUPS * R) {
        device const uint4* w = W + high_at(r, k);
        const uint middle = twice((uint(base[r / TILE]) - 1) << 7 | 16), have = min(R, n - r);
        float sum[R * M] = {};
        for (uint c = lane; c < k / 16; c += 32) {
            for (uint s = 0; s < R; ++s) {
                if (s >= have) break;
                const uint4 h = w[s * (k / 16) + c];
                for (uint i = 0; i < 4; ++i) {
                    const float4 v = floats(middle_of(halves(h[i]), middle));
                    for (uint t = 0; t < M; ++t) sum[s * M + t] = add4(v, x[t * (k / 4) + c * 4 + i], sum[s * M + t]);
                }
            }
        }
        for (uint s = 0; s < R; ++s) {
            for (uint t = 0; t < M; ++t) {
                const float v = simd_sum(sum[s * M + t]);
                if (lane == 0 && s < have) y[ulong(t) * n + r + s] = v, best[t].offer(v, r + s);
            }
        }
    }
    if (lane == 0)
        for (uint t = 0; t < M; ++t) value[t * GROUPS + sg] = best[t].value, row[t * GROUPS + sg] = best[t].row;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < M) {
        Best all;
        for (uint i = 0; i < GROUPS; ++i) all.offer(value[id * GROUPS + i], row[id * GROUPS + i]);
        values[id * HEAD_BLOCKS + group.x] = all.value, rows[id * HEAD_BLOCKS + group.x] = all.row;
    }
}

#define ESTIMATE(M) template [[host_name("head_estimate_" #M)]] kernel decltype(head_estimate<M>) head_estimate<M>;
ESTIMATE(1) ESTIMATE(2) ESTIMATE(3) ESTIMATE(4) ESTIMATE(5) ESTIMATE(6) ESTIMATE(7) ESTIMATE(8)

kernel void head_bar(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device const uint4* W [[buffer(HEAD_W)]], device const float4* X [[buffer(HEAD_X)]],
                     device const uchar* base [[buffer(HEAD_BASE)]], device const float* values [[buffer(HEAD_VALUES)]], device const uint* rows [[buffer(HEAD_ROWS)]],
                     device HeadToken* state [[buffer(HEAD_STATE)]], threadgroup float* value [[threadgroup(0)]], threadgroup uint* row [[threadgroup(1)]], PLACE) {
    const uint t = group.x;
    best_of(values + t * HEAD_BLOCKS, rows + t * HEAD_BLOCKS, a.blocks, value, row, id);
    if (sg) return;
    const uint r = row[0];
    const float bar = product(W, base, a, r, X + ulong(a.first + t) * (a.k / 4), lane);
    if (lane == 0) {
        state[t].bar = bar, state[t].row = r;
        atomic_store_explicit(&state[t].count, 0, memory_order_relaxed);
    }
}

kernel void head_filter(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device const float* rest [[buffer(HEAD_REST)]], device const float* y [[buffer(HEAD_Y)]],
                        device HeadToken* state [[buffer(HEAD_STATE)]], device uint* list [[buffer(HEAD_LIST)]], PLACE) {
    const uint t = group.y, r = group.x * THREADS + id;
    const bool keep = r < a.n && r != state[t].row && !(fma(state[t].norm, rest[r], y[ulong(t) * a.n + r]) + 1e-5f < state[t].bar);
    const uint some = simd_sum(uint(keep)), before = simd_prefix_exclusive_sum(uint(keep));
    if (!some) return;
    uint at = 0;
    if (lane == 0) at = atomic_fetch_add_explicit(&state[t].count, some, memory_order_relaxed);
    at = simd_broadcast_first(at);
    if (keep) list[ulong(t) * a.n + at + before] = r;
}

// As many threadgroups work as there are simdgroups' worth of rows.
static inline uint working(uint count) { return min(uint(HEAD_REFINERS), (count + GROUPS - 1) / GROUPS); }

kernel void head_refine(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device const uint4* W [[buffer(HEAD_W)]], device const float4* X [[buffer(HEAD_X)]],
                        device const uchar* base [[buffer(HEAD_BASE)]], device HeadToken* state [[buffer(HEAD_STATE)]], device const uint* lists [[buffer(HEAD_LIST)]],
                        device float* values [[buffer(HEAD_VALUES)]], device uint* rows [[buffer(HEAD_ROWS)]], threadgroup float* value [[threadgroup(0)]],
                        threadgroup uint* row [[threadgroup(1)]], PLACE) {
    const uint t = group.y, count = atomic_load_explicit(&state[t].count, memory_order_relaxed), active = working(count);
    if (group.x >= active) return;
    device const uint* list = lists + ulong(t) * a.n;
    Best best;
    for (uint i = group.x * GROUPS + sg; i < count; i += active * GROUPS)
        best.offer(product(W, base, a, list[i], X + ulong(a.first + t) * (a.k / 4), lane), list[i]);
    if (lane == 0) value[sg] = best.value, row[sg] = best.row;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id) return;
    for (uint i = 1; i < GROUPS; ++i) best.offer(value[i], row[i]);
    values[t * HEAD_BLOCKS + group.x] = best.value, rows[t * HEAD_BLOCKS + group.x] = best.row;
}

kernel void head_finish(constant HeadArgs& a [[buffer(HEAD_ARGS)]], device const float* values [[buffer(HEAD_VALUES)]], device const uint* rows [[buffer(HEAD_ROWS)]],
                        device HeadToken* state [[buffer(HEAD_STATE)]], device uint* result [[buffer(HEAD_ROW)]], threadgroup float* value [[threadgroup(0)]],
                        threadgroup uint* row [[threadgroup(1)]], PLACE) {
    const uint t = group.x, count = atomic_load_explicit(&state[t].count, memory_order_relaxed);
    Best best = best_of(values + t * HEAD_BLOCKS, rows + t * HEAD_BLOCKS, working(count), value, row, id);
    if (id) return;
    best.offer(state[t].bar, state[t].row);
    result[a.first + t] = best.row;
}
