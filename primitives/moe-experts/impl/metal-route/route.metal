// See route_metal.h.
//
// - route_sort: a threadgroup a token, a simdgroup for 64 experts. Each simdgroup sorts its own, two in a lane, in registers (a
//   bitonic network); then the first sorts the best sixteen of every simdgroup. Only the picks' logits are looked up again, for the
//   weights.
// - route_lanes: a simdgroup a token. A lane has every 32nd expert in registers. The picks come one after another, each the
//   largest of what is left, the lower expert on a tie.
// - route_table: lane j % 32 looks up pick j and reads only that expert's logit.
//
// The scores are added up with the rounding errors kept. Loops over arrays of a thread end at compile-time bounds.
#include <metal_stdlib>
#include "route_metal.h"
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

enum Score : uint { SOFTMAX, SIGMOID, SQRT_SOFTPLUS, SIGMOID_LOGIT_BIAS, SOFTMAX_OF_PICKS };
constant uint SCORE [[function_constant(0)]];
constant bool BY_LOGIT = SCORE == SIGMOID_LOGIT_BIAS || SCORE == SOFTMAX_OF_PICKS;
constant bool BIASED [[function_constant(1)]];

// e^x; infinity from 2^128 and zero below 2^-126.
inline float exponential(float x) {
    x = clamp(x, -1000.0f, 1000.0f);
    const float k = rint(x * 1.44269504f);
    float f = fma(k, -0x1.62e4p-1f, x);  // ln 2 in two parts, the first with few bits
    f = fma(k, -0x1.7f7d1cp-20f, f);
    float p = 1.0f / 5040.0f;
    p = fma(p, f, 1.0f / 720.0f);
    p = fma(p, f, 1.0f / 120.0f);
    p = fma(p, f, 1.0f / 24.0f);
    p = fma(p, f, 1.0f / 6.0f);
    p = fma(p, f, 0.5f);
    p = fma(p, f, 1.0f);
    p = fma(p, f, 1.0f);
    const int e = int(k);
    if (e > 127) return INFINITY;
    return e < -126 ? 0.0f : p * as_type<float>(uint(e + 127) << 23);
}
inline float sigmoid(float v) { return 1.0f / (1.0f + exponential(-v)); }

// sqrt(ln(1 + exp(v))). With h = exp(-|v| / 2) and t = h * h it is sqrt(v + ln(1 + t)) above 0 and h * sqrt(ln(1 + t) / t) below,
// where neither 1 + exp(v) can lose exp(v) nor exp(v) vanish before the score does.
// ln(1 + t) = 2 atanh(z), z = t / (2 + t) <= 1 / 3; atanh(z) / z is a polynomial in z^2 here, good to 6e-9.
inline float sqrt_softplus(float v) {
    const float h = exponential(-0.5f * abs(v)), t = h * h, d = 1.0f / (2.0f + t), z = t * d, w = z * z;
    float p = fma(0.14005996f, w, 0.14000902f);
    p = fma(p, w, 0.20010763f);
    p = fma(p, w, 0.3333321f);
    const float ratio = 2.0f * d * fma(p, w, 1.0f);  // ln(1 + t) / t
    return v > 0.0f ? sqrt(fma(t, ratio, v)) : h * sqrt(ratio);
}
inline float score_of(float v) { return SCORE == SQRT_SOFTPLUS ? sqrt_softplus(v) : sigmoid(v); }

// A sum with its rounding errors.
struct Sum {
    float total = 0.0f, lost = 0.0f;
    void add(float x) {
        const float next = total + x, back = next - total;
        lost += (total - (next - back)) + (x - back);
        total = next;
    }
    float value(float eps) const { return total + (lost + eps); }
};

// ---- Sorting ----

constant int NONE = 0x7fffffff;

// (key, expert) in the order of the picks: the larger key first, of equal ones the lower expert.
inline bool before(uint a, int i, uint b, int j) { return a > b || (a == b && i < j); }

// A bitonic sort of the simdgroup's 32 P pairs from this step on: pair lane * P + r is in k[r], e[r].
template <int SIZE, int STRIDE, int P>
inline void sort_from(thread uint (&k)[P], thread int (&e)[P], int lane) {
    UNROLL
    for (int r = 0; r < P; ++r) {
        const int at = lane * P + r;
        if constexpr (STRIDE >= P) {
            const uint other = simd_shuffle_xor(k[r], ushort(STRIDE / P));
            const int whose = simd_shuffle_xor(e[r], ushort(STRIDE / P));
            const bool take = before(k[r], e[r], other, whose) != (!(at & STRIDE) == !(at & SIZE));
            k[r] = take ? other : k[r], e[r] = take ? whose : e[r];
        } else if (!(r & STRIDE)) {
            const int q = r | STRIDE, i = e[r], j = e[q];
            const uint a = k[r], b = k[q];
            const bool swap = before(a, i, b, j) != !(at & SIZE);
            k[r] = swap ? b : a, e[r] = swap ? j : i;
            k[q] = swap ? a : b, e[q] = swap ? i : j;
        }
    }
    if constexpr (STRIDE > 1) {
        sort_from<SIZE, STRIDE / 2>(k, e, lane);
    } else if constexpr (SIZE < 32 * P) {
        sort_from<SIZE * 2, SIZE>(k, e, lane);
    }
}

kernel void route_sort(constant RouteArgs& a [[buffer(0)]], device const float* logits_all [[buffer(1)]], device const float* bias [[buffer(2)]],
                       device int* idx [[buffer(3)]], device float* weight [[buffer(4)]], uint token [[threadgroup_position_in_grid]],
                       uint group_ [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]],
                       uint lane_ [[thread_index_in_simdgroup]]) {
    threadgroup uint keys[8 * 16];
    threadgroup int experts[8 * 16];
    threadgroup float kept[8 * 64], picked[16];  // the logits; the picks' scores
    const int group = group_, lane = lane_;
    device const float* logits = logits_all + size_t(token) * a.n;
    uint key[2];
    int e[2];
    UNROLL
    for (int r = 0; r < 2; ++r) {
        const int own = group * 64 + lane * 2 + r;
        const float v = own < a.n ? logits[own] : -INFINITY;
        kept[own] = v;
        const float s = BY_LOGIT ? v : score_of(v);
        const float choice = s + (BIASED && own < a.n ? bias[own] : 0.0f);
        const uint bits = choice == 0.0f ? 0u : as_type<uint>(choice);  // one for both zeros
        // the order of the floats; behind it what is ruled out, and then what is not there
        key[r] = own >= a.n ? 0u : v == -INFINITY ? 1u : bits ^ (bits >> 31 ? 0xffffffffu : 0x80000000u);
        e[r] = own < a.n ? own : NONE;
    }
    sort_from<2, 1>(key, e, lane);
    if (lane < 8) {
        UNROLL
        for (int r = 0; r < 2; ++r) keys[group * 16 + lane * 2 + r] = key[r], experts[group * 16 + lane * 2 + r] = e[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group) return;
    uint top[4];
    int whose[4];
    UNROLL
    for (int r = 0; r < 4; ++r) {
        const int at = lane * 4 + r;
        const bool there = at < int(groups) * 16;
        top[r] = there ? keys[at] : 0u;
        whose[r] = there ? experts[at] : NONE;
    }
    sort_from<2, 1>(top, whose, lane);
    // picks 4 lane .. 4 lane + 3
    const float most = SCORE == SOFTMAX_OF_PICKS ? simd_broadcast_first(lane == 0 ? kept[whose[0]] : 0.0f) : 0.0f;
    device int* its_idx = idx + size_t(token) * a.k;
    UNROLL
    for (int r = 0; r < 4; ++r) {
        const int j = lane * 4 + r;
        if (j < a.k) {
            const float v = kept[whose[r]];
            picked[j] = SCORE == SOFTMAX_OF_PICKS ? exponential(v - most) : score_of(v);
            its_idx[j] = whose[r];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= a.k) return;
    Sum sum;
    for (int j = 0; j < a.k; ++j) sum.add(picked[j]);
    weight[size_t(token) * a.k + lane] = picked[lane] / (a.norm ? sum.value(a.eps) : 1.0f) * a.scale;
}

// ---- One pick after another ----

template <int EACH>
kernel void route_lanes(constant RouteArgs& a [[buffer(0)]], device const float* logits_all [[buffer(1)]], device const float* bias [[buffer(2)]],
                        device int* idx_all [[buffer(3)]], device float* weight_all [[buffer(4)]],
                        uint token [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    threadgroup float picked[EACH * 32];
    const int lane = lane_;
    device const float* logits = logits_all + size_t(token) * a.n;
    device int* idx = idx_all + size_t(token) * a.k;
    device float* weight = weight_all + size_t(token) * a.k;
    float score[EACH], choice[EACH];  // BY_LOGIT: the logit, because only the picks need their scores
    UNROLL
    for (int i = 0; i < EACH; ++i) choice[i] = lane + 32 * i < a.n ? logits[lane + 32 * i] : -INFINITY;
    if (SCORE == SOFTMAX) {
        float most = -INFINITY;
        Sum sum;
        UNROLL
        for (int i = 0; i < EACH; ++i) most = max(most, choice[i]);
        most = simd_max(most);
        UNROLL
        for (int i = 0; i < EACH; ++i) score[i] = exponential(choice[i] - most), sum.add(score[i]);
        const float whole = simd_sum(sum.value(0.0f));
        UNROLL
        for (int i = 0; i < EACH; ++i) score[i] /= whole;
    } else {
        UNROLL
        for (int i = 0; i < EACH; ++i) score[i] = BY_LOGIT ? choice[i] : score_of(choice[i]);
    }
    UNROLL
    for (int i = 0; i < EACH; ++i)
        if (choice[i] != -INFINITY) choice[i] = score[i] + (BIASED ? bias[lane + 32 * i] : 0.0f);
    Sum sum;
    float first = 0.0f;
    for (int j = 0; j < a.k; ++j) {
        float best = -INFINITY;
        int at = NONE;
        UNROLL
        for (int i = 0; i < EACH; ++i) {
            const bool more = choice[i] > best;
            best = more ? choice[i] : best;
            at = more ? lane + 32 * i : at;
        }
        const float top = simd_max(best);
        at = simd_min(best == top ? at : NONE);
        float its = -INFINITY;
        UNROLL
        for (int i = 0; i < EACH; ++i) {
            const bool mine = at == lane + 32 * i;
            its = mine ? score[i] : its;
            choice[i] = mine ? -INFINITY : choice[i];
        }
        its = simd_max(its);
        if (j == 0) first = its;
        if (SCORE == SIGMOID_LOGIT_BIAS) its = sigmoid(its);
        if (SCORE == SOFTMAX_OF_PICKS) its = exponential(its - first);
        if (lane == 0) {
            idx[j] = at;
            picked[j] = its;
        }
        sum.add(its);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float over = a.norm ? sum.value(a.eps) : 1.0f;
    for (int j = lane; j < a.k; j += 32) weight[j] = picked[j] / over * a.scale;
}
#define LANES(EACH) template [[host_name("route_lanes_" #EACH)]] kernel void route_lanes<EACH>( \
    constant RouteArgs&, device const float*, device const float*, device int*, device float*, uint, uint);
LANES(4)
LANES(8)
LANES(12)
LANES(16)
LANES(32)

// ---- Picks from a table ----

kernel void route_table(constant RouteArgs& a [[buffer(0)]], device const float* logits_all [[buffer(1)]], device const int* table [[buffer(2)]],
                        device int* idx_all [[buffer(3)]], device float* weight_all [[buffer(4)]], device const int* tokens [[buffer(5)]],
                        uint t [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    const int lane = lane_, token = tokens[t];
    device const float* logits = logits_all + size_t(t) * a.n;
    device int* idx = idx_all + size_t(t) * a.k;
    device float* weight = weight_all + size_t(t) * a.k;
    if (token < 0 || token >= a.rows) {
        for (int j = lane; j < a.k; j += 32) idx[j] = -1, weight[j] = 0.0f;
        return;
    }
    device const int* row = table + size_t(token) * a.k;
    Sum sum;
    float first = 0.0f;
    for (int j = lane; j < a.k; j += 32) {
        const int e = row[j];
        const float s = score_of(logits[e]);
        idx[j] = e;
        sum.add(s);
        if (j < 32) first = s;
        else weight[j] = s;
    }
    UNROLL
    for (int o = 16; o > 0; o /= 2) {
        const float other = simd_shuffle_xor(sum.total, ushort(o)), lost = simd_shuffle_xor(sum.lost, ushort(o));
        // the same two numbers in the same order in both lanes, so that both get the same
        const float x = lane & o ? sum.total : other;
        sum.total = lane & o ? other : sum.total;
        sum.lost += lost;
        sum.add(x);
    }
    const float over = a.norm ? sum.value(a.eps) : 1.0f;
    if (lane < a.k) weight[lane] = first / over * a.scale;
    for (int j = lane + 32; j < a.k; j += 32) weight[j] = weight[j] / over * a.scale;
}
