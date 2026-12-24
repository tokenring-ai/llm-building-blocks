// The variance-normalised key/value cache (KVarN, kvarn_k4v2_g128) on Metal. Formulas, shapes and byte layout:
// ../../SPEC.md; how to dispatch: kvarn_cache_metal.h.
//
// Copyright 2026 Huawei Technologies Switzerland AG
// Copyright contributors to the vLLM project
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// MODIFIED FILE. The record layout, the variance normalisation and the packing of a tile derive from KVarN
// (https://github.com/huawei-csl/KVarN at 7586257f, Apache-2.0), by way of this repository's CUDA implementation
// (../cuda-tr-infer), whose method these kernels follow. Changed for Metal: a plane is balanced in the registers of 32
// simdgroups, which hold it by tokens and by channels; the scales are updated by products, not in logarithms; a simdgroup takes
// up to 4 queries, and reads whole words of codes; the sums of a query keep their power of two apart.
//
// Compile with -fmetal-math-mode=safe: what no query sees may hold NaN.
#include <metal_stdlib>
#include "kvarn_cache_metal.h"
using namespace metal;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int T = KVARN_T, ITERATIONS = 8;

// The Hadamard transform, not normalised, in a simdgroup's registers: channel 32 j + lane is v[j].
template <int R>
inline void butterflies(thread float* v, int lane) {
    UNROLL
    for (int h = 1; h < 32; h *= 2) {
        const bool upper = lane & h;
        UNROLL
        for (int j = 0; j < R; ++j) {
            const float other = simd_shuffle_xor(v[j], ushort(h));
            v[j] = upper ? other - v[j] : v[j] + other;
        }
    }
    UNROLL
    for (int h = 1; h < R; h *= 2)
        UNROLL
        for (int j = 0; j < R; ++j)
            if (!(j & h)) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}
// 1 / sqrt(d) for a power of two
inline float norm_of(int d) { return d == 32 ? 0x1.6a09e6p-3f : d == 64 ? 0.125f : d == 128 ? 0x1.6a09e6p-4f : d == 256 ? 0.0625f : 0x1.6a09e6p-5f; }

// ---- encode ----

// The rotated planes, rounded to float16: a simdgroup a row.
template <int R>
kernel void kvarn_rotate(constant KvarnTiles& a [[buffer(0)]], device const half* k [[buffer(1)]], device const half* v [[buffer(2)]],
                         device half* rotated [[buffer(4)]], uint3 at [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int d = 32 * R;
    const int row = at.x * 4 + sg, head = at.y % a.heads, tile = at.y / a.heads;
    device const half* in = (at.z ? v : k) + ((size_t(tile) * T + row) * a.heads + head) * d + lane;
    float x[R];
    UNROLL
    for (int j = 0; j < R; ++j) x[j] = float(in[32 * j]);
    butterflies<R>(x, lane);
    device half* out = rotated + ((size_t(at.z) * a.tiles * a.heads + at.y) * T + row) * d + lane;
    const float norm = float(half(norm_of(d)));
    UNROLL
    for (int j = 0; j < R; ++j) out[32 * j] = half(x[j] * norm);
}

// The standard deviations of lines with 32 N numbers each, scaled with a factor of the line and those of its numbers.
template <int LINES, int N>
inline void deviations(thread const half (&x)[LINES][N], thread const float* line, thread const float* across, thread float* out) {
    float sum[LINES], square[LINES];
    UNROLL
    for (int i = 0; i < LINES; ++i) {
        float s = 0.0f;
        UNROLL
        for (int j = 0; j < N; ++j) s = fma(float(x[i][j]), across[j], s);
        sum[i] = simd_sum(s) * (1.0f / (32 * N));
    }
    UNROLL
    for (int i = 0; i < LINES; ++i) {  // the mean is only nearly right: what is left of it is taken out
        float s = 0.0f, q = 0.0f;
        UNROLL
        for (int j = 0; j < N; ++j) {
            const float e = fma(float(x[i][j]), across[j], -sum[i]);
            s += e;
            q = fma(e, e, q);
        }
        s = simd_sum(s);
        square[i] = simd_sum(q) - s * s * (1.0f / (32 * N));
        out[i] = sqrt(max(square[i], 0.0f) / (32 * N - 1)) * line[i];
    }
}
// exp(clip(ln s + ln clip(sd, 1e-3, 1e3), -0.3, 10))
inline float updated(float s, float sd) { return clamp(s * clamp(sd, 1e-3f, 1e3f), 0x1.7b4c86p-1f, 0x1.5829dcp+14f); }

// A threadgroup of 32 simdgroups packs the keys (z = 0) or the values of a head of a tile. Each has the plane's numbers twice in
// its registers: 4 tokens, and R channels. So every sum along a line stays in a simdgroup, and only the scales go
// through threadgroup memory.
template <int R>
kernel void kvarn_encode(constant KvarnTiles& a [[buffer(0)]], device uchar* records [[buffer(3)]], device const half* rotated [[buffer(4)]],
                         uint3 at [[threadgroup_position_in_grid]], uint sg_ [[simdgroup_index_in_threadgroup]],
                         uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int d = 32 * R;
    threadgroup float token[T], channel[d];  // the reciprocals of the scales
    threadgroup float4 ends[32];
    const bool key = at.z == 0;
    const int sg = sg_, lane = lane_;
    device const half* plane = rotated + (size_t(at.z) * a.tiles * a.heads + at.y) * T * d;

    half rows[4][R], columns[R][4];  // channels lane R + j of tokens 4 sg + i; tokens 4 lane + i of channels R sg + j
    UNROLL
    for (int i = 0; i < 4; ++i)
        UNROLL
        for (int j = 0; j < R; ++j) {
            rows[i][j] = plane[(4 * sg + i) * d + R * lane + j];
            columns[j][i] = plane[(4 * lane + i) * d + R * sg + j];
        }
    float st[4], sc[R], best_t[4], best_c[R], dt[4], dc[R], by_token[4], by_channel[R], own_t[4], own_c[R];
    UNROLL
    for (int i = 0; i < 4; ++i) st[i] = best_t[i] = by_token[i] = own_t[i] = 1.0f;
    UNROLL
    for (int j = 0; j < R; ++j) sc[j] = best_c[j] = by_channel[j] = own_c[j] = 1.0f;
    float best = 0.0f;

#define PUT_TOKENS                                                 \
    UNROLL                                                         \
    for (int i = 0; i < 4; ++i) {                                  \
        st[i] = updated(st[i], dt[i]);                             \
        own_t[i] = 1.0f / st[i];                                   \
        if (lane == i) token[4 * sg + i] = own_t[i];               \
    }
#define PUT_CHANNELS                                               \
    UNROLL                                                         \
    for (int j = 0; j < R; ++j) {                                  \
        sc[j] = updated(sc[j], dc[j]);                             \
        own_c[j] = 1.0f / sc[j];                                   \
        if (lane == j) channel[R * sg + j] = own_c[j];             \
    }
#define GET_TOKENS                                                 \
    threadgroup_barrier(mem_flags::mem_threadgroup);               \
    UNROLL                                                         \
    for (int i = 0; i < 4; ++i) by_token[i] = token[4 * lane + i];
#define GET_CHANNELS                                               \
    threadgroup_barrier(mem_flags::mem_threadgroup);               \
    UNROLL                                                         \
    for (int j = 0; j < R; ++j) by_channel[j] = channel[R * lane + j];

    for (int iteration = 0;; ++iteration) {
        deviations<4, R>(rows, own_t, by_channel, dt);
        deviations<R, 4>(columns, own_c, by_token, dc);
        float4 e = float4(INFINITY, 0.0f, INFINITY, 0.0f);
        UNROLL
        for (int i = 0; i < 4; ++i) e.xy = float2(min(e.x, dt[i]), max(e.y, dt[i]));
        UNROLL
        for (int j = 0; j < R; ++j) e.zw = float2(min(e.z, dc[j]), max(e.w, dc[j]));
        if (lane == 0) ends[sg] = e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        e = ends[lane];
        const float2 low = simd_min(e.xz), high = simd_max(e.yw);
        const float uneven = high.x / max(low.x, 1e-8f) + high.y / max(low.y, 1e-8f);
        if (iteration == 0 || uneven <= best) {
            best = uneven;
            UNROLL
            for (int i = 0; i < 4; ++i) best_t[i] = st[i];
            UNROLL
            for (int j = 0; j < R; ++j) best_c[j] = sc[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (iteration == ITERATIONS) break;
        if (key) {
            PUT_TOKENS
            GET_TOKENS
            deviations<R, 4>(columns, own_c, by_token, dc);
            PUT_CHANNELS
            GET_CHANNELS
        } else {
            PUT_CHANNELS
            GET_CHANNELS
            deviations<4, R>(rows, own_t, by_channel, dt);
            PUT_TOKENS
            GET_TOKENS
        }
    }

    UNROLL
    for (int i = 0; i < 4; ++i)
        if (lane == i) token[4 * sg + i] = 1.0f / best_t[i];
    UNROLL
    for (int j = 0; j < R; ++j)
        if (lane == j) channel[R * sg + j] = 1.0f / best_c[j];
    GET_TOKENS
    GET_CHANNELS

    device uchar* record = records + size_t(at.y) * a.stride;
    device uchar* codes = key ? record : record + T * d / 2 + 4 * d + 2 * T;
    device half* params = (device half*)(codes + T * d / (key ? 2 : 4));
    if (key) {  // a channel along its tokens
        UNROLL
        for (int j = 0; j < R; ++j) {
            float z[4], lo = INFINITY, hi = -INFINITY;
            UNROLL
            for (int i = 0; i < 4; ++i) {
                z[i] = float(columns[j][i]) * by_token[i] * (1.0f / best_c[j]);
                lo = min(lo, z[i]);
                hi = max(hi, z[i]);
            }
            lo = simd_min(lo), hi = simd_max(hi);
            const float step = max((hi - lo) / 15.0f, 1e-10f);
            ushort word = 0;
            UNROLL
            for (int i = 0; i < 4; ++i) word |= ushort(clamp(rint((z[i] - lo) / step), 0.0f, 15.0f)) << (4 * i);
            const int c = R * sg + j;
            ((device ushort*)codes)[c * (T / 4) + lane] = word;
            if (lane == 0) {
                params[c] = half(step * best_c[j]);
                params[d + c] = half(lo * best_c[j]);
            }
        }
        if (lane < 4) params[2 * d + 4 * sg + lane] = half(best_t[lane]);
    } else {  // a token along its channels
        UNROLL
        for (int i = 0; i < 4; ++i) {
            float z[R], lo = INFINITY, hi = -INFINITY;
            UNROLL
            for (int j = 0; j < R; ++j) {
                z[j] = float(rows[i][j]) * by_channel[j] * (1.0f / best_t[i]);
                lo = min(lo, z[j]);
                hi = max(hi, z[j]);
            }
            lo = simd_min(lo), hi = simd_max(hi);
            const float step = max((hi - lo) / 3.0f, 1e-10f);
            uint word = 0;  // 16 channels, of 16 / R lanes
            UNROLL
            for (int j = 0; j < R; ++j) word |= uint(clamp(rint((z[j] - lo) / step), 0.0f, 3.0f)) << (2 * ((lane * R + j) % 16));
            UNROLL
            for (int h = 1; h * R < 16; h *= 2) word |= simd_shuffle_xor(word, ushort(h));
            const int t = 4 * sg + i;
            if (lane * R % 16 == 0) ((device uint*)codes)[(t * d + lane * R) / 16] = word;
            if (lane == 0) {
                params[d + t] = half(step * best_t[i]);
                params[d + T + t] = half(lo * best_t[i]);
            }
        }
        UNROLL
        for (int j = 0; j < R; ++j)
            if (lane == j) params[R * sg + j] = half(best_c[j]);
        for (int i = 102 * d + 6 * T + 32 * sg + lane; i < a.stride; i += 1024) record[i] = 0;
    }
}

// ---- decode ----

// A simdgroup decodes the keys or the values of a head of ROWS tokens.
template <int R, int ROWS>
kernel void kvarn_decode(constant KvarnTiles& a [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                         device const uchar* records [[buffer(3)]], uint3 at [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int d = 32 * R;
    const int first = (at.x * 4 + sg) * ROWS, head = at.y % a.heads, tile = at.y / a.heads;
    device const uchar* record = records + size_t(at.y) * a.stride;
    float x[ROWS][R];
    if (at.z == 0) {
        device const half* params = (device const half*)(record + T * d / 2);
        UNROLL
        for (int j = 0; j < R; ++j) {
            const int c = 32 * j + lane;
            const uint word = ((device const uint*)record)[(c * T + first) / 8] >> (4 * (first % 8));
            const float step = float(params[c]), low = float(params[d + c]);
            UNROLL
            for (int i = 0; i < ROWS; ++i) x[i][j] = fma(float(word >> (4 * i) & 15), step, low);
        }
        UNROLL
        for (int i = 0; i < ROWS; ++i) {
            const float token = float(params[2 * d + first + i]);
            UNROLL
            for (int j = 0; j < R; ++j) x[i][j] *= token;
        }
    } else {
        device const uint* codes = (device const uint*)(record + T * d / 2 + 4 * d + 2 * T);
        device const half* params = (device const half*)(codes + T * d / 16);
        float channel[R];
        UNROLL
        for (int j = 0; j < R; ++j) channel[j] = float(params[32 * j + lane]);
        UNROLL
        for (int i = 0; i < ROWS; ++i) {
            const int t = first + i;
            const float step = float(params[d + t]), low = float(params[d + T + t]);
            UNROLL
            for (int j = 0; j < R; ++j) x[i][j] = fma(float(codes[(t * d + 32 * j + lane) / 16] >> (2 * (lane % 16)) & 3), step, low) * channel[j];
        }
    }
    device float* out = (at.z ? v : k) + ((size_t(tile) * T + first) * a.heads + head) * d + lane;
    UNROLL
    for (int i = 0; i < ROWS; ++i) {
        butterflies<R>(x[i], lane);
        UNROLL
        for (int j = 0; j < R; ++j) out[size_t(i) * a.heads * d + 32 * j] = x[i][j] * norm_of(d);
    }
}

// ---- attend ----
//
// The query is rotated instead of the keys, the sum of the stored values is rotated back once, and the tiles are split
// among threadgroups whose results kvarn_merge puts together. A tile at a time, so that each factor of the format is applied once:
//
//   logits:  token[t] * (sum over c of q[c] low[c]  +  sum over c of (q[c] step[c]) code[c][t])
//   values:  channel[c] * (sum over t of w[t] low[t]  +  sum over t of (w[t] step[t]) code[t][c])
//
// A lane reads whole words of codes, 8 tokens of a channel or 16 channels of a token, for a part of the channels or tokens;
// the parts are then added up. An exponential is kept as e^s = 2^i e^f, and the sums of a query have a power of two in front, so
// that they are never multiplied by a rounded number.

constant int AHEAD = 4;  // reads of a lane that do not wait for each other
constant int NOTHING = -(1 << 28);  // the exponent of a sum that has seen nothing yet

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

// Lanes that differ in bit `stride` have sums for the same N items: adds them, and leaves each lane half the items, the first
// half where the bit is 0.
template <int N, int Q, int M>
inline void fold(thread float (&x)[M][Q], int lane, int stride) {
    const bool upper = lane & stride;
    UNROLL
    for (int i = 0; i < N / 2; ++i)
        UNROLL
        for (int q = 0; q < Q; ++q)
            x[i][q] = (upper ? x[i + N / 2][q] : x[i][q]) + simd_shuffle_xor(upper ? x[i][q] : x[i + N / 2][q], ushort(stride));
}
// Folds the sums for 16 channels over all lanes that have the same ones: G lanes have different ones. Returns the first
// channel left to this lane.
template <int N, int G, int Q>
inline int fold_channels(thread float (&x)[16][Q], int lane, int stride) {
    if constexpr (G * (16 / N) < 32) {
        fold<N, Q>(x, lane, stride);
        return (lane & stride ? N / 2 : 0) + fold_channels<N / 2, G, Q>(x, lane, stride * 2);
    } else {
        return 0;
    }
}
inline int first_seen(int position, int window) { return window > 0 && position >= window ? position - window + 1 : 0; }

// A simdgroup computes Q queries, `together` heads of `tokens` positions that are all in one tile.
template <int R, int Q>
kernel void kvarn_attend(constant KvarnAttend& a [[buffer(0)]], device const float* q_all [[buffer(1)]], device const half* k [[buffer(2)]],
                         device const half* v [[buffer(3)]], device const uchar* records [[buffer(4)]], device float* y [[buffer(5)]],
                         device float* part [[buffer(6)]], device KvarnHead* part_head [[buffer(7)]],
                         uint3 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int d = 32 * R;
    threadgroup float query[2][Q][d];  // as given, for plain tiles, and rotated
    threadgroup float weights[Q][T];
    const int lane = lane_, group = a.heads / a.kv_heads, chunks = (group + a.together - 1) / a.together, first = a.n - a.m;
    const int head = at.y / chunks, first_head = head * group + at.y % chunks * a.together;
    const int first_position = (first / a.tokens + at.z) * a.tokens, own = first_position / T;
    const int start = first_seen(max(first_position, first), a.window) / T, tiles = own + 1 - start;
    const int begin = start + tiles * int(at.x) / a.pieces, end = start + tiles * int(at.x + 1) / a.pieces;
    const size_t row = size_t(a.kv_heads) * d;

#define POSITION(q) (first_position + (q) / a.together)
#define ACTIVE(q) (POSITION(q) >= first && POSITION(q) < a.n && first_head + (q) % a.together < (head + 1) * group)
#define INDEX(q) (size_t(POSITION(q) - first) * a.heads + first_head + (q) % a.together)
    float plain[Q][R], stored[Q][R], sum[Q];
    int exponent[Q];
    UNROLL
    for (int q = 0; q < Q; ++q) {
        float x[R];
        const bool active = ACTIVE(q);
        UNROLL
        for (int j = 0; j < R; ++j) {
            x[j] = active ? q_all[INDEX(q) * d + lane + 32 * j] : 0.0f;
            query[0][q][lane + 32 * j] = x[j];
            plain[q][j] = stored[q][j] = 0.0f;
        }
        butterflies<R>(x, lane);
        UNROLL
        for (int j = 0; j < R; ++j) query[1][q][lane + 32 * j] = x[j] * norm_of(d);
        sum[q] = 0.0f;
        exponent[q] = NOTHING;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int G = 2 * R;  // lanes with different channels of a token's values
    int left = 0;             // the first of the lane's channels in `stored`
    for (int tile = begin; tile < end; ++tile) {
        const bool sealed = tile > 0 && tile < own;
        device const uchar* record = sealed ? records + (size_t(tile - 1) * a.kv_heads + head) * a.stride : records;
        device const half *k_step = (device const half*)(record + T * d / 2), *k_low = k_step + d, *k_token = k_low + d;
        device const uint* v_codes = (device const uint*)(k_token + T);
        device const half *v_channel = (device const half*)(v_codes + T * d / 16), *v_step = v_channel + d, *v_low = v_step + T;
        const size_t place = (size_t(tile == 0 ? 0 : T + (tile - 1) * T % a.ring) * a.kv_heads + head) * d;

        // Logits. A lane ends up with those of tokens t0 .. t0 + 3.
        const int t0 = lane % 16 * 8 + lane / 16 * 4;
        float s[8][Q];
        UNROLL
        for (int t = 0; t < 8; ++t)
            UNROLL
            for (int q = 0; q < Q; ++q) s[t][q] = 0.0f;
        if (sealed) {
            float constants[Q];  // the same for all tokens
            UNROLL
            for (int q = 0; q < Q; ++q) constants[q] = 0.0f;
            for (int c0 = lane / 16; c0 < d; c0 += 2 * AHEAD) {
                uint codes[AHEAD];
                float step[AHEAD], low[AHEAD];
                UNROLL
                for (int i = 0; i < AHEAD; ++i) {
                    const int c = c0 + 2 * i;
                    codes[i] = ((device const uint*)record)[c * (T / 8) + lane % 16];
                    step[i] = float(k_step[c]), low[i] = float(k_low[c]);
                }
                UNROLL
                for (int i = 0; i < AHEAD; ++i) {
                    float f[Q];
                    UNROLL
                    for (int q = 0; q < Q; ++q) {
                        const float x = query[1][q][c0 + 2 * i];
                        f[q] = x * step[i];
                        constants[q] = fma(x, low[i], constants[q]);
                    }
                    UNROLL
                    for (int t = 0; t < 8; ++t) {
                        const float code = float(codes[i] >> (4 * t) & 15);
                        UNROLL
                        for (int q = 0; q < Q; ++q) s[t][q] = fma(f[q], code, s[t][q]);
                    }
                }
            }
            UNROLL
            for (int t = 0; t < 8; ++t)
                UNROLL
                for (int q = 0; q < Q; ++q) s[t][q] += constants[q];
            fold<8, Q>(s, lane, 16);
            UNROLL
            for (int t = 0; t < 4; ++t) {
                const float token = float(k_token[t0 + t]);
                UNROLL
                for (int q = 0; q < Q; ++q) s[t][q] *= token;
            }
        } else {
            float own_q[Q][R];
            UNROLL
            for (int q = 0; q < Q; ++q)
                UNROLL
                for (int j = 0; j < R; ++j) own_q[q][j] = query[0][q][lane * R + j];
            for (int from = 0; from < T; from += 8) {
                if (tile == own && from >= first_position % T + a.tokens) break;  // rows after them may not be there
                UNROLL
                for (int t = 0; t < 8; ++t)
                    UNROLL
                    for (int q = 0; q < Q; ++q) s[t][q] = 0.0f;
                UNROLL
                for (int t = 0; t < 8; ++t)
                    UNROLL
                    for (int j = 0; j < R; ++j) {
                        const float x = float(k[place + (from + t) * row + lane * R + j]);
                        UNROLL
                        for (int q = 0; q < Q; ++q) s[t][q] = fma(own_q[q][j], x, s[t][q]);
                    }
                fold<8, Q>(s, lane, 16);
                fold<4, Q>(s, lane, 8);
                fold<2, Q>(s, lane, 4);
                const int t = from + (lane & 16 ? 4 : 0) + (lane & 8 ? 2 : 0) + (lane & 4 ? 1 : 0);
                UNROLL
                for (int q = 0; q < Q; ++q) {
                    float x = s[0][q];
                    x += simd_shuffle_xor(x, ushort(2));
                    x += simd_shuffle_xor(x, ushort(1));
                    if (lane % 4 == 0) weights[q][t] = x;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL
            for (int t = 0; t < 4; ++t)
                UNROLL
                for (int q = 0; q < Q; ++q) s[t][q] = weights[q][t0 + t];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Weights
        float shrink[Q], constants[Q];
        UNROLL
        for (int q = 0; q < Q; ++q) {
            const int position = POSITION(q), from = first_seen(position, a.window) - tile * T, to = ACTIVE(q) ? position + 1 - tile * T : 0;
            int e[4], most = exponent[q];
            float w[4], mass = 0.0f, constant_part = 0.0f;
            UNROLL
            for (int t = 0; t < 4; ++t) {
                const bool seen = t0 + t >= from && t0 + t < to;  // what no query sees may hold anything
                w[t] = exponential(seen ? s[t][q] * a.scale : 0.0f, e[t]);
                if (!seen) w[t] = 0.0f, e[t] = NOTHING;
                most = max(most, e[t]);
            }
            most = simd_max(most);
            shrink[q] = most > exponent[q] ? power(exponent[q] - most) : 1.0f;
            exponent[q] = most;
            UNROLL
            for (int t = 0; t < 4; ++t) {
                w[t] *= power(e[t] - most);
                mass += w[t];
                if (sealed && w[t] > 0.0f) {
                    constant_part = fma(w[t], float(v_low[t0 + t]), constant_part);
                    w[t] *= float(v_step[t0 + t]);
                }
                weights[q][t0 + t] = w[t];
            }
            sum[q] = fma(sum[q], shrink[q], simd_sum(mass));
            constants[q] = simd_sum(constant_part);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Weights times values
        if (sealed) {
            float x[16][Q];
            UNROLL
            for (int j = 0; j < 16; ++j)
                UNROLL
                for (int q = 0; q < Q; ++q) x[j][q] = 0.0f;
            for (int first_t = lane / G; first_t < T; first_t += 32 / G * AHEAD) {
                uint codes[AHEAD];
                UNROLL
                for (int i = 0; i < AHEAD; ++i) codes[i] = v_codes[(first_t + 32 / G * i) * G + lane % G];
                UNROLL
                for (int i = 0; i < AHEAD; ++i) {
                    float w[Q];
                    UNROLL
                    for (int q = 0; q < Q; ++q) w[q] = weights[q][first_t + 32 / G * i];
                    UNROLL
                    for (int j = 0; j < 16; ++j) {
                        const float code = float(codes[i] >> (2 * j) & 3);
                        UNROLL
                        for (int q = 0; q < Q; ++q) x[j][q] = fma(w[q], code, x[j][q]);
                    }
                }
            }
            left = 16 * (lane % G) + fold_channels<16, G, Q>(x, lane, G);
            UNROLL
            for (int j = 0; j < R; ++j) {
                const float channel = float(v_channel[left + j]);
                UNROLL
                for (int q = 0; q < Q; ++q) stored[q][j] = fma(stored[q][j], shrink[q], (x[j][q] + constants[q]) * channel);
            }
            UNROLL
            for (int q = 0; q < Q; ++q)
                UNROLL
                for (int j = 0; j < R; ++j) plain[q][j] *= shrink[q];
        } else {
            float x[Q][R];
            UNROLL
            for (int q = 0; q < Q; ++q)
                UNROLL
                for (int j = 0; j < R; ++j) x[q][j] = 0.0f;
            for (int from = 0; from < T; from += 8) {
                if (tile == own && from >= first_position % T + a.tokens) break;
                half value[8][R];
                UNROLL
                for (int t = 0; t < 8; ++t)
                    UNROLL
                    for (int j = 0; j < R; ++j) value[t][j] = v[place + (from + t) * row + lane * R + j];
                UNROLL
                for (int t = 0; t < 8; ++t) {
                    float w[Q], any = 0.0f;
                    UNROLL
                    for (int q = 0; q < Q; ++q) any += w[q] = weights[q][from + t];
                    UNROLL
                    for (int j = 0; j < R; ++j) {
                        const float there = any == 0.0f ? 0.0f : float(value[t][j]);
                        UNROLL
                        for (int q = 0; q < Q; ++q) x[q][j] = fma(w[q], there, x[q][j]);
                    }
                }
            }
            UNROLL
            for (int q = 0; q < Q; ++q)
                UNROLL
                for (int j = 0; j < R; ++j) {
                    plain[q][j] = fma(plain[q][j], shrink[q], x[q][j]);
                    stored[q][j] *= shrink[q];
                }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Rotate the sums of the stored values back. If there were none, `left` is 0 and all of them are zero.
    UNROLL
    for (int q = 0; q < Q; ++q)
        UNROLL
        for (int j = 0; j < R; ++j) query[0][q][lane + 32 * j] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL
    for (int q = 0; q < Q; ++q)
        UNROLL
        for (int j = 0; j < R; ++j)
            if (stored[q][j] != 0.0f) query[0][q][left + j] = stored[q][j];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL
    for (int q = 0; q < Q; ++q) {
        float x[R];
        UNROLL
        for (int j = 0; j < R; ++j) x[j] = query[0][q][lane + 32 * j];
        butterflies<R>(x, lane);
        UNROLL
        for (int j = 0; j < R; ++j) query[1][q][lane + 32 * j] = x[j] * norm_of(d);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL
    for (int q = 0; q < Q; ++q) {
        if (!ACTIVE(q)) continue;
        const size_t to = INDEX(q);
        UNROLL
        for (int j = 0; j < R; ++j) {
            const float x = plain[q][j] + query[1][q][lane * R + j];
            if (a.pieces == 1) y[to * d + lane * R + j] = x / sum[q];
            else part[(at.x * (size_t(a.m) * a.heads) + to) * d + lane * R + j] = x;
        }
        if (a.pieces > 1 && lane == 0) part_head[at.x * (size_t(a.m) * a.heads) + to] = {exponent[q], sum[q]};
    }
}

// The sum of the pieces: a simdgroup has 32 channels of a head, and a lane also the power of two of every 32nd piece, which it
// hands to the others.
kernel void kvarn_merge(constant KvarnAttend& a [[buffer(0)]], device float* y [[buffer(5)]], device const float* part [[buffer(6)]],
                        device const KvarnHead* part_head [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr int TURNS = KVARN_PIECES / 32;
    const size_t all = size_t(a.m) * a.heads;
    const int c = at.x * 32 + lane;
    KvarnHead head[TURNS];
    int most = NOTHING;
    UNROLL
    for (int i = 0; i < TURNS; ++i) {
        const int p = 32 * i + lane;
        head[i] = {NOTHING, 0.0f};
        if (p < a.pieces) head[i] = part_head[p * all + at.y];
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
            for (int j = 0; j < 4; ++j) x[j] = p + j < a.pieces ? part[((p + j) * all + at.y) * a.dim + c] : 0.0f;
            UNROLL
            for (int j = 0; j < 4; ++j) s = fma(x[j], simd_shuffle(f, ushort(p % 32 + j)), s);
        }
    }
    y[size_t(at.y) * a.dim + c] = s / simd_sum(sum);
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define WIDTH(R, ROWS)                                     \
    KERNEL("kvarn_rotate_" #R, kvarn_rotate<R>)            \
    KERNEL("kvarn_encode_" #R, kvarn_encode<R>)            \
    KERNEL("kvarn_decode_" #R, kvarn_decode<R, ROWS>)      \
    KERNEL("kvarn_attend_" #R "_1", kvarn_attend<R, 1>)    \
    KERNEL("kvarn_attend_" #R "_2", kvarn_attend<R, 2>)    \
    KERNEL("kvarn_attend_" #R "_3", kvarn_attend<R, 3>)    \
    KERNEL("kvarn_attend_" #R "_4", kvarn_attend<R, 4>)
WIDTH(1, 8) WIDTH(2, 8) WIDTH(4, 8) WIDTH(8, 4) WIDTH(16, 2)
