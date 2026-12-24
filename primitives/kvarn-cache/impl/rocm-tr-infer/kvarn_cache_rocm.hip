// The variance-normalised key/value cache (KVarN, kvarn_k4v2_g128) on AMD GPUs. Formulas, shapes and byte layout:
// ../../SPEC.md; interface: kvarn_cache_rocm.h.
//
// Copyright 2026 Huawei Technologies Switzerland AG
// Copyright contributors to the vLLM project
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// MODIFIED FILE. The record layout and the variance normalisation derive from KVarN
// (https://github.com/huawei-csl/KVarN at 7586257f, Apache-2.0). tr-infer rewrote them as CUDA kernels; ../cuda-tr-infer is its
// version, changed for this repository; and this is that one, changed for AMD's GPUs: encode keeps a plane in the registers
// of its waves and not in shared memory, where 128 rows of 256 float16 numbers have no room, and takes each deviation around
// the mean itself; decode takes eight tokens to a wave; attention has other sizes of blocks.
#include "kvarn_cache_rocm.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

constexpr int T = 128;        // positions of a tile
constexpr int ITERATIONS = 8;

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O, class T>
__device__ __forceinline__ T across(T x) {
    static_assert(sizeof(T) == 4, "one register");
    const unsigned u = __builtin_bit_cast(unsigned, x);
    unsigned r;
    if constexpr (O == 1) {
        r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    } else if constexpr (O == 8) {
        r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    } else {
        static_assert(O == 16, "a wave has 32 lanes");
        r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    }
    return __builtin_bit_cast(T, r);
}
// `op` of x over groups of COUNT neighbouring lanes.
template <int COUNT = 32, class V, class F>
__device__ __forceinline__ V over_lanes(V x, F op) {
    if constexpr (COUNT == 1) {
        return x;
    } else {
        return over_lanes<COUNT / 2>(op(x, across<COUNT / 2>(x)), op);
    }
}
__device__ __forceinline__ float wave_sum(float x) {
    return over_lanes(x, [](float a, float b) { return a + b; });
}
__device__ __forceinline__ float wave_max(float x) {
    return over_lanes(x, [](float a, float b) { return fmaxf(a, b); });
}

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// __syncthreads() would also throw away the first-level cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// The bytes of a record that are used, and from one record to the next.
__host__ __device__ constexpr size_t record_used(int d) { return size_t(T) * d * 3 / 4 + 6 * d + 6 * T; }
size_t record_size(int d) {
    const size_t used = record_used(d);
    if (d < 256) return (used + 7) & ~size_t(7);
    size_t padded = T;
    while (padded < used) padded *= 2;
    return padded;
}

__device__ __forceinline__ float half(const _Float16* p) { return float(*p); }

// --- the Hadamard transform ---

// The Hadamard transform, not normalised, in a wave's registers: channel 32 j + lane is v[j].
template <int R>
__device__ __forceinline__ void butterflies(float (&v)[R], int lane) {
    const auto step = [&](float other, float& x, int h) { x = other + (lane & h ? -x : x); };
#pragma unroll
    for (float& x : v) {
        step(across<1>(x), x, 1), step(across<2>(x), x, 2), step(across<4>(x), x, 4), step(across<8>(x), x, 8);
        step(across<16>(x), x, 16);
    }
#pragma unroll
    for (int h = 1; h < R; h *= 2)
#pragma unroll
        for (int j = 0; j < R; ++j)
            if (!(j & h)) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}
template <int R>
constexpr float NORM = R == 1 ? 0.17677669f : R == 2 ? 0.125f : R == 4 ? 0.088388346f : 0.0625f;  // 1 / sqrt(32 R)
template <int R>
__device__ __forceinline__ void rotate(float (&v)[R], int lane) {
    butterflies(v, lane);
#pragma unroll
    for (int j = 0; j < R; ++j) v[j] *= NORM<R>;
}

// --- encode ---

__device__ __forceinline__ float updated(float s, float sd) {
    return expf(fminf(10.f, fmaxf(-.3f, logf(s) + logf(fminf(1e3f, fmaxf(1e-3f, sd))))));
}

constexpr int WAVES = 8, OWN = T / WAVES;  // of a block; tokens of a wave

// One block packs the keys (blockIdx.y = 0) or the values of one head of one tile. A wave holds 16 rows of it, rotated, in its
// registers: lane l the channels 32 j + l. So what goes along the channels stays in the wave, and what goes along the
// tokens is added up through the LDS.
template <int R>
__global__ void __launch_bounds__(WAVES * 32)
    k_encode(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, int heads, size_t stride, uint8_t* __restrict__ records) {
    constexpr int d = 32 * R;
    __shared__ float part[2][WAVES][d], ends[WAVES][2];
    const bool key = blockIdx.y == 0;
    const int tile = blockIdx.x / heads, head = blockIdx.x % heads, lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5);

    Half2 x[OWN / 2][R];
    {
        const _Float16* source = reinterpret_cast<const _Float16*>(key ? k : v) + ((size_t(tile) * T + wave * OWN) * heads + head) * d + lane;
        float row[OWN][R];
#pragma unroll
        for (int i = 0; i < OWN; ++i)
#pragma unroll
            for (int j = 0; j < R; ++j) row[i][j] = half(source + size_t(i) * heads * d + 32 * j);
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            butterflies(row[i], lane);
#pragma unroll
            for (int j = 0; j < R; ++j) x[i / 2][j][i % 2] = _Float16(row[i][j] * float(_Float16(NORM<R>)));
        }
    }

    // The scales of the wave's tokens and the lane's channels, and their reciprocals; those of the most even state
    float token[OWN], channel[R], by_token[OWN], by_channel[R], best_token[OWN], best_channel[R], best = 0.f;
#pragma unroll
    for (int i = 0; i < OWN; ++i) token[i] = by_token[i] = best_token[i] = 1.f;
#pragma unroll
    for (int j = 0; j < R; ++j) channel[j] = by_channel[j] = best_channel[j] = 1.f;
    const auto z = [&](int i, int j) {
        const float value = float(x[i / 2][j][i % 2]);
        return key ? value * by_token[i] * by_channel[j] : value * by_channel[j] * by_token[i];
    };
    // Over the waves. A buffer may be used again once the waves have met in the other.
    const auto over_waves = [&](int buffer, float(&s)[R], auto op) {
#pragma unroll
        for (int j = 0; j < R; ++j) part[buffer][wave][32 * j + lane] = s[j];
        barrier();
#pragma unroll
        for (int j = 0; j < R; ++j) {
            s[j] = part[buffer][0][32 * j + lane];
#pragma unroll
            for (int w = 1; w < WAVES; ++w) s[j] = op(s[j], part[buffer][w][32 * j + lane]);
        }
    };
    const auto add = [](float a, float b) { return a + b; };

    // Standard deviations. The first pass gives the mean, the second the squares around it.
    float token_sd[OWN], channel_sd[R];
    const auto measure_tokens = [&] {
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            float mean = 0.f, square = 0.f;
#pragma unroll
            for (int j = 0; j < R; ++j) mean += z(i, j);
            mean = wave_sum(mean) * (1.f / d);
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const float e = z(i, j) - mean;
                square = fmaf(e, e, square);
            }
            token_sd[i] = sqrtf(wave_sum(square) * (1.f / (d - 1)));
        }
    };
    const auto measure_channels = [&] {
        float mean[R] = {}, square[R] = {};
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int i = 0; i < OWN; ++i) mean[j] += z(i, j);
        over_waves(0, mean, add);
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                const float e = z(i, j) - mean[j] * (1.f / T);
                square[j] = fmaf(e, e, square[j]);
            }
        over_waves(1, square, add);
#pragma unroll
        for (int j = 0; j < R; ++j) channel_sd[j] = sqrtf(square[j] * (1.f / (T - 1)));
    };
    const auto update_tokens = [&] {
#pragma unroll
        for (int i = 0; i < OWN; ++i) token[i] = updated(token[i], token_sd[i]), by_token[i] = 1.f / token[i];
    };
    const auto update_channels = [&] {
#pragma unroll
        for (int j = 0; j < R; ++j) channel[j] = updated(channel[j], channel_sd[j]), by_channel[j] = 1.f / channel[j];
    };
    for (int iteration = 0;; ++iteration) {
        measure_tokens();
        measure_channels();
        float low = INFINITY, high = 0.f, low_c = INFINITY, high_c = 0.f;
#pragma unroll
        for (const float s : token_sd) low = fminf(low, s), high = fmaxf(high, s);
        if (lane == 0) ends[wave][0] = low, ends[wave][1] = high;
#pragma unroll
        for (const float s : channel_sd) low_c = fminf(low_c, s), high_c = fmaxf(high_c, s);
        low_c = -wave_max(-low_c), high_c = wave_max(high_c);
        barrier();
#pragma unroll
        for (int w = 0; w < WAVES; ++w) low = fminf(low, ends[w][0]), high = fmaxf(high, ends[w][1]);
        // Every wave comes to the same score: all have it from the same numbers.
        const float score = high / fmaxf(low, 1e-8f) + high_c / fmaxf(low_c, 1e-8f);
        if (iteration == 0 || score <= best) {
            best = score;
#pragma unroll
            for (int i = 0; i < OWN; ++i) best_token[i] = token[i];
#pragma unroll
            for (int j = 0; j < R; ++j) best_channel[j] = channel[j];
        }
        if (iteration == ITERATIONS) break;
        if (key) {
            update_tokens();
            measure_channels();
            update_channels();
        } else {
            update_channels();
            measure_tokens();
            update_tokens();
        }
    }
#pragma unroll
    for (int i = 0; i < OWN; ++i) by_token[i] = 1.f / best_token[i];
#pragma unroll
    for (int j = 0; j < R; ++j) by_channel[j] = 1.f / best_channel[j];

    uint8_t* record = records + size_t(blockIdx.x) * stride;
    const auto code = [](float x, float low, float step, float top) { return unsigned(rintf(fminf(top, fmaxf(0.f, (x - low) / step)))); };
    if (key) {
        _Float16* params = reinterpret_cast<_Float16*>(record + T * d / 2);
        float low[R], high[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            low[j] = high[j] = z(0, j);
#pragma unroll
            for (int i = 1; i < OWN; ++i) low[j] = fminf(low[j], z(i, j)), high[j] = fmaxf(high[j], z(i, j));
        }
        over_waves(0, low, [](float a, float b) { return fminf(a, b); });
        over_waves(1, high, [](float a, float b) { return fmaxf(a, b); });
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int c = 32 * j + lane;
            const float step = fmaxf((high[j] - low[j]) / 15.f, 1e-10f);
#pragma unroll
            for (int i0 = 0; i0 < OWN; i0 += 8) {
                unsigned word = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) word |= code(z(i0 + i, j), low[j], step, 15.f) << (4 * i);
                reinterpret_cast<unsigned*>(record)[(c * T + wave * OWN + i0) / 8] = word;
            }
            if (wave == 0) params[c] = _Float16(step * best_channel[j]), params[d + c] = _Float16(low[j] * best_channel[j]);
        }
#pragma unroll
        for (int i = 0; i < OWN; ++i)
            if (lane == i) params[2 * d + wave * OWN + i] = _Float16(best_token[i]);
    } else {
        unsigned* codes = reinterpret_cast<unsigned*>(record + T * d / 2 + 4 * d + 2 * T);
        _Float16* params = reinterpret_cast<_Float16*>(codes + T * d / 16);
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int t = wave * OWN + i;
            float low = INFINITY, high = -INFINITY;
#pragma unroll
            for (int j = 0; j < R; ++j) low = fminf(low, z(i, j)), high = fmaxf(high, z(i, j));
            low = -wave_max(-low), high = wave_max(high);
            const float step = fmaxf((high - low) / 3.f, 1e-10f);
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const unsigned word = over_lanes<16>(code(z(i, j), low, step, 3.f) << (2 * (lane & 15)), [](unsigned a, unsigned b) { return a | b; });
                if ((lane & 15) == 0) codes[(t * d + 32 * j + lane) / 16] = word;
            }
            if (lane == i) params[d + t] = _Float16(step * best_token[i]), params[d + T + t] = _Float16(low * best_token[i]);
        }
        if (wave == 0) {
#pragma unroll
            for (int j = 0; j < R; ++j) params[32 * j + lane] = _Float16(best_channel[j]);
            for (size_t i = record_used(d) + lane; i < stride; i += 32) record[i] = 0;
        }
    }
}

// --- decode ---

// Grid (tiles * heads, 2). A wave decodes the keys or the values of a head for 8 tokens; lane l has the channels 32 j + l.
template <int R>
__global__ void __launch_bounds__(512) k_decode(const uint8_t* __restrict__ records, int heads, size_t stride, float* __restrict__ k, float* __restrict__ v) {
    constexpr int d = 32 * R;
    const int lane = threadIdx.x & 31, first = uniform(threadIdx.x >> 5) * 8, tile = blockIdx.x / heads, head = blockIdx.x % heads;
    const uint8_t* record = records + size_t(blockIdx.x) * stride;
    float x[8][R];
    if (blockIdx.y == 0) {
        const _Float16* params = reinterpret_cast<const _Float16*>(record + T * d / 2);
        unsigned codes[R];
        float step[R], low[R], token[8];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int c = 32 * j + lane;
            codes[j] = reinterpret_cast<const unsigned*>(record)[(c * T + first) / 8], step[j] = half(params + c), low[j] = half(params + d + c);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) token[i] = half(params + 2 * d + first + i);
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < R; ++j) x[i][j] = fmaf(float(codes[j] >> (4 * i) & 15), step[j], low[j]) * token[i];
    } else {
        const unsigned* all = reinterpret_cast<const unsigned*>(record + T * d / 2 + 4 * d + 2 * T);
        const _Float16* params = reinterpret_cast<const _Float16*>(all + T * d / 16);
        float channel[R];
#pragma unroll
        for (int j = 0; j < R; ++j) channel[j] = half(params + 32 * j + lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = first + i;
            const float step = half(params + d + t), low = half(params + d + T + t);
#pragma unroll
            for (int j = 0; j < R; ++j)
                x[i][j] = fmaf(float(all[(t * d + 32 * j + lane) / 16] >> (2 * (lane & 15)) & 3), step, low) * channel[j];
        }
    }
    float* out = (blockIdx.y ? v : k) + ((size_t(tile) * T + first) * heads + head) * d + lane;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        rotate(x[i], lane);
#pragma unroll
        for (int j = 0; j < R; ++j) out[size_t(i) * heads * d + 32 * j] = x[i][j];
    }
}

// --- attention ---
//
// The query is rotated instead of the keys, the sum of the rotated values is rotated back once,
// and the positions are split among blocks whose results k_combine puts together. It takes a tile at
// a time, so that each factor of the format is applied once:
//
//   logits:  token[t] * (sum over c of q[c] low[c]  +  sum over c of (q[c] step[c]) code[c][t])
//   values:  channel[c] * (sum over t of w[t] low[t]  +  sum over t of (w[t] step[t]) code[t][c])
//
// A thread reads whole words of codes, 8 tokens of a channel or 16 channels of a token, for a part of the channels
// or tokens; the parts are then added up. The sums of a tile are finished before they are added to those of the
// tiles before it, which keeps long caches accurate.

struct Cache {
    const uint16_t *k, *v;
    const uint8_t* records;
    size_t stride;  // of a record
    int heads, ring;

    __device__ const _Float16* plain(const uint16_t* plane, int tile, int head, int d) const {
        const int row = tile == 0 ? 0 : T + (tile - 1) * T % ring;
        return reinterpret_cast<const _Float16*>(plane) + (size_t(row) * heads + head) * d;
    }
    __device__ const uint8_t* record(int tile, int head) const {
        return records + (size_t(tile - 1) * heads + head) * stride;
    }
};

struct Queries {
    const float* q;
    int first, n;  // the positions first .. n - 1
    int heads, window;
    float scale;
};

// The queries of a block: `heads` heads (or what is left of a group) of `tokens` tokens, a power of two. Blocks start
// at multiples of `tokens`, so a block's own positions are all in one tile.
struct Batch {
    int heads, tokens;
};

__device__ __forceinline__ int first_seen(int query, int window) {
    return window > 0 && query >= window ? query - window + 1 : 0;
}

// Lanes that differ in bit STRIDE have sums for the same N items: adds them, and leaves each lane half the items,
// the first half where the bit is 0.
template <int N, int STRIDE, int M, int Q>
__device__ __forceinline__ void fold(float (&x)[M][Q], int lane) {
    const bool upper = lane & STRIDE;
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const float mine = upper ? x[i + N / 2][q] : x[i][q], other = upper ? x[i][q] : x[i + N / 2][q];
            x[i][q] = mine + across<STRIDE>(other);
        }
}

// Folds the sums for 16 channels over all lanes that have the same ones: G lanes have different ones. Returns the
// first channel left to this lane.
template <int N, int G, int STRIDE, int Q>
__device__ __forceinline__ int fold_channels(float (&x)[16][Q], int lane) {
    if constexpr (G * (16 / N) < 32) {
        fold<N, STRIDE>(x, lane);
        return (lane & STRIDE ? N / 2 : 0) + fold_channels<N / 2, G, STRIDE * 2>(x, lane);
    } else {
        return 0;
    }
}

template <int R, int Q>
__global__ void __launch_bounds__(128) k_attend(Cache c, Queries a, Batch b, float* __restrict__ partial, float* __restrict__ y) {
    constexpr int d = 32 * R;
    const int tid = threadIdx.x, wave = uniform(tid >> 5), lane = tid & 31;
    const int group = a.heads / c.heads, chunks = (group + b.heads - 1) / b.heads;
    const int head = blockIdx.y / chunks, first_head = head * group + blockIdx.y % chunks * b.heads;
    const int first_position = (a.first / b.tokens + blockIdx.x) * b.tokens;
    const int own = first_position / T;
    const int start = first_seen(max(first_position, a.first), a.window) / T, tiles = own + 1 - start;
    const int lo = start + tiles * int(blockIdx.z) / int(gridDim.z), hi = start + tiles * int(blockIdx.z + 1) / int(gridDim.z);

    __shared__ float query[2][Q][d], total[2][Q][d];  // as given and for plain tiles; rotated and for records
    __shared__ union {
        float logits[4][Q][T];
        float values[4][Q][d];
    } part;
    __shared__ float weights[Q][T], prior[Q], base[Q];

    // Warp q looks after query q.
    float peak = -INFINITY, sum = 0.f;
    const auto position_of = [&](int q) { return first_position + q / b.heads; };
    const auto active = [&](int q) {
        return q < Q && position_of(q) >= a.first && position_of(q) < a.n && first_head + q % b.heads < (head + 1) * group;
    };
    const auto index_of = [&](int q) { return size_t(position_of(q) - a.first) * a.heads + first_head + q % b.heads; };
    if (wave < Q) {
        const int q = wave;
        float x[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            x[j] = active(q) ? a.q[index_of(q) * d + lane + 32 * j] : 0.f;
            query[0][q][lane + 32 * j] = x[j];
            total[0][q][lane + 32 * j] = total[1][q][lane + 32 * j] = 0.f;
        }
        rotate(x, lane);
#pragma unroll
        for (int j = 0; j < R; ++j) query[1][q][lane + 32 * j] = x[j];
    }
    barrier();

    for (int tile = lo; tile < hi; ++tile) {
        const bool sealed = tile > 0 && tile < own;
        const uint8_t* record = sealed ? c.record(tile, head) : nullptr;
        const _Float16 *k_step = reinterpret_cast<const _Float16*>(record + T * d / 2), *k_low = k_step + d, *k_token = k_low + d;
        const unsigned* v_codes = reinterpret_cast<const unsigned*>(k_token + T);
        const _Float16 *v_channel = reinterpret_cast<const _Float16*>(v_codes + T * d / 16), *v_step = v_channel + d, *v_low = v_step + T;
        const size_t row = size_t(c.heads) * d;

        // --- logits ---
        if (sealed) {
            // A thread has one word of 8 tokens in every eighth channel.
            const int word = lane % 16, first = 2 * wave + lane / 16;
            float s[8][Q] = {}, constant[Q] = {};
#pragma unroll 4
            for (int col = first; col < d; col += 8) {
                const unsigned codes = reinterpret_cast<const unsigned*>(record)[col * (T / 8) + word];
                const float step = float(k_step[col]), low = float(k_low[col]);
                float f[Q];
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const float x = query[1][q][col];
                    f[q] = x * step;
                    constant[q] = fmaf(x, low, constant[q]);
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float code = float(codes >> (4 * t) & 15);
#pragma unroll
                    for (int q = 0; q < Q; ++q) s[t][q] = fmaf(f[q], code, s[t][q]);
                }
            }
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int q = 0; q < Q; ++q) s[t][q] += constant[q];
            fold<8, 16>(s, lane);
            const int t0 = word * 8 + (lane / 16) * 4;
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int q = 0; q < Q; ++q) part.logits[wave][q][t0 + t] = s[t][q];
        } else {
            // A wave has 32 tokens, 8 at a time; a lane has R channels.
            const _Float16* k = c.plain(c.k, tile, head, d) + lane * R;
            for (int t0 = 32 * wave; t0 < 32 * wave + 32; t0 += 8) {
                float s[8][Q] = {};
                if (tile < own || t0 <= first_position % T + b.tokens - 1) {  // rows after them may not be there
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        float x[Q];
#pragma unroll
                        for (int q = 0; q < Q; ++q) x[q] = query[0][q][lane * R + j];
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const float key = float(k[(t0 + t) * row + j]);
#pragma unroll
                            for (int q = 0; q < Q; ++q) s[t][q] = fmaf(x[q], key, s[t][q]);
                        }
                    }
                    fold<8, 16>(s, lane);
                    fold<4, 8>(s, lane);
                    fold<2, 4>(s, lane);
                }
                const int t = t0 + (lane & 16 ? 4 : 0) + (lane & 8 ? 2 : 0) + (lane & 4 ? 1 : 0);
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    float x = s[0][q];
                    x += across<2>(x);
                    x += across<1>(x);
                    if (lane % 4 == 0) part.logits[0][q][t] = x;
                }
            }
        }
        barrier();

        // --- weights, relative to the largest logit so far ---
        if (wave < Q) {
            const int q = wave, position = position_of(q);
            const int from = first_seen(position, a.window) - tile * T, to = active(q) ? position + 1 - tile * T : 0;
            float s[4], next = peak;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = lane + 32 * j;
                s[j] = part.logits[0][q][t];
                if (sealed) s[j] = (s[j] + part.logits[1][q][t] + part.logits[2][q][t] + part.logits[3][q][t]) * float(k_token[t]);
                s[j] = t >= from && t < to ? s[j] * a.scale : -INFINITY;
                next = fmaxf(next, s[j]);
            }
            next = wave_max(next);
            const bool any = next > -INFINITY;
            float mass = 0.f, constant = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = lane + 32 * j;
                float w = any ? expf(s[j] - next) : 0.f;
                mass += w;
                if (sealed && w > 0.f) {  // what no query sees may hold anything
                    constant = fmaf(w, float(v_low[t]), constant);
                    w *= float(v_step[t]);
                }
                weights[q][t] = w;
            }
            mass = wave_sum(mass);
            constant = wave_sum(constant);
            const float old = any ? expf(peak - next) : 1.f;
            sum = sum * old + mass;
            peak = next;
            if (lane == 0) {
                prior[q] = old;
                base[q] = constant;
            }
        }
        barrier();

        // --- weights times values ---
        // A thread has 16 channels of every (128 / G)-th token.
        {
            constexpr int G = 2 * R, STEP = T / G;
            const int channels = lane % G, first = wave * (32 / G) + lane / G;
            const _Float16* v = c.plain(c.v, tile, head, d) + 16 * channels;
            float s[16][Q] = {};
#pragma unroll 4
            for (int i = 0; i < G; ++i) {
                const int t = first + i * STEP;
                float w[Q];
#pragma unroll
                for (int q = 0; q < Q; ++q) w[q] = weights[q][t];
                if (sealed) {
                    const unsigned codes = v_codes[t * G + channels];
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float code = float(codes >> (2 * j) & 3);
#pragma unroll
                        for (int q = 0; q < Q; ++q) s[j][q] = fmaf(w[q], code, s[j][q]);
                    }
                } else if (tile < own || t < first_position % T + b.tokens) {
                    bool used = false;  // a row that no query sees may hold anything
#pragma unroll
                    for (int q = 0; q < Q; ++q) used |= w[q] != 0.f;
                    if (!used) continue;
                    const uint4 h[2] = {reinterpret_cast<const uint4*>(v + t * row)[0], reinterpret_cast<const uint4*>(v + t * row)[1]};
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const uint4 u = h[j / 8];
                        const unsigned pair = j % 8 < 2 ? u.x : j % 8 < 4 ? u.y : j % 8 < 6 ? u.z : u.w;
                        const float value = float(__builtin_bit_cast(_Float16, uint16_t(j % 2 ? pair >> 16 : pair)));
#pragma unroll
                        for (int q = 0; q < Q; ++q) s[j][q] = fmaf(w[q], value, s[j][q]);
                    }
                }
            }
            const int left = 16 * channels + fold_channels<16, G, G>(s, lane);
#pragma unroll
            for (int j = 0; j < R; ++j)
#pragma unroll
                for (int q = 0; q < Q; ++q) part.values[wave][q][left + j] = s[j][q];
        }
        barrier();
        for (int col = tid; col < d; col += T) {
            const float channel = sealed ? float(v_channel[col]) : 1.f;
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const float x = part.values[0][q][col] + part.values[1][q][col] + part.values[2][q][col] + part.values[3][q][col];
                const float old = prior[q], constant = sealed ? base[q] : 0.f;
                total[sealed][q][col] = fmaf(total[sealed][q][col], old, (x + constant) * channel);
                total[!sealed][q][col] *= old;
            }
        }
        barrier();
    }

    if (active(wave)) {
        const int q = wave;
        float x[R];
#pragma unroll
        for (int j = 0; j < R; ++j) x[j] = total[1][q][lane + 32 * j];
        rotate(x, lane);
        const bool alone = gridDim.z == 1;
        float* out = alone ? y + index_of(q) * d : partial + (index_of(q) * gridDim.z + blockIdx.z) * (d + 2);
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float v = total[0][q][lane + 32 * j] + x[j];
            out[lane + 32 * j] = alone ? v / sum : v;
        }
        if (!alone && lane == 0) {
            out[d] = peak;
            out[d + 1] = sum;
        }
    }
}

constexpr int MAX_SPLITS = 128;

// Puts the splits of a query together; a block for each query. partial [m][heads][splits][dim + 2]: a sum of
// weighted values, the largest logit, the sum of weights.
__global__ void __launch_bounds__(128) k_combine(const float* __restrict__ partial, int splits, int d, float* __restrict__ y) {
    const float* in = partial + size_t(blockIdx.x) * splits * (d + 2);
    const int tid = threadIdx.x;
    __shared__ float peak[MAX_SPLITS], mass[MAX_SPLITS], factor[MAX_SPLITS];
    if (tid < splits) {
        peak[tid] = in[tid * (d + 2) + d];
        mass[tid] = in[tid * (d + 2) + d + 1];
    }
    barrier();
    float largest = -INFINITY, sum = 0.f;
    for (int i = 0; i < splits; ++i) largest = fmaxf(largest, peak[i]);
    if (tid < splits) factor[tid] = mass[tid] > 0.f ? expf(peak[tid] - largest) : 0.f;
    barrier();
    for (int i = 0; i < splits; ++i) sum = fmaf(mass[i], factor[i], sum);
    for (int col = tid; col < d; col += blockDim.x) {
        float value = 0.f;
        for (int i = 0; i < splits; ++i) value = fmaf(in[i * (d + 2) + col], factor[i], value);
        y[size_t(blockIdx.x) * d + col] = value / sum;
    }
}

// --- launches ---

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
int guarded(F&& f) {
    try {
        f();
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = std::string("KVarN cache: ") + e.what();
        return -1;
    }
}

void check_width(int d) { require(d == 32 || d == 64 || d == 128 || d == 256, "heads of 32, 64, 128 or 256 channels"); }

constexpr int BLOCKS = 512;  // enough to fill a large GPU; more of them only divide the work further

int group_heads(const KvarnCacheShape& s) { return std::min(4, s.heads / s.kv_heads); }

// Tokens of a block: as many as make up to four queries.
Batch batch_of(const KvarnCacheShape& s) {
    const int heads = group_heads(s);
    int tokens = 1;
    while (s.m > 1 && tokens * 2 * heads <= 4) tokens *= 2;
    return {heads, tokens};
}

dim3 blocks_of(const KvarnCacheShape& s) {
    const Batch b = batch_of(s);
    const int first = s.n - s.m, group = s.heads / s.kv_heads;
    const int batches = (s.n - 1) / b.tokens - first / b.tokens + 1, across = s.kv_heads * ((group + b.heads - 1) / b.heads);
    const int seen = s.window > 0 ? std::max(0, first - s.window + 1) : 0;
    const int tiles = (s.n - 1) / T + 1 - seen / T;
    const int64_t work = int64_t(batches) * across * tiles;
    const int each = int(std::max<int64_t>((work + BLOCKS - 1) / BLOCKS, (tiles + MAX_SPLITS - 1) / MAX_SPLITS));  // tiles of a block
    return dim3(batches, across, (tiles + each - 1) / each);
}

template <int R>
auto attend_kernel(int queries) {
    return queries == 1 ? k_attend<R, 1> : queries == 2 ? k_attend<R, 2> : queries == 3 ? k_attend<R, 3> : k_attend<R, 4>;
}

}  // namespace

extern "C" const char* kvarn_cache_rocm_error() { return g_err.c_str(); }

extern "C" size_t kvarn_cache_rocm_record_bytes(int dim) { return record_size(dim); }

extern "C" int kvarn_cache_rocm_encode(const uint16_t* k, const uint16_t* v, int tiles, int kv_heads, int dim,
                                       uint8_t* records, hipStream_t stream) {
    return guarded([&] {
        check_width(dim);
        require(tiles > 0 && kv_heads > 0, "no tiles or heads");
        const auto kernel = dim == 32 ? k_encode<1> : dim == 64 ? k_encode<2> : dim == 128 ? k_encode<4> : k_encode<8>;
        kernel<<<dim3(unsigned(tiles) * kv_heads, 2), WAVES * 32, 0, stream>>>(k, v, kv_heads, record_size(dim), records);
    });
}

extern "C" int kvarn_cache_rocm_decode(const uint8_t* records, int tiles, int kv_heads, int dim, float* k, float* v,
                                       hipStream_t stream) {
    return guarded([&] {
        check_width(dim);
        require(tiles > 0 && kv_heads > 0, "no tiles or heads");
        const auto kernel = dim == 32 ? k_decode<1> : dim == 64 ? k_decode<2> : dim == 128 ? k_decode<4> : k_decode<8>;
        kernel<<<dim3(unsigned(tiles) * kv_heads, 2), 512, 0, stream>>>(records, kv_heads, record_size(dim), k, v);
    });
}

extern "C" size_t kvarn_cache_rocm_scratch_bytes(const KvarnCacheShape& s) {
    const unsigned splits = blocks_of(s).z;
    return splits > 1 ? size_t(s.m) * s.heads * splits * (s.dim + 2) * sizeof(float) : 0;
}

extern "C" int kvarn_cache_rocm_attend(const KvarnCacheShape& s, const float* q, const uint16_t* k, const uint16_t* v,
                                       const uint8_t* records, float* y, void* scratch, hipStream_t stream) {
    return guarded([&] {
        check_width(s.dim);
        require(s.m > 0 && s.m <= s.n && s.window >= 0, "need 1 <= m <= n");
        require(s.kv_heads > 0 && s.heads > 0 && s.heads % s.kv_heads == 0, "heads must be a multiple of kv_heads");
        require(s.ring > 0 && s.ring % T == 0 && s.n - std::max(T, (s.n - s.m) / T * T) <= s.ring, "the ring is too short");
        const Cache c = {k, v, records, record_size(s.dim), s.kv_heads, s.ring};
        const Queries a = {q, s.n - s.m, s.n, s.heads, s.window, s.scale};
        const Batch b = batch_of(s);
        const dim3 grid = blocks_of(s);
        const int queries = b.heads * b.tokens;
        const auto kernel = s.dim == 32    ? attend_kernel<1>(queries)
                            : s.dim == 64  ? attend_kernel<2>(queries)
                            : s.dim == 128 ? attend_kernel<4>(queries)
                                           : attend_kernel<8>(queries);
        kernel<<<grid, 128, 0, stream>>>(c, a, b, static_cast<float*>(scratch), y);
        if (grid.z > 1)
            k_combine<<<unsigned(s.m) * s.heads, 128, 0, stream>>>(static_cast<float*>(scratch), int(grid.z), s.dim, y);
    });
}
