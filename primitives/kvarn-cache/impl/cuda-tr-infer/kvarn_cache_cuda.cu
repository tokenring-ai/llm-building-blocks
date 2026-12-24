// The variance-normalised key/value cache (KVarN, kvarn_k4v2_g128) on CUDA. Formulas, shapes and byte
// layout: ../../SPEC.md; interface: kvarn_cache_cuda.h.
//
// Copyright 2026 Huawei Technologies Switzerland AG
// Copyright contributors to the vLLM project
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// MODIFIED FILE. The record layout and the variance normalisation derive from KVarN
// (https://github.com/huawei-csl/KVarN at 7586257f, Apache-2.0). tr-infer rewrote them as CUDA kernels; this
// is its version (crates/tr-model/src/cuda/resident_dense_kvarn.cuh at f79563350), changed for this
// repository: plain pointers in place of its cache structure, one sequence, no position bias, sink or gate; deviations
// in one pass and with reciprocals; attention a tile at a time.
#include "kvarn_cache_cuda.h"

#include <algorithm>
#include <cmath>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits
// for that one's writes and then lets the next one in. On older cards both compile to a plain launch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif

namespace {

constexpr unsigned ALL = 0xffffffffu;
constexpr int T = 128;        // positions of a tile
constexpr int ITERATIONS = 8;

thread_local std::string g_err;

// The bytes of a record that are used, and from one record to the next.
__host__ __device__ constexpr size_t record_used(int d) { return size_t(T) * d * 3 / 4 + 6 * d + 6 * T; }
size_t record_size(int d) {
    const size_t used = record_used(d);
    if (d < 256) return (used + 7) & ~size_t(7);
    size_t padded = T;
    while (padded < used) padded *= 2;
    return padded;
}

__device__ __forceinline__ float half_at(const void* data, int i) {
    return __half2float(static_cast<const __half*>(data)[i]);
}

// --- the Hadamard transform ---

// The Hadamard transform, not normalised, in a warp's registers: channel 32 j + lane is v[j].
template <int R>
__device__ __forceinline__ void butterflies(float (&v)[R], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2)
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float other = __shfl_xor_sync(ALL, v[j], h);
            v[j] = lane & h ? other - v[j] : v[j] + other;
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
__device__ __forceinline__ void rotate(float (&v)[R], int lane) {
    butterflies(v, lane);
    const float norm = rsqrtf(32.f * R);
#pragma unroll
    for (int j = 0; j < R; ++j) v[j] *= norm;
}

// --- encode ---

// A plane, the keys or the values of one head of one tile, in shared memory. A row is two numbers longer than it
// has channels, so that the threads that read one channel of 32 tokens find them in different banks.
struct Plane {
    const __half* x;
    const float *token, *channel;  // the reciprocals of the scales
    int d;
    bool key;
    __device__ __forceinline__ float operator()(int row, int col) const {
        const float v = __half2float(x[row * (d + 2) + col]);
        return key ? v * token[row] * channel[col] : v * channel[col] * token[row];
    }
};

// The standard deviation of token i over the channels, or of channel i over the tokens. The sums are of the distances
// from a guess of the mean, the mean of the first eight numbers; it is at most sqrt(count / 8) deviations off, so little
// cancels when it is put right at the end. They are finished in parts of 32: the bytes need them that accurate.
template <bool Tokens>
__device__ __forceinline__ float deviation(const Plane& p, int i) {
    const int count = Tokens ? p.d : T;
    float guess = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) guess += Tokens ? p(i, j) : p(j, i);
    guess *= 0.125f;
    float sum = 0.f, square = 0.f;
    for (int from = 0; from < count; from += 32) {
        float s1 = 0.f, s2 = 0.f;
#pragma unroll 8
        for (int j = from; j < from + 32; ++j) {
            const float e = (Tokens ? p(i, j) : p(j, i)) - guess;
            s1 += e;
            s2 = fmaf(e, e, s2);
        }
        sum += s1;
        square += s2;
    }
    return sqrtf(fmaxf(0.f, square - sum * sum / count) / (count - 1));
}

__device__ __forceinline__ float spread(const float* values, int n) {
    float low = INFINITY, high = 0.f;
    for (int i = 0; i < n; ++i) {
        low = fminf(low, values[i]);
        high = fmaxf(high, values[i]);
    }
    return high / fmaxf(low, 1e-8f);
}

__device__ __forceinline__ float updated(float s, float sd) {
    return expf(fminf(10.f, fmaxf(-.3f, logf(s) + logf(fminf(1e3f, fmaxf(1e-3f, sd))))));
}

// One block packs the keys (blockIdx.z = 0) or the values of one head of one tile. It has a thread for each
// channel; with fewer than 128 of them a thread has several tokens.
template <int R>
__global__ void k_encode(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, int heads, size_t stride,
                         uint8_t* __restrict__ records) {
    PDL_WAIT();
    constexpr int d = 32 * R, OWN = d < T ? T / d : 1;  // tokens of a thread: lane, lane + d, ...
    const bool key = blockIdx.z == 0;
    const int head = blockIdx.y, lane = threadIdx.x;
    const bool has_token = lane < T;
    extern __shared__ __half rotated[];  // [128][dim + 2]
    __shared__ float token[T], channel[d], td[T], cd[d], best;
    __shared__ bool keep;
    const Plane plane = {rotated, token, channel, d, key};

    // A warp rotates a row.
    const __half* source = reinterpret_cast<const __half*>(key ? k : v) + (size_t(blockIdx.x) * T * heads + head) * d + lane % 32;
    const float norm = __half2float(__float2half_rn(1.f / sqrtf(float(d))));
    for (int row = lane / 32; row < T; row += R) {
        float x[R];
#pragma unroll
        for (int j = 0; j < R; ++j) x[j] = __half2float(source[size_t(row) * heads * d + 32 * j]);
        butterflies(x, lane % 32);
#pragma unroll
        for (int j = 0; j < R; ++j) rotated[row * (d + 2) + 32 * j + lane % 32] = __float2half_rn(x[j] * norm);
    }

    // The scales of this thread's tokens and channel, those of the most even state, and in shared memory the
    // reciprocals of the present ones.
    float st[OWN], sc = 1.f, best_t[OWN], best_c = 1.f;
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        st[i] = best_t[i] = 1.f;
        if (has_token) token[lane + i * d] = 1.f;
    }
    channel[lane] = 1.f;
    const auto measure_tokens = [&] {
#pragma unroll
        for (int i = 0; i < OWN; ++i)
            if (has_token) td[lane + i * d] = deviation<true>(plane, lane + i * d);
    };
    const auto update_tokens = [&] {
#pragma unroll
        for (int i = 0; i < OWN; ++i)
            if (has_token) {
                st[i] = updated(st[i], td[lane + i * d]);
                token[lane + i * d] = 1.f / st[i];
            }
    };
    const auto update_channel = [&] {
        sc = updated(sc, cd[lane]);
        channel[lane] = 1.f / sc;
    };
    __syncthreads();
    for (int iteration = 0; iteration <= ITERATIONS; ++iteration) {
        measure_tokens();
        cd[lane] = deviation<false>(plane, lane);
        __syncthreads();
        if (lane == 0) {
            const float score = spread(td, T) + spread(cd, d);
            keep = iteration == 0 || score <= best;
            if (keep) best = score;
        }
        __syncthreads();
        if (keep) {
#pragma unroll
            for (int i = 0; i < OWN; ++i) best_t[i] = st[i];
            best_c = sc;
        }
        if (iteration == ITERATIONS) break;
        if (key) {
            update_tokens();
            __syncthreads();
            cd[lane] = deviation<false>(plane, lane);
            __syncthreads();
            update_channel();
        } else {
            update_channel();
            __syncthreads();
            measure_tokens();
            __syncthreads();
            update_tokens();
        }
        __syncthreads();
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < OWN; ++i)
        if (has_token) token[lane + i * d] = 1.f / best_t[i];
    channel[lane] = 1.f / best_c;
    __syncthreads();

    // A thread codes a channel of the keys, along the tokens, or a token of the values, along the channels.
    uint8_t* record = records + (size_t(blockIdx.x) * heads + head) * stride;
    uint8_t* codes = key ? record : record + T * d / 2 + 4 * d + 2 * T;
    __half* params = reinterpret_cast<__half*>(codes + T * d / (key ? 2 : 4));
    const int count = key ? T : d, bits = key ? 4 : 2, lanes = 32 / bits, max_code = (1 << bits) - 1;
#pragma unroll
    for (int n = 0; n < OWN; ++n) {
        const int i = lane + n * d;
        if (key ? n > 0 : !has_token) break;
        float lo = INFINITY, hi = -INFINITY;
#pragma unroll 8
        for (int j = 0; j < count; ++j) {
            const float x = key ? plane(j, i) : plane(i, j);
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
        const float step = fmaxf((hi - lo) / max_code, 1e-10f), other = key ? best_c : best_t[n];
        params[(key ? 0 : d) + i] = __float2half_rn(step * other);
        params[(key ? d : d + T) + i] = __float2half_rn(lo * other);
        for (int j = 0; j < count; j += lanes) {
            unsigned word = 0;
            for (int l = 0; l < lanes; ++l) {
                const float x = key ? plane(j + l, i) : plane(i, j + l);
                word |= unsigned(__float2int_rn(fminf(float(max_code), fmaxf(0.f, (x - lo) / step)))) << (bits * l);
            }
            reinterpret_cast<unsigned*>(codes)[(i * count + j) / lanes] = word;
        }
    }
    if (key) {
#pragma unroll
        for (int i = 0; i < OWN; ++i)
            if (has_token) params[2 * d + lane + i * d] = __float2half_rn(best_t[i]);
    } else {
        params[lane] = __float2half_rn(best_c);
        for (size_t i = record_used(d) + lane; i < stride; i += d) record[i] = 0;
    }
}

// --- reading a record ---

// Channel `col` of the key of token `token`, still rotated.
__device__ __forceinline__ float stored_key(const uint8_t* record, int d, int token, int col) {
    const uint8_t* params = record + T * d / 2;
    const unsigned code = (record[(col * T + token) / 2] >> (4 * (token % 2))) & 15;
    return (code * half_at(params, col) + half_at(params, d + col)) * half_at(params, 2 * d + token);
}

__device__ __forceinline__ float stored_value(const uint8_t* record, int d, int token, int col) {
    const uint8_t* codes = record + T * d / 2 + 4 * d + 2 * T;
    const uint8_t* params = codes + T * d / 4;
    const unsigned code = (codes[(token * d + col) / 4] >> (2 * (col % 4))) & 3;
    return (code * half_at(params, d + token) + half_at(params, d + T + token)) * half_at(params, col);
}

// A warp decodes the keys or the values of one head of one token.
template <int R>
__global__ void k_decode(const uint8_t* __restrict__ records, int heads, size_t stride, float* __restrict__ k,
                         float* __restrict__ v) {
    PDL_WAIT();
    constexpr int d = 32 * R;
    const int lane = threadIdx.x % 32, token = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32;
    const size_t tile = blockIdx.x / heads, head = blockIdx.x % heads;
    const uint8_t* record = records + size_t(blockIdx.x) * stride;
    float x[R];
#pragma unroll
    for (int j = 0; j < R; ++j)
        x[j] = blockIdx.z ? stored_value(record, d, token, lane + 32 * j) : stored_key(record, d, token, lane + 32 * j);
    rotate(x, lane);
    float* out = (blockIdx.z ? v : k) + ((tile * T + token) * heads + head) * d + lane;
#pragma unroll
    for (int j = 0; j < R; ++j) out[32 * j] = x[j];
}

// --- attention ---
//
// As in tr-infer, the query is rotated instead of the keys, the sum of the rotated values is rotated back once,
// and the positions are split among blocks whose results k_combine puts together. Its kernels unpack a few rows
// at a time; this one takes a tile at a time, so that each factor of the format is applied once:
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

    __device__ const __half* plain(const uint16_t* plane, int tile, int head, int d) const {
        const int row = tile == 0 ? 0 : T + (tile - 1) * T % ring;
        return reinterpret_cast<const __half*>(plane) + (size_t(row) * heads + head) * d;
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

// The code in the lowest bits of x, as a float32: 2^23 + code has the code in its last bits.
__device__ __forceinline__ float code_of(unsigned x, unsigned mask) {
    return __uint_as_float((x & mask) | 0x4b000000u) - 8388608.f;
}

// Lanes that differ in bit `stride` have sums for the same N items: adds them, and leaves each lane half the items,
// the first half where the bit is 0.
template <int N, int M, int Q>
__device__ __forceinline__ void fold(float (&x)[M][Q], int lane, int stride) {
    const bool upper = lane & stride;
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const float mine = upper ? x[i + N / 2][q] : x[i][q], other = upper ? x[i][q] : x[i + N / 2][q];
            x[i][q] = mine + __shfl_xor_sync(ALL, other, stride);
        }
}

// Folds the sums for 16 channels over all lanes that have the same ones: G lanes have different ones. Returns the
// first channel left to this lane.
template <int N, int G, int Q>
__device__ __forceinline__ int fold_channels(float (&x)[16][Q], int lane, int stride) {
    if constexpr (G * (16 / N) < 32) {
        fold<N>(x, lane, stride);
        return (lane & stride ? N / 2 : 0) + fold_channels<N / 2, G>(x, lane, stride * 2);
    } else {
        return 0;
    }
}

template <int R, int Q>
__global__ void k_attend(Cache c, Queries a, Batch b, float* __restrict__ partial, float* __restrict__ y) {
    PDL_WAIT();
    constexpr int d = 32 * R;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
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
    if (warp < Q) {
        const int q = warp;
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
    __syncthreads();

    for (int tile = lo; tile < hi; ++tile) {
        const bool sealed = tile > 0 && tile < own;
        const uint8_t* record = sealed ? c.record(tile, head) : nullptr;
        const __half *k_step = reinterpret_cast<const __half*>(record + T * d / 2), *k_low = k_step + d, *k_token = k_low + d;
        const unsigned* v_codes = reinterpret_cast<const unsigned*>(k_token + T);
        const __half *v_channel = reinterpret_cast<const __half*>(v_codes + T * d / 16), *v_step = v_channel + d, *v_low = v_step + T;
        const size_t row = size_t(c.heads) * d;

        // --- logits ---
        if (sealed) {
            // A thread has one word of 8 tokens in every eighth channel.
            const int word = lane % 16, first = 2 * warp + lane / 16;
            float s[8][Q] = {}, constant[Q] = {};
#pragma unroll 4
            for (int col = first; col < d; col += 8) {
                const unsigned codes = reinterpret_cast<const unsigned*>(record)[col * (T / 8) + word];
                const float step = __half2float(k_step[col]), low = __half2float(k_low[col]);
                float f[Q];
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const float x = query[1][q][col];
                    f[q] = x * step;
                    constant[q] = fmaf(x, low, constant[q]);
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float code = code_of(codes >> (4 * t), 15);
#pragma unroll
                    for (int q = 0; q < Q; ++q) s[t][q] = fmaf(f[q], code, s[t][q]);
                }
            }
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int q = 0; q < Q; ++q) s[t][q] += constant[q];
            fold<8>(s, lane, 16);
            const int t0 = word * 8 + (lane / 16) * 4;
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int q = 0; q < Q; ++q) part.logits[warp][q][t0 + t] = s[t][q];
        } else {
            // A warp has 32 tokens, 8 at a time; a lane has R channels.
            const __half* k = c.plain(c.k, tile, head, d) + lane * R;
            for (int t0 = 32 * warp; t0 < 32 * warp + 32; t0 += 8) {
                float s[8][Q] = {};
                if (tile < own || t0 <= first_position % T + b.tokens - 1) {  // rows after them may not be there
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        float x[Q];
#pragma unroll
                        for (int q = 0; q < Q; ++q) x[q] = query[0][q][lane * R + j];
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const float key = __half2float(k[(t0 + t) * row + j]);
#pragma unroll
                            for (int q = 0; q < Q; ++q) s[t][q] = fmaf(x[q], key, s[t][q]);
                        }
                    }
                    fold<8>(s, lane, 16);
                    fold<4>(s, lane, 8);
                    fold<2>(s, lane, 4);
                }
                const int t = t0 + (lane & 16 ? 4 : 0) + (lane & 8 ? 2 : 0) + (lane & 4 ? 1 : 0);
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    float x = s[0][q];
                    x += __shfl_xor_sync(ALL, x, 2);
                    x += __shfl_xor_sync(ALL, x, 1);
                    if (lane % 4 == 0) part.logits[0][q][t] = x;
                }
            }
        }
        __syncthreads();

        // --- weights, relative to the largest logit so far ---
        if (warp < Q) {
            const int q = warp, position = position_of(q);
            const int from = first_seen(position, a.window) - tile * T, to = active(q) ? position + 1 - tile * T : 0;
            float s[4], next = peak;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = lane + 32 * j;
                s[j] = part.logits[0][q][t];
                if (sealed) s[j] = (s[j] + part.logits[1][q][t] + part.logits[2][q][t] + part.logits[3][q][t]) * __half2float(k_token[t]);
                s[j] = t >= from && t < to ? s[j] * a.scale : -INFINITY;
                next = fmaxf(next, s[j]);
            }
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) next = fmaxf(next, __shfl_xor_sync(ALL, next, delta));
            const bool any = next > -INFINITY;
            float mass = 0.f, constant = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = lane + 32 * j;
                float w = any ? expf(s[j] - next) : 0.f;
                mass += w;
                if (sealed && w > 0.f) {  // what no query sees may hold anything
                    constant = fmaf(w, __half2float(v_low[t]), constant);
                    w *= __half2float(v_step[t]);
                }
                weights[q][t] = w;
            }
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) mass += __shfl_xor_sync(ALL, mass, delta);
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) constant += __shfl_xor_sync(ALL, constant, delta);
            const float old = any ? expf(peak - next) : 1.f;
            sum = sum * old + mass;
            peak = next;
            if (lane == 0) {
                prior[q] = old;
                base[q] = constant;
            }
        }
        __syncthreads();

        // --- weights times values ---
        // A thread has 16 channels of every (128 / G)-th token.
        {
            constexpr int G = 2 * R, STEP = T / G;
            const int channels = lane % G, first = warp * (32 / G) + lane / G;
            const __half* v = c.plain(c.v, tile, head, d) + 16 * channels;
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
                        const float code = code_of(codes >> (2 * j), 3);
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
                        __half bits;
                        reinterpret_cast<uint16_t&>(bits) = uint16_t(j % 2 ? pair >> 16 : pair);
                        const float value = __half2float(bits);
#pragma unroll
                        for (int q = 0; q < Q; ++q) s[j][q] = fmaf(w[q], value, s[j][q]);
                    }
                }
            }
            const int left = 16 * channels + fold_channels<16, G>(s, lane, G);
#pragma unroll
            for (int j = 0; j < R; ++j)
#pragma unroll
                for (int q = 0; q < Q; ++q) part.values[warp][q][left + j] = s[j][q];
        }
        __syncthreads();
        for (int col = tid; col < d; col += T) {
            const float channel = sealed ? __half2float(v_channel[col]) : 1.f;
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const float x = part.values[0][q][col] + part.values[1][q][col] + part.values[2][q][col] + part.values[3][q][col];
                const float old = prior[q], constant = sealed ? base[q] : 0.f;
                total[sealed][q][col] = fmaf(total[sealed][q][col], old, (x + constant) * channel);
                total[!sealed][q][col] *= old;
            }
        }
        __syncthreads();
    }

    if (active(warp)) {
        const int q = warp;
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
__global__ void k_combine(const float* __restrict__ partial, int splits, int d, float* __restrict__ y) {
    PDL_WAIT();
    const float* in = partial + size_t(blockIdx.x) * splits * (d + 2);
    const int tid = threadIdx.x;
    __shared__ float peak[MAX_SPLITS], mass[MAX_SPLITS], factor[MAX_SPLITS];
    if (tid < splits) {
        peak[tid] = in[tid * (d + 2) + d];
        mass[tid] = in[tid * (d + 2) + d + 1];
    }
    __syncthreads();
    float largest = -INFINITY, sum = 0.f;
    for (int i = 0; i < splits; ++i) largest = fmaxf(largest, peak[i]);
    if (tid < splits) factor[tid] = mass[tid] > 0.f ? expf(peak[tid] - largest) : 0.f;
    __syncthreads();
    for (int i = 0; i < splits; ++i) sum = fmaf(mass[i], factor[i], sum);
    for (int col = tid; col < d; col += blockDim.x) {
        float value = 0.f;
        for (int i = 0; i < splits; ++i) value = fmaf(in[i * (d + 2) + col], factor[i], value);
        y[size_t(blockIdx.x) * d + col] = value / sum;
    }
}

// --- launches ---

bool pdl_available() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// kernel(args...) as a dependent launch.
template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, cudaStream_t stream, Args... args) {
    if (shared > 32 * 1024)
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(unsigned(threads));
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl_available() ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

void check_width(int d) { require(d == 32 || d == 64 || d == 128 || d == 256, "heads of 32, 64, 128 or 256 channels"); }

constexpr int BLOCKS = 512;  // enough to fill a large GPU; more of them only divide the work further

int group_heads(const KvarnCacheShape& s) { return std::min(4, s.heads / s.kv_heads); }

// Tokens of a block: as many as make up to four queries. Eight are no faster: they need so many registers and so much
// shared memory that half as many blocks fit into the GPU.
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

extern "C" const char* kvarn_cache_cuda_error() { return g_err.c_str(); }

extern "C" size_t kvarn_cache_cuda_record_bytes(int dim) { return record_size(dim); }

extern "C" int kvarn_cache_cuda_encode(const uint16_t* k, const uint16_t* v, int tiles, int kv_heads, int dim,
                                       uint8_t* records, cudaStream_t stream) {
    return guarded([&] {
        check_width(dim);
        require(tiles > 0 && kv_heads > 0, "no tiles or heads");
        const auto kernel = dim == 32 ? k_encode<1> : dim == 64 ? k_encode<2> : dim == 128 ? k_encode<4> : k_encode<8>;
        launch(kernel, dim3(tiles, kv_heads, 2), dim, T * size_t(dim + 2) * 2, stream, k, v, kv_heads, record_size(dim), records);
    });
}

extern "C" int kvarn_cache_cuda_decode(const uint8_t* records, int tiles, int kv_heads, int dim, float* k, float* v,
                                       cudaStream_t stream) {
    return guarded([&] {
        check_width(dim);
        require(tiles > 0 && kv_heads > 0, "no tiles or heads");
        const auto kernel = dim == 32 ? k_decode<1> : dim == 64 ? k_decode<2> : dim == 128 ? k_decode<4> : k_decode<8>;
        launch(kernel, dim3(unsigned(tiles) * kv_heads, T / 8, 2), 256, 0, stream, records, kv_heads, record_size(dim), k, v);
    });
}

extern "C" size_t kvarn_cache_cuda_scratch_bytes(const KvarnCacheShape& s) {
    const unsigned splits = blocks_of(s).z;
    return splits > 1 ? size_t(s.m) * s.heads * splits * (s.dim + 2) * sizeof(float) : 0;
}

extern "C" int kvarn_cache_cuda_attend(const KvarnCacheShape& s, const float* q, const uint16_t* k, const uint16_t* v,
                                       const uint8_t* records, float* y, void* scratch, cudaStream_t stream) {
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
        launch(kernel, grid, 128, 0, stream, c, a, b, static_cast<float*>(scratch), y);
        if (grid.z > 1)
            launch(k_combine, dim3(unsigned(s.m) * s.heads), 128, 0, stream, static_cast<float*>(scratch), int(grid.z), s.dim, y);
    });
}
