// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// The sparse attention index on CUDA, from Strata: scores on the tensor cores, and two ways to choose. Formulas and
// shapes: ../../SPEC.md; interface: dsa_index.h.
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67, engine/src/nemochonk/ncx/: ncx_dsa_prefill.cuh
// (k_dsa_indexer_scores_fast, k_topk_det_fast and their helpers) and ncx_topk_par.cuh. Changed for
// llm-building-blocks; impl.json has the list.
//
// Scores: a block takes a tile of tokens and a tile of keys, and goes through the heads one by one. A warp multiplies
// 16 tokens by 64 keys and keeps the weighted sum over the heads in registers. The operands are float32, which the
// tensor cores do not take, so each is a pair of float16, hi = f16(x) and lo = f16(x - hi), and a product is
// hi hi + hi lo + lo hi; lo lo, up to 2^-22 of a product, is only added where few products or heads make up a score. For lo not to
// be lost, every row is first multiplied by a power of two that brings its largest entry near the top of float16's range.
// `prepare` does that for the queries, once; a block of keys is converted as it is read.
//
// Choice: both kernels find the k-th best score by its bits, 11, 11 and 10 from the top, and then write the positions
// in order; of equal scores the lowest positions are taken. `one block` does it for a token in one block. For a long
// history that is slow, and `many blocks` lets each block take a chunk of 4,096 scores: the blocks count their chunks into
// bins and add them into the token's, and one block a token picks the bin of the k-th best. Then every chunk
// counts what it will write, one block a token turns the counts into places, and the chunks write.
//
// Dependent launch is not used: with up to nine short kernels in a row it was slower on the card this was tuned on.
#include "dsa_index.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string g_err;

// ---- scores ----------------------------------------------------------------------------------------------------------

constexpr int WARP_TOKENS = 16, WARP_KEYS = 64;
constexpr int EVERY = -1;  // `skip` of k_score: score every token, and fill what it does not see

__device__ __forceinline__ void copy16(void* to, const void* from) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(to)), "l"(from));
#endif
}
__device__ __forceinline__ void copy_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int LEFT>  // waits until no more than LEFT groups are under way
__device__ __forceinline__ void copy_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(LEFT) : "memory");
#endif
}
__device__ __forceinline__ void load8x8(uint32_t (&r)[4], const uint16_t* p) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
#endif
}
// A thread (lane = 4 g + n) holds of the 16 x 8 result c the rows g and g + 8, columns 2 n and 2 n + 1.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ float pow2(int e) { return __int_as_float((e + 127) << 23); }

__device__ __forceinline__ uint32_t split(float x0, float x1, uint32_t& lo) {
    union {
        __half2 h;
        uint32_t u;
    } hi, l;
    hi.h = __floats2half2_rn(x0, x1);
    const float2 r = __half22float2(hi.h);
    l.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = l.u;
    return hi.u;
}

// What `prepare` makes of the queries: a row for each token and head, [2][wide] float16, hi and lo, times a power of two,
// and the head's weight divided by it.
struct Queries {
    uint16_t* rows;  // [m][heads][2][wide]
    float* weight;   // [m][heads]
};

// A row of 4 d4 values, 128 PARTS at most, as pairs of float16 into hi and lo, times the power of two whose inverse it returns.
// The warp's lanes hold it, 4 values in a lane and part, zeros behind its end; `wide` of its columns are written.
template <int PARTS>
__device__ __forceinline__ float split_row(const float4 (&x)[PARTS], int wide, uint16_t* hi, uint16_t* lo) {
    float most = 0.f;
#pragma unroll
    for (int p = 0; p < PARTS; ++p) most = fmaxf(most, fmaxf(fmaxf(fabsf(x[p].x), fabsf(x[p].y)), fmaxf(fabsf(x[p].z), fabsf(x[p].w))));
#pragma unroll
    for (int o = 16; o; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    // the largest entry goes to [2^14, 2^15)
    const int e = most > 0.f ? min(max(14 - ((__float_as_int(most) >> 23) - 127), -100), 100) : 0;
    const float f = pow2(e);
#pragma unroll
    for (int p = 0; p < PARTS; ++p) {
        const int c = 4 * (p * 32 + int(threadIdx.x & 31));
        if (c < wide) {
            uint2 h, l;
            h.x = split(x[p].x * f, x[p].y * f, l.x);
            h.y = split(x[p].z * f, x[p].w * f, l.y);
            *reinterpret_cast<uint2*>(hi + c) = h;
            *reinterpret_cast<uint2*>(lo + c) = l;
        }
    }
    return pow2(-e);
}

constexpr int PREPARE_ROWS = 8;  // of a warp

// A warp takes 8 rows [token][head].
__global__ void __launch_bounds__(128) k_prepare(const float* __restrict__ q, const float* __restrict__ w, int rows, int dim, Queries out) {
    const int lane = threadIdx.x & 31, wide = (dim + 15) / 16 * 16, d4 = dim / 4;
    const long long first = ((long long)blockIdx.x * 4 + (threadIdx.x >> 5)) * PREPARE_ROWS;
    float4 x[PREPARE_ROWS][2];
#pragma unroll
    for (int i = 0; i < PREPARE_ROWS; ++i)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c = p * 32 + lane;
            x[i][p] = first + i < rows && c < d4 ? reinterpret_cast<const float4*>(q)[(first + i) * d4 + c] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
    for (int i = 0; i < PREPARE_ROWS; ++i) {
        const long long r = first + i;
        if (r >= rows) return;
        uint16_t* to = out.rows + r * 2 * wide;
        const float inverse = split_row(x[i], wide, to, to + wide);
        if (lane == 0) out.weight[r] = w[r] * inverse;
    }
}

// The queries of all heads, one after the other, are read in segments of 64 columns, two segments ahead of their use.
constexpr int SEGMENT = 64, RING = 3, SEGMENT_STRIDE = SEGMENT + 8;

// Shared memory of a block that takes this many tokens and keys.
constexpr size_t score_shared(int tokens, int keys, int wide) {
    return size_t(keys) * 2 * (wide + 8) * sizeof(uint16_t) + size_t(RING) * 2 * tokens * SEGMENT_STRIDE * sizeof(uint16_t) +
           size_t(tokens + keys) * sizeof(float);
}

// Block (b, t) scores the tokens from t * T * 16 against the keys from b * K * 64, with T * K warps. Tokens that see at
// most `skip` positions are left out. DIM: `dim`, or 0 for any.
template <int T, int K, int DIM>
__global__ void __launch_bounds__(T* K * 32) k_score(Queries q, const float* __restrict__ keys, const int* __restrict__ visible, int m, int n,
                                                     int heads, int any_dim, float scale, int skip, float* __restrict__ scores) {
    constexpr int TOKENS = T * WARP_TOKENS, KEYS = K * WARP_KEYS, WARPS = T * K, THREADS = WARPS * 32;
    extern __shared__ __align__(16) unsigned char raw[];
    const int dim = DIM ? DIM : any_dim, wide = (dim + 15) / 16 * 16, stride = wide + 8, d4 = dim / 4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint16_t* kh = reinterpret_cast<uint16_t*>(raw);              // [KEYS][stride]
    uint16_t *kl = kh + KEYS * stride, *qs = kl + KEYS * stride;  // qs: [RING][hi, lo][TOKENS][SEGMENT_STRIDE]
    float* k_inverse = reinterpret_cast<float*>(qs + RING * 2 * TOKENS * SEGMENT_STRIDE);  // [KEYS]
    int* seen = reinterpret_cast<int*>(k_inverse + KEYS);         // [TOKENS], 0 for a token that is left out
    const int t0 = blockIdx.y * TOKENS, k0 = blockIdx.x * KEYS, tokens = min(TOKENS, m - t0), here = min(KEYS, n - k0);
    const bool fill = skip == EVERY;

    int most = 0;  // that any of the tokens sees
    for (int t = 0; t < tokens; ++t) {
        const int v = visible[t0 + t];
        if (v > skip) most = max(most, v);
        if (tid == t % THREADS) seen[t] = v > skip ? v : 0;
    }
    if (k0 >= most) {  // every thread leaves
        if (fill)
            for (int i = tid; i < tokens * here; i += THREADS) scores[size_t(t0 + i / here) * n + k0 + i % here] = -INFINITY;
        return;
    }
    const int have = min(here, most - k0);

    const bool all = dim < 32 || heads < 4;  // so few products, or heads, that lo lo shows
    const int per_head = (wide + SEGMENT - 1) / SEGMENT, segments = heads * per_head;
    const auto stage = [&](int g) {  // reads segment g
        const int h = g / per_head, from = g % per_head * SEGMENT;
        uint16_t* to = qs + g % RING * 2 * TOKENS * SEGMENT_STRIDE;
        if (g < segments)
#pragma unroll
            for (int i = tid; i < 2 * TOKENS * (SEGMENT / 8); i += THREADS) {
                const int c = i % (SEGMENT / 8) * 8, r = i / (SEGMENT / 8), t = r % TOKENS, lo = r / TOKENS;
                if (from + c >= wide) continue;
                if (t < tokens)
                    copy16(to + r * SEGMENT_STRIDE + c, q.rows + ((size_t(t0 + t) * heads + h) * 2 + lo) * wide + from + c);
                else
                    *reinterpret_cast<uint4*>(to + r * SEGMENT_STRIDE + c) = make_uint4(0u, 0u, 0u, 0u);
            }
        copy_commit();
    };
#pragma unroll
    for (int g = 0; g < RING - 1; ++g) stage(g);

    {  // the keys: a warp takes whole rows
        constexpr int PARTS = DIM && DIM <= 128 ? 1 : 2, AT_ONCE = 16 / PARTS;
        const float4* from = reinterpret_cast<const float4*>(keys) + size_t(k0) * d4;
        for (int r0 = warp; r0 < KEYS; r0 += AT_ONCE * WARPS) {
            float4 x[AT_ONCE][PARTS];
#pragma unroll
            for (int i = 0; i < AT_ONCE; ++i)
#pragma unroll
                for (int p = 0; p < PARTS; ++p) {
                    const int r = r0 + i * WARPS, c = p * 32 + lane;
                    x[i][p] = r < have && c < d4 ? from[size_t(r) * d4 + c] : make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
            for (int i = 0; i < AT_ONCE; ++i) {
                const int r = r0 + i * WARPS;
                if (r < KEYS) {
                    const float inverse = split_row(x[i], wide, kh + r * stride, kl + r * stride);
                    if (lane == 0) k_inverse[r] = inverse;
                }
            }
        }
    }

    const int row0 = warp / K * WARP_TOKENS, col0 = warp % K * WARP_KEYS;
    // the piece of a 16 x 16 tile that ldmatrix gives a lane: of the left factor, and of the right one, stored by columns
    const int arow = row0 + (lane & 7) + 8 * ((lane >> 3) & 1), aright = 8 * (lane >> 4);
    const int brow = col0 + (lane & 7) + 8 * (lane >> 4), bright = 8 * ((lane >> 3) & 1);
    const int row = row0 + (lane >> 2), col = col0 + 2 * (lane & 3);
    const auto weight = [&](int t, int h) { return t < tokens && h < heads ? q.weight[size_t(t0 + t) * heads + h] : 0.f; };
    float sum[WARP_KEYS / 8][4] = {}, next0 = weight(row, 0), next1 = weight(row + 8, 0);
    for (int h = 0; h < heads; ++h) {
        const float w0 = next0, w1 = next1;
        next0 = weight(row, h + 1), next1 = weight(row + 8, h + 1);
        float dot[WARP_KEYS / 8][4] = {}, low[WARP_KEYS / 8][4] = {};  // hi hi, and the rest
#pragma unroll(DIM ? (DIM + SEGMENT - 1) / SEGMENT : 1)
        for (int p = 0; p < per_head; ++p) {
            const int g = h * per_head + p;
            copy_wait<RING - 2>();
            __syncthreads();  // this segment is in, and the last one is done with
            stage(g + RING - 1);
            const uint16_t *qh = qs + g % RING * 2 * TOKENS * SEGMENT_STRIDE, *ql = qh + TOKENS * SEGMENT_STRIDE;
#pragma unroll(DIM ? SEGMENT / 16 : 1)
            for (int c = 0; c < SEGMENT; c += 16) {
                const int kc = p * SEGMENT + c;
                if (kc >= wide) break;
                uint32_t ah[4], al[4];
                load8x8(ah, qh + arow * SEGMENT_STRIDE + aright + c);
                load8x8(al, ql + arow * SEGMENT_STRIDE + aright + c);
#pragma unroll
                for (int j = 0; j < WARP_KEYS / 16; ++j) {
                    uint32_t bh[4], bl[4];
                    load8x8(bh, kh + (brow + 16 * j) * stride + bright + kc);
                    load8x8(bl, kl + (brow + 16 * j) * stride + bright + kc);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        if (all) mma(low[2 * j + i], al, bl[2 * i], bl[2 * i + 1]);
                        mma(low[2 * j + i], ah, bl[2 * i], bl[2 * i + 1]);
                        mma(low[2 * j + i], al, bh[2 * i], bh[2 * i + 1]);
                        mma(dot[2 * j + i], ah, bh[2 * i], bh[2 * i + 1]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < WARP_KEYS / 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) sum[j][e] = fmaf(e < 2 ? w0 : w1, fmaxf(dot[j][e] + low[j][e], 0.f), sum[j][e]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int t = row + 8 * (e >> 1);
        if (t >= tokens) break;
        const int limit = seen[t] - k0;
        float* out = scores + size_t(t0 + t) * n + k0;
#pragma unroll
        for (int j = 0; j < WARP_KEYS / 8; ++j) {
            const int c = col + 8 * j + (e & 1);
            if (c < limit && c < here)
                out[c] = sum[j][e] * (k_inverse[c] * scale);
            else if (fill && c < here)
                out[c] = -INFINITY;
        }
    }
}

// ---- choice ----------------------------------------------------------------------------------------------------------

constexpr int THREADS = 256, WARPS = THREADS / 32;
constexpr int CHUNK = 4096, PER_THREAD = CHUNK / THREADS;  // at most 32: a thread keeps its scores' marks in one word
constexpr int MOST_CHUNKS = 1024;                          // of a token
constexpr int BINS = 2048;                                 // of the first two rounds; the third has half as many

// The scratch space of one token.
struct Row {
    uint32_t bins[BINS];
    uint32_t kth;   // the key of the k-th best score, as far as its bits are known
    uint32_t need;  // how many of the keys equal to it are chosen; 0 if fewer than k scores are available: all are chosen
    uint32_t larger[MOST_CHUNKS], equal[MOST_CHUNKS];  // of each chunk; then, how many places and equals come before it
};

// Larger score, larger key. 0 for a score that may not be chosen (-infinity, NaN), and for no other.
__device__ __forceinline__ uint32_t order(float v) {
    if (!(v > -INFINITY)) return 0u;
    const uint32_t u = __float_as_uint(v + 0.f);  // -0 becomes 0: they are equal
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// The sum of v over the lanes up to and including this one.
__device__ __forceinline__ uint32_t sum_to_lane(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

// The bin, from the highest of the first USED down, that holds the want-th key, into *bin, and the key's rank inside it into
// *rank. Rank 0 if there are fewer keys than that. `sums`: shared, one a warp. Every thread calls it; ends with a barrier.
template <int USED>
__device__ __forceinline__ void find_bin(const uint32_t* bins, uint32_t* sums, uint32_t want, uint32_t* bin, uint32_t* rank) {
    constexpr int EACH = USED / THREADS;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, top = USED - 1 - tid * EACH;
    uint32_t mine = 0;
#pragma unroll
    for (int i = 0; i < EACH; ++i) mine += bins[top - i];
    const uint32_t to = sum_to_lane(mine, lane);
    if (lane == 31) sums[warp] = to;
    __syncthreads();
    if (tid == 0) *rank = 0u;
    uint32_t before = to - mine, all = 0u;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        before += w < warp ? sums[w] : 0u;
        all += sums[w];
    }
    __syncthreads();
    if (before < want && want <= before + mine) {  // one thread
        int b = top;
        for (want -= before; bins[b] < want; --b) want -= bins[b];
        *bin = uint32_t(b);
        *rank = want;
    } else if (tid == 0 && all < want) {
        *bin = 0u;
    }
    __syncthreads();
}

// Block t chooses for token t. `all_if_few`: the scores of a token that sees at most k positions were not computed, and it
// takes them all.
__global__ void __launch_bounds__(THREADS, 4) k_one_block(const float* __restrict__ scores, const int* __restrict__ visible, int n, int k,
                                                       int all_if_few, int* __restrict__ idx) {
    constexpr int NEAR = 1024, STEP = 4 * THREADS;  // keys near the k-th best that are kept; positions written at a time
    const int t = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, seen = visible[t];
    int* out = idx + size_t(t) * k;
    if (all_if_few && seen <= k) {
        for (int i = tid; i < k; i += THREADS) out[i] = i < seen ? i : -1;
        return;
    }
    const float* s = scores + size_t(t) * n;
    __shared__ uint32_t bins[BINS], sums[WARPS], near[NEAR], equal_of[WARPS], chosen_of[WARPS], bin, rank, count;
    const auto clear = [&] {
        for (int b = tid; b < BINS; b += THREADS) bins[b] = 0u;
        __syncthreads();
    };
    const auto each = [&](auto f) {  // f(key) for the keys this thread takes
        const bool by4 = (reinterpret_cast<uintptr_t>(s) & 15u) == 0u;
        const int quads = by4 ? seen / 4 : 0;
        for (int i = tid; i < quads; i += THREADS) {
            const float4 v = reinterpret_cast<const float4*>(s)[i];
            f(order(v.x)), f(order(v.y)), f(order(v.z)), f(order(v.w));
        }
        for (int i = quads * 4 + tid; i < seen; i += THREADS) f(order(s[i]));
    };
    clear();
    each([&](uint32_t key) {
        atomicAdd(&bins[key >> 21], key ? 1u : 0u);
    });
    __syncthreads();
    find_bin<BINS>(bins, sums, uint32_t(k), &bin, &rank);
    uint32_t kth = 0u, need = rank;  // of a token with fewer than k available scores, every key above 0 is chosen
    if (need) {
        kth = bin << 21;
        const bool keep = bins[bin] <= uint32_t(NEAR);
        __syncthreads();
        if (tid == 0) count = 0u;
        clear();
        each([&](uint32_t key) {
            if ((key >> 21) != (kth >> 21)) return;
            atomicAdd(&bins[(key >> 10) & 0x7ffu], 1u);
            if (keep) near[atomicAdd(&count, 1u)] = key;
        });
        __syncthreads();
        find_bin<BINS>(bins, sums, need, &bin, &rank);
        kth |= bin << 10;
        need = rank;
        __syncthreads();
        clear();
        const auto last = [&](uint32_t key) {
            if ((key >> 10) == (kth >> 10)) atomicAdd(&bins[key & 0x3ffu], 1u);
        };
        if (keep) {
            for (uint32_t i = tid; i < count; i += THREADS) last(near[i]);
        } else {
            each(last);
        }
        __syncthreads();
        find_bin<BINS / 2>(bins, sums, need, &bin, &rank);
        kth |= bin;
        need = rank;
    }
    uint32_t place = 0u, equals = 0u;  // before this step's positions
    for (int first = 0; first < seen && place < uint32_t(k); first += STEP) {
        const int j = first + 4 * tid;
        uint32_t chosen = 0u, equal = 0u, key[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) key[i] = j + i < seen ? order(s[j + i]) : 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            chosen |= uint32_t(key[i] > kth) << i;
            equal |= uint32_t(key[i] == kth) << i;
        }
        __syncthreads();
        const uint32_t ne = uint32_t(__popc(equal)), to = sum_to_lane(ne, lane);
        if (lane == 31) equal_of[warp] = to;
        __syncthreads();
        uint32_t e = equals + to - ne;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            e += w < warp ? equal_of[w] : 0u;
            equals += equal_of[w];
        }
        for (uint32_t b = equal; b && e < need; b &= b - 1u, ++e) chosen |= b & (0u - b);
        const uint32_t nc = uint32_t(__popc(chosen)), upto = sum_to_lane(nc, lane);
        if (lane == 31) chosen_of[warp] = upto;
        __syncthreads();
        uint32_t at = place + upto - nc;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            at += w < warp ? chosen_of[w] : 0u;
            place += chosen_of[w];
        }
        for (; chosen; chosen &= chosen - 1u, ++at) out[at] = j + __ffs(int(chosen)) - 1;
    }
    for (long long i = (long long)place + tid; i < k; i += THREADS) out[i] = -1;
}

// The key of position j of a token. In every kernel below, a token that sees at most `few` positions takes them all,
// whatever is in its scores; -1 where the scores of every token count.
//
// These kernels are over in a few microseconds, most of which is waiting for memory. So the scores are asked for together
// with the token's limit and its row, and not after them: up to n they can be read, whether the token sees them or not.
__device__ __forceinline__ void load_scores(float (&v)[PER_THREAD], const float* s, int first, int apart, int n) {
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) v[i] = first + i * apart < n ? s[first + i * apart] : 0.f;
}
__device__ __forceinline__ uint32_t key_of(float v, int j, int seen, int few) {
    return j >= seen ? 0u : seen <= few ? ~0u : order(v);
}

// Block (c, t) counts chunk c of token t into the token's bins, by the round's digit of the keys that agree with
// the digits already found.
template <int ROUND>
__global__ void __launch_bounds__(THREADS) k_count_digit(const float* __restrict__ scores, const int* __restrict__ visible, int n,
                                                         int few, Row* __restrict__ rows) {
    const int c = int(blockIdx.x), t = int(blockIdx.y), tid = int(threadIdx.x);
    const int first = c * CHUNK + (tid >> 5) * (CHUNK / WARPS) + (tid & 31), seen = visible[t];  // a warp reads a run of scores
    Row& row = rows[t];
    const uint32_t kth = ROUND == 0 ? 0u : row.kth;
    float v[PER_THREAD];
    load_scores(v, scores + size_t(t) * n, first, 32, n);
    if (c * CHUNK >= seen || (ROUND > 0 && kth == 0u)) return;  // without a kth, every available score is chosen
    __shared__ uint32_t bins[BINS];
    for (int b = tid; b < BINS; b += THREADS) bins[b] = 0u;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        const uint32_t k = key_of(v[i], first + i * 32, seen, few);
        if constexpr (ROUND == 0) {
            if (k) atomicAdd(&bins[k >> 21], 1u);
        } else if constexpr (ROUND == 1) {
            if ((k >> 21) == (kth >> 21)) atomicAdd(&bins[(k >> 10) & 0x7ffu], 1u);
        } else {
            if ((k >> 10) == (kth >> 10)) atomicAdd(&bins[k & 0x3ffu], 1u);
        }
    }
    __syncthreads();
    for (int b = tid; b < BINS; b += THREADS) {
        const uint32_t count = bins[b];
        if (count) atomicAdd(&row.bins[b], count);
    }
}

// Block t finds the bin of token t, from the highest down, that holds the wanted key, and clears the bins.
template <int ROUND>
__global__ void __launch_bounds__(THREADS) k_find_digit(Row* __restrict__ rows, int k) {
    const int tid = int(threadIdx.x);
    Row& row = rows[blockIdx.x];
    if (ROUND > 0 && row.kth == 0u) return;
    __shared__ uint32_t bins[BINS], sums[WARPS], bin, rank;
    uint32_t count[BINS / THREADS];
#pragma unroll
    for (int i = 0; i < BINS / THREADS; ++i) count[i] = row.bins[i * THREADS + tid];
#pragma unroll
    for (int i = 0; i < BINS / THREADS; ++i) {
        bins[i * THREADS + tid] = count[i];
        row.bins[i * THREADS + tid] = 0u;
    }
    __syncthreads();
    find_bin<ROUND == 2 ? BINS / 2 : BINS>(bins, sums, ROUND == 0 ? uint32_t(k) : row.need, &bin, &rank);
    if (tid == 0) {
        row.kth = ROUND == 0 ? bin << 21 : row.kth | (ROUND == 1 ? bin << 10 : bin);  // 0 if fewer than k are available
        row.need = rank;
    }
}

// Block (c, t) counts the scores of its chunk above and at the k-th best.
__global__ void __launch_bounds__(THREADS) k_count(const float* __restrict__ scores, const int* __restrict__ visible, int n,
                                                   int few, Row* __restrict__ rows) {
    const int c = int(blockIdx.x), t = int(blockIdx.y), tid = int(threadIdx.x);
    const int first = c * CHUNK + (tid >> 5) * (CHUNK / WARPS) + (tid & 31), seen = visible[t];  // a warp reads a run of scores
    Row& row = rows[t];
    const uint32_t kth = row.kth;
    float v[PER_THREAD];
    load_scores(v, scores + size_t(t) * n, first, 32, n);
    __shared__ uint32_t all_larger, all_equal;
    if (tid == 0) all_larger = all_equal = 0u;
    __syncthreads();
    uint32_t larger = 0u, equal = 0u;
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        const uint32_t k = key_of(v[i], first + i * 32, seen, few);
        larger += uint32_t(k > kth);
        equal += uint32_t(k == kth);  // if kth is 0 this means nothing, and no equal is wanted
    }
    if (larger) atomicAdd(&all_larger, larger);
    if (equal) atomicAdd(&all_equal, equal);
    __syncthreads();
    if (tid == 0) {
        row.larger[c] = all_larger;
        row.equal[c] = all_equal;
    }
}

// Block t turns the counts of token t's chunks into the place each starts at, and writes the -1s after the last.
__global__ void __launch_bounds__(THREADS) k_places(Row* __restrict__ rows, int chunks, int k, int* __restrict__ idx) {
    const int t = int(blockIdx.x), tid = int(threadIdx.x);
    Row& row = rows[t];
    __shared__ uint32_t larger[MOST_CHUNKS], equal[MOST_CHUNKS], total;
    for (int c = tid; c < chunks; c += THREADS) {
        larger[c] = row.larger[c];
        equal[c] = row.equal[c];
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t need = row.need;
        uint32_t place = 0u, equals = 0u;
        for (int c = 0; c < chunks; ++c) {
            const uint32_t g = larger[c], e = equal[c];
            larger[c] = place;
            equal[c] = equals;
            place += g + (equals < need ? min(e, need - equals) : 0u);
            equals += e;
        }
        total = place;
    }
    __syncthreads();
    for (int c = tid; c < chunks; c += THREADS) {
        row.larger[c] = larger[c];
        row.equal[c] = equal[c];
    }
    for (long long i = (long long)total + tid; i < k; i += THREADS) idx[size_t(t) * k + i] = -1;
}

// Block (c, t) writes the chosen positions of its chunk.
__global__ void __launch_bounds__(THREADS) k_write(const float* __restrict__ scores, const int* __restrict__ visible, int n, int k,
                                                   int few, const Row* __restrict__ rows, int* __restrict__ idx) {
    const int c = int(blockIdx.x), t = int(blockIdx.y), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int seen = visible[t], first = c * CHUNK + tid * PER_THREAD;
    const Row& row = rows[t];
    const uint32_t kth = row.kth, need = row.need, larger = row.larger[c], equals_before = row.equal[c];
    float v[PER_THREAD];
    load_scores(v, scores + size_t(t) * n, first, 1, n);
    if (c * CHUNK >= seen) return;
    int* out = idx + size_t(t) * k;
    __shared__ uint32_t equal_of[WARPS], chosen_of[WARPS];
    uint32_t chosen = 0u, equal = 0u;
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        const uint32_t key = key_of(v[i], first + i, seen, few);
        chosen |= uint32_t(key > kth) << i;
        equal |= uint32_t(key == kth) << i;
    }
    const uint32_t equals = uint32_t(__popc(equal)), equals_to = sum_to_lane(equals, lane);
    if (lane == 31) equal_of[warp] = equals_to;
    __syncthreads();
    uint32_t e = equals_before + equals_to - equals;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) e += w < warp ? equal_of[w] : 0u;
    for (uint32_t q = equal; q && e < need; q &= q - 1u, ++e) chosen |= q & (0u - q);
    const uint32_t count = uint32_t(__popc(chosen)), count_to = sum_to_lane(count, lane);
    if (lane == 31) chosen_of[warp] = count_to;
    __syncthreads();
    uint32_t place = larger + count_to - count;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) place += w < warp ? chosen_of[w] : 0u;
    for (; chosen; chosen &= chosen - 1u, ++place) out[place] = first + __ffs(int(chosen)) - 1;
}

// ---- launching -------------------------------------------------------------------------------------------------------

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <int T, int K, int DIM>
void launch_score(const Queries& q, const float* keys, const int* visible, int m, int n, int heads, int dim, float scale, int skip,
                  float* scores, cudaStream_t stream) {
    const size_t shared = score_shared(T * WARP_TOKENS, K * WARP_KEYS, (dim + 15) / 16 * 16);
    check(cudaFuncSetAttribute(k_score<T, K, DIM>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)));
    const dim3 grid((n - 1) / (K * WARP_KEYS) + 1, (m - 1) / (T * WARP_TOKENS) + 1);
    k_score<T, K, DIM><<<grid, T * K * 32, shared, stream>>>(q, keys, visible, m, n, heads, dim, scale, skip, scores);
    check(cudaGetLastError());
}

size_t score_words(int m, int heads, int dim) { return size_t(m) * heads * ((dim + 15) / 16 * 16 + 1); }

void score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads, int dim, float scale, int skip,
           uint32_t* scratch, float* scores, cudaStream_t stream) {
    const int rows = m * heads;
    const Queries made = {reinterpret_cast<uint16_t*>(scratch), reinterpret_cast<float*>(scratch) + size_t(rows) * ((dim + 15) / 16 * 16)};
    k_prepare<<<(rows - 1) / (4 * PREPARE_ROWS) + 1, 128, 0, stream>>>(q, w, rows, dim, made);
    check(cudaGetLastError());
    // The matrices of longer keys would not all fit into shared memory.
    const bool few = m <= WARP_TOKENS;
    const bool square = heads > 16;  // 32 tokens by 128 keys reads less for each product, 64 by 64 starts sooner
    const auto launch = dim == 128  ? (few ? launch_score<1, 2, 128> : square ? launch_score<2, 2, 128> : launch_score<4, 1, 128>)
                        : dim < 128 ? (few ? launch_score<1, 2, 0> : square ? launch_score<2, 2, 0> : launch_score<4, 1, 0>)
                                    : (few ? launch_score<1, 1, 0> : launch_score<2, 1, 0>);
    launch(made, keys, visible, m, n, heads, dim, scale, skip, scores, stream);
}

// Up to this many tokens leave part of a large card idle with one block each; tuned on a card of 188 processors.
constexpr int FEW_TOKENS = 128, LONG = 12288;
bool in_many_blocks(int m, int n) { return m <= FEW_TOKENS && n > LONG && n <= MOST_CHUNKS * CHUNK; }

void select(const float* scores, const int* visible, int m, int n, int k, bool all_if_few, uint32_t* scratch, int* idx,
            cudaStream_t stream) {
    if (!in_many_blocks(m, n)) {
        k_one_block<<<m, THREADS, 0, stream>>>(scores, visible, n, k, all_if_few, idx);
        return check(cudaGetLastError());
    }
    const int chunks = (n - 1) / CHUNK + 1, few = all_if_few ? k : -1;
    Row* rows = reinterpret_cast<Row*>(scratch);
    const dim3 all(chunks, m);
    check(cudaMemsetAsync(rows, 0, size_t(m) * sizeof(Row), stream));
    k_count_digit<0><<<all, THREADS, 0, stream>>>(scores, visible, n, few, rows);
    k_find_digit<0><<<m, THREADS, 0, stream>>>(rows, k);  // leaves the bins at zero for the next round
    k_count_digit<1><<<all, THREADS, 0, stream>>>(scores, visible, n, few, rows);
    k_find_digit<1><<<m, THREADS, 0, stream>>>(rows, k);
    k_count_digit<2><<<all, THREADS, 0, stream>>>(scores, visible, n, few, rows);
    k_find_digit<2><<<m, THREADS, 0, stream>>>(rows, k);
    k_count<<<all, THREADS, 0, stream>>>(scores, visible, n, few, rows);
    k_places<<<m, THREADS, 0, stream>>>(rows, chunks, k, idx);
    k_write<<<all, THREADS, 0, stream>>>(scores, visible, n, k, few, rows, idx);
    check(cudaGetLastError());
}

template <class F>
int guard(F&& f) {
    try {
        int device = 0, major = 0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        if (major < 8) throw std::runtime_error("compute capability 8.0 is needed");
        f();
        return 0;
    } catch (const std::exception& e) {
        cudaGetLastError();  // not left for the next call
        g_err = e.what();
        return 1;
    }
}

void check_shape(int m, int n, int heads, int dim) {
    if (m < 1 || m > 65535 || n < 1) throw std::runtime_error("1 to 65,535 tokens and at least one position");
    if (heads < 1 || heads > 64) throw std::runtime_error("1 to 64 heads");
    if (dim < 16 || dim > 256 || dim % 4) throw std::runtime_error("dim must be a multiple of 4 from 16 to 256");
}

}  // namespace

extern "C" {

const char* dsa_index_error() { return g_err.c_str(); }

size_t dsa_index_scratch_words(int m, int n, int heads, int dim) {
    return std::max(score_words(m, heads, dim), in_many_blocks(m, n) ? size_t(m) * (sizeof(Row) / sizeof(uint32_t)) : 0);
}

int dsa_index_score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads, int dim, float scale,
                    uint32_t* scratch, float* scores, cudaStream_t stream) {
    return guard([&] {
        check_shape(m, n, heads, dim);
        score(q, w, keys, visible, m, n, heads, dim, scale, EVERY, scratch, scores, stream);
    });
}

int dsa_index_select(const float* scores, const int* visible, int m, int n, int k, uint32_t* scratch, int* idx, cudaStream_t stream) {
    return guard([&] {
        check_shape(m, n, 1, 16);
        if (k < 1) throw std::runtime_error("k must be at least 1");
        select(scores, visible, m, n, k, false, scratch, idx, stream);
    });
}

int dsa_index(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads, int dim, int k, float scale,
              float* scores, uint32_t* scratch, int* idx, cudaStream_t stream) {
    return guard([&] {
        check_shape(m, n, heads, dim);
        if (k < 1) throw std::runtime_error("k must be at least 1");
        if (n > k) score(q, w, keys, visible, m, n, heads, dim, scale, k, scratch, scores, stream);
        select(scores, visible, m, n, k, true, scratch, idx, stream);
    });
}
}
