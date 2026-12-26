// The Gated DeltaNet recurrence on CUDA, from Strata: the serial kernel that keeps all value heads of a key
// head together, and the recurrence in chunks of 32 tokens on the tensor cores.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67: engine/src/prefill/gdn_tc.cuh (gdn_tc_prep_kernel
// and gdn_tc_scan_8c_kernel) and gdn_rec_kh_kernel of engine/src/prefill/kernels.cu. Changed for llm-building-blocks;
// impl.json has the list. Formulas and shapes: ../../SPEC.md; interface: gated_deltanet.h.
//
// chunked. With D(t, i) = exp(g[i + 1] + .. + g[t]) and D(t) = exp(g[0] + .. + g[t]), a chunk that starts from S is
//
//   A(t, i) = beta[t] D(t, i) k[t] . k[i]   i < t        T = (I + A)^-1
//   P(t, i) = D(t, i) q[t] . k[i]           i <= t
//   U = T (beta (V - D(t) K S)),   Y = D(t) Q S + P U,   S = D(31) S + K^T (D(31, i) U)
//
// `prepare` computes T and P of all chunks at once, a block for each chunk and key head: they do not depend on the
// state. `scan` then walks the chunks, a block for some of the value columns of a head and a warp for 8 of them, with that part of the
// state in registers and everything else read ahead with cp.async.
//
// A float32 operand x of the tensor cores is a pair of float16: hi = f16(x) and lo = f16(x - hi); a product is
// hi hi + hi lo + lo hi. For lo not to be lost the largest entry should be near the top of float16's range, so
// everything carries a power of two: q and k one for each row, the state, the right hand sides and U one for
// each warp and chunk, T one for each chunk.
#include "gated_deltanet.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

constexpr int D = 128;  // keys and values of a head
constexpr int C = 32;   // tokens of a chunk
constexpr int MOST = 2048 / C;  // chunks prepared at a time: the scratch holds this many

// The value head that is number j of those that read key head `key`.
__device__ __forceinline__ int value_head(const GatedDeltaNetArgs& a, int key, int j) {
    return a.periodic ? key + j * a.nk : key * (a.nv / a.nk) + j;
}
__device__ __forceinline__ int key_head(const GatedDeltaNetArgs& a, int head) {
    return a.periodic ? head % a.nk : head / (a.nv / a.nk);
}

// exp(g). Near 0 it is a series whose last step is the only rounding that counts: expf's errors lean to one side there, and
// over many tokens that forget next to nothing they add up.
__device__ __forceinline__ float decay_of(float g) {
    const float near0 = fmaf(fmaf(fmaf(1.f / 6.f, g, 0.5f), g, 1.f), g, 1.f), any = expf(g);
    return g > -0.015625f ? near0 : any;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float pow2(int e) { return __int_as_float((e + 127) << 23); }

__device__ __forceinline__ void copy4(float* to, const float* from) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned)__cvta_generic_to_shared(to)), "l"(from));
#endif
}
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
    asm volatile("cp.async.wait_group %0;\n" ::"n"(LEFT));
#endif
}

// ---- token by token -------------------------------------------------------------------------------------------------

constexpr int COLS = 32, WARPS = 4, ROWS = D / WARPS;  // of a block: value columns, warps, and keys of a warp
constexpr int AHEAD = 8;                               // tokens read ahead at a time

// Grid (key heads * groups * 4), 128 threads: G value heads that read one key head, 32 of their columns.
template <int G, bool NORM>
__global__ void __launch_bounds__(COLS* WARPS) k_serial(GatedDeltaNetArgs a) {
    constexpr int THREADS = COLS * WARPS, QUADS = D / 4, VQUADS = COLS / 4;  // pieces of 16 bytes in a row
    __shared__ __align__(16) float sq[2][AHEAD][D], sk[2][AHEAD][D], sv[2][AHEAD][G][COLS];
    __shared__ float sg[2][AHEAD][G], sb[2][AHEAD][G], read_part[G][WARPS][COLS], out_part[G][WARPS][COLS], size[2][AHEAD];
    constexpr float ROOT = 0.0883883476f;  // 1 / sqrt(D)
    const int groups = a.nv / a.nk / G, part_of = blockIdx.x % (D / COLS), rest = blockIdx.x / (D / COLS);
    const int key = rest / groups, first = rest % groups * G;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tid = threadIdx.x, col = part_of * COLS + lane;
    int head[G];
    float s[G][ROWS];
#pragma unroll
    for (int j = 0; j < G; ++j) {
        head[j] = value_head(a, key, first + j);
        const float* from = a.state + (size_t(head[j]) * D + warp * ROWS) * D + col;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) s[j][r] = from[r * D];
    }
    const int blocks = (a.m + AHEAD - 1) / AHEAD;
    const auto stage = [&](int n) {
        const int b = n & 1, t0 = n * AHEAD;
        for (int p = tid; p < AHEAD * 2 * QUADS; p += THREADS) {
            const int i = p / (2 * QUADS), w = p % (2 * QUADS), is_k = w / QUADS, c = w % QUADS * 4;
            if (t0 + i < a.m) copy16(is_k ? &sk[b][i][c] : &sq[b][i][c], (is_k ? a.k : a.q) + (size_t(t0 + i) * a.nk + key) * D + c);
        }
        for (int p = tid; p < AHEAD * G * VQUADS; p += THREADS) {
            const int i = p / (G * VQUADS), w = p % (G * VQUADS), j = w / VQUADS, c = w % VQUADS * 4;
            if (t0 + i < a.m)
                copy16(&sv[b][i][j][c], a.v + (size_t(t0 + i) * a.nv + value_head(a, key, first + j)) * D + part_of * COLS + c);
        }
        for (int p = tid; p < 2 * AHEAD * G; p += THREADS) {
            const int is_b = p / (AHEAD * G), w = p % (AHEAD * G), i = w / G, j = w % G;
            if (t0 + i < a.m)
                copy4(is_b ? &sb[b][i][j] : &sg[b][i][j], (is_b ? a.beta : a.g) + size_t(t0 + i) * a.nv + value_head(a, key, first + j));
        }
    };
    if (blocks > 0) stage(0);
    copy_commit();
    for (int n = 0; n < blocks; ++n) {
        if (n + 1 < blocks) stage(n + 1);  // into the buffer that every thread has finished with
        copy_commit();
        copy_wait<1>();
        __syncthreads();
        const int b = n & 1, count = min(a.m - n * AHEAD, AHEAD);
        if constexpr (NORM) {
            for (int p = warp; p < 2 * count; p += WARPS) {
                const float4 x = reinterpret_cast<const float4*>(p & 1 ? sk[b][p >> 1] : sq[b][p >> 1])[lane];
                const float f = 1.f / sqrtf(warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) + a.eps);
                if (lane == 0) size[p & 1][p >> 1] = f;
            }
            __syncthreads();
        }
        for (int i = 0; i < count; ++i) {
            const float fq = NORM ? size[0][i] : 1.f, fk = NORM ? size[1][i] : 1.f;
            float k[ROWS], g[G], read[G], delta[G], out[G];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) k[r] = sk[b][i][warp * ROWS + r];
#pragma unroll
            for (int j = 0; j < G; ++j) g[j] = decay_of(sg[b][i][j]), read[j] = out[j] = 0.f;
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int j = 0; j < G; ++j) read[j] = fmaf(s[j][r], k[r], read[j]);
#pragma unroll
            for (int j = 0; j < G; ++j) read_part[j][warp][lane] = read[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < G; ++j)
            {
                const float sum = read_part[j][0][lane] + read_part[j][1][lane] + read_part[j][2][lane] + read_part[j][3][lane];
                delta[j] = (sv[b][i][j][lane] - (NORM ? g[j] * fk : g[j]) * sum) * (NORM ? sb[b][i][j] * fk : sb[b][i][j]);
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float q = sq[b][i][warp * ROWS + r];
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    s[j][r] = fmaf(g[j], s[j][r], k[r] * delta[j]);
                    out[j] = fmaf(s[j][r], q, out[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < G; ++j) out_part[j][warp][lane] = out[j];
            __syncthreads();
            if (warp < G)
                a.y[(size_t(n * AHEAD + i) * a.nv + value_head(a, key, first + warp)) * D + col] =
                    (out_part[warp][0][lane] + out_part[warp][1][lane] + out_part[warp][2][lane] + out_part[warp][3][lane]) *
                    (NORM ? fq * ROOT : ROOT);
        }
    }
#pragma unroll
    for (int j = 0; j < G; ++j) {
        float* to = a.state + (size_t(head[j]) * D + warp * ROWS) * D + col;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) to[r * D] = s[j][r];
    }
}

// ---- 32 tokens at a time --------------------------------------------------------------------------------------------

constexpr int LD = D + 8;  // values of a row of a [token][key] matrix in shared memory: the padding keeps loads free of conflicts
constexpr int LC = C + 8;  // of a [token][token] matrix
constexpr int LA = C + 4;  // of one in float32
constexpr int UNIT = 13;   // q, k and P carry 2^13: their entries are below 2 and below 4

struct Token {
    float beta, decay, rest;  // decay = D(t), rest = D(31, t)
    uint32_t sizes;           // the powers of two taken out of k[t] (low byte) and q[t], as float32 exponents
};
__device__ __forceinline__ float k_size(uint32_t sizes) { return __int_as_float((sizes & 255) << 23); }
__device__ __forceinline__ float q_size(uint32_t sizes) { return __int_as_float((sizes >> 8) << 23); }

// What `prepare` leaves for `scan`, for up to MOST chunks. Pairs of matrices are hi and lo.
struct Scratch {
    uint16_t* t;       // [chunk][value head][2][C][C]  size of k[t] times T(t, i), times 2^e
    uint16_t* p;       // [chunk][value head][2][C][C]  P / (size of q[t]) / (size of k[i]), times 2^UNIT
    uint16_t* kq;      // [chunk][key head][4][C][D]    k and q over their sizes, times 2^UNIT
    Token* token;      // [chunk][value head][C]
    float* t_inverse;  // [chunk][value head]           2^-e
};

__device__ __forceinline__ void load8x8(uint32_t (&r)[4], const uint16_t* p) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
#endif
}
__device__ __forceinline__ void load8x8_transposed(uint32_t (&r)[4], const uint16_t* p) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
#endif
}
__device__ __forceinline__ uint32_t transposed(uint32_t x) {
    uint32_t y = 0;
#if __CUDA_ARCH__ >= 800
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
#endif
    return y;
}
// A thread (lane = 4 g + n) holds of the 16 x 8 result c the rows g and g + 8, columns 2 n and 2 n + 1.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float warp_max(float v) {  // of numbers that are not negative: their bits are in the same order
#if __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
    return v;
#endif
}
// The exponent that brings the largest entry into [2^14, 2^15), or 0 for a matrix of zeros.
__device__ __forceinline__ int exponent_for(float largest) {
    if (largest == 0.f) return 0;
    return min(max(14 - ((__float_as_int(largest) >> 23) - 127), -100), 100);
}

__device__ __forceinline__ void split(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    union {
        __half2 h;
        uint32_t u;
    } v;
    v.h = __floats2half2_rn(x0, x1);
    hi = v.u;
    const float2 r = __half22float2(v.h);
    v.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = v.u;
}
__device__ __forceinline__ void store4(uint16_t* hi, uint16_t* lo, float4 x, float f) {
    uint2 h, l;
    split(x.x * f, x.y * f, h.x, l.x);
    split(x.z * f, x.w * f, h.y, l.y);
    *reinterpret_cast<uint2*>(hi) = h;
    *reinterpret_cast<uint2*>(lo) = l;
}

struct alignas(16) PrepareShared {
    union {
        uint16_t kq[4][C][LD];  // k hi, k lo, q hi, q lo
        float a[4][C][LA];      // written when the products are done
    };
    float gram[2][C][LA];  // k[t] . k[i], q[t] . k[i], over the rows' sizes
    float size[2][C];      // of k and q
};

// Grid (chunks, key heads * groups), 256 threads: the matrices of one chunk for G value heads that read one key head.
template <int G>
__global__ void __launch_bounds__(256) k_prepare(GatedDeltaNetArgs a, Scratch out, int t0) {
    extern __shared__ __align__(16) unsigned char raw[];
    PrepareShared& s = *reinterpret_cast<PrepareShared*>(raw);
    const int chunk = blockIdx.x, groups = a.nv / a.nk / G, key = blockIdx.y / groups, group = blockIdx.y % groups;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t1 = t0 + chunk * C, count = min(C, a.m - t1);
    // At the end warp j works on T and warp G + j on P of value head j, lane i on token i. Tokens past the end
    // have beta 0 and decay 1, and change nothing.
    const int j = warp % G, head = value_head(a, key, group * G + j), i = lane;
    const bool mine = warp < 2 * G && i < count;
    const float beta = mine ? a.beta[size_t(t1 + i) * a.nv + head] : 0.f;
    const float g = mine ? a.g[size_t(t1 + i) * a.nv + head] : 0.f;
    {
        float4 x[8];  // rows warp + 8 n of k and of q
        float ss[8];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int t = warp + 8 * (n & 3);
            x[n] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < count) x[n] = reinterpret_cast<const float4*>((n < 4 ? a.k : a.q) + (size_t(t1 + t) * a.nk + key) * D)[lane];
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) ss[n] = x[n].x * x[n].x + x[n].y * x[n].y + x[n].z * x[n].z + x[n].w * x[n].w;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int n = 0; n < 8; ++n) ss[n] += __shfl_xor_sync(0xffffffffu, ss[n], o);
        uint16_t* image = out.kq + (size_t(chunk) * a.nk + key) * 4 * C * D;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int t = warp + 8 * (n & 3), of = n < 4 ? 0 : 2;
            // with the norm |x| <= 1 and the size is 1; without, |x| / size is in [1, 2)
            float size = 1.f;
            const int e = __float_as_int(ss[n]) >> 23;
            if (!a.l2norm && e) size = __int_as_float((((e - 127) >> 1) + 127) << 23);
            const float f = (a.l2norm ? 1.f / sqrtf(ss[n] + a.eps) : 1.f / size) * float(1 << UNIT);
            store4(&s.kq[of][t][4 * lane], &s.kq[of + 1][t][4 * lane], x[n], f);
            if (group == 0) store4(image + (of * C + t) * D + 4 * lane, image + ((of + 1) * C + t) * D + 4 * lane, x[n], f);
            if (lane == 0) s.size[of >> 1][t] = size;
        }
    }
    __syncthreads();
    {  // the products: rows 16 mt .., columns 16 np .. of one of the two
        const int of = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const int row = (lane & 7) + 8 * ((lane >> 3) & 1), right = 8 * (lane >> 4);
        const int brow = (lane & 7) + 8 * (lane >> 4), bright = 8 * ((lane >> 3) & 1);
        float c[2][4] = {}, low[2][4] = {};
#pragma unroll
        for (int k = 0; k < D; k += 16) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            load8x8(ah, &s.kq[2 * of][16 * mt + row][right + k]);
            load8x8(al, &s.kq[2 * of + 1][16 * mt + row][right + k]);
            load8x8(bh, &s.kq[0][16 * np + brow][bright + k]);
            load8x8(bl, &s.kq[1][16 * np + brow][bright + k]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                mma(low[h], al, bh[2 * h], bh[2 * h + 1]);
                mma(low[h], ah, bl[2 * h], bl[2 * h + 1]);
                mma(c[h], ah, bh[2 * h], bh[2 * h + 1]);
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = 16 * mt + (lane >> 2) + 8 * (e >> 1), n = 16 * np + 8 * h + 2 * (lane & 3) + (e & 1);
                s.gram[of][t][n] = n <= t ? (c[h][e] + low[h][e]) * (1.f / float(1 << 2 * UNIT)) : 0.f;
            }
    }
    __syncthreads();
    if (warp >= 2 * G) return;  // no barrier for all threads follows
    // D(t, i) for all t, D(i) and D(31, i), multiplied up: as differences of running sums of g they would lose the
    // small ones that follow a large one
    float between[C], decay = 1.f, x = 1.f;
    {
        const float d = decay_of(g);
#pragma unroll
        for (int t = 0; t < C; ++t) {
            const float dt = __shfl_sync(0xffffffffu, d, t);
            if (t <= i) decay *= dt;
            if (t > i) x *= dt;
            between[t] = x;
        }
    }
    const size_t at = size_t(chunk) * a.nv + head;
    if (warp >= G) {
        uint16_t *hi = out.p + at * 2 * C * C, *lo = hi + C * C;
#pragma unroll
        for (int t = 0; t < C; ++t) {
            const float v = i <= t ? between[t] * s.gram[1][t][i] * float(1 << UNIT) : 0.f;
            const __half h = __float2half_rn(v);
            hi[t * C + i] = __half_as_ushort(h);
            lo[t * C + i] = __half_as_ushort(__float2half_rn(v - __half2float(h)));
        }
        const uint32_t sizes = (__float_as_uint(s.size[0][i]) >> 23) | (__float_as_uint(s.size[1][i]) >> 23) << 8;
        *reinterpret_cast<float4*>(&out.token[at * C + i]) = make_float4(beta, decay, x, __uint_as_float(sizes));
        return;
    }
    const float size = s.size[0][i];
#pragma unroll
    for (int t = 0; t < C; ++t) {
        const float bt = __shfl_sync(0xffffffffu, beta, t);
        s.a[j][t][i] = i < t ? bt * between[t] * (size * s.size[0][t]) * s.gram[0][t][i] : 0.f;
    }
    __syncwarp();
    // T by forward substitution, lane i column i
    float col[C], largest = 0.f;
#pragma unroll
    for (int t = 0; t < C; ++t) {
        float v = 0.f;
#pragma unroll
        for (int n = 0; n < t; ++n) v = fmaf(-s.a[j][t][n], col[n], v);
        col[t] = i < t ? v : (i == t ? 1.f : 0.f);
    }
#pragma unroll
    for (int t = 0; t < C; ++t) {
        col[t] *= s.size[0][t];
        largest = fmaxf(largest, fabsf(col[t]));
    }
    const int e = exponent_for(warp_max(largest));
    const float f = pow2(e);
    uint16_t *hi = out.t + at * 2 * C * C, *lo = hi + C * C;
#pragma unroll
    for (int t = 0; t < C; ++t) {
        const __half h = __float2half_rn(col[t] * f);
        hi[t * C + i] = __half_as_ushort(h);
        lo[t * C + i] = __half_as_ushort(__float2half_rn(col[t] * f - __half2float(h)));
    }
    if (i == 0) out.t_inverse[at] = pow2(-e);
}

// Two buffers for what is read in every part of a chunk, one for what is done with before the state's update.
template <int COLUMNS>
struct alignas(16) ScanShared {
    uint16_t kq[4][2][C][LD];  // k hi, k lo, q hi, q lo
    float v[C][COLUMNS + 8];
    uint16_t t[2][C][LC], p[2][C][LC];  // hi, lo
    Token token[2][C];
    float t_inverse[2];
};

__device__ __forceinline__ Token load(const Token* p) {  // that the compiler does not keep over the phases of a chunk
    float4 v = {};
#if __CUDA_ARCH__ >= 800
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
#endif
    return {v.x, v.y, v.z, __float_as_uint(v.w)};
}

// 16 of the inner values of a product, as the thread's part of its right factor, 8 columns.
struct Right {
    uint32_t h0, h1, l0, l1;
    __device__ __forceinline__ Right(const float (&x)[4], float f) {
        split(x[0] * f, x[1] * f, h0, l0);
        split(x[2] * f, x[3] * f, h1, l1);
        h0 = transposed(h0), h1 = transposed(h1), l0 = transposed(l0), l1 = transposed(l1);
    }
};
__device__ __forceinline__ void mma_pair(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], const Right& b) {
    mma(c, ah, b.l0, b.l1);
    mma(c, al, b.h0, b.h1);
    mma(c, ah, b.h0, b.h1);
}
// y = M x for T or P, [32 x 32] with zeros above the diagonal
__device__ __forceinline__ void triangular(float (&y)[2][4], const uint16_t (&m)[2][C][LC], const float (&x)[2][4], float f) {
    const int lane = threadIdx.x & 31, row = 8 * ((lane >> 3) & 1) + (lane & 7), right = 8 * (lane >> 4);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const Right b(x[n], f);
#pragma unroll
        for (int mt = n; mt < 2; ++mt) {
            uint32_t ah[4], al[4];
            load8x8(ah, &m[0][16 * mt + row][16 * n + right]);
            load8x8(al, &m[1][16 * mt + row][16 * n + right]);
            mma_pair(y[mt], ah, al, b);
        }
    }
}

// Grid (value heads * PARTS), a warp for each 8 of the block's 128 / PARTS value columns.
template <int PARTS>
__global__ void __launch_bounds__(D / PARTS / 8 * 32, 1) k_scan(GatedDeltaNetArgs a, Scratch in, int t0, int chunks) {
    constexpr int COLUMNS = D / PARTS, THREADS = COLUMNS / 8 * 32;
    extern __shared__ __align__(16) unsigned char raw[];
    ScanShared<COLUMNS>& s = *reinterpret_cast<ScanShared<COLUMNS>*>(raw);
    const int head = blockIdx.x / PARTS, key = key_head(a, head), first = blockIdx.x % PARTS * COLUMNS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, n2 = 2 * (lane & 3), col = 8 * warp + n2;
    // Reads chunk c: k, q and the tokens' numbers into buffer c & 1, then v, T and P into the only one.
    const auto stage_keys = [&](int c) {
        const int b = c & 1;
        const uint16_t* from = in.kq + (size_t(c) * a.nk + key) * 4 * C * D + tid % (D / 8) * 8;
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int r = tid / (D / 8); r < C; r += THREADS / (D / 8))
                copy16(&s.kq[im][b][r][tid % (D / 8) * 8], from + (size_t(im) * C + r) * D);
        const size_t at = size_t(c) * a.nv + head;
        if (tid < C) copy16(&s.token[b][tid], in.token + at * C + tid);
        if (tid == 0) copy4(&s.t_inverse[b], in.t_inverse + at);
    };
    const auto stage_rest = [&](int c) {
        const int t1 = t0 + c * C;
#pragma unroll
        for (int p = tid; p < C * COLUMNS / 4; p += THREADS) {
            const int t = p / (COLUMNS / 4), x = p % (COLUMNS / 4) * 4;
            if (t1 + t < a.m)
                copy16(&s.v[t][x], a.v + (size_t(t1 + t) * a.nv + head) * D + first + x);
            else
                *reinterpret_cast<float4*>(&s.v[t][x]) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const size_t at = (size_t(c) * a.nv + head) * 2 * C * C;
#pragma unroll
        for (int p = tid; p < 2 * C * C / 8; p += THREADS) {
            const int im = p / (C * C / 8), t = p % (C * C / 8) / (C / 8), i = p % (C / 8) * 8;
            copy16(&s.t[im][t][i], in.t + at + (im * C + t) * C + i);
            copy16(&s.p[im][t][i], in.p + at + (im * C + t) * C + i);
        }
    };
    float* state = a.state + (size_t(head) * D + g) * D + first + col;
    float st[D / 16][4];  // keys 16 r + g and 16 r + g + 8, two columns
#pragma unroll
    for (int r = 0; r < D / 16; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) st[r][e] = state[(16 * r + 8 * (e >> 1)) * D + (e & 1)];
    const auto largest = [](const auto& x) {
        float m[4] = {};
#pragma unroll
        for (int r = 0; r < int(sizeof(x) / sizeof(x[0])); ++r)
#pragma unroll
            for (int e = 0; e < 4; ++e) m[e] = fmaxf(m[e], fabsf(x[r][e]));
        return exponent_for(warp_max(fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3]))));
    };
    const int row = 8 * ((lane >> 3) & 1) + (lane & 7), right = 8 * (lane >> 4);
    const float q_scale = rsqrtf(float(D));
    stage_keys(0);
    stage_rest(0);
    copy_commit();
    for (int c = 0; c < chunks; ++c) {
        const int b = c & 1, t1 = t0 + c * C;
        copy_wait<0>();
        __syncthreads();
        if (c + 1 < chunks) {
            stage_keys(c + 1);
            copy_commit();
        }
        // K S and Q S
        const int es = largest(st);
        float x[2][4] = {}, qs[2][4] = {};
#pragma unroll
        for (int r = 0; r < D / 16; ++r) {
            const Right sr(st[r], pow2(es));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t ah[4], al[4];
                load8x8(ah, &s.kq[0][b][16 * mt + row][16 * r + right]);
                load8x8(al, &s.kq[1][b][16 * mt + row][16 * r + right]);
                mma_pair(x[mt], ah, al, sr);
                load8x8(ah, &s.kq[2][b][16 * mt + row][16 * r + right]);
                load8x8(al, &s.kq[3][b][16 * mt + row][16 * r + right]);
                mma_pair(qs[mt], ah, al, sr);
            }
        }
        const float s_inverse = pow2(-es) * (1.f / float(1 << UNIT));
        // beta (V - D(t) K S)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = 16 * mt + g + 8 * h;
                const Token k = load(&s.token[b][t]);
                const float2 v = *reinterpret_cast<const float2*>(&s.v[t][col]);
                const float f = -k.decay * k_size(k.sizes) * s_inverse;
                x[mt][2 * h] = k.beta * fmaf(f, x[mt][2 * h], v.x);
                x[mt][2 * h + 1] = k.beta * fmaf(f, x[mt][2 * h + 1], v.y);
            }
        // U, times the sizes of k
        const int ex = largest(x);
        float u[2][4] = {};
        triangular(u, s.t, x, pow2(ex));
        const float x_inverse = pow2(-ex) * s.t_inverse[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int e = 0; e < 4; ++e) u[mt][e] *= x_inverse;
        // Y = D(t) Q S + P U
        const int eu = largest(u);
        const float u_scale = pow2(eu), u_inverse = pow2(-eu) * (1.f / float(1 << UNIT));
        float y[2][4] = {};
        triangular(y, s.p, u, u_scale);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = 16 * mt + g + 8 * h;
                const Token k = load(&s.token[b][t]);
                const float f = q_scale * q_size(k.sizes), d = k.decay * s_inverse;
                if (t1 + t < a.m)
                    *reinterpret_cast<float2*>(a.y + (size_t(t1 + t) * a.nv + head) * D + first + col) =
                        make_float2(f * fmaf(d, qs[mt][2 * h], u_inverse * y[mt][2 * h]),
                                    f * fmaf(d, qs[mt][2 * h + 1], u_inverse * y[mt][2 * h + 1]));
            }
        __syncthreads();  // v, T and P are done with
        if (c + 1 < chunks) {
            stage_rest(c + 1);
            copy_commit();
        }
        // S = D(31) S + K^T (D(31, i) U)
        const float decay = load(&s.token[b][C - 1]).decay;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float f = load(&s.token[b][16 * mt + g + 8 * h]).rest;
                u[mt][2 * h] *= f;
                u[mt][2 * h + 1] *= f;
            }
        const Right u0(u[0], u_scale), u1(u[1], u_scale);
#pragma unroll
        for (int r = 0; r < D / 16; ++r) {
            float z[4] = {};
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                uint32_t ah[4], al[4];
                load8x8_transposed(ah, &s.kq[0][b][16 * n + 8 * (lane >> 4) + (lane & 7)][16 * r + 8 * ((lane >> 3) & 1)]);
                load8x8_transposed(al, &s.kq[1][b][16 * n + 8 * (lane >> 4) + (lane & 7)][16 * r + 8 * ((lane >> 3) & 1)]);
                mma_pair(z, ah, al, n ? u1 : u0);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) st[r][e] = fmaf(u_inverse, z[e], st[r][e] * decay);
        }
    }
#pragma unroll
    for (int r = 0; r < D / 16; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) state[(16 * r + 8 * (e >> 1)) * D + (e & 1)] = st[r][e];
}

// ---- launching ------------------------------------------------------------------------------------------------------

thread_local std::string g_error;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class... Args>
void launch(void (*kernel)(Args...), dim3 grid, unsigned threads, size_t shared, cudaStream_t stream, Args... args) {
    if (shared) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = threads;
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    check(cudaLaunchKernelEx(&cfg, kernel, args...), "launch");
}

// The value heads of a key head are taken together in groups of up to 4.
int group_size(const GatedDeltaNetArgs& a) {
    const int each = a.nv / a.nk;
    for (int g = 4; g > 1; --g)
        if (each % g == 0) return g;
    return 1;
}

size_t bytes(int m, int nk, int nv) {
    const size_t chunks = std::min((m + C - 1) / C, MOST);
    return chunks * (size_t(nv) * (4 * C * C * 2 + C * sizeof(Token) + 4) + size_t(nk) * 4 * C * D * 2);
}

void serial(const GatedDeltaNetArgs& a, cudaStream_t stream) {
    const int g = group_size(a);
    const auto pick = [g](auto norm) {
        constexpr bool NORM = decltype(norm)::value;
        return g == 4 ? k_serial<4, NORM> : g == 3 ? k_serial<3, NORM> : g == 2 ? k_serial<2, NORM> : k_serial<1, NORM>;
    };
    const auto kernel = a.l2norm ? pick(std::true_type()) : pick(std::false_type());
    launch(kernel, dim3(unsigned(a.nv / g) * (D / COLS)), COLS * WARPS, 0, stream, GatedDeltaNetArgs(a));
}

void chunked(const GatedDeltaNetArgs& a, void* scratch, int device, cudaStream_t stream) {
    if (!scratch || reinterpret_cast<uintptr_t>(scratch) % 16) throw std::runtime_error("scratch memory aligned to 16 bytes is needed");
    int processors = 0;
    check(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device), "processors");
    const size_t most = std::min((a.m + C - 1) / C, MOST), nv = a.nv;
    Scratch s;
    s.t = static_cast<uint16_t*>(scratch);
    s.p = s.t + most * nv * 2 * C * C;
    s.kq = s.p + most * nv * 2 * C * C;
    s.token = reinterpret_cast<Token*>(s.kq + most * a.nk * 4 * C * D);
    s.t_inverse = reinterpret_cast<float*>(s.token + most * nv * C);
    const int g = group_size(a);
    const auto prepare = g == 4 ? k_prepare<4> : g == 3 ? k_prepare<3> : g == 2 ? k_prepare<2> : k_prepare<1>;
    // a block has a processor to itself: the finest division that still runs all blocks at once
    const int parts = 8 * a.nv <= processors ? 8 : 4 * a.nv <= processors ? 4 : 2;
    for (int t0 = 0; t0 < a.m; t0 += MOST * C) {
        const int chunks = std::min((a.m - t0 + C - 1) / C, MOST);
        launch(prepare, dim3(unsigned(chunks), unsigned(a.nv / g)), 256, sizeof(PrepareShared), stream, GatedDeltaNetArgs(a), Scratch(s),
               t0);
        const dim3 grid(unsigned(a.nv * parts));
        if (parts == 8)
            launch(k_scan<8>, grid, 64, sizeof(ScanShared<16>), stream, GatedDeltaNetArgs(a), Scratch(s), t0, chunks);
        else if (parts == 4)
            launch(k_scan<4>, grid, 128, sizeof(ScanShared<32>), stream, GatedDeltaNetArgs(a), Scratch(s), t0, chunks);
        else
            launch(k_scan<2>, grid, 256, sizeof(ScanShared<64>), stream, GatedDeltaNetArgs(a), Scratch(s), t0, chunks);
    }
}

int run(const GatedDeltaNetArgs& a, bool in_chunks, void* scratch, cudaStream_t stream) {
    try {
        if (a.m < 0 || a.nk < 1 || a.nv < a.nk || a.nv % a.nk) throw std::runtime_error("nv must be a multiple of nk");
        if (a.m == 0) return 0;
        int device = 0, major = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability");
        if (major < 8) throw std::runtime_error("compute capability 8.0 is needed");
        if (in_chunks)
            chunked(a, scratch, device, stream);
        else
            serial(a, stream);
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("gated deltanet: ") + e.what();
        return -1;
    }
}

}  // namespace

extern "C" const char* gated_deltanet_error() { return g_error.c_str(); }
extern "C" size_t gated_deltanet_chunked_scratch_bytes(int m, int nk, int nv) { return bytes(m, nk, nv); }
extern "C" size_t gated_deltanet_scratch_bytes(int m, int nk, int nv) {
    return m >= GATED_DELTANET_CHUNKED_FROM ? bytes(m, nk, nv) : 0;
}
extern "C" int gated_deltanet_serial(const GatedDeltaNetArgs* a, cudaStream_t stream) { return run(*a, false, nullptr, stream); }
extern "C" int gated_deltanet_chunked(const GatedDeltaNetArgs* a, void* scratch, cudaStream_t stream) {
    return run(*a, true, scratch, stream);
}
extern "C" int gated_deltanet(const GatedDeltaNetArgs* a, void* scratch, cudaStream_t stream) {
    return run(*a, a->m >= GATED_DELTANET_CHUNKED_FROM, scratch, stream);
}
