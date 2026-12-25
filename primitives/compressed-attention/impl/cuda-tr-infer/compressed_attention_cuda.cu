// SPDX-License-Identifier: MIT
// Attention over a window and compressed blocks on CUDA. Formulas and shapes: ../../SPEC.md; interface:
// compressed_attention_cuda.h.
//
// One cache row serves all heads and is key and value at once. So a block takes the rows of one token to many heads: 16 rows
// at a time go through shared memory (or L1), and every thread keeps its columns of the output in registers from the first
// row to the last. When the tokens are too few to fill the GPU, a token's rows are cut into parts, a block each, and
// `combine` puts the parts together.
#include "compressed_attention_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of the kernel, waits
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

thread_local std::string g_err;

constexpr int MAX_DIM = 512;
constexpr int PART = MAX_DIM + 4;     // floats a head keeps of a part: maximum, sum, two unused, the unnormalized output
constexpr int MAX_PARTS = 96;
constexpr int COMBINE_COLUMNS = 128;  // of a block of `combine`
constexpr int MAX_POOL_DIM = 1024;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float half4_max(float v) {  // over each half of a warp
#pragma unroll
    for (int o = 8; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float half4_sum(float v) {
#pragma unroll
    for (int o = 8; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// A long sum of weights, in float32 with what each addition lost carried along. Thousands of equal weights would otherwise all
// be rounded the same way.
__device__ __forceinline__ void add(float& sum, float& lost, float more) {
    const float x = more - lost, y = sum + x;
    lost = (y - sum) - x;
    sum = y;
}

__device__ __forceinline__ uint2 to_bf16(float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

// c [16][8] += a [16][16] * b [16][8]
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p))));
}
__device__ __forceinline__ void ldmatrix_t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p))));
}

// ---- The rows a token reads ----------------------------------------------------------------

struct Input {
    const float *q, *sink;
    const char *kv, *ckv;
    const uint16_t *kv_scales, *ckv_scales;
    const int *span, *picks, *count;
    const float* turn;
    int heads, dim, cap, k, rot;
    float scale;
};

struct Row {
    const char* values;
    const uint16_t* scales;
};

struct Rows {  // of token t: the window's, the oldest first, then the picks
    int first, raw, total;
    const int* picks;
    __device__ __forceinline__ Rows(const Input& in, int t)
        : first(in.span[2 * t]), raw(max(0, in.span[2 * t + 1] - first + 1)), total(raw + in.count[t]), picks(in.picks + size_t(t) * in.k) {}
    template <int TYPE>
    __device__ __forceinline__ Row at(const Input& in, int i) const {
        const bool window = i < raw;
        const size_t row = window ? (first + i) % in.cap : picks[i - raw];
        constexpr int BYTES = TYPE == COMPRESSED_ATTENTION_F32 ? 4 : TYPE == COMPRESSED_ATTENTION_Q8_0 ? 1 : 2;
        return {(window ? in.kv : in.ckv) + row * in.dim * BYTES,
                TYPE == COMPRESSED_ATTENTION_Q8_0 ? (window ? in.kv_scales : in.ckv_scales) + row * (in.dim / 32) : nullptr};
    }
};

// Columns 4 i .. 4 i + 3 of a row.
template <int TYPE>
__device__ __forceinline__ float4 load4(const Row& r, int i) {
    if constexpr (TYPE == COMPRESSED_ATTENTION_F32) {
        return __ldg(reinterpret_cast<const float4*>(r.values) + i);
    } else if constexpr (TYPE == COMPRESSED_ATTENTION_Q8_0) {
        const int c = __ldg(reinterpret_cast<const int*>(r.values) + i);
        const float d = __half2float(__ushort_as_half(__ldg(r.scales + (i >> 3))));
        return make_float4(d * float(int8_t(c)), d * float(int8_t(c >> 8)), d * float(int8_t(c >> 16)), d * float(c >> 24));
    } else {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(r.values) + i);
        if constexpr (TYPE == COMPRESSED_ATTENTION_BF16) {
            return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                               __uint_as_float(u.y & 0xffff0000u));
        } else {
            return make_float4(__half2float(__ushort_as_half(uint16_t(u.x))), __half2float(__ushort_as_half(uint16_t(u.x >> 16))),
                               __half2float(__ushort_as_half(uint16_t(u.y))), __half2float(__ushort_as_half(uint16_t(u.y >> 16))));
        }
    }
}

// Columns d and d + 1 (d even) of token t's output turned back, if they are among the last `rot`.
__device__ __forceinline__ void turn_back(const Input& in, int t, int d, float& a, float& b) {
    const int c = d - (in.dim - in.rot);
    if (c < 0) return;
    const float2 cs = __ldg(reinterpret_cast<const float2*>(in.turn) + (size_t(t) * in.rot + c) / 2);
    const float x = a;
    a = x * cs.x + b * cs.y;
    b = b * cs.x - x * cs.y;
}
__device__ __forceinline__ float4 turn_back(const Input& in, int t, int d, float4 v) {
    turn_back(in, t, d, v.x, v.y);
    turn_back(in, t, d + 2, v.z, v.w);
    return v;
}

// ---- attend ----------------------------------------------------------------------------------

// Rows of 512 columns, 32 heads a block. 16 threads hold two heads, each thread 32 of their columns. The rows go through
// shared memory 16 at a time. The softmax runs over the rows against a reference that moves, and the sums with it, only when
// a logit is more than 16 above it: so exp() stays below e^16, and most rows need no rescaling.
// PARTS: block z takes the rows [z * chunk, (z + 1) * chunk) and leaves its sums in `part`. Without, the sink starts the sum.
template <int TYPE, bool PARTS>
__global__ void __launch_bounds__(256) attend_wide(Input in, int chunk, float* __restrict__ part, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ float4 tile[16][MAX_DIM / 4];
    const int t = int(blockIdx.x), z = int(blockIdx.z), tid = int(threadIdx.x);
    const int head0 = int(blockIdx.y) * 32 + (tid / 16) * 2, lane = tid % 16;
    const Rows rows(in, t);
    const int begin = PARTS ? z * chunk : 0, end = PARTS ? min(rows.total, begin + chunk) : rows.total;
    float4 q[2][8], acc[2][8];
    float top[2], sum[2], lost[2] = {0.f, 0.f};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4* from = reinterpret_cast<const float4*>(in.q + (size_t(t) * in.heads + head0 + h) * MAX_DIM);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            q[h][j] = from[lane + 16 * j];
            acc[h][j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        top[h] = PARTS ? -INFINITY : in.sink[head0 + h];
        sum[h] = PARTS ? 0.f : 1.f;
    }
    for (int r0 = begin; r0 < end; r0 += 16) {
        const int count = min(16, end - r0);
        __syncthreads();
        for (int i = tid; i < count * (MAX_DIM / 4); i += 256) {
            const int r = i / (MAX_DIM / 4), c = i % (MAX_DIM / 4);
            tile[r][c] = load4<TYPE>(rows.at<TYPE>(in, r0 + r), c);
        }
        __syncthreads();
        float more[2] = {0.f, 0.f};  // this tile's weights
        for (int r = 0; r < count; ++r) {
            float4 k[8];
            float d[2] = {0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                k[j] = tile[r][lane + 16 * j];
#pragma unroll
                for (int h = 0; h < 2; ++h) d[h] += q[h][j].x * k[j].x + q[h][j].y * k[j].y + q[h][j].z * k[j].z + q[h][j].w * k[j].w;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float s = half4_sum(d[h]) * in.scale;
                if (s > top[h] + 16.f) {
                    const float fade = __expf(top[h] - s);
                    sum[h] *= fade;
                    lost[h] *= fade;
                    more[h] *= fade;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[h][j].x *= fade; acc[h][j].y *= fade; acc[h][j].z *= fade; acc[h][j].w *= fade;
                    }
                    top[h] = s;
                }
                const float e = __expf(s - top[h]);
                more[h] += e;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[h][j].x += e * k[j].x; acc[h][j].y += e * k[j].y;
                    acc[h][j].z += e * k[j].z; acc[h][j].w += e * k[j].w;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) add(sum[h], lost[h], more[h]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const size_t head = size_t(t) * in.heads + head0 + h;
        float* p = PARTS ? part + (head * gridDim.z + z) * PART : nullptr;
        float4* to = reinterpret_cast<float4*>(PARTS ? p + 4 : y + head * MAX_DIM);
        const float inv = PARTS ? 1.f : 1.f / sum[h];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 v = acc[h][j];
            if constexpr (!PARTS) {
                v = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                v = turn_back(in, t, lane * 4 + 64 * j, v);
            }
            to[lane + 16 * j] = v;
        }
        if (PARTS && lane == 0) p[0] = top[h], p[1] = sum[h];
    }
}

// Any number of heads and columns: a warp for each head, 8 heads a block, which find the rows in the L1 cache.
template <int TYPE, bool PARTS>
__global__ void __launch_bounds__(256) attend_warp(Input in, float* __restrict__ part, float* __restrict__ y) {
    PDL_WAIT();
    const int t = int(blockIdx.x), z = int(blockIdx.z), lane = int(threadIdx.x) & 31;
    const int h = int(blockIdx.y) * 8 + (int(threadIdx.x) >> 5);
    if (h >= in.heads) return;
    const Rows rows(in, t);
    const int each = PARTS ? (rows.total + int(gridDim.z) - 1) / int(gridDim.z) : rows.total;
    const int begin = PARTS ? z * each : 0, end = min(rows.total, begin + each);
    const size_t head = size_t(t) * in.heads + h;
    const int dim4 = in.dim >> 2;

    float4 q[4] = {}, acc[4] = {};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int i = g * 32 + lane;
        if (i < dim4) q[g] = reinterpret_cast<const float4*>(in.q + head * in.dim)[i];
    }
    float top = PARTS ? -INFINITY : in.sink[h], sum = PARTS ? 0.f : 1.f, lost = 0.f;
    for (int r0 = begin; r0 < end; r0 += 16) {
        float more = 0.f;  // the weights of these 16 rows
        for (int r = r0; r < min(end, r0 + 16); ++r) {
            const Row row = rows.at<TYPE>(in, r);
            float4 k[4];
            float s = 0.f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int i = g * 32 + lane;
                k[g] = i < dim4 ? load4<TYPE>(row, i) : make_float4(0.f, 0.f, 0.f, 0.f);
                s = fmaf(q[g].x, k[g].x, s);
                s = fmaf(q[g].y, k[g].y, s);
                s = fmaf(q[g].z, k[g].z, s);
                s = fmaf(q[g].w, k[g].w, s);
            }
            s = warp_sum(s) * in.scale;
            const float higher = fmaxf(top, s);
            const float fade = PARTS && r == begin ? 0.f : __expf(top - higher), e = __expf(s - higher);
            sum *= fade;
            lost *= fade;
            more = more * fade + e;
            top = higher;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                acc[g].x = fmaf(e, k[g].x, acc[g].x * fade);
                acc[g].y = fmaf(e, k[g].y, acc[g].y * fade);
                acc[g].z = fmaf(e, k[g].z, acc[g].z * fade);
                acc[g].w = fmaf(e, k[g].w, acc[g].w * fade);
            }
        }
        add(sum, lost, more);
    }
    float* p = PARTS ? part + (head * gridDim.z + z) * PART : nullptr;
    float4* to = reinterpret_cast<float4*>(PARTS ? p + 4 : y + head * in.dim);
    const float inv = PARTS ? 1.f : 1.f / sum;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int i = g * 32 + lane;
        if (i >= dim4) continue;
        float4 v = acc[g];
        if constexpr (!PARTS) {
            v = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            v = turn_back(in, t, 4 * i, v);
        }
        to[i] = v;
    }
    if (PARTS && lane == 0) p[0] = top, p[1] = sum;
}

// Puts the parts of one head and the sink together, 128 columns a block. The four warps share the parts.
__global__ void __launch_bounds__(128) combine(Input in, const float* __restrict__ part, int parts, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ float s_e[MAX_PARTS], s_top[4], s_sum[4];
    __shared__ float4 s_acc[3][32];
    const int t = int(blockIdx.x), h = int(blockIdx.y), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const size_t head = size_t(t) * in.heads + h;
    const float* p = part + head * parts * PART;
    const float sink = in.sink[h];

    float2 mine = make_float2(-INFINITY, 0.f);  // maximum and sum of part `tid`
    if (tid < parts) mine = __ldg(reinterpret_cast<const float2*>(p + size_t(tid) * PART));
    float top = mine.y > 0.f ? mine.x : -INFINITY;
#pragma unroll
    for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if (lane == 0) s_top[warp] = top;
    __syncthreads();
    top = fmaxf(fmaxf(sink, s_top[0]), fmaxf(s_top[1], fmaxf(s_top[2], s_top[3])));
    const bool nothing = top == -INFINITY;  // no row and no sink
    const float e = mine.y > 0.f ? __expf(mine.x - top) : 0.f;
    if (tid < parts) s_e[tid] = e;
    const float sum = warp_sum(e * mine.y);
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    const float inv = nothing ? 0.f : 1.f / (__expf(sink - top) + s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);

    const int d = int(blockIdx.z) * COMBINE_COLUMNS + lane * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (d < in.dim) {
        for (int z = warp; z < parts; z += 4) {
            const float w = s_e[z];
            if (w == 0.f) continue;
            const float4 v = __ldg(reinterpret_cast<const float4*>(p + size_t(z) * PART + 4 + d));
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
    }
    if (warp > 0) s_acc[warp - 1][lane] = acc;
    __syncthreads();
    if (warp == 0 && d < in.dim) {
        const float4 a = s_acc[0][lane], b = s_acc[1][lane], c = s_acc[2][lane];
        acc.x = (acc.x + a.x + b.x + c.x) * inv;
        acc.y = (acc.y + a.y + b.y + c.y) * inv;
        acc.z = (acc.z + a.z + b.z + c.z) * inv;
        acc.w = (acc.w + a.w + b.w + c.w) * inv;
        *reinterpret_cast<float4*>(y + head * in.dim + d) = turn_back(in, t, d, acc);
    }
}

// ---- attend_bf16 -----------------------------------------------------------------------------

// Two tensor-core products for each tile of 16 rows: logits = q * tile^T, then acc += weights * tile, for 16 heads a block. A
// warp has 64 of the columns. The softmax runs from tile to tile. PARTS as in attend_wide.
template <int TYPE, bool PARTS>
__global__ void __launch_bounds__(256) attend_tiles(Input in, float* __restrict__ part, float* __restrict__ y) {
    PDL_WAIT();
    // 8 more columns than needed: rows then start in different banks, which ldmatrix wants
    __shared__ __align__(16) __nv_bfloat16 s_tile[16][MAX_DIM + 8];  // the queries, then each tile of rows
    __shared__ __align__(16) __nv_bfloat16 s_w[16][16 + 8];
    __shared__ float s_logit[8][16][16];  // each warp's share
    __shared__ float s_fade[16], s_top[16], s_sum[16], s_lost[16];
    const int t = int(blockIdx.x), h0 = int(blockIdx.y) * 16, z = int(blockIdx.z);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int dim = in.dim, dim4 = dim >> 2, parts = int(gridDim.z);
    const Rows rows(in, t);
    const int tiles = (rows.total + 15) >> 4, each = PARTS ? (tiles + parts - 1) / parts : tiles;
    const int begin = PARTS ? z * each * 16 : 0, end = min(rows.total, begin + each * 16);
    const auto out = [&](int h) { return part + ((size_t(t) * in.heads + h) * parts + z) * PART; };

    if (PARTS && begin >= end) {
        if (tid < 16 && h0 + tid < in.heads) {
            out(h0 + tid)[0] = -INFINITY;
            out(h0 + tid)[1] = 0.f;
        }
        return;
    }
    if (tid < 16) {
        s_top[tid] = PARTS ? -INFINITY : h0 + tid < in.heads ? in.sink[h0 + tid] : 0.f;
        s_sum[tid] = PARTS ? 0.f : 1.f;
        s_lost[tid] = 0.f;
    }
    // Each warp brings two rows of a tile: first the scaled queries of the 16 heads.
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int r = warp * 2 + u, h = h0 + r;
        uint2* to = reinterpret_cast<uint2*>(s_tile[r]);
        const float4* from = reinterpret_cast<const float4*>(in.q + (size_t(t) * in.heads + h) * dim);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int i = g * 32 + lane;
            if (i >= dim4) continue;
            if (h < in.heads) {
                const float4 v = __ldg(from + i);
                to[i] = to_bf16(make_float4(v.x * in.scale, v.y * in.scale, v.z * in.scale, v.w * in.scale));
            } else {
                to[i] = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();
    const int d0 = warp * 64, mrow = lane & 15, mcol = (lane >> 4) * 8, g8 = lane >> 2, col = (lane & 3) * 2;
    uint32_t q[4][4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (d0 + i * 16 < dim) ldmatrix(q[i], &s_tile[mrow][d0 + i * 16 + mcol]);
    }
    __syncthreads();

    float acc[8][4] = {};  // 16 heads by 8 columns, 8 times
    for (int r0 = begin; r0 < end; r0 += 16) {
        const int count = min(16, end - r0);
        // All loads of the two rows go out before the first is waited for.
        if constexpr (TYPE == COMPRESSED_ATTENTION_BF16) {
            uint4 v[2][2] = {};
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (warp * 2 + u >= count) continue;
                const Row row = rows.at<TYPE>(in, r0 + warp * 2 + u);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    if (g * 32 + lane < dim >> 3) v[u][g] = __ldg(reinterpret_cast<const uint4*>(row.values) + g * 32 + lane);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int at = (i & 1) * 32 + lane;
                if (at < dim >> 3) reinterpret_cast<uint4*>(s_tile[warp * 2 + (i >> 1)])[at] = v[i >> 1][i & 1];
            }
        } else {
            float4 v[2][4] = {};
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (warp * 2 + u >= count) continue;
                const Row row = rows.at<TYPE>(in, r0 + warp * 2 + u);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    if (g * 32 + lane < dim4) v[u][g] = load4<TYPE>(row, g * 32 + lane);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int at = (i & 3) * 32 + lane;
                if (at < dim4) reinterpret_cast<uint2*>(s_tile[warp * 2 + (i >> 2)])[at] = to_bf16(v[i >> 2][i & 3]);
            }
        }
        __syncthreads();

        float s0[4] = {}, s1[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (d0 + i * 16 < dim) {
                uint32_t k[4];
                ldmatrix(k, &s_tile[mrow][d0 + i * 16 + mcol]);
                mma(s0, q[i], k[0], k[2]);
                mma(s1, q[i], k[1], k[3]);
            }
        }
        float(*share)[16] = s_logit[warp];
        share[g8][col] = s0[0];
        share[g8][col + 1] = s0[1];
        share[g8 + 8][col] = s0[2];
        share[g8 + 8][col + 1] = s0[3];
        share[g8][col + 8] = s1[0];
        share[g8][col + 9] = s1[1];
        share[g8 + 8][col + 8] = s1[2];
        share[g8 + 8][col + 9] = s1[3];
        __syncthreads();

        // A thread for each pair of a head and a row.
        const int h = tid >> 4, r = tid & 15;
        float s = -INFINITY;
        if (r < count)
            s = s_logit[0][h][r] + s_logit[1][h][r] + s_logit[2][h][r] + s_logit[3][h][r] + s_logit[4][h][r] + s_logit[5][h][r] +
                s_logit[6][h][r] + s_logit[7][h][r];
        const float before = s_top[h], sum = s_sum[h], top = fmaxf(before, half4_max(s));
        const float fade = PARTS && sum == 0.f ? 0.f : __expf(before - top);
        const float w = r < count ? __expf(s - top) : 0.f, more = half4_sum(w);
        s_w[h][r] = __float2bfloat16_rn(w);
        if (r == 0) {
            s_top[h] = top;
            float total = sum * fade, lost = s_lost[h] * fade;
            add(total, lost, more);
            s_sum[h] = total;
            s_lost[h] = lost;
            s_fade[h] = fade;
        }
        __syncthreads();

        if (d0 < dim) {
            if (!PARTS || r0 > begin) {
                const float f0 = s_fade[g8], f1 = s_fade[g8 + 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j][0] *= f0, acc[j][1] *= f0, acc[j][2] *= f1, acc[j][3] *= f1;
            }
            uint32_t weights[4];
            ldmatrix(weights, &s_w[mrow][mcol]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (d0 + j * 16 < dim) {
                    uint32_t v[4];
                    ldmatrix_t(v, &s_tile[mrow][d0 + j * 16 + mcol]);
                    mma(acc[2 * j], weights, v[0], v[1]);
                    mma(acc[2 * j + 1], weights, v[2], v[3]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (PARTS) {
        if (tid < 16 && h0 + tid < in.heads) {
            out(h0 + tid)[0] = s_top[tid];
            out(h0 + tid)[1] = s_sum[tid];
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int g = g8 + 8 * half, h = h0 + g;
        if (d0 >= dim || h >= in.heads) continue;
        const float inv = PARTS ? 1.f : 1.f / s_sum[g];
        float* to = PARTS ? out(h) + 4 : y + (size_t(t) * in.heads + h) * dim;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = d0 + j * 8 + col;
            if (d >= dim) continue;
            float a = acc[j][2 * half], b = acc[j][2 * half + 1];
            if constexpr (!PARTS) {
                a *= inv, b *= inv;
                turn_back(in, t, d, a, b);
            }
            *reinterpret_cast<float2*>(to + d) = make_float2(a, b);
        }
    }
}

// ---- score_bf16 ------------------------------------------------------------------------------

// Two blocks of 16 keys in turn go through shared memory; a warp has 16 of the heads. A block takes `each` keys, then the
// `each` keys after those of all other blocks, and so on.
// TWO: rows of 64 columns, of which a warp brings two at a time.
template <bool TWO>
__global__ void __launch_bounds__(128) score_tiles(const float* __restrict__ q, const float* __restrict__ w,
                                                   const float* __restrict__ keys, const int* __restrict__ visible, int n, int heads,
                                                   int dim, float scale, int each, float* __restrict__ scores) {
    PDL_WAIT();
    __shared__ __align__(16) __nv_bfloat16 s_rows[64][128 + 8];  // the queries, then two tiles of keys
    __shared__ float s_sum[2][4][16];
    const int t = int(blockIdx.y), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int h0 = warp * 16, dim4 = dim >> 2, tiles = dim >> 4;
    const int seen = min(n, max(0, visible[t]));
    float* out = scores + size_t(t) * n;
    const auto bring = [&](const float* from, int rows, __nv_bfloat16(*to)[128 + 8], int first, auto mine) {
        const int column = TWO ? lane & 15 : lane;
        if (column >= dim4) return;
#pragma unroll
        for (int u = 0; u < decltype(mine)::value; u += TWO ? 2 : 1) {
            const int r = first + u + (TWO ? lane >> 4 : 0);
            uint2 v = make_uint2(0u, 0u);
            if (r < rows) v = to_bf16(__ldg(reinterpret_cast<const float4*>(from + size_t(r) * dim) + column));
            reinterpret_cast<uint2*>(to[r])[column] = v;
        }
    };
    const std::integral_constant<int, 16> sixteen;
    const std::integral_constant<int, 4> four;
    const int mrow = lane & 15, mcol = (lane >> 4) * 8, g8 = lane >> 2, col = (lane & 3) * 2;
    uint32_t a[8][4];
    float w0 = 0.f, w1 = 0.f;
    if (int(blockIdx.x) * each < seen) {
        bring(q + size_t(t) * heads * dim, heads, s_rows, h0, sixteen);
        __syncwarp();
        if (h0 < heads) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < tiles) ldmatrix(a[i], &s_rows[h0 + mrow][i * 16 + mcol]);
            }
        }
        const float* wt = w + size_t(t) * heads;
        if (h0 + g8 < heads) w0 = wt[h0 + g8] * scale;
        if (h0 + g8 + 8 < heads) w1 = wt[h0 + g8 + 8] * scale;
        __syncthreads();
    }
    int turn = 0;
    for (int begin = int(blockIdx.x) * each; begin < n; begin += int(gridDim.x) * each) {
        const int end = min(n, begin + each), last = min(end, seen);
        for (int j0 = begin; j0 < last; j0 += 16, turn ^= 1) {
            const int count = min(16, last - j0);
            __nv_bfloat16(*tile)[128 + 8] = s_rows + turn * 16;
            bring(keys + size_t(j0) * dim, count, tile, warp * 4, four);
            __syncthreads();
            float r[4] = {};
            if (h0 < heads) {
                float c0[4] = {}, c1[4] = {};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < tiles) {
                        uint32_t k[4];
                        ldmatrix(k, &tile[mrow][i * 16 + mcol]);
                        mma(c0, a[i], k[0], k[2]);
                        mma(c1, a[i], k[1], k[3]);
                    }
                }
                r[0] = (c0[0] > 0.f ? c0[0] * w0 : 0.f) + (c0[2] > 0.f ? c0[2] * w1 : 0.f);
                r[1] = (c0[1] > 0.f ? c0[1] * w0 : 0.f) + (c0[3] > 0.f ? c0[3] * w1 : 0.f);
                r[2] = (c1[0] > 0.f ? c1[0] * w0 : 0.f) + (c1[2] > 0.f ? c1[2] * w1 : 0.f);
                r[3] = (c1[1] > 0.f ? c1[1] * w0 : 0.f) + (c1[3] > 0.f ? c1[3] * w1 : 0.f);
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) r[i] += __shfl_xor_sync(0xffffffffu, r[i], o);
                }
            }
            if (lane < 4) {
                s_sum[turn][warp][col] = r[0];
                s_sum[turn][warp][col + 1] = r[1];
                s_sum[turn][warp][col + 8] = r[2];
                s_sum[turn][warp][col + 9] = r[3];
            }
            __syncthreads();
            if (tid < count) out[j0 + tid] = s_sum[turn][0][tid] + s_sum[turn][1][tid] + s_sum[turn][2][tid] + s_sum[turn][3][tid];
        }
        for (int j = max(begin, seen) + tid; j < end; j += 128) out[j] = -INFINITY;
    }
}

// ---- pool ------------------------------------------------------------------------------------

struct Pool {
    const float *v, *g, *norm, *turn;
    int ratio, dim, overlap, before, rot;
    float eps;
};

__global__ void __launch_bounds__(512) pool_block(Pool a, float* __restrict__ c) {
    PDL_WAIT();
    __shared__ float s_x[MAX_POOL_DIM], s_sum[16];
    const int b = int(blockIdx.x), tid = int(threadIdx.x), dim = a.dim;
    const size_t width = dim * (1 + a.overlap);
    const size_t own = size_t(b + a.before) * a.ratio;  // the first row of the block's own
    // Row i of those the block pools: with overlap the first half of the columns of the block before, then the second of its own.
    const auto at = [&](int i, int d) {
        if (!a.overlap) return (own + i) * width + d;
        return i < a.ratio ? (own - a.ratio + i) * width + d : (own + i - a.ratio) * width + dim + d;
    };
    const int first = a.overlap && own == 0 ? a.ratio : 0, rows = a.ratio * (1 + a.overlap);
    float squares = 0.f;
    for (int d = tid; d < dim; d += 512) {
        float top = -INFINITY, sum = 0.f, x = 0.f;
        for (int i = first; i < rows; ++i) top = fmaxf(top, a.g[at(i, d)]);
        for (int i = first; i < rows; ++i) {
            const float e = expf(a.g[at(i, d)] - top);
            sum += e;
            x = fmaf(e, a.v[at(i, d)], x);
        }
        x /= sum;
        s_x[d] = x;
        squares += x * x;
    }
    squares = warp_sum(squares);
    if ((tid & 31) == 0) s_sum[tid >> 5] = squares;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) total += s_sum[i];
    const float inv = 1.f / sqrtf(total / float(dim) + a.eps);
    const int off = dim - a.rot;
    float* out = c + size_t(b) * dim;
    for (int d = tid; d < dim; d += 512) {
        float x = s_x[d] * inv * a.norm[d];
        if (d >= off) {
            const int other = (d - off) ^ 1;
            const float y = s_x[off + other] * inv * a.norm[off + other];
            const float2 cs = reinterpret_cast<const float2*>(a.turn)[(size_t(b) * a.rot + d - off) / 2];
            x = x * cs.x + (other & 1 ? -y : y) * cs.y;
        }
        out[d] = x;
    }
}

// ---- candidates ------------------------------------------------------------------------------

// Floats above -infinity as integers in the same order; 0 and -0 are one.
__device__ __forceinline__ uint32_t ordered(float v) {
    if (v == 0.f) v = 0.f;
    const uint32_t u = __float_as_uint(v);
    return u & 0x80000000u ? ~u : u ^ 0x80000000u;
}

struct Shared {  // of a block that looks for the k-th largest value
    uint32_t hist[2048];
    uint32_t sum[8], before[8], bin, above;
};

// The bin in which the count from the highest bin down reaches `remaining`; `above` gets the count over it.
template <int BINS>
__device__ __forceinline__ uint32_t find_bin(Shared& s, uint32_t remaining, uint32_t& above) {
    constexpr int EACH = BINS / 256;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int high = BINS - 1 - tid * EACH, low = high - (EACH - 1);
    uint32_t mine = 0;
#pragma unroll
    for (int b = high; b >= low; --b) mine += s.hist[b];
    uint32_t scan = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, scan, o);
        if (lane >= o) scan += v;
    }
    if (lane == 31) s.sum[warp] = scan;
    __syncthreads();
    uint32_t start = scan - mine;
#pragma unroll
    for (int i = 0; i < 8; ++i) start += i < warp ? s.sum[i] : 0u;
    if (start < remaining && start + mine >= remaining) {
        for (int b = high; b >= low; --b) {
            if (start + s.hist[b] >= remaining) {
                s.bin = uint32_t(b);
                s.above = start;
                break;
            }
            start += s.hist[b];
        }
    }
    __syncthreads();
    above = s.above;
    const uint32_t bin = s.bin;
    __syncthreads();
    return bin;
}

// The k-th largest of the values above -infinity, as ordered() has it, by three histograms of 11, 11 and 10 bits. There are
// more than k of them. `ties` gets how many of the values equal to it belong to the k.
__device__ __forceinline__ uint32_t kth(Shared& s, const float* __restrict__ values, int n, int k, int& ties) {
    uint32_t remaining = uint32_t(k), prefix = 0;
    const int tid = int(threadIdx.x);
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const uint32_t bins = pass == 2 ? 1024 : 2048;
        for (uint32_t b = tid; b < bins; b += 256) s.hist[b] = 0;
        __syncthreads();
        for (int j = tid; j < n; j += 256) {
            if (!(values[j] > -INFINITY)) continue;
            const uint32_t key = ordered(values[j]) >> shift;
            if (pass == 0 || key / bins == prefix) atomicAdd(&s.hist[key % bins], 1u);
        }
        __syncthreads();
        uint32_t above;
        const uint32_t bin = pass == 2 ? find_bin<1024>(s, remaining, above) : find_bin<2048>(s, remaining, above);
        remaining -= above;
        prefix = prefix * bins + bin;
    }
    ties = int(remaining);
    return prefix;
}

// One token a block.
__global__ void __launch_bounds__(256) choose_groups(const float* __restrict__ scores, const int* __restrict__ visible, int n, int top,
                                                     int size, int stride, float* __restrict__ values, uint8_t* __restrict__ mask) {
    PDL_WAIT();
    __shared__ Shared shared;
    __shared__ int s_count[8];
    const int t = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int seen = min(n, max(0, visible[t])), groups = (seen + size - 1) / size;
    const float* in = scores + size_t(t) * n;
    float* best = values + size_t(t) * stride;
    uint8_t* out = mask + size_t(t) * n;
    const bool all = top >= groups;
    for (int j = tid; j < n; j += 256) out[j] = all && j < seen;
    if (all) return;

    int available = 0;
    for (int b = tid; b < groups; b += 256) {
        float v = b == groups - 1 ? INFINITY : -INFINITY;
        if (b < groups - 1) {
            for (int j = b * size; j < (b + 1) * size; ++j) v = fmaxf(v, in[j]);
        }
        best[b] = v;
        available += v > -INFINITY;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) available += __shfl_xor_sync(0xffffffffu, available, o);
    if (lane == 0) s_count[warp] = available;
    __syncthreads();
    available = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) available += s_count[i];
    __syncthreads();

    uint32_t least = 0;  // everything above -infinity
    int ties = available;
    if (available > top) least = kth(shared, best, groups, top, ties);
    for (int base = 0; base < groups; base += 256) {
        const int b = base + tid;
        const bool may = b < groups && best[b] > -INFINITY;
        const uint32_t key = may ? ordered(best[b]) : 0;
        bool take = may && key > least;
        if (ties > 0) {  // of the values equal to the last chosen one, the lowest groups
            const bool equal = may && key == least;
            const unsigned lanes = __ballot_sync(0xffffffffu, equal);
            if (lane == 0) s_count[warp] = __popc(lanes);
            __syncthreads();
            int before = __popc(lanes & ((1u << lane) - 1)), here = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                before += i < warp ? s_count[i] : 0;
                here += s_count[i];
            }
            take |= equal && before < ties;
            ties = max(0, ties - here);
            __syncthreads();
        }
        if (take) {
            for (int j = b * size; j < min((b + 1) * size, seen); ++j) out[j] = 1;
        }
    }
}

// ---- Launching -------------------------------------------------------------------------------

struct Device {
    int id = -1, major = 0, processors = 0;
};
const Device& current_device() {
    static thread_local Device known;
    int id = 0;
    cudaGetDevice(&id);
    if (known.id != id) {
        cudaDeviceGetAttribute(&known.major, cudaDevAttrComputeCapabilityMajor, id);
        cudaDeviceGetAttribute(&known.processors, cudaDevAttrMultiProcessorCount, id);
        known.id = id;
    }
    return known;
}

template <class... P, class... A>
void launch(void (*kernel)(P...), dim3 grid, unsigned threads, cudaStream_t stream, A... args) {
    if (g_err.size()) return;
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(threads);
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = current_device().major >= 9 ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&config, kernel, P(args)...);
    if (e != cudaSuccess) g_err = std::string("launch: ") + cudaGetErrorString(e);
}

int up(int a, int b) { return (a + b - 1) / b; }
int done() { return g_err.empty() ? 0 : 1; }
int refuse(const char* why) {
    g_err = why;
    return 1;
}

const char* problem(const compressed_attention_input& in) {
    if (in.dim < 16 || in.dim % 16 || in.dim > MAX_DIM) return "dim must be a multiple of 16 up to 512";
    if (in.type != COMPRESSED_ATTENTION_F32 && in.type != COMPRESSED_ATTENTION_F16 && in.type != COMPRESSED_ATTENTION_Q8_0 &&
        in.type != COMPRESSED_ATTENTION_BF16)
        return "unknown type of cache rows";
    if (in.type == COMPRESSED_ATTENTION_Q8_0 && in.dim % 32) return "Q8_0 needs a dim that is a multiple of 32";
    if (in.rot < 0 || in.rot % 2 || in.rot > in.dim) return "rot must be even and at most dim";
    if (in.m < 1 || in.heads < 1 || in.heads > 65535 || in.cap < 1 || in.k < 0 || in.window < 0) return "a size is out of range";
    return nullptr;
}

Input device_input(const compressed_attention_input& a) {
    return {a.q, a.sink, static_cast<const char*>(a.kv.values), static_cast<const char*>(a.ckv.values), a.kv.scales, a.ckv.scales,
            a.span, a.picks, a.count, a.turn, a.heads, a.dim, a.cap, a.k, a.rot, a.scale};
}

// Calls f with the row type as a template argument.
template <class F>
void with_type(int type, F&& f) {
    switch (type) {
        case COMPRESSED_ATTENTION_F32: return f(std::integral_constant<int, COMPRESSED_ATTENTION_F32>());
        case COMPRESSED_ATTENTION_F16: return f(std::integral_constant<int, COMPRESSED_ATTENTION_F16>());
        case COMPRESSED_ATTENTION_Q8_0: return f(std::integral_constant<int, COMPRESSED_ATTENTION_Q8_0>());
        default: return f(std::integral_constant<int, COMPRESSED_ATTENTION_BF16>());
    }
}

void launch_combine(const Input& in, int m, const float* part, int parts, float* y, cudaStream_t stream) {
    launch(combine, dim3(m, in.heads, up(in.dim, COMBINE_COLUMNS)), 128, stream, in, part, parts, y);
}

struct Plan {  // of `attend`
    bool wide;
    int parts, chunk;  // rows of a part, for attend_wide
};
// One row after the other is slow however few they are, so the rows are cut as far as there are processors for the parts, and at
// least every 1024: a longer sum in float32 is too inaccurate.
Plan attend_plan(int m, int heads, int dim, int window, int k) {
    const int rows = window + k, tiles = std::max(1, up(rows, 16)), processors = current_device().processors;
    if (dim == MAX_DIM && heads % 32 == 0) {
        const int parts = std::min({MAX_PARTS, tiles, std::max({1, up(rows, 1024), processors / (m * (heads / 32))})});
        const int chunk = up(tiles, parts);
        return {true, up(tiles, chunk), chunk * 16};
    }
    return {false, std::min({MAX_PARTS, tiles, std::max({1, up(rows, 1024), 3 * processors / (m * up(heads, 8))})}), 0};  // smaller blocks: three fit
}

}  // namespace

const char* compressed_attention_cuda_error() { return g_err.c_str(); }

int compressed_attention_cuda_pool(const float* v, const float* g, const float* norm, const float* turn, int blocks, int ratio,
                                   int dim, int overlap, int before, int rot, float eps, float* c, cudaStream_t stream) {
    g_err.clear();
    if (dim < 1 || dim > MAX_POOL_DIM) return refuse("pool: dim must be from 1 to 1024");
    if (blocks < 1 || ratio < 1 || rot < 0 || rot % 2 || rot > dim || (before && !overlap)) return refuse("pool: a size is out of range");
    launch(pool_block, dim3(blocks), 512, stream, Pool{v, g, norm, turn, ratio, dim, overlap != 0, before != 0, rot, eps}, c);
    return done();
}

size_t compressed_attention_cuda_candidates_scratch(int m, int n, int size) { return size_t(m) * up(n, size) * sizeof(float); }

int compressed_attention_cuda_candidates(const float* scores, const int* visible, int m, int n, int top, int size, uint8_t* mask,
                                         void* scratch, cudaStream_t stream) {
    g_err.clear();
    if (m < 1 || n < 1 || top < 1 || size < 1) return refuse("candidates: a size is out of range");
    launch(choose_groups, dim3(m), 256, stream, scores, visible, n, top, size, up(n, size), static_cast<float*>(scratch), mask);
    return done();
}

int compressed_attention_cuda_score_bf16(const float* q, const float* w, const float* keys, const int* visible, int m, int n,
                                         int heads, int dim, float scale, float* scores, cudaStream_t stream) {
    g_err.clear();
    if (heads < 1 || heads > 64) return refuse("score_bf16: heads must be from 1 to 64");
    if (dim < 16 || dim % 16 || dim > 128) return refuse("score_bf16: dim must be a multiple of 16 up to 128");
    if (m < 1 || m > 65535 || n < 1) return refuse("score_bf16: a size is out of range");
    // The more tokens fill the GPU, the more keys a block may take for the one time it reads the queries.
    const int each = m >= 256 && n >= 512 ? 128 : m >= 64 ? 64 : m >= 4 ? 32 : 16;
    launch(dim == 64 ? score_tiles<true> : score_tiles<false>, dim3(std::min(up(n, each), 384), m), 128, stream, q, w, keys, visible, n, heads, dim, scale, each, scores);
    return done();
}

size_t compressed_attention_cuda_attend_scratch(int m, int heads, int dim, int window, int k) {
    const Plan plan = attend_plan(m, heads, dim, window, k);
    return plan.parts > 1 ? size_t(m) * heads * plan.parts * PART * sizeof(float) : 0;
}

int compressed_attention_cuda_attend(const compressed_attention_input* a, float* y, void* scratch, cudaStream_t stream) {
    g_err.clear();
    if (const char* why = problem(*a)) return refuse(why);
    const Input in = device_input(*a);
    const Plan plan = attend_plan(a->m, a->heads, a->dim, a->window, a->k);
    float* part = static_cast<float*>(scratch);
    const bool split = plan.parts > 1;
    with_type(a->type, [&](auto type) {
        constexpr int TYPE = decltype(type)::value;
        if (plan.wide)
            launch(split ? attend_wide<TYPE, true> : attend_wide<TYPE, false>, dim3(a->m, a->heads / 32, plan.parts), 256, stream, in,
                   plan.chunk, part, y);
        else
            launch(split ? attend_warp<TYPE, true> : attend_warp<TYPE, false>, dim3(a->m, up(a->heads, 8), plan.parts), 256, stream, in, part, y);
    });
    if (split) launch_combine(in, a->m, part, plan.parts, y, stream);
    return done();
}

int compressed_attention_cuda_parts(int m, int heads, int window, int k) {
    // A processor for each part while parts are large; up to 1.7 blocks a processor if a part keeps 4 tiles.
    const int64_t blocks = int64_t(m) * up(heads, 16);
    const int tiles = up(window + k, 16), processors = current_device().processors;
    const int parts = int(std::min<int64_t>(std::max(processors / blocks, std::min<int64_t>(processors * 17 / 10 / blocks, up(tiles, 4))),
                                            std::min(MAX_PARTS, tiles)));
    return parts > 1 ? up(tiles, up(tiles, parts)) : 0;
}

size_t compressed_attention_cuda_attend_bf16_scratch(int m, int heads, int dim, int parts) {
    return size_t(m) * heads * parts * PART * sizeof(float);
}

int compressed_attention_cuda_attend_bf16(const compressed_attention_input* a, int parts, float* y, void* scratch,
                                          cudaStream_t stream) {
    g_err.clear();
    if (const char* why = problem(*a)) return refuse(why);
    if (parts < 0 || parts > MAX_PARTS) return refuse("parts must be from 0 to 96");
    const Input in = device_input(*a);
    float* part = static_cast<float*>(scratch);
    with_type(a->type, [&](auto type) {
        constexpr int TYPE = decltype(type)::value;
        launch(parts ? attend_tiles<TYPE, true> : attend_tiles<TYPE, false>, dim3(a->m, up(a->heads, 16), std::max(1, parts)), 256, stream,
               in, part, y);
    });
    if (parts) launch_combine(in, a->m, part, parts, y, stream);
    return done();
}
