// SPDX-License-Identifier: MIT
// Attention over a shared latent cache with sinks, and the choice of its pooled index, on CUDA. Formulas and shapes:
// ../../SPEC.md; interface: pooled_latent_attention_cuda.h.
//
// One cache row serves all heads, as key and as value. A block takes the rows of one token to eight heads: 32 rows at a time go
// through shared memory, and every thread keeps its columns of the output in registers from the first row to the last. When the
// tokens are too few to fill the GPU, a token's rows are cut into parts, a block each, and `combine` puts the parts together.
#include "pooled_latent_attention_cuda.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <string>
#include <type_traits>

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

constexpr int LATENT = 512, ROPE = 64;  // the largest, and those the kernels are fastest at
constexpr int HEADS = 8, TILE = 32;     // of a block, and its rows at a time
constexpr int STRIDE = LATENT + ROPE + 1;  // of rows in shared memory: odd, so that a column is spread over the banks
constexpr int MAX_PARTS = 96;

// ---- The rows a token reads ----------------------------------------------------------------

struct Input {
    const float *ql, *qr, *sink;
    const char* c;
    const void* c_scales;
    const float* kr;
    const int *span, *idx;
    int heads, latent, rope, cap, k;
    float scale;
};

// The number of entries before the first -1. All lanes of the warp call it. A list mostly ends in its last entries, so half the lanes
// look there, and the other half cut what is before into 17.
__device__ __forceinline__ int length(const int* list, int k) {
    const int lane = threadIdx.x & 31;
    int from = 0;
    while (k > 0) {
        const int rest = max(k - 16, 0), step = rest / 17 + 1;
        const int probe = lane < 16 ? min((lane + 1) * step, rest) - 1 : rest + lane - 16;
        const uint32_t good = __ballot_sync(0xffffffffu, probe < 0 || (probe < k && list[from + probe] >= 0));
        if (good >> 15 & 1) {
            const int last = __popc(good >> 16);
            if (last || !rest || (rest - 1) < 16 * step) return from + rest + last;
        }
        const int steps = __popc(good & 0xffffu), skip = min(steps * step, rest);
        from += skip;
        k = steps == 16 ? rest - skip : min(step - 1, rest - skip);
    }
    return from;
}

struct Rows {
    int first, count;
    const int* list;
    __device__ __forceinline__ Rows(const Input& in, int t) {
        if (in.k) {
            list = in.idx + size_t(t) * in.k;
            first = 0;
            count = length(list, in.k);
        } else {
            list = nullptr;
            first = in.span[2 * t];
            count = max(0, in.span[2 * t + 1] - first + 1);
        }
    }
    __device__ __forceinline__ int at(const Input& in, int i) const { return list ? list[i] : (first + i) % in.cap; }
};

// The part of a block: tiles from `begin` to `end`.
struct Part {
    int begin, end;
    __device__ __forceinline__ Part(int rows, int part, int parts) {
        const int tiles = (rows + TILE - 1) / TILE;
        begin = int(int64_t(part) * tiles / parts), end = int(int64_t(part + 1) * tiles / parts);
    }
};

__device__ __forceinline__ float e4m3(uint32_t code) { return __half2float(__nv_cvt_fp8_to_halfraw(uint8_t(code), __NV_E4M3)); }

// 16 bytes of row `row`, the `at`-th such piece, as floats: `out` is where the row begins.
template <int TYPE>
__device__ __forceinline__ void load16(const Input& in, int latent, int row, int at, float fp8_scale, float* out) {
    if constexpr (TYPE == POOLED_LATENT_F32) {
        const float4 v = reinterpret_cast<const float4*>(in.c + size_t(row) * latent * 4)[at];
        out += 4 * at;
        out[0] = v.x, out[1] = v.y, out[2] = v.z, out[3] = v.w;
    } else if constexpr (TYPE == POOLED_LATENT_F16 || TYPE == POOLED_LATENT_BF16) {
        const uint4 v = reinterpret_cast<const uint4*>(in.c + size_t(row) * latent * 2)[at];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        out += 8 * at;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t bits = w[i >> 1] >> ((i & 1) * 16) & 0xffffu;
            out[i] = TYPE == POOLED_LATENT_BF16 ? __uint_as_float(bits << 16) : __half2float(__ushort_as_half(uint16_t(bits)));
        }
    } else {
        const uint4 v = reinterpret_cast<const uint4*>(in.c + size_t(row) * latent)[at];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        float scale = fp8_scale;
        if constexpr (TYPE == POOLED_LATENT_Q8_0) {
            scale = __half2float(__ushort_as_half(static_cast<const uint16_t*>(in.c_scales)[size_t(row) * (latent / 32) + at / 2]));
        }
        out += 16 * at;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t bits = w[i >> 2] >> ((i & 3) * 8) & 0xffu;
            out[i] = scale * (TYPE == POOLED_LATENT_FP8 ? e4m3(bits) : float(int8_t(bits)));
        }
    }
}

// sum += x, keeping what the addition loses: many equal numbers all round the same way.
__device__ __forceinline__ void add(float& sum, float& lost, float x) {
    const float y = x - lost, t = sum + y;
    lost = (t - sum) - y;
    sum = t;
}

// ---- attend --------------------------------------------------------------------------------

struct Shared {  // 98 KB
    float q[HEADS * (LATENT + ROPE)];
    float rows[TILE * STRIDE];
    float weight[TILE * HEADS];
    float top[HEADS], sum[HEADS], fade[HEADS];
    float partial[4 * HEADS * TILE];
};

// One block: token x, heads 8 y .. 8 y + 7, part z of the token's rows. FULL: 512 columns and 64 rotary ones.
// WAIT: launched behind the kernel before it. The wait keeps the compiler from moving loads, which costs a long prompt more than it brings.
template <int TYPE, bool FULL, bool WAIT>
__global__ void __launch_bounds__(256) attend_tiles(Input in, int parts, float* __restrict__ y, float* __restrict__ part_top,
                                                    float* __restrict__ part_sum) {
    if (WAIT) PDL_WAIT();
    extern __shared__ __align__(16) char memory[];
    Shared& s = *reinterpret_cast<Shared*>(memory);
    const int token = blockIdx.x, head0 = blockIdx.y * HEADS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int latent = FULL ? LATENT : in.latent, rope = FULL ? ROPE : in.rope, dim = latent + rope, quarter = dim / 4;
    constexpr int BYTES = TYPE == POOLED_LATENT_F32 ? 4 : TYPE == POOLED_LATENT_F16 || TYPE == POOLED_LATENT_BF16 ? 2 : 1;
    const int pieces = latent * BYTES / 16;
    const Rows read(in, token);
    const Part part(read.count, blockIdx.z, parts);
    for (int i = tid; i < HEADS * dim; i += 256) {
        const int h = i / dim, d = i - h * dim;
        const size_t head = size_t(token) * in.heads + head0 + h;
        s.q[i] = head0 + h >= in.heads ? 0.f : d < latent ? in.ql[head * latent + d] : in.qr[head * rope + d - latent];
    }
    if (tid < HEADS) s.top[tid] = -INFINITY, s.sum[tid] = 0.f;
    float acc[HEADS][2];
#pragma unroll
    for (int h = 0; h < HEADS; ++h) acc[h][0] = acc[h][1] = 0.f;
    __syncthreads();
    for (int tile = part.begin; tile < part.end; ++tile) {
        const int base = tile * TILE, valid = min(TILE, read.count - base);
#pragma unroll
        for (int i = 0; i < TILE / 8; ++i) {
            const int r = warp * (TILE / 8) + i;
            if (r < valid) {
                const int row = read.at(in, base + r);
                float* to = s.rows + r * STRIDE;
                float scale = 0.f;
                if constexpr (TYPE == POOLED_LATENT_FP8) {
                    scale = static_cast<const float*>(in.c_scales)[row];
                }
                if constexpr (FULL) {
#pragma unroll
                    for (int u = 0; u < LATENT * BYTES / 16 / 32; ++u) load16<TYPE>(in, latent, row, lane + 32 * u, scale, to);
                } else {
                    for (int at = lane; at < pieces; at += 32) load16<TYPE>(in, latent, row, at, scale, to);
                }
                if (FULL || 2 * lane < rope) {
                    const float2 v = reinterpret_cast<const float2*>(in.kr + size_t(row) * rope)[lane];
                    to[latent + 2 * lane] = v.x;
                    to[latent + 2 * lane + 1] = v.y;
                }
            }
        }
        __syncthreads();
        {
            // A thread has 2 heads x 2 rows over a quarter of the columns, which takes 0.6 loads for a multiply-add where one product a
            // thread takes 2. The four quarters are added below.
            const int fourth = tid >> 6, h = 2 * ((tid & 63) >> 4), r = 2 * (tid & 15);
            const float4* q0 = reinterpret_cast<const float4*>(s.q + h * dim + fourth * quarter);
            const float4* q1 = reinterpret_cast<const float4*>(s.q + (h + 1) * dim + fourth * quarter);
            const float *k0 = s.rows + r * STRIDE + fourth * quarter, *k1 = k0 + STRIDE;
            float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
#pragma unroll 4
            for (int d = 0; d < quarter; d += 4) {
                const float4 u = q0[d >> 2], v = q1[d >> 2];
                const float a = k0[d], b = k0[d + 1], c = k0[d + 2], e = k0[d + 3];
                const float f = k1[d], g = k1[d + 1], i = k1[d + 2], j = k1[d + 3];
                a00 += u.x * a, a00 += u.y * b, a00 += u.z * c, a00 += u.w * e;
                a01 += u.x * f, a01 += u.y * g, a01 += u.z * i, a01 += u.w * j;
                a10 += v.x * a, a10 += v.y * b, a10 += v.z * c, a10 += v.w * e;
                a11 += v.x * f, a11 += v.y * g, a11 += v.z * i, a11 += v.w * j;
            }
            float* to = s.partial + fourth * HEADS * TILE + h * TILE + r;
            to[0] = a00, to[1] = a01, to[TILE] = a10, to[TILE + 1] = a11;
        }
        __syncthreads();
        {  // a warp a head, a lane a row
            float logit = -INFINITY;
            if (lane < valid) logit = (((s.partial[tid] + s.partial[256 + tid]) + s.partial[512 + tid]) + s.partial[768 + tid]) * in.scale;
            float most = logit;
#pragma unroll
            for (int o = 16; o; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
            const float old = s.top[warp], top = fmaxf(old, most);
            const float weight = logit == -INFINITY ? 0.f : expf(logit - top);
            float sum = weight;
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            s.weight[lane * HEADS + warp] = weight;
            if (lane == 0) {
                const float fade = old == top ? 1.f : expf(old - top);
                s.sum[warp] = s.sum[warp] * fade + sum;
                s.top[warp] = top;
                s.fade[warp] = fade;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < HEADS; ++h) {
            const float fade = s.fade[h];
            if (fade != 1.f) acc[h][0] *= fade, acc[h][1] *= fade;
        }
        float tile_sum[HEADS][2];  // the rows of a tile first, then the tile: fewer roundings that all go one way
#pragma unroll
        for (int h = 0; h < HEADS; ++h) tile_sum[h][0] = tile_sum[h][1] = 0.f;
        for (int r = 0; r < valid; ++r) {
            const float a = s.rows[r * STRIDE + tid], b = s.rows[r * STRIDE + tid + 256];
            const float4 u = reinterpret_cast<const float4*>(s.weight)[2 * r], v = reinterpret_cast<const float4*>(s.weight)[2 * r + 1];
            const float w[HEADS] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                tile_sum[h][0] += w[h] * a;
                tile_sum[h][1] += w[h] * b;
            }
        }
#pragma unroll
        for (int h = 0; h < HEADS; ++h) acc[h][0] += tile_sum[h][0], acc[h][1] += tile_sum[h][1];
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const int head = head0 + h;
        if (head >= in.heads) break;
        const float top = s.top[h];
        if (parts == 1) {
            const float sink = in.sink[head], most = fmaxf(top, sink);
            const float e = top == -INFINITY ? 0.f : expf(top - most);
            const float total = s.sum[h] * e + (sink == -INFINITY ? 0.f : expf(sink - most));
            const float f = total > 0.f ? e / total : 0.f;
            float* to = y + (size_t(token) * in.heads + head) * latent;
            if (tid < latent) to[tid] = acc[h][0] * f;
            if (tid + 256 < latent) to[tid + 256] = acc[h][1] * f;
        } else {
            const size_t at = (size_t(token) * in.heads + head) * parts + blockIdx.z;
            if (tid == 0) part_top[2 * at] = top, part_top[2 * at + 1] = s.sum[h];
            if (tid < latent) part_sum[at * latent + tid] = acc[h][0];
            if (tid + 256 < latent) part_sum[at * latent + tid + 256] = acc[h][1];
        }
    }
}

// The parts of a head and its sink. One block a head.
__global__ void combine(Input in, int parts, const float* __restrict__ part_top, const float* __restrict__ part_sum, float* __restrict__ y) {
    PDL_WAIT();
    const int token = blockIdx.x, head = blockIdx.y, tid = threadIdx.x, latent = in.latent;
    const size_t at = (size_t(token) * in.heads + head) * parts;
    const float sink = in.sink[head];
    float most = sink;
    for (int p = 0; p < parts; ++p) most = fmaxf(most, part_top[2 * (at + p)]);
    float total = sink == -INFINITY ? 0.f : expf(sink - most), a = 0.f, b = 0.f, lost = 0.f, lost_a = 0.f, lost_b = 0.f;
    for (int p = 0; p < parts; ++p) {
        const float sum = part_top[2 * (at + p) + 1];
        if (sum == 0.f) continue;  // no rows
        const float e = expf(part_top[2 * (at + p)] - most);
        add(total, lost, sum * e);
        if (tid < latent) add(a, lost_a, part_sum[(at + p) * latent + tid] * e);
        if (tid + 256 < latent) add(b, lost_b, part_sum[(at + p) * latent + tid + 256] * e);
    }
    float* to = y + (size_t(token) * in.heads + head) * latent;
    if (tid < latent) to[tid] = total > 0.f ? a / total : 0.f;
    if (tid + 256 < latent) to[tid + 256] = total > 0.f ? b / total : 0.f;
}

// ---- attend_fp8 ----------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
constexpr int WORDS = LATENT / 4;  // of four codes

// d [16][8] += a [16][32] * b [32][8], both E4M3
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Column `column` of the rows 4 four .. 4 four + 3: the same codes serve both products.
__device__ __forceinline__ uint32_t column_word(const uint32_t (&key)[TILE][WORDS + 5], int column, int four) {
    const int row = four * 4, at = column / 4, byte = column % 4, pick = 0x40 + byte * 0x11;
    const uint32_t lo = __byte_perm(key[row][at], key[row + 1][at], pick), hi = __byte_perm(key[row + 2][at], key[row + 3][at], pick);
    return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

#endif

template <bool FULL>
__global__ void __launch_bounds__(128) attend_tiles_fp8(Input in, int parts, float* __restrict__ y, float* __restrict__ part_top,
                                                        float* __restrict__ part_sum) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    PDL_WAIT();
    constexpr int WARPS = 4, BATCHES = LATENT / (16 * WARPS);
    __shared__ uint32_t key[TILE][WORDS + 5], query[HEADS][WORDS];  // the 5: rows start in different banks
    __shared__ float key_scale[TILE], query_scale[HEADS], key_rope[TILE][ROPE + 1], query_rope[HEADS][ROPE];
    __shared__ float scores[HEADS][TILE], unit[HEADS], top[HEADS], sums[HEADS], fades[HEADS];
    __shared__ __align__(4) uint8_t weight[HEADS][TILE];
    const int token = blockIdx.x, head0 = blockIdx.y * HEADS, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int group = lane / 4, offset = lane % 4;
    const int latent = FULL ? LATENT : in.latent, rope = FULL ? ROPE : in.rope, words = latent / 4;
    const Rows read(in, token);
    const Part part(read.count, blockIdx.z, parts);
    for (int h = warp; h < HEADS; h += WARPS) {
        const bool real = head0 + h < in.heads;
        const size_t head = size_t(token) * in.heads + head0 + h;
        float most = 0.f;
        for (int c = lane; c < latent; c += 32) most = fmaxf(most, real ? fabsf(in.ql[head * latent + c]) : 0.f);
        const float scale = warp_max(most) / 448.f, inverse = scale > 0.f ? 1.f / scale : 0.f;
        for (int c = lane; c < WORDS; c += 32) {
            const float4 x = real && c < words ? reinterpret_cast<const float4*>(in.ql + head * latent)[c] : make_float4(0.f, 0.f, 0.f, 0.f);
            const uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x.x * inverse, x.y * inverse), __NV_SATFINITE, __NV_E4M3);
            const uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x.z * inverse, x.w * inverse), __NV_SATFINITE, __NV_E4M3);
            query[h][c] = uint32_t(lo) | uint32_t(hi) << 16;
        }
        for (int c = lane; c < ROPE; c += 32) query_rope[h][c] = real && c < rope ? in.qr[head * rope + c] : 0.f;
        if (lane == 0) query_scale[h] = scale, top[h] = -INFINITY, sums[h] = 0.f;
    }
    float acc[BATCHES][4] = {};
    __syncthreads();
    for (int tile = part.begin; tile < part.end; ++tile) {
        const int base = tile * TILE, valid = min(TILE, read.count - base);
        for (int r = warp; r < TILE; r += WARPS) {
            const bool real = r < valid;
            const int row = real ? read.at(in, base + r) : 0;
            const uint32_t* from = reinterpret_cast<const uint32_t*>(in.c + size_t(row) * latent);
            // All loads first, so that a row costs the latency of memory once.
            uint32_t codes[WORDS / 32];
            float rotary[ROPE / 32];
            const float scale = real && lane == 0 ? static_cast<const float*>(in.c_scales)[row] : 0.f;
#pragma unroll
            for (int i = 0; i < WORDS / 32; ++i) codes[i] = real && (FULL || lane + 32 * i < words) ? from[lane + 32 * i] : 0;
#pragma unroll
            for (int i = 0; i < ROPE / 32; ++i) rotary[i] = real && (FULL || lane + 32 * i < rope) ? in.kr[size_t(row) * rope + lane + 32 * i] : 0.f;
#pragma unroll
            for (int i = 0; i < WORDS / 32; ++i) key[r][lane + 32 * i] = codes[i];
#pragma unroll
            for (int i = 0; i < ROPE / 32; ++i) key_rope[r][lane + 32 * i] = rotary[i];
            if (lane == 0) key_scale[r] = scale;
        }
        __syncthreads();
        if (warp < 2) {  // each of two warps: 16 rows by the 8 heads
            const int key0 = warp * 16 + group, key1 = key0 + 8;
            float dot[4] = {};
            for (int c = offset; c < words; c += 8) {
                const uint32_t a[4] = {key[key0][c], key[key1][c], key[key0][c + 4], key[key1][c + 4]};
                const uint32_t b[2] = {query[group][c], query[group][c + 4]};
                mma(dot, a, b);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int h = offset * 2 + i;
                scores[h][key0] = dot[i] * key_scale[key0] * query_scale[h];
                scores[h][key1] = dot[i + 2] * key_scale[key1] * query_scale[h];
            }
        }
        __syncthreads();
        for (int h = warp; h < HEADS; h += WARPS) {  // a lane a row
            float rotary = 0.f;
#pragma unroll 4
            for (int d = 0; d < ROPE; ++d) rotary = fmaf(query_rope[h][d], key_rope[lane][d], rotary);
            const float logit = lane < valid ? (scores[h][lane] + rotary) * in.scale : -INFINITY;
            const float old = top[h], most = fmaxf(old, warp_max(logit)), fade = expf(old - most);
            const float e = lane < valid ? expf(logit - most) : 0.f;
            float sum = e;
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float w = e * key_scale[lane], step = warp_max(w) / 448.f;
            weight[h][lane] = __nv_cvt_float_to_fp8(step > 0.f ? w / step : 0.f, __NV_SATFINITE, __NV_E4M3);
            __syncwarp();  // the maximum is read above by all lanes
            if (lane == 0) unit[h] = step, fades[h] = fade, top[h] = most, sums[h] = sums[h] * fade + sum;
        }
        __syncthreads();
        const uint32_t* w = reinterpret_cast<const uint32_t*>(weight[group]);
        const uint32_t b[2] = {w[offset], w[offset + 4]};
#pragma unroll
        for (int i = 0; i < BATCHES; ++i) {
            const int c = (warp * BATCHES + i) * 16 + group;
            if (!FULL && c >= latent) break;
            const uint32_t a[4] = {column_word(key, c, offset), column_word(key, c + 8, offset), column_word(key, c, offset + 4),
                                   column_word(key, c + 8, offset + 4)};
            float v[4] = {};
            mma(v, a, b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int h = offset * 2 + j % 2;
                acc[i][j] = fmaf(v[j], unit[h], acc[i][j] * fades[h]);
            }
        }
        __syncthreads();
    }
    if (tid < HEADS && parts > 1 && head0 + tid < in.heads) {
        const size_t at = (size_t(token) * in.heads + head0 + tid) * parts + blockIdx.z;
        part_top[2 * at] = top[tid], part_top[2 * at + 1] = sums[tid];
    }
#pragma unroll
    for (int i = 0; i < BATCHES; ++i) {
        const int c = (warp * BATCHES + i) * 16 + group;
        if (!FULL && c >= latent) break;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h = offset * 2 + j % 2, head = head0 + h, column = c + j / 2 * 8;
            if (head >= in.heads) continue;
            if (parts == 1) {
                const float sink = in.sink[head], most = fmaxf(top[h], sink);
                const float e = top[h] == -INFINITY ? 0.f : expf(top[h] - most);
                const float total = sums[h] * e + (sink == -INFINITY ? 0.f : expf(sink - most));
                y[(size_t(token) * in.heads + head) * latent + column] = total > 0.f ? acc[i][j] * e / total : 0.f;
            } else {
                part_sum[((size_t(token) * in.heads + head) * parts + blockIdx.z) * latent + column] = acc[i][j];
            }
        }
    }
#endif
}

// ---- select --------------------------------------------------------------------------------

// Unsigned numbers in the order of the floats, -0 with 0.
__device__ __forceinline__ uint32_t ordered(float f) {
    const uint32_t u = __float_as_uint(f + 0.f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// The sum of v over the threads up to this one, and over all 256.
__device__ __forceinline__ int block_scan(int v, int* shared, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    __syncthreads();
    if (lane == 31) shared[warp] = v;
    __syncthreads();
    int before = 0, all = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < warp) before += shared[i];
        all += shared[i];
    }
    *total = all;
    return v + before;
}

// One block a token: four rounds of a radix histogram find the score of the last chosen group and how many of that score are chosen;
// a pass over the groups in order writes the list.
__global__ void __launch_bounds__(256) choose(const float* __restrict__ scores, const int* __restrict__ pos, int stride, int ratio, int top,
                                              int* __restrict__ idx) {
    PDL_WAIT();
    __shared__ int hist[256], shared[8], s_left;
    __shared__ uint32_t s_prefix;
    const int token = blockIdx.x, tid = threadIdx.x, width = (top + 1) * ratio, at = pos[token], n = at / ratio;
    const float* s = scores + size_t(token) * stride;
    int* out = idx + size_t(token) * width;
    int count = 0;  // entries before the token's own group
    if (n > top) {
        if (tid == 0) s_prefix = 0, s_left = top;
        __syncthreads();
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            for (int g = tid; g < n; g += 256) {
                const uint32_t key = ordered(s[g]);
                if (shift == 24 || key >> (shift + 8) == prefix >> (shift + 8)) atomicAdd(&hist[key >> shift & 255u], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int left = s_left, digit = 255;
                for (; hist[digit] < left; --digit) left -= hist[digit];
                s_left = left;
                s_prefix = prefix | uint32_t(digit) << shift;
            }
            __syncthreads();
        }
        const uint32_t least = s_prefix;
        const int need = s_left;  // of the groups that score exactly that
        int equal_before = 0, before = 0;
        for (int base = 0; base < n; base += 256) {
            const int g = base + tid;
            const uint32_t key = g < n ? ordered(s[g]) : 0u;
            const int more = g < n && key > least, equal = g < n && key == least;
            int equals, chosen;
            const int rank = equal_before + block_scan(equal, shared, &equals) - equal;
            const int take = more || (equal && rank < need);
            const int place = before + block_scan(take, shared, &chosen) - 1;
            if (take) {
                if (ratio == 4) {
                    reinterpret_cast<int4*>(out)[place] = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
                } else {
                    for (int j = 0; j < ratio; ++j) out[place * ratio + j] = g * ratio + j;
                }
            }
            equal_before += equals;
            before += chosen;
            __syncthreads();
        }
        count = top * ratio;
    }
    // The token's own group, or everything if nothing had to be left out; then -1.
    const int first = n > top ? n * ratio : 0;
    for (int i = count + tid; i < width; i += 256) out[i] = first + i - count <= at ? first + i - count : -1;
}

// ---- Launching -----------------------------------------------------------------------------

struct Device {
    int id = -1, major = 0, minor = 0, processors = 0;
};
const Device& current_device() {
    static thread_local Device known;
    int id = 0;
    cudaGetDevice(&id);
    if (known.id != id) {
        cudaDeviceGetAttribute(&known.major, cudaDevAttrComputeCapabilityMajor, id);
        cudaDeviceGetAttribute(&known.minor, cudaDevAttrComputeCapabilityMinor, id);
        cudaDeviceGetAttribute(&known.processors, cudaDevAttrMultiProcessorCount, id);
        known.id = id;
    }
    return known;
}

template <class... P, class... A>
void launch(void (*kernel)(P...), dim3 grid, unsigned threads, size_t shared, bool dependent, cudaStream_t stream, A... args) {
    if (g_err.size()) return;
    if (shared) {
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared));
        if (e != cudaSuccess) {
            g_err = std::string("shared memory: ") + cudaGetErrorString(e);
            return;
        }
    }
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = shared;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = dependent && current_device().major >= 9 ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&config, kernel, P(args)...);
    if (e != cudaSuccess) g_err = std::string("launch: ") + cudaGetErrorString(e);
}

int up(int a, int b) { return (a + b - 1) / b; }
int done() { return g_err.empty() ? 0 : 1; }
int refuse(const char* why) {
    g_err = why;
    return 1;
}

const char* problem(const pooled_latent_attention_input& in) {
    if (in.latent < 64 || in.latent % 64 || in.latent > LATENT) return "latent must be a multiple of 64 up to 512";
    if (in.rope < 0 || in.rope % 16 || in.rope > ROPE) return "rope must be a multiple of 16 up to 64";
    if (in.type != POOLED_LATENT_F32 && in.type != POOLED_LATENT_F16 && in.type != POOLED_LATENT_Q8_0 && in.type != POOLED_LATENT_BF16 &&
        in.type != POOLED_LATENT_FP8)
        return "unknown type of latent rows";
    if (in.m < 1 || in.heads < 1 || in.heads > 65535 || in.cap < 1 || in.k < 0 || in.window < 0) return "a size is out of range";
    return nullptr;
}

Input device_input(const pooled_latent_attention_input& a) {
    return {a.ql, a.qr, a.sink, static_cast<const char*>(a.c), a.c_scales, a.kr, a.span, a.idx, a.heads, a.latent, a.rope, a.cap, a.k, a.scale};
}

// Calls f with the row type as a template argument.
template <class F>
void with_type(int type, F&& f) {
    switch (type) {
        case POOLED_LATENT_F32: return f(std::integral_constant<int, POOLED_LATENT_F32>());
        case POOLED_LATENT_F16: return f(std::integral_constant<int, POOLED_LATENT_F16>());
        case POOLED_LATENT_Q8_0: return f(std::integral_constant<int, POOLED_LATENT_Q8_0>());
        case POOLED_LATENT_BF16: return f(std::integral_constant<int, POOLED_LATENT_BF16>());
        default: return f(std::integral_constant<int, POOLED_LATENT_FP8>());
    }
}

// Into how many parts `attend` cuts the rows of a token. A processor holds one block at a time, so the blocks run in waves; a block
// costs about half a tile to start, and joining costs a little for each part.
int attend_parts(int m, int heads, int window, int k) {
    const int64_t tiles = std::max(1, up(k ? k : window, TILE)), blocks = int64_t(m) * up(heads, HEADS), wave = std::max(1, current_device().processors);
    if (blocks > 16 * wave) return 1;  // the last wave is then a small part of the time
    int best = 1;
    double least = 0;
    for (int parts = 1; parts <= std::min<int64_t>(tiles, MAX_PARTS); ++parts) {
        const double cost = double((blocks * parts + wave - 1) / wave) * (0.45 + double((tiles + parts - 1) / parts)) + (parts > 1 ? 1.0 + 0.03 * parts : 0.0);
        if (parts == 1 || cost < least) best = parts, least = cost;
    }
    return best;
}

size_t parts_bytes(int m, int heads, int latent, int parts) {
    return parts > 1 ? size_t(m) * heads * parts * (latent + 2) * sizeof(float) : 0;
}

}  // namespace

const char* pooled_latent_attention_cuda_error() { return g_err.c_str(); }

int pooled_latent_attention_cuda_select(const float* scores, const int* pos, int m, int n, int ratio, int top, int* idx,
                                        cudaStream_t stream) {
    g_err.clear();
    if (m < 1 || m > 65535 || n < 0 || ratio < 1 || top < 1) return refuse("select: a size is out of range");
    launch(choose, dim3(m), 256, 0, true, stream, scores, pos, n, ratio, top, idx);
    return done();
}

size_t pooled_latent_attention_cuda_attend_scratch(int m, int heads, int latent, int window, int k) {
    return parts_bytes(m, heads, latent, attend_parts(m, heads, window, k));
}

int pooled_latent_attention_cuda_attend(const pooled_latent_attention_input* a, float* y, void* scratch, cudaStream_t stream) {
    g_err.clear();
    if (const char* why = problem(*a)) return refuse(why);
    const Input in = device_input(*a);
    const int parts = attend_parts(a->m, a->heads, a->window, a->k);
    const bool full = a->latent == LATENT && a->rope == ROPE, wait = a->m <= 16;
    float *top = static_cast<float*>(scratch), *sum = top + size_t(a->m) * a->heads * parts * 2;
    with_type(a->type, [&](auto type) {
        constexpr int TYPE = decltype(type)::value;
        launch(full ? (wait ? attend_tiles<TYPE, true, true> : attend_tiles<TYPE, true, false>)
                    : (wait ? attend_tiles<TYPE, false, true> : attend_tiles<TYPE, false, false>),
               dim3(a->m, up(a->heads, HEADS), parts), 256, sizeof(Shared), wait, stream, in, parts, y, top, sum);
    });
    if (parts > 1) launch(combine, dim3(a->m, a->heads), 256, 0, true, stream, in, parts, top, sum, y);
    return done();
}

size_t pooled_latent_attention_cuda_attend_fp8_scratch(int m, int heads, int latent, int parts) { return parts_bytes(m, heads, latent, parts); }

int pooled_latent_attention_cuda_attend_fp8(const pooled_latent_attention_input* a, int parts, float* y, void* scratch, cudaStream_t stream) {
    g_err.clear();
    if (const char* why = problem(*a)) return refuse(why);
    if (a->type != POOLED_LATENT_FP8) return refuse("attend_fp8 reads FP8 rows");
    if (parts < 1 || parts > MAX_PARTS) return refuse("parts must be from 1 to 96");
    const Device& card = current_device();
    if (card.major * 10 + card.minor < 89) return refuse("attend_fp8 needs compute capability 8.9 or later");
    const Input in = device_input(*a);
    float *top = static_cast<float*>(scratch), *sum = top + size_t(a->m) * a->heads * parts * 2;
    launch(a->latent == LATENT && a->rope == ROPE ? attend_tiles_fp8<true> : attend_tiles_fp8<false>, dim3(a->m, up(a->heads, HEADS), parts), 128, 0,
           true, stream, in, parts, y, top, sum);
    if (parts > 1) launch(combine, dim3(a->m, a->heads), 256, 0, true, stream, in, parts, top, sum, y);
    return done();
}
