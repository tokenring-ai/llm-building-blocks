// GGUF weights straight from their blocks, times activations of 8 bits, on the integer tensor cores.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine), a fork of Strata: src/kernels/cuda/q8_tc_gemm.cu at
// 8beb8f65497b, written by Rafid Ahsan. What was changed for llm-building-blocks is listed in impl.json. The layouts of the
// blocks, the unpacking of the scales of Q4_K and Q5_K, and the rounding of mul_q8 follow ggml (MIT, see LICENSE).
//
// `round_x` rounds the activations. `product` then has a block of threads for a tile of 64 or 128 tokens and 64 or 128 rows, and
// takes 128 columns a step. Codes are copied to shared memory a step ahead (cp.async) and never expanded there: a warp has 64 tokens
// and 16 or 32 rows and unpacks a piece of a row once for all its tokens. An integer product of 32 columns (16 for Q6_K) is below
// 2^22, so 1.5 * 2^23 added to it in the tensor core makes its bits those of a float32: no conversion is needed.
#include "int8_tiles.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <type_traits>

namespace {

enum { Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14 };

template <int TYPE>
struct Format {
    static constexpr bool offset = TYPE == Q4_K || TYPE == Q5_K;
    static constexpr int columns = TYPE == Q8_0 ? 128 : 256;  // that a step of the weights has
    static constexpr int bytes = TYPE == Q8_0 ? 4 * 34 : TYPE == Q4_K ? 144 : TYPE == Q5_K ? 176 : 210;
    static constexpr int chunks = TYPE == Q8_0 ? 9 : TYPE == Q4_K ? 9 : TYPE == Q5_K ? 11 : 14;  // of 16 bytes, wherever the step begins
    static constexpr int stride = chunks * 16;
};

constexpr int STEP = 128;  // columns of the activations

struct Args {
    const uint8_t* W;
    const int8_t* codes;  // [m][k]
    const float* scale;   // [m][k / 32]
    const float* sum;     // [m][k / 32], scale times the sum of the 32 codes
    float* y;
    int n, k, m;
};

// ---- the activations ----

// 8 threads round 32 columns; a block has 1,024 columns of one token. GGML: mul_q8, else mul_q8x1. K: by 256 columns.
template <bool GGML, bool K>
__global__ void __launch_bounds__(256) round_x(const float* __restrict__ x, int k, int8_t* __restrict__ codes, float* __restrict__ scale, float* __restrict__ sum) {
    __shared__ float peaks[8][2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, group = tid >> 6;
    const int64_t row = blockIdx.y, first = int64_t(blockIdx.x) * 1024 + tid * 4;
    const bool here = first < k;
    const float4 v4 = here ? *reinterpret_cast<const float4*>(x + row * k + first) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float v[4] = {v4.x, v4.y, v4.z, v4.w};

    float s, u;  // the scale, and what x is multiplied with
    if constexpr (GGML && K) {
        // The first of the largest magnitude, with its sign.
        float best = v[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) best = fabsf(v[i]) > fabsf(best) ? v[i] : best;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {  // lanes o apart: the lower one's comes first
            const float other = __shfl_xor_sync(0xffffffffu, best, o);
            const bool lower = !(lane & o);
            best = lower ? (fabsf(other) > fabsf(best) ? other : best) : (fabsf(best) > fabsf(other) ? best : other);
        }
        if (lane == 0) peaks[warp][0] = best;
        __syncthreads();
        const float a = peaks[2 * group][0], b = peaks[2 * group + 1][0];
        best = fabsf(b) > fabsf(a) ? b : a;
        u = best != 0.f ? -127.f / best : 0.f;
        s = best != 0.f ? 1.f / u : 0.f;
    } else {
        float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        s = a / 127.f;
        if constexpr (GGML) {
            u = s != 0.f ? 1.f / s : 0.f;
            s = __half2float(__float2half_rn(s));
        } else {
            u = a != 0.f ? 127.f / a : 0.f;
        }
    }
    int q[4], total = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float r = v[i] * u;
        q[i] = max(-128, min(127, GGML && !K ? int(roundf(r)) : __float2int_rn(r)));
        total += q[i];
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
    if (!here) return;
    *reinterpret_cast<uint32_t*>(codes + row * k + first) =
        uint32_t(uint8_t(q[0])) | uint32_t(uint8_t(q[1])) << 8 | uint32_t(uint8_t(q[2])) << 16 | uint32_t(uint8_t(q[3])) << 24;
    if ((lane & 7) == 0) {
        const int64_t at = (row * k + first) / 32;
        scale[at] = s;
        sum[at] = s * float(total);
    }
}

// ---- tensor cores and shared memory ----

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void copy16(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(shared_address(to)), "l"(from));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldmatrix(uint32_t (&r)[4], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
__device__ __forceinline__ void ldmatrix(uint32_t (&r)[2], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(at));
}

constexpr int BIAS = 0x4B400000;        // the bits of 1.5 * 2^23; plus an integer i below 2^22, those of 1.5 * 2^23 + i
constexpr float BIAS_F = 12582912.0f;

__device__ __forceinline__ void mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(BIAS));
}
__device__ __forceinline__ void mma(int (&d)[4], const uint32_t (&a)[2], uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0), "r"(BIAS));
}

// Where a byte of a token's 128 codes is: rows take turns with the order of their 16-byte pieces, so that ldmatrix meets no bank twice.
__device__ __forceinline__ int code_at(int row, int byte) { return row * STEP + (byte ^ ((row & 7) << 4)); }

__device__ __forceinline__ uint32_t load4(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t load4_even(const uint8_t* base, int off) {  // from an even address
    const uint32_t lo = load4(base + (off & ~3));
    return off & 2 ? __funnelshift_r(lo, load4(base + (off & ~3) + 4), 16) : lo;
}
__device__ __forceinline__ float half_at(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }

// ---- the product ----

template <int NR>
using Sums = float[4][NR][4];  // [16 tokens][8 rows][what a lane has of the 16 by 8 numbers]

struct Place {
    int lane, tokens, rows;  // the first token and the first row of the warp in its tile
    __device__ int group() const { return lane >> 2; }
    __device__ int byte() const { return (lane & 3) * 4; }
};

// The scales of a lane's two columns of a product, which are rows of W: `mine` is that of row group().
__device__ __forceinline__ void pair(float mine, int lane, float& s0, float& s1) {
    const int from = (lane & 3) * 8;
    s0 = __shfl_sync(0xffffffffu, mine, from);
    s1 = __shfl_sync(0xffffffffu, mine, from + 4);
}

// 32 columns: all tokens of the warp times NR * 8 rows.
template <int NR>
__device__ __forceinline__ void tiles32(uint32_t codes, const float* scale, int sub, const Place& at, const uint32_t (&b)[NR][2], const float (&s)[NR][2], Sums<NR>& acc) {
    float bias[NR][2];
#pragma unroll
    for (int r = 0; r < NR; ++r) bias[r][0] = s[r][0] * -BIAS_F, bias[r][1] = s[r][1] * -BIAS_F;
    const uint32_t from = codes + uint32_t(code_at(at.tokens + (at.lane & 15), sub * 32 + (at.lane >> 4) * 16));
    const float* own = scale + (at.tokens + at.group()) * 4 + sub;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t a[4];
        ldmatrix(a, from + t * 16 * STEP);
        const float e0 = own[t * 64], e1 = own[t * 64 + 32];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int d[4];
            mma(d, a, b[r][0], b[r][1]);
            acc[t][r][0] = fmaf(e0, fmaf(s[r][0], __int_as_float(d[0]), bias[r][0]), acc[t][r][0]);
            acc[t][r][1] = fmaf(e0, fmaf(s[r][1], __int_as_float(d[1]), bias[r][1]), acc[t][r][1]);
            acc[t][r][2] = fmaf(e1, fmaf(s[r][0], __int_as_float(d[2]), bias[r][0]), acc[t][r][2]);
            acc[t][r][3] = fmaf(e1, fmaf(s[r][1], __int_as_float(d[3]), bias[r][1]), acc[t][r][3]);
        }
    }
}

// Q8_0: `rows` has 4 blocks of 34 bytes for each row, the first at `shift` (0 or 8).
template <int SUB, int NR>
__device__ __forceinline__ void step_q8(uint32_t codes, const float* scale, const uint8_t* rows, int shift, const Place& at, Sums<NR>& acc) {
    constexpr int stride = Format<Q8_0>::stride;
    uint32_t b[NR][2];
    float s[NR][2];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const uint8_t* p = rows + (at.rows + r * 8 + at.group()) * stride + shift + SUB * 34;
        float mine;
        if constexpr (SUB & 1) {  // the codes, after the scale, are at a multiple of 4
            mine = half_at(p);
            b[r][0] = load4(p + 2 + at.byte());
            b[r][1] = load4(p + 18 + at.byte());
        } else {  // the scale is: a lane reads 2 bytes too early, and gets the rest from the next lane
            const uint32_t w0 = load4(p + at.byte()), w1 = load4(p + 16 + at.byte());
            const int last = (at.lane & 3) == 3, next = (at.lane & ~3) + ((at.lane + 1) & 3);
            mine = __half2float(__ushort_as_half(uint16_t(w0)));
            const uint32_t end = last ? *reinterpret_cast<const uint16_t*>(p + 32) : 0u;
            const uint32_t n0 = __shfl_sync(0xffffffffu, (at.lane & 3) == 0 ? w1 : w0, next), n1 = __shfl_sync(0xffffffffu, w1, next);
            b[r][0] = __funnelshift_r(w0, n0, 16);
            b[r][1] = __funnelshift_r(w1, last ? end : n1, 16);
        }
        pair(mine, at.lane, s[r][0], s[r][1]);
    }
    tiles32<NR>(codes, scale, SUB, at, b, s, acc);
}

// The 6-bit numbers of 32 columns, from the first 16 bytes of a block of Q4_K or Q5_K.
template <int HALF>
__device__ __forceinline__ int scale_of(const uint4& h, int i) {
    return HALF ? h.w >> (8 * i) & 15 | (h.y >> (8 * i + 6) & 3) << 4 : h.y >> (8 * i) & 63;
}
template <int HALF>
__device__ __forceinline__ int offset_of(const uint4& h, int i) {
    return HALF ? h.w >> (8 * i + 4) & 15 | (h.z >> (8 * i + 6) & 3) << 4 : h.z >> (8 * i) & 63;
}

// Q4_K and Q5_K: half of a block of 256 columns. `table` holds the warp's scales and offsets, unpacked, by 32 columns.
template <int TYPE, int HALF, int NR>
__device__ __forceinline__ void half_block(uint32_t codes, const float* scale, const float* sum, const uint8_t* rows, float* table, const Place& at, Sums<NR>& acc) {
    constexpr int stride = Format<TYPE>::stride, HEIGHT = NR * 8;
    constexpr bool TABLE = NR == 4;
    if (TABLE && at.lane < HEIGHT) {
        const uint4 h = *reinterpret_cast<const uint4*>(rows + (at.rows + at.lane) * stride);
        const float d = __half2float(__ushort_as_half(uint16_t(h.x))), least = __half2float(__ushort_as_half(uint16_t(h.x >> 16)));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            table[i * HEIGHT + at.lane] = d * float(scale_of<HALF>(h, i));
            table[(4 + i) * HEIGHT + at.lane] = -(least * float(offset_of<HALF>(h, i)));
        }
    }
    uint4 head[TABLE ? 1 : NR];  // with few rows a lane keeps the scales of its own, and the others ask for them
    if constexpr (TABLE) {
        __syncwarp();
    } else {
#pragma unroll
        for (int r = 0; r < NR; ++r) head[r] = *reinterpret_cast<const uint4*>(rows + (at.rows + r * 8 + at.group()) * stride);
    }
    uint32_t top[NR][2];
    if constexpr (TYPE == Q5_K) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint8_t* p = rows + (at.rows + r * 8 + at.group()) * stride + 16 + at.byte();
            top[r][0] = load4(p), top[r][1] = load4(p + 16);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b[NR][2];
        float s[NR][2];
        const float* own = sum + (at.tokens + at.group()) * 4 + i;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint8_t* p = rows + (at.rows + r * 8 + at.group()) * stride + (TYPE == Q4_K ? 16 : 48) + 32 * (2 * HALF + i / 2) + at.byte();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                b[r][j] = load4(p + 16 * j) >> (4 * (i & 1)) & 0x0f0f0f0fu;
                if constexpr (TYPE == Q5_K) b[r][j] |= (top[r][j] >> (4 * HALF + i) & 0x01010101u) << 4;
            }
            float2 d, o;
            if constexpr (TABLE) {
                d = *reinterpret_cast<const float2*>(table + i * HEIGHT + r * 8 + 2 * (at.lane & 3));
                o = *reinterpret_cast<const float2*>(table + (4 + i) * HEIGHT + r * 8 + 2 * (at.lane & 3));
            } else {
                pair(__half2float(__ushort_as_half(uint16_t(head[r].x))) * float(scale_of<HALF>(head[r], i)), at.lane, d.x, d.y);
                pair(-(__half2float(__ushort_as_half(uint16_t(head[r].x >> 16))) * float(offset_of<HALF>(head[r], i))), at.lane, o.x, o.y);
            }
            s[r][0] = d.x, s[r][1] = d.y;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float e0 = own[t * 64], e1 = own[t * 64 + 32];
                acc[t][r][0] = fmaf(e0, o.x, acc[t][r][0]);
                acc[t][r][1] = fmaf(e0, o.y, acc[t][r][1]);
                acc[t][r][2] = fmaf(e1, o.x, acc[t][r][2]);
                acc[t][r][3] = fmaf(e1, o.y, acc[t][r][3]);
            }
        }
        tiles32<NR>(codes, scale, i, at, b, s, acc);
    }
    __syncwarp();  // before the table is written again
}

// Q6_K: 16 columns of half a block. A block has 210 bytes, so each row has a shift of its own.
template <int HALF, int PIECE, int NR>
__device__ __forceinline__ void step_q6(uint32_t codes, const float* scale, const uint8_t* rows, const int (&start)[NR], const Place& at, Sums<NR>& acc) {
    constexpr int SUB = PIECE / 2, COLUMN = 16 * (PIECE & 1);
    uint32_t b[NR];
    float s[NR][2];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int p = start[r];
        const uint32_t low = load4_even(rows, p + 64 * HALF + 32 * (SUB & 1) + COLUMN + at.byte()) >> (SUB & 2) * 2 & 0x0f0f0f0fu;
        const uint32_t high = load4_even(rows, p + 128 + 32 * HALF + COLUMN + at.byte()) >> 2 * SUB & 0x03030303u;
        b[r] = (((low | high << 4) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;  // 32 less in each byte
        pair(half_at(rows + p + 208) * float(int8_t(rows[p + 192 + 8 * HALF + PIECE])), at.lane, s[r][0], s[r][1]);
    }
    const uint32_t from = codes + uint32_t(code_at(at.tokens + (at.lane & 7) + (at.lane >> 3 & 1) * 8, SUB * 32 + COLUMN));
    const float* own = scale + (at.tokens + at.group()) * 4 + SUB;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t a[2];
        ldmatrix(a, from + t * 16 * STEP);
        const float e0 = own[t * 64], e1 = own[t * 64 + 32];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int d[4];
            mma(d, a, b[r]);
            acc[t][r][0] = fmaf(__int_as_float(d[0]) - BIAS_F, e0 * s[r][0], acc[t][r][0]);
            acc[t][r][1] = fmaf(__int_as_float(d[1]) - BIAS_F, e0 * s[r][1], acc[t][r][1]);
            acc[t][r][2] = fmaf(__int_as_float(d[2]) - BIAS_F, e1 * s[r][0], acc[t][r][2]);
            acc[t][r][3] = fmaf(__int_as_float(d[3]) - BIAS_F, e1 * s[r][1], acc[t][r][3]);
        }
    }
}

// A tile of 64 * WM tokens and 32 * NR rows; 4 * WM warps.
template <int TYPE, int WM, int NR>
struct Tile {
    using F = Format<TYPE>;
    static constexpr int tokens = 64 * WM, rows = 32 * NR, threads = 128 * WM;
    static constexpr int codes = tokens * STEP, scales = tokens * 16, weights = rows * F::stride;       // bytes of one step
    static constexpr int table = F::offset && NR == 4 ? 8 * NR * 8 * 4 : 0;                                        // of one warp
    static constexpr int shared = 2 * (codes + scales * (F::offset ? 2 : 1) + weights) + 4 * WM * table;
};

template <int TYPE, int WM, int NR>
__global__ void __launch_bounds__(128 * WM, WM == 1 ? 2 : 1) product(const Args p) {
    using F = Format<TYPE>;
    using T = Tile<TYPE, WM, NR>;
    extern __shared__ __align__(128) uint8_t memory[];
    uint8_t* const s_codes = memory;
    float* const s_scale = reinterpret_cast<float*>(s_codes + 2 * T::codes);
    float* const s_sum = reinterpret_cast<float*>(s_codes + 2 * (T::codes + T::scales));  // with an offset only
    uint8_t* const s_rows = s_codes + 2 * (T::codes + T::scales * (F::offset ? 2 : 1));

    // Tiles side by side in time share what they read: 8 tiles of rows with all tokens, then the next 8.
    const int across = (p.n + T::rows - 1) / T::rows, down = (p.m + T::tokens - 1) / T::tokens;
    const int group = blockIdx.x / (8 * down), rest = blockIdx.x - group * (8 * down), wide = min(8, across - group * 8);
    const int row0 = (group * 8 + rest % wide) * T::rows, token0 = rest / wide * T::tokens;
    const int64_t row_bytes = int64_t(p.k / F::columns) * F::bytes;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const Place at = {lane, (warp >> 2) * 64, (warp & 3) * NR * 8};
    float* const table = reinterpret_cast<float*>(s_rows + 2 * T::weights + warp * T::table);

    // Tokens and rows past the end are copies of the last one, and are not stored.
    const auto load_codes = [&](int step) {
        const int stage = step & 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = tid + i * T::threads, t = piece >> 3, c = (piece & 7) * 16;
            copy16(s_codes + stage * T::codes + code_at(t, c), p.codes + int64_t(min(token0 + t, p.m - 1)) * p.k + step * STEP + c);
        }
        const int t = tid % T::tokens;
        const int64_t from = int64_t(min(token0 + t, p.m - 1)) * (p.k / 32) + step * 4;
        if (tid < T::tokens) {
            copy16(s_scale + (stage * T::tokens + t) * 4, p.scale + from);
        } else if constexpr (F::offset) {
            copy16(s_sum + (stage * T::tokens + t) * 4, p.sum + from);
        }
    };
    const auto load_rows = [&](int step) {
#pragma unroll
        for (int i = tid; i < T::rows * F::chunks; i += T::threads) {
            const int r = i / F::chunks, c = i - r * F::chunks;
            int64_t from = int64_t(min(row0 + r, p.n - 1)) * row_bytes + int64_t(step) * F::bytes;
            if constexpr (TYPE == Q8_0 || TYPE == Q6_K) from &= ~int64_t(15);  // the others have blocks of whole 16 bytes
            copy16(s_rows + (step & 1) * T::weights + r * F::stride + c * 16, p.W + from + c * 16);
        }
    };

    // gridDim.y blocks of threads share the columns, by whole 256.
    const int all = p.k / 256, share = (all + gridDim.y - 1) / gridDim.y;
    const int first = min(int(blockIdx.y) * share, all) * 2, steps = min(first + share * 2, all * 2);
    if (first == steps) return;

    // Small tiles wait for memory rather than for the tensor cores: they ask for the next step before this one has arrived.
    constexpr bool EARLY = WM == 1;
    Sums<NR> acc = {};
    load_codes(first);
    load_rows(TYPE == Q8_0 ? first : first / 2);
    commit();
    for (int step = first; step < steps; ++step) {
        const bool more = step + 1 < steps;
        const bool more_rows = TYPE == Q8_0 ? more : !(step & 1) && step + 2 < steps;  // that this step has to ask for
        if constexpr (EARLY) {
            if (more) {
                load_codes(step + 1);
                if (more_rows) load_rows(TYPE == Q8_0 ? step + 1 : step / 2 + 1);
                commit();
                wait<1>();
            } else {
                wait<0>();
            }
            __syncthreads();
        } else {
            if (TYPE != Q8_0 && (step & 1) && more) {
                wait<1>();  // the rows of the next block may still be on their way
            } else {
                wait<0>();
            }
            __syncthreads();
            if (more) load_codes(step + 1), commit();
            if (more_rows) load_rows(TYPE == Q8_0 ? step + 1 : step / 2 + 1), commit();
        }
        const uint32_t codes = shared_address(s_codes + (step & 1) * T::codes);
        const float* scale = s_scale + (step & 1) * T::tokens * 4;
        if constexpr (TYPE == Q8_0) {
            const uint8_t* rows = s_rows + (step & 1) * T::weights;
            const int shift = (step & 1) * 8;
            step_q8<0, NR>(codes, scale, rows, shift, at, acc);
            step_q8<1, NR>(codes, scale, rows, shift, at, acc);
            step_q8<2, NR>(codes, scale, rows, shift, at, acc);
            step_q8<3, NR>(codes, scale, rows, shift, at, acc);
        } else {
            const int block = step / 2, half = step & 1;
            const uint8_t* rows = s_rows + (block & 1) * T::weights;
            if constexpr (F::offset) {
                const float* sum = s_sum + (step & 1) * T::tokens * 4;
                if (half) {
                    half_block<TYPE, 1, NR>(codes, scale, sum, rows, table, at, acc);
                } else {
                    half_block<TYPE, 0, NR>(codes, scale, sum, rows, table, at, acc);
                }
            } else {
                int start[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const int row = at.rows + r * 8 + at.group();
                    start[r] = row * F::stride + int((int64_t(min(row0 + row, p.n - 1)) * row_bytes + int64_t(block) * F::bytes) & 15);
                }
                const auto pieces = [&](auto h) {
                    constexpr int H = decltype(h)::value;
                    step_q6<H, 0, NR>(codes, scale, rows, start, at, acc);
                    step_q6<H, 1, NR>(codes, scale, rows, start, at, acc);
                    step_q6<H, 2, NR>(codes, scale, rows, start, at, acc);
                    step_q6<H, 3, NR>(codes, scale, rows, start, at, acc);
                    step_q6<H, 4, NR>(codes, scale, rows, start, at, acc);
                    step_q6<H, 5, NR>(codes, scale, rows, start, at, acc);
                    step_q6<H, 6, NR>(codes, scale, rows, start, at, acc);
                    step_q6<H, 7, NR>(codes, scale, rows, start, at, acc);
                };
                if (half) {
                    pieces(std::integral_constant<int, 1>{});
                } else {
                    pieces(std::integral_constant<int, 0>{});
                }
            }
        }
        if (EARLY && more) __syncthreads();  // what was read now is written next
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int row = row0 + at.rows + r * 8 + 2 * (lane & 3);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int token = token0 + at.tokens + t * 8 + at.group();
            if (token >= p.m) continue;
            float* out = p.y + int64_t(token) * p.n + row;
            const float* v = &acc[t / 2][r][2 * (t & 1)];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (row + i >= p.n) continue;
                if (gridDim.y > 1) {
                    atomicAdd(out + i, v[i]);
                } else {
                    out[i] = v[i];
                }
            }
        }
    }
}

// ---- calls ----

thread_local char message[256];

int fail(const char* what) {
    std::snprintf(message, sizeof message, "%s", what);
    return 1;
}
int fail(const char* what, cudaError_t e) {
    std::snprintf(message, sizeof message, "%s: %s", what, cudaGetErrorString(e));
    return 1;
}

template <int TYPE, int WM, int NR>
int queue(const Args& a, int tiles, int parts, cudaStream_t stream) {
    using T = Tile<TYPE, WM, NR>;
    static std::atomic<bool> ready[64];
    int device = 0;
    cudaGetDevice(&device);
    if (device >= 64 || !ready[device].load(std::memory_order_relaxed)) {
        cudaError_t e = cudaFuncSetAttribute(product<TYPE, WM, NR>, cudaFuncAttributeMaxDynamicSharedMemorySize, T::shared);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(product<TYPE, WM, NR>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (e != cudaSuccess) return fail("shared memory", e);
        if (device < 64) ready[device].store(true, std::memory_order_relaxed);
    }
    if (parts > 1) cudaMemsetAsync(a.y, 0, size_t(a.m) * a.n * sizeof(float), stream);
    product<TYPE, WM, NR><<<dim3(tiles, parts), T::threads, T::shared, stream>>>(a);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fail("product", e);
}

template <int TYPE>
int choose(const Args& a, cudaStream_t stream) {
    int device = 0, processors = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
    const int64_t tokens = (a.m + 127) / 128, large = (a.n + 127) / 128 * tokens, medium = (a.n + 63) / 64 * tokens, small = (a.n + 63) / 64 * ((a.m + 63) / 64);
    if (small > INT32_MAX) return fail("too many tiles");
    // Large tiles read less, but leave processors idle if there are few.
    if (a.m >= 128 && a.n >= 2048 && large * 4 >= int64_t(processors) * 3) return queue<TYPE, 2, 4>(a, int(large), 1, stream);
    if (a.m >= 128 && a.n >= 256 && medium * 4 >= int64_t(processors) * 3) return queue<TYPE, 2, 2>(a, int(medium), 1, stream);
    // Too few even of the small ones: several blocks of threads share a tile's columns, and add up in y.
    int parts = 1;
    while (parts < 4 && small * parts * 2 <= 2 * int64_t(processors) && a.k / 256 >= parts * 8) parts *= 2;
    return queue<TYPE, 1, 2>(a, int(small), parts, stream);
}

bool aligned(const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

}  // namespace

extern "C" {

const char* int8_tiles_error() { return message; }

size_t int8_tiles_scratch_bytes(int k, int m) { return size_t(m) * size_t(k) / 32 * (32 + 2 * sizeof(float)); }

int int8_tiles_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, int ggml_rounding, float* y, void* scratch, cudaStream_t stream) {
    if (n < 1 || k < 256 || k % 256 || m < 1 || m > 65535) return fail("k must be a multiple of 256 and m 1 to 65,535");
    if (type != Q8_0 && type != Q4_K && type != Q5_K && type != Q6_K) return fail("type must be 8, 12, 13 or 14");
    if (!aligned(W) || !aligned(x) || !aligned(scratch)) return fail("W, x and scratch must be aligned to 16 bytes");
    const size_t groups = size_t(m) * (k / 32);
    int8_t* codes = static_cast<int8_t*>(scratch);
    float *scale = reinterpret_cast<float*>(codes + groups * 32), *sum = scale + groups;
    const dim3 grid((k + 1023) / 1024, m);
    if (!ggml_rounding)
        round_x<false, false><<<grid, 256, 0, stream>>>(x, k, codes, scale, sum);
    else if (type == Q8_0)
        round_x<true, false><<<grid, 256, 0, stream>>>(x, k, codes, scale, sum);
    else
        round_x<true, true><<<grid, 256, 0, stream>>>(x, k, codes, scale, sum);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return fail("round_x", e);
    const Args a = {W, codes, scale, sum, y, n, k, m};
    switch (type) {
        case Q8_0: return choose<Q8_0>(a, stream);
        case Q4_K: return choose<Q4_K>(a, stream);
        case Q5_K: return choose<Q5_K>(a, stream);
        default: return choose<Q6_K>(a, stream);
    }
}
}
