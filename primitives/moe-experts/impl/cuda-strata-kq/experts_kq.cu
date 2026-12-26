// Mixture-of-experts with K-quant weights and activations rounded to 8 bits, on NVIDIA's integer tensor cores.
// LOSSY: not the operation `experts` of SPEC.md but an approximation of it; experts_kq.h says what is rounded.
//
// From Strata (https://github.com/Niko1221/Strata at 464a7bde8c67caf98a65a971fa8bc9856720941c,
// engine/src/kernels/cuda/moe_tc_kq_w64.cuh, its "fast" kernels), changed as impl.json says.
//
// MIT License. Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Mark Dierolf (the plan of a batch and the launches). Full text: LICENSE.
#include "experts_kq.h"

#include <cuda_fp16.h>

#include "picks.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "The integer products with columns of 32 and cp.async need compute capability 8.0"
#endif

namespace {

using namespace moe_tr;

constexpr int TOKENS = ITEM;  // picks of an expert that a tile takes
constexpr int Q2K = 10, Q3K = 11, Q4K = 12, Q5K = 13, Q6K = 14;  // ggml's numbers

// 32 activations: codes of -127 to 127 times the scale.
struct Act {
    float scale;
    int8_t qs[32];
};
static_assert(sizeof(Act) == 36, "as the kernels index it");

// One value a lane. A NaN or an infinity stays one: it makes the scale one, and with it the results.
__device__ __forceinline__ void round_block(float v, Act& out, int lane) {
    float a = fabsf(v), bad = isfinite(v) ? 0.f : 1.f;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        bad = fmaxf(bad, __shfl_xor_sync(0xffffffffu, bad, o));
    }
    const float d = a / 127.f;
    out.qs[lane] = int8_t(d > 0.f && bad == 0.f ? __float2int_rn(v / d) : 1);
    if (d == 0.f) out.qs[lane] = 0;
    if (lane == 0) out.scale = bad != 0.f ? NAN : d;
}

__global__ void __launch_bounds__(256) round_activations(const float* __restrict__ x, size_t blocks, Act* __restrict__ out) {
    WAIT_FOR_PREVIOUS();
    const size_t b = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b < blocks) round_block(x[b * 32 + lane], out[b], lane);
}

// Rows of one expert's matrix, and where the whole tensor begins and ends: nothing outside it is read.
struct Rows {
    const uint8_t* first;
    uintptr_t lo, hi;
    __device__ bool at_edge(size_t bytes) const { return reinterpret_cast<uintptr_t>(first) + bytes + 16 > hi; }
};
__device__ __forceinline__ Rows rows_of(const uint8_t* tensor, int n, int rows, int expert, int row, size_t row_bytes) {
    const size_t matrix = size_t(rows) * row_bytes;
    return {tensor + expert * matrix + row * row_bytes, reinterpret_cast<uintptr_t>(tensor), reinterpret_cast<uintptr_t>(tensor) + n * matrix};
}

// The scale of 16 columns of a Q3_K block, 6 bits less 32.
__device__ __forceinline__ int q3k_scale(const uint8_t* scales, int i) {
    const int lo = (scales[i & 7] >> (4 * (i >> 3))) & 15, hi = (scales[8 + (i & 3)] >> (2 * (i >> 2))) & 3;
    return (lo | hi << 4) - 32;
}

__device__ __forceinline__ uint32_t fold3(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t fold2(uint32_t lo4, uint32_t scale) {
    return (lo4 & 0x03030303u) * (scale & 15u);
}

__device__ __forceinline__ float smem_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ void decode_k4_sc(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

__device__ __forceinline__ void mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

template <int GTYPE>
__device__ __forceinline__ constexpr int sb_bytes() {
    if constexpr (GTYPE == Q2K) return 84;
    else if constexpr (GTYPE == Q3K) return 110;
    else if constexpr (GTYPE == Q4K) return 144;
    else if constexpr (GTYPE == Q5K) return 176;
    else return 210;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int sb_stride() {
    if constexpr (GTYPE == Q2K) return 96;        // 6 x 16 B aligned slab covering 4-byte-aligned 84 B Q2_K
    else if constexpr (GTYPE == Q3K) return 128;  // 8 x 16 B aligned slab covering 2-byte-aligned 110 B Q3_K
    else if constexpr (GTYPE == Q4K) return 144;
    else if constexpr (GTYPE == Q5K) return 176;
    else return 224;   // 14 x 16 B aligned cp.async.cg slab covering any 2-byte-aligned 210 B Q6_K superblock
}

template <int GTYPE>
__device__ __forceinline__ constexpr bool is_unaligned() {
    return (sb_bytes<GTYPE>() & 15) != 0;
}

// Per-warp Swap-AB INT8 TC accumulate for 1 K-quant super-block (256 K-elements) across 16 rows x <=16 tokens.
// Uses 0-bank-conflict XOR-swizzled s_xq32 + transposed float s_dx[8][16] + transposed float2 s_xs[8*16].
template <int GTYPE>
__device__ __forceinline__ void mma_sb(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const float (*s_dx)[TOKENS], const float* s_xs,
    const int32_t* s_xhalf,
    int g, int tig, int r_cnt,
    float (&acc)[2][4]) {
    const bool has_nt1 = (r_cnt > 8);
    if constexpr (GTYPE == Q2K) {
        const float d0_all = smem_fp16_b2(blk0 + 80);
        const float m0_all = smem_fp16_b2(blk0 + 82);
        const float d1_all = smem_fp16_b2(blk1 + 80);
        const float m1_all = smem_fp16_b2(blk1 + 82);
        const uint8_t* sc0_p = blk0;
        const uint8_t* sc1_p = blk1;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = smem_ld32_b2(qs0_p + 32 * n + tig * 4);
            const uint32_t raw0_hi = smem_ld32_b2(qs0_p + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = smem_ld32_b2(qs1_p + 32 * n + tig * 4);
            const uint32_t raw1_hi = smem_ld32_b2(qs1_p + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const uint8_t c0_lo = sc0_p[2 * b + 0], c0_hi = sc0_p[2 * b + 1];
                const uint8_t c1_lo = sc1_p[2 * b + 0], c1_hi = sc1_p[2 * b + 1];
                const uint32_t a0 = fold2(raw0_lo >> shift, c0_lo);
                const uint32_t a2 = fold2(raw0_hi >> shift, c0_hi);
                const uint32_t a1 = fold2(raw1_lo >> shift, c1_lo);
                const uint32_t a3 = fold2(raw1_hi >> shift, c1_hi);
                const int m0_lo = (int) (c0_lo >> 4), m0_hi = (int) (c0_hi >> 4);
                const int m1_lo = (int) (c1_lo >> 4), m1_hi = (int) (c1_hi >> 4);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b][t0]);
                    const int u0_x = s_xhalf[(b * 2 + 0) * TOKENS + t0];
                    const int u1_x = s_xhalf[(b * 2 + 1) * TOKENS + t0];
                    const int u0_y = s_xhalf[(b * 2 + 0) * TOKENS + t0 + 1];
                    const int u1_y = s_xhalf[(b * 2 + 1) * TOKENS + t0 + 1];
                    acc[0][0] += dx01.x * (d0_all * (float) d[0] - m0_all * (float) (m0_lo * u0_x + m0_hi * u1_x));
                    acc[0][1] += dx01.y * (d0_all * (float) d[1] - m0_all * (float) (m0_lo * u0_y + m0_hi * u1_y));
                    acc[0][2] += dx01.x * (d1_all * (float) d[2] - m1_all * (float) (m1_lo * u0_x + m1_hi * u1_x));
                    acc[0][3] += dx01.y * (d1_all * (float) d[3] - m1_all * (float) (m1_lo * u0_y + m1_hi * u1_y));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b][t0]);
                    const int u0_x = s_xhalf[(b * 2 + 0) * TOKENS + t0];
                    const int u1_x = s_xhalf[(b * 2 + 1) * TOKENS + t0];
                    const int u0_y = s_xhalf[(b * 2 + 0) * TOKENS + t0 + 1];
                    const int u1_y = s_xhalf[(b * 2 + 1) * TOKENS + t0 + 1];
                    acc[1][0] += dx01.x * (d0_all * (float) d[0] - m0_all * (float) (m0_lo * u0_x + m0_hi * u1_x));
                    acc[1][1] += dx01.y * (d0_all * (float) d[1] - m0_all * (float) (m0_lo * u0_y + m0_hi * u1_y));
                    acc[1][2] += dx01.x * (d1_all * (float) d[2] - m1_all * (float) (m1_lo * u0_x + m1_hi * u1_x));
                    acc[1][3] += dx01.y * (d1_all * (float) d[3] - m1_all * (float) (m1_lo * u0_y + m1_hi * u1_y));
                }
            }
        }
    } else if constexpr (GTYPE == Q3K) {
        const float d0_all = -smem_fp16_b2(blk0 + 108);
        const float d1_all = -smem_fp16_b2(blk1 + 108);
        const uint8_t* sc0_p = blk0 + 96;
        const uint8_t* sc1_p = blk1 + 96;
        const uint32_t hm0_lo = smem_ld32_b2(blk0 + tig * 4);
        const uint32_t hm0_hi = smem_ld32_b2(blk0 + 16 + tig * 4);
        const uint32_t hm1_lo = smem_ld32_b2(blk1 + tig * 4);
        const uint32_t hm1_hi = smem_ld32_b2(blk1 + 16 + tig * 4);
        const uint8_t* qs0_p = blk0 + 32;
        const uint8_t* qs1_p = blk1 + 32;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = smem_ld32_b2(qs0_p + 32 * n + tig * 4);
            const uint32_t raw0_hi = smem_ld32_b2(qs0_p + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = smem_ld32_b2(qs1_p + 32 * n + tig * 4);
            const uint32_t raw1_hi = smem_ld32_b2(qs1_p + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const int s0_lo = q3k_scale(sc0_p, 2 * b + 0);
                const int s0_hi = q3k_scale(sc0_p, 2 * b + 1);
                const int s1_lo = q3k_scale(sc1_p, 2 * b + 0);
                const int s1_hi = q3k_scale(sc1_p, 2 * b + 1);
                const uint32_t r0_lo = ((raw0_lo >> shift) & 0x03030303u) | (((hm0_lo >> b) & 0x01010101u) << 2);
                const uint32_t r0_hi = ((raw0_hi >> shift) & 0x03030303u) | (((hm0_hi >> b) & 0x01010101u) << 2);
                const uint32_t r1_lo = ((raw1_lo >> shift) & 0x03030303u) | (((hm1_lo >> b) & 0x01010101u) << 2);
                const uint32_t r1_hi = ((raw1_hi >> shift) & 0x03030303u) | (((hm1_hi >> b) & 0x01010101u) << 2);
                const uint32_t a0 = fold3(r0_lo, s0_lo);
                const uint32_t a2 = fold3(r0_hi, s0_hi);
                const uint32_t a1 = fold3(r1_lo, s1_lo);
                const uint32_t a3 = fold3(r1_hi, s1_hi);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b][t0]);
                    acc[0][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[0][0]);
                    acc[0][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[0][1]);
                    acc[0][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[0][2]);
                    acc[0][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[0][3]);
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b][t0]);
                    acc[1][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[1][0]);
                    acc[1][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[1][1]);
                    acc[1][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[1][2]);
                    acc[1][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[1][3]);
                }
            }
        }
    } else if constexpr (GTYPE == Q4K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                decode_k4_sc(sc0_p, b, s0, mn0);
                decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b][t0]);
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * TOKENS + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b][t0]);
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * TOKENS + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == Q5K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4);
        const uint32_t qh0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4);
        const uint32_t qh1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4);
        const uint32_t qh1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4);
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                decode_k4_sc(sc0_p, b, s0, mn0);
                decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b][t0]);
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * TOKENS + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b][t0]);
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * TOKENS + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == Q6K) {
        const float d0_all = smem_fp16_b2(blk0 + 208);
        const float d1_all = smem_fp16_b2(blk1 + 208);
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
#pragma unroll 1
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t qh1 = smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t ql0_a = smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4);
                const uint32_t ql0_b = smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4);
                const uint32_t ql1_a = smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4);
                const uint32_t ql1_b = smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4);
#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int b32 = 4 * n + qid;
                    const int sub = 2 * b32 + half16;
                    const float dw0 = d0_all * (float) sc0_p[sub];
                    const float dw1 = d1_all * (float) sc1_p[sub];

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const int col = (half16 << 3) | (b32 ^ g);

                    {
                        const uint32_t b0 = s_xq32[(g * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 2 * tig;
                        const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b32][t0]);
                        acc[0][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[0][0]);
                        acc[0][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[0][1]);
                        acc[0][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[0][2]);
                        acc[0][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[0][3]);
                    }
                    if (has_nt1) {
                        const int tg = 8 + g;
                        const uint32_t b0 = s_xq32[(tg * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 8 + 2 * tig;
                        const float2 dx01 = *reinterpret_cast<const float2*>(&s_dx[b32][t0]);
                        acc[1][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[1][0]);
                        acc[1][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[1][1]);
                        acc[1][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[1][2]);
                        acc[1][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[1][3]);
                    }
                }
            }
        }
    }
}

// 128-bit L2-coherent cp.async.cg weight stager for 64 rows (32 rows each from base0/base1 when split, or 64 from base0)
// x 1 K-quant super-block into SMEM `s_w[64][SB_STRIDE]`.
template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void cpasync_w64(
    uint8_t* s_w, const Rows& w0, const Rows& w1, size_t row_bytes, int kb, int tid) {
    constexpr int SB_B = sb_bytes<GTYPE>();
    constexpr int SB_S = sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    constexpr bool kUnaligned = is_unaligned<GTYPE>();
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;          // 0..7
    const int hl = tid & 15;          // 0..15
    if (hl < SEGS) {
        const Rows& w = (!SPLIT_HALF || hw < 4) ? w0 : w1;
        const uint8_t* const base = w.first;
        const uintptr_t lo_end = w.lo, hi_end = w.hi;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            if constexpr (kUnaligned) {
                const uintptr_t safe16 = (lo_end + 15u) & ~uintptr_t(15);
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) hl * 16u;
                const bool full16 = (addr >= lo_end) && (addr + 16u <= hi_end);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            } else {
                const uintptr_t addr = raw + (size_t) hl * 16u;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(addr) : "memory");
            }
        }
    }
}

template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void edge_fixup(
    uint8_t* s_w, const Rows& w0, const Rows& w1, size_t row_bytes, int kb, int tid) {
    constexpr int SB_B = sb_bytes<GTYPE>();
    constexpr int SB_S = sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < SEGS) {
        const Rows& w = (!SPLIT_HALF || hw < 4) ? w0 : w1;
        const uint8_t* const base = w.first;
        const uintptr_t lo_end = w.lo, hi_end = w.hi;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) hl * 16u;
            if ((addr < lo_end) || (addr + 16u > hi_end)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + (size_t) SB_B) ? (addr + 16u) : (raw + (size_t) SB_B);
                uint8_t* dst = s_w + (size_t) sr * SB_S;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

// Stage 1: Fused GU + SwiGLU + Q8_1 quantization (32 gate + 32 up rows x <=16 tokens per tile, 128 threads/CTA).
// Double-buffers weights via cp.async.cg for Q4_K/Q5_K (23.4/27.5 KiB SMEM); single-buffers Q6_K (18.8 KiB SMEM).
template <int TG>
__global__ void __launch_bounds__(128, (TG == Q6K) ? 4 : 3) gate_up(
    const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, int n, int h, int ffn, int k, const int* __restrict__ sorted,
    const Item* __restrict__ items, const int* __restrict__ total, const Act* __restrict__ X, Act* __restrict__ hq) {
    WAIT_FOR_PREVIOUS();
    constexpr int SB_B = sb_bytes<TG>();
    constexpr int SB_S = sb_stride<TG>();
    constexpr bool kUnaligned = is_unaligned<TG>();
    constexpr int WBUFS = (TG == Q6K) ? 1 : 2;
    constexpr bool kNeedXs = (TG == Q4K || TG == Q5K);
    constexpr bool kNeedHalfXs = (TG == Q2K);

    __shared__ union {
        alignas(16) uint8_t sw[WBUFS][64 * SB_S];
        struct {
            float gate[TOKENS][32];
            float up[TOKENS][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[TOKENS * 16];
    __shared__ alignas(16) float s_dx[8][TOKENS];
    __shared__ alignas(16) float s_xs[kNeedXs ? (8 * TOKENS) : 1];
    __shared__ alignas(16) int32_t s_xhalf[kNeedHalfXs ? (8 * 2 * TOKENS) : 1];
    __shared__ int32_t s_tok[TOKENS];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1: gate [0..31], 2..3: up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int ntot = *total;
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (ffn >> 5);   // n_ff / 32
    const int n_sb = (int) (h >> 8);    // n_embd / 256
    const int nb_x = (int) (h >> 5);    // n_embd / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const Item it = items[ntile];
        const int r_cnt = it.count, r_start = it.first;

        if (tid < TOKENS) {
            s_tok[tid] = (tid < r_cnt) ? sorted[r_start + tid] / k : -1;
        }
        __syncthreads();

        const int m0 = m_tile * 32;
        const Rows w_gate = rows_of(gate, n, ffn, it.expert, m0, row_bytes);
        const Rows w_up = rows_of(up, n, ffn, it.expert, m0, row_bytes);

        if constexpr (WBUFS == 2) {
            cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, 0, tid);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const uint8_t* const w_my = (warp < 2) ? w_gate.first : w_up.first;
        const int my_r0 = (warp & 1) * 16 + g;
        const int my_r1 = my_r0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r1 * row_bytes) & 15u) : 0;
        const bool tile_has_edge = kUnaligned && (w_gate.at_edge(32 * row_bytes) || w_up.at_edge(32 * row_bytes));

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            const int cur = (WBUFS == 2) ? (kb & 1) : 0;
            if constexpr (WBUFS == 1) {
                cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, kb, tid);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            // Load <=16 tokens x 8 blocks into XOR-swizzled s_xq4 + float s_dx + s_xs / s_xhalf
            const int tk = tid >> 3;    // 0..15
            const int b8 = tid & 7;     // 0..7
            const int bs = b8 ^ (tk & 7);
            const int tok = s_tok[tk];
            if (tok >= 0) {
                const Act* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + b8;
                const float dh = xb->scale;
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(xb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * TOKENS + tk] = dh * (float) qsum;
                } else if constexpr (kNeedHalfXs) {
                    int u0 = __dp4a(0x01010101, (int) w0, 0);
                    u0 = __dp4a(0x01010101, (int) w1, u0);
                    u0 = __dp4a(0x01010101, (int) w2, u0);
                    u0 = __dp4a(0x01010101, (int) w3, u0);
                    int u1 = __dp4a(0x01010101, (int) w4, 0);
                    u1 = __dp4a(0x01010101, (int) w5, u1);
                    u1 = __dp4a(0x01010101, (int) w6, u1);
                    u1 = __dp4a(0x01010101, (int) w7, u1);
                    s_xhalf[(b8 * 2 + 0) * TOKENS + tk] = u0;
                    s_xhalf[(b8 * 2 + 1) * TOKENS + tk] = u1;
                }
            } else {
                s_dx[b8][tk] = 0.f;
                if constexpr (kNeedXs) {
                    s_xs[b8 * TOKENS + tk] = 0.0f;
                }
                if constexpr (kNeedHalfXs) {
                    s_xhalf[(b8 * 2 + 0) * TOKENS + tk] = 0;
                    s_xhalf[(b8 * 2 + 1) * TOKENS + tk] = 0;
                }
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    edge_fixup<TG, true>(u.sw[cur], w_gate, w_up, row_bytes, kb, tid);
                }
            }
            __syncthreads();

            if constexpr (WBUFS == 2) {
                if (kb + 1 < n_sb) {
                    cpasync_w64<TG, true>(u.sw[cur ^ 1], w_gate, w_up, row_bytes, kb + 1, tid);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            }

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            mma_sb<TG>(u.sw[cur] + (size_t) wr0 * SB_S + o0, u.sw[cur] + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, s_xhalf, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Write 32 gate + 32 up rows into union-shared u.epi (u.sw is dead after K loop)
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < r_cnt) { dst_mat[t0][lr0] = acc[0][0]; dst_mat[t0][lr1] = acc[0][2]; }
        if (t1 < r_cnt) { dst_mat[t1][lr0] = acc[0][1]; dst_mat[t1][lr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { dst_mat[8 + t0][lr0] = acc[1][0]; dst_mat[8 + t0][lr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { dst_mat[8 + t1][lr0] = acc[1][1]; dst_mat[8 + t1][lr1] = acc[1][3]; }
        }
        __syncthreads();

        // SwiGLU, and its results rounded to 8 bits: a warp is a block of 32.
        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = ((long long) (r_start + t) * (long long) m_tiles + (long long) m_tile) * 32LL + (long long) lane;
            round_block(hv, hq[q_idx >> 5], lane);
        }
        __syncthreads();
    }
}

// Stage 2: Swap-AB INT8 TC Down projection (64 output rows x <=16 tokens per tile, 128 threads/CTA).
template <int TD>
__global__ void __launch_bounds__(128, 4) down_project(
    const uint8_t* __restrict__ down, int n, int h, int ffn, const int* __restrict__ sorted, const Item* __restrict__ items,
    const int* __restrict__ total, const Act* __restrict__ hq, float* __restrict__ out) {
    WAIT_FOR_PREVIOUS();
    constexpr int SB_B = sb_bytes<TD>();
    constexpr int SB_S = sb_stride<TD>();
    constexpr bool kUnaligned = is_unaligned<TD>();
    constexpr bool kNeedXs = (TD == Q4K || TD == Q5K);
    constexpr bool kNeedHalfXs = (TD == Q2K);

    __shared__ union {
        alignas(16) uint8_t sw[64 * SB_S];
        alignas(16) float sout[TOKENS][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[TOKENS * 16];
    __shared__ alignas(16) float s_dx[8][TOKENS];
    __shared__ alignas(16) float s_xs[kNeedXs ? (8 * TOKENS) : 1];
    __shared__ alignas(16) int32_t s_xhalf[kNeedHalfXs ? (8 * 2 * TOKENS) : 1];
    __shared__ int32_t s_dst[TOKENS];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 64 rows
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = *total;
    const int m_tile = (int) blockIdx.x;
    const int n_sb = (int) (ffn >> 8);        // n_ff / 256
    const int nb_h = (int) (ffn >> 5);        // n_ff / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const Item it = items[ntile];
        const int r_cnt = it.count, r_start = it.first;

        if (tid < TOKENS) {
            s_dst[tid] = (tid < r_cnt) ? sorted[r_start + tid] : -1;
        }
        __syncthreads();

        const int m0 = m_tile * 64;
        const Rows w_down = rows_of(down, n, h, it.expert, m0, row_bytes);
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down.first + (size_t) wr0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down.first + (size_t) wr1 * row_bytes) & 15u) : 0;
        const bool tile_has_edge = kUnaligned && (w_down.at_edge(64 * row_bytes));

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            cpasync_w64<TD, false>(u.sw, w_down, w_down, row_bytes, kb, tid);
            asm volatile("cp.async.commit_group;" ::: "memory");

            const int tk = tid >> 3;
            const int b8 = tid & 7;
            const int bs = b8 ^ (tk & 7);
            if (tk < r_cnt) {
                const Act* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b8;
                const float dh = hb->scale;
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * TOKENS + tk] = dh * (float) qsum;
                } else if constexpr (kNeedHalfXs) {
                    int u0 = __dp4a(0x01010101, (int) w0, 0);
                    u0 = __dp4a(0x01010101, (int) w1, u0);
                    u0 = __dp4a(0x01010101, (int) w2, u0);
                    u0 = __dp4a(0x01010101, (int) w3, u0);
                    int u1 = __dp4a(0x01010101, (int) w4, 0);
                    u1 = __dp4a(0x01010101, (int) w5, u1);
                    u1 = __dp4a(0x01010101, (int) w6, u1);
                    u1 = __dp4a(0x01010101, (int) w7, u1);
                    s_xhalf[(b8 * 2 + 0) * TOKENS + tk] = u0;
                    s_xhalf[(b8 * 2 + 1) * TOKENS + tk] = u1;
                }
            } else {
                s_dx[b8][tk] = 0.f;
                if constexpr (kNeedXs) {
                    s_xs[b8 * TOKENS + tk] = 0.0f;
                }
                if constexpr (kNeedHalfXs) {
                    s_xhalf[(b8 * 2 + 0) * TOKENS + tk] = 0;
                    s_xhalf[(b8 * 2 + 1) * TOKENS + tk] = 0;
                }
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    edge_fixup<TD, false>(u.sw, w_down, w_down, row_bytes, kb, tid);
                }
            }
            __syncthreads();

            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            mma_sb<TD>(u.sw + (size_t) wr0 * SB_S + o0, u.sw + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, s_xhalf, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Union-shared coalesced float4 epilogue
        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0][0]; u.sout[t0][wr1] = acc[0][2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[0][1]; u.sout[t1][wr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { u.sout[8 + t0][wr0] = acc[1][0]; u.sout[8 + t0][wr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { u.sout[8 + t1][wr0] = acc[1][1]; u.sout[8 + t1][wr1] = acc[1][3]; }
        }
        __syncthreads();

        // 16 float4s per row (64 floats), 128 threads write 8 rows per pass
        const int total_f4 = r_cnt * 16;
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + (size_t) dst_row * (size_t) h + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
}

// ---- Launching ----

struct Scratch {
    int *sorted, *total;
    Item* items;
    Act *x, *f;
    float* out;
    size_t bytes;
};
Scratch carve(void* p, int n, int k, int h, int ffn, int m) {
    Pieces s{reinterpret_cast<uintptr_t>(p)};
    const size_t picks = size_t(m) * k;
    Scratch z;
    z.sorted = s.take<int>(picks);
    z.total = s.take<int>(1);
    z.items = s.take<Item>(picks / ITEM + n);
    z.x = s.take<Act>(size_t(m) * h / 32);
    z.f = s.take<Act>(picks * ffn / 32);
    z.out = s.take<float>(picks * h);
    z.bytes = s.used;
    return z;
}

template <int TYPE>
void products(const Card& c, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, int k, int tiles,
              const Scratch& z, cudaStream_t stream) {
    const unsigned across = unsigned(tiles < 256 ? tiles : 256);
    launch(c, gate_up<TYPE>, dim3(ffn / 32, across), 128, 0, stream, gate, up, n, h, ffn, k, z.sorted, z.items, z.total, z.x, z.f);
    launch(c, down_project<TYPE>, dim3(h / 64, across), 128, 0, stream, down, n, h, ffn, z.sorted, z.items, z.total, z.f, z.out);
}

}  // namespace

const char* moe_strata_kq_error() { return error_text; }

size_t moe_strata_kq_scratch_bytes(int n, int k, int h, int ffn, int m) { return carve(nullptr, n, k, h, ffn, m).bytes; }

int moe_strata_kq_experts(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                          const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const Card c = card();
        if (c.major < 8) throw std::runtime_error("needs compute capability 8.0");
        if (n < 1 || n > MAX_EXPERTS) throw std::runtime_error("1 to 512 experts");
        if (h < 1 || ffn < 1 || h % 256 || ffn % 256) throw std::runtime_error("h and ffn must be multiples of 256");
        if (m < 1 || k < 1 || m > 65535 || size_t(m) * k > 0x7fffffff / 2) throw std::runtime_error("1 to 65,535 tokens");
        const Scratch z = carve(scratch, n, k, h, ffn, m);
        const int picks = m * k, tiles = picks / ITEM + (picks < n ? picks : n);
        const size_t blocks = size_t(m) * h / 32;
        launch(c, round_activations, dim3(unsigned((blocks + 7) / 8)), 256, 0, stream, x, blocks, z.x);
        launch(c, make_plan, dim3(1), 512, 0, stream, idx, picks, n, z.sorted, z.items, z.total);
        switch (type) {
            case Q2K: products<Q2K>(c, gate, up, down, n, h, ffn, k, tiles, z, stream); break;
            case Q3K: products<Q3K>(c, gate, up, down, n, h, ffn, k, tiles, z, stream); break;
            case Q4K: products<Q4K>(c, gate, up, down, n, h, ffn, k, tiles, z, stream); break;
            case Q5K: products<Q5K>(c, gate, up, down, n, h, ffn, k, tiles, z, stream); break;
            case Q6K: products<Q6K>(c, gate, up, down, n, h, ffn, k, tiles, z, stream); break;
            default: throw std::runtime_error("type 10 to 14 (Q2_K to Q6_K)");
        }
        launch(c, combine, dim3(m, h / 256), 256, 0, stream, z.out, idx, weight, n, k, y, h);
    });
}
