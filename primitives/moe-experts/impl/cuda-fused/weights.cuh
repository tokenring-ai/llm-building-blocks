// The weights of an expert's row, 32 columns at a time, straight from the checkpoint's bytes with aligned loads: as float32
// for a few tokens (`Eight`), and as what the tensor cores multiply for a batch (`Raw`: loaded first, decoded a step later).
// The layouts of the blocks are ggml's (MIT, see LICENSE).
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {

enum { Q8_0 = 8, Q4_K = 12, Q6_K = 14, NVFP4 = 100 };

// The tensor cores take the integers of Q8_0 and Q4_K, whose scales hold for 32 columns, as int8, and the weights of Q6_K and
// NVFP4, whose scales hold for 16, as float16: Q6_K's integers, and NVFP4's codes times their scales, which float16 holds exactly.
template <int F>
constexpr bool INTEGER = F == Q8_0 || F == Q4_K;

__host__ __device__ constexpr size_t row_bytes(int type, int k) {
    return type == Q8_0 ? size_t(k) / 32 * 34 : type == Q4_K ? size_t(k) / 256 * 144 : type == Q6_K ? size_t(k) / 256 * 210 : size_t(k) / 2;
}

struct Row {
    const uint8_t* data;
    const uint8_t* scale;  // NVFP4
};
template <int F>
__device__ __forceinline__ Row row_of(const uint8_t* data, const uint8_t* scale, size_t r, int k) {
    return {data + r * row_bytes(F, k), F == NVFP4 ? scale + r * (k / 16) : nullptr};
}

__device__ __forceinline__ uint4 load16(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint32_t load2(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float half_at(uint32_t bits) { return __half2float(__ushort_as_half(uint16_t(bits))); }
__device__ __forceinline__ uint32_t bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// The 34 bytes at an even address: the three 16-byte chunks that hold them.
struct Chunks {
    uint4 c[3];
};
__device__ __forceinline__ Chunks load34(const uint8_t* p) {
    const uint8_t* q = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(15));
    return {{load16(q), load16(q + 16), load16(q + 32)}};
}
// -> bytes 0 to 31 of them (FROM 0) or 2 to 33 (FROM 2) in w; returns bytes 0 and 1.
template <int FROM>
__device__ __forceinline__ uint32_t shift34(const Chunks& raw, const uint8_t* p, uint32_t (&out)[8]) {
    uint32_t w[12] = {raw.c[0].x, raw.c[0].y, raw.c[0].z, raw.c[0].w, raw.c[1].x, raw.c[1].y,
                      raw.c[1].z, raw.c[1].w, raw.c[2].x, raw.c[2].y, raw.c[2].z, raw.c[2].w};
    const uint32_t at = uint32_t(reinterpret_cast<uintptr_t>(p)) & 15;
#pragma unroll
    for (int i = 0; i < 10; ++i) w[i] = at & 8 ? w[i + 2] : w[i];
#pragma unroll
    for (int i = 0; i < 9; ++i) w[i] = at & 4 ? w[i + 1] : w[i];
    const bool odd = at & 2;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t half = __funnelshift_r(w[i], w[i + 1], 16);
        out[i] = FROM == 0 ? (odd ? half : w[i]) : (odd ? w[i + 1] : half);
    }
    return (odd ? w[0] >> 16 : w[0]) & 0xffff;
}

// Scale and minimum of sub-block i of a Q4_K block, from its first 16 bytes.
__device__ __forceinline__ void q4k_scale(uint4 head, int i, float& scale, float& minus) {
    const int sh = (i & 3) * 8;
    const uint32_t a = head.y >> sh, b = head.z >> sh, c = head.w >> sh;
    const uint32_t s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint32_t m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    scale = half_at(head.x) * float(s);
    minus = half_at(head.x >> 16) * float(m);
}

// Q6_K: a block is 128 bytes of low nibbles, 64 of upper two bits, 16 signed scales, and d. The codes of its columns
// 32 i to 32 i + 31, still with 32 added.
__device__ __forceinline__ const uint8_t* q6k_low(const uint8_t* block, int i) { return block + i / 4 * 64 + i % 2 * 32; }
__device__ __forceinline__ const uint8_t* q6k_high(const uint8_t* block, int i) { return block + 128 + i / 4 * 32; }
__device__ __forceinline__ void q6k_codes(const uint32_t (&low)[8], const uint32_t (&high)[8], int i, uint32_t (&q)[8]) {
#pragma unroll
    for (int w = 0; w < 8; ++w) q[w] = (low[w] >> (i / 2 % 2 * 4) & 0x0f0f0f0fu) | (high[w] >> (i % 4 * 2) & 0x03030303u) << 4;
}
__device__ __forceinline__ float2 q6k_scales(uint32_t two, uint32_t d) {
    return make_float2(half_at(d) * float(int8_t(two)), half_at(d) * float(int8_t(two >> 8)));
}

// The two E2M1 numbers in the lower byte of v, the low nibble first, divided by FP4_UNIT.
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
constexpr float FP4_UNIT = 1.f;
#else
constexpr float FP4_UNIT = 16384.f;  // moved into a float16's bits; 0.5 is subnormal then, and exact
#endif
__device__ __forceinline__ __half2 e2m1x2(uint32_t v) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    uint32_t h;
    asm("{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(h) : "r"(v));
#else
    const uint32_t h = (v & 0x7) << 9 | (v & 0x8) << 12 | (v & 0x70) << 21 | (v & 0x80) << 24;
#endif
    return *reinterpret_cast<const __half2*>(&h);
}
// The two E4M3 numbers in the lower two bytes of v.
__device__ __forceinline__ __half2 e4m3x2(uint32_t v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
    return __half2(h);
}

// ---- float32 ----

// Four bytes at an even address, by aligned loads.
template <int F>
__device__ __forceinline__ uint32_t load4(const uint8_t* p) {
    if constexpr (F == Q4_K || F == NVFP4) {
        return *reinterpret_cast<const uint32_t*>(p);
    } else {
        return load2(p) | load2(p + 2) << 16;
    }
}

// Eight weights of a row, from a column c that is a multiple of 8, as a lane reads them. NVFP4: without the expert's global
// scale.
template <int F>
struct Eight {
    float scale, minus;
    int8_t q[8];
    __device__ __forceinline__ void load(const Row& row, int c) {
        uint32_t w[2];
        if constexpr (F == Q8_0) {
            const uint8_t* b = row.data + size_t(c / 32) * 34;
            w[0] = load4<F>(b + 2 + c % 32), w[1] = load4<F>(b + 6 + c % 32);
            scale = half_at(load2(b));
        } else if constexpr (F == Q4_K) {
            const uint8_t* b = row.data + size_t(c / 256) * 144;
            const int j = c / 32 % 8;
            q4k_scale(load16(b), j, scale, minus);
            const uint2 two = *reinterpret_cast<const uint2*>(b + 16 + j / 2 * 32 + c % 32);
            w[0] = two.x >> (j % 2 * 4) & 0x0f0f0f0fu, w[1] = two.y >> (j % 2 * 4) & 0x0f0f0f0fu;
        } else {
            const uint8_t* b = row.data + size_t(c / 256) * 210;
            const int j = c / 32 % 8;
            const uint8_t *low = q6k_low(b, j) + c % 32, *high = q6k_high(b, j) + c % 32;
            scale = half_at(load2(b + 208)) * float(int8_t(b[192 + c % 256 / 16]));
#pragma unroll
            for (int i = 0; i < 2; ++i)
                w[i] = (load4<F>(low + 4 * i) >> (j / 2 % 2 * 4) & 0x0f0f0f0fu) | (load4<F>(high + 4 * i) >> (j % 4 * 2) & 0x03030303u) << 4;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = int8_t(int8_t(w[i / 4] >> (i % 4 * 8)) - (F == Q6_K ? 32 : 0));
    }
    __device__ __forceinline__ float dot(const float* x) const {
        float s = 0.f, sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(float(q[i]), x[i], s);
        s *= scale;
        if constexpr (F == Q4_K) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sum += x[i];
            s = fmaf(-minus, sum, s);
        }
        return s;
    }
};
template <>
struct Eight<NVFP4> {
    uint32_t q, scale;
    __device__ __forceinline__ void load(const Row& row, int c) { q = load4<NVFP4>(row.data + c / 2), scale = row.scale[c / 16]; }
    __device__ __forceinline__ float dot(const float* x) const {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(e2m1x2(q >> (8 * i) & 255u));
            s = fmaf(v.x, x[2 * i], s);
            s = fmaf(v.y, x[2 * i + 1], s);
        }
        return s * (__half22float2(e4m3x2(scale)).x * FP4_UNIT);
    }
};

// ---- For the tensor cores ----

constexpr int T_ROWS = 64;  // rows of a tile

// Decoded weights of a step. 16 more bytes a row spread a load over the banks. A weight is code * scale - minus.
template <int F>
struct Stage {
    static constexpr int STEP = INTEGER<F> ? 4 : 2;     // blocks of 32 columns
    static constexpr int WIDTH = INTEGER<F> ? 32 : 64;  // bytes of 32 columns
    uint8_t code[T_ROWS][STEP * WIDTH + 16];
    float scale[F == NVFP4 ? 1 : F == Q6_K ? 2 * STEP : STEP][T_ROWS];  // of 32 columns; Q6_K: 16
    float minus[F == Q4_K ? STEP : 1][T_ROWS];
};

// What a thread decodes in a step, STEP / 2 blocks of a row: loaded, then into shared memory. Blocks from `nb` on are zero.
template <int F>
struct Raw;

template <>
struct Raw<Q8_0> {
    Chunks c[2];
    const uint8_t* at;
    int blocks;
    __device__ __forceinline__ void load(const Row& row, int b, int nb) {
        blocks = min(2, nb - b);
        at = row.data + size_t(b) * 34;
        if (blocks > 0) c[0] = load34(at);
        if (blocks > 1) c[1] = load34(at + 34);
    }
    __device__ __forceinline__ void decode(int b, int r, Stage<Q8_0>& s) const {
        const int i = b % 4;
        uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q[8] = {};
            float d = 0.f;
            if (h < blocks) d = half_at(shift34<2>(c[h], at + 34 * h, q));
            to[2 * h] = make_uint4(q[0], q[1], q[2], q[3]);
            to[2 * h + 1] = make_uint4(q[4], q[5], q[6], q[7]);
            s.scale[i + h][r] = d;
        }
    }
};

template <>
struct Raw<Q4_K> {
    uint4 head, q[2];
    __device__ __forceinline__ void load(const Row& row, int b, int nb) {
        if (b >= nb) return;  // never: rows are whole blocks of 8
        const uint8_t* p = row.data + size_t(b / 8) * 144;
        head = load16(p);
        q[0] = load16(p + 16 + b % 8 * 16);
        q[1] = load16(p + 32 + b % 8 * 16);
    }
    __device__ __forceinline__ void decode(int b, int r, Stage<Q4_K>& s) const {
        const int i = b % 4;
        uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
        const auto low = [](uint4 v, int sh) {
            return make_uint4(v.x >> sh & 0x0f0f0f0fu, v.y >> sh & 0x0f0f0f0fu, v.z >> sh & 0x0f0f0f0fu, v.w >> sh & 0x0f0f0f0fu);
        };
        to[0] = low(q[0], 0), to[1] = low(q[1], 0);
        to[2] = low(q[0], 4), to[3] = low(q[1], 4);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float d, m;
            q4k_scale(head, b % 8 + h, d, m);
            s.scale[i + h][r] = d;
            s.minus[i + h][r] = m;
        }
    }
};

template <>
struct Raw<Q6_K> {
    Chunks low, high;
    const uint8_t* block;
    uint32_t two, d;
    __device__ __forceinline__ void load(const Row& row, int b, int nb) {
        if (b >= nb) return;  // never, as above
        block = row.data + size_t(b / 8) * 210;
        low = load34(q6k_low(block, b % 8));
        high = load34(q6k_high(block, b % 8));
        two = load2(block + 192 + b % 8 * 2);
        d = load2(block + 208);
    }
    __device__ __forceinline__ void decode(int b, int r, Stage<Q6_K>& s) const {
        const int i = b % 2;
        uint32_t l[8], h[8], q[8];
        shift34<0>(low, q6k_low(block, b % 8), l);
        shift34<0>(high, q6k_high(block, b % 8), h);
        q6k_codes(l, h, b % 8, q);
        uint32_t w[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {  // 0x6600 is 1536 as float16, whose last place is 1
            const uint32_t two = q[j / 2] >> (j % 2 * 16), v = 0x66006600u | (two & 0xff) | (two & 0xff00) << 8;
            w[j] = bits(__hsub2(*reinterpret_cast<const __half2*>(&v), __float2half2_rn(1568.f)));
        }
        uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 64);
#pragma unroll
        for (int j = 0; j < 4; ++j) to[j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
        const float2 v = q6k_scales(two, d);
        s.scale[2 * i][r] = v.x;
        s.scale[2 * i + 1][r] = v.y;
    }
};

template <>
struct Raw<NVFP4> {
    uint4 q;
    uint32_t two;
    __device__ __forceinline__ void load(const Row& row, int b, int nb) {
        q = b < nb ? load16(row.data + size_t(b) * 16) : make_uint4(0, 0, 0, 0);
        two = b < nb ? load2(row.scale + size_t(b) * 2) : 0;
    }
    __device__ __forceinline__ void decode(int b, int r, Stage<NVFP4>& s) const {
        const uint32_t v[4] = {q.x, q.y, q.z, q.w};
        const __half2 both = e4m3x2(two), unit = __float2half2_rn(FP4_UNIT);  // back to its size first: a scale of up to 448 times 2^14 is no float16
        const __half2 scale[2] = {__low2half2(both), __high2half2(both)};
        uint32_t w[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            __half2 q = e2m1x2(v[j / 4] >> (j % 4 * 8) & 255);
            if constexpr (FP4_UNIT != 1.f) {
                q = __hmul2(q, unit);
            }
            w[j] = bits(__hmul2(q, scale[j / 8]));
        }
        uint4* to = reinterpret_cast<uint4*>(s.code[r] + b % 2 * 64);
#pragma unroll
        for (int j = 0; j < 4; ++j) to[j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
    }
};

}  // namespace
