// Reading weights: Q8_0 and Q4_K blocks (layouts: ggml's, MIT, see LICENSE) and NVFP4 codes.
#pragma once
#include "kernels.cuh"

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define FP4_CONVERSION 1
#else
#define FP4_CONVERSION 0
#endif

namespace attention_input_cuda_impl {
namespace {

__device__ __forceinline__ size_t row_bytes(int type, int h) {
    return type == AI_Q8_0 ? size_t(h) / 32 * 34 : type == AI_Q4_K ? size_t(h) / 256 * 144 : size_t(h) / 2;
}

__device__ __forceinline__ uint4 load16(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ float half_at(uint32_t bits) { return __half2float(__ushort_as_half(uint16_t(bits))); }

// A Q8_0 block, 34 bytes at an even address: the three 16-byte chunks that hold it.
struct RawQ8 {
    uint4 c[3];
};
__device__ __forceinline__ RawQ8 load_q8(const uint8_t* block) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(block) & ~uintptr_t(15));
    return {{load16(p), load16(p + 16), load16(p + 32)}};
}
// -> its 32 codes in order, and its scale.
__device__ __forceinline__ float unpack_q8(const RawQ8& raw, const uint8_t* block, uint32_t (&codes)[8]) {
    uint32_t w[12] = {raw.c[0].x, raw.c[0].y, raw.c[0].z, raw.c[0].w, raw.c[1].x, raw.c[1].y,
                      raw.c[1].z, raw.c[1].w, raw.c[2].x, raw.c[2].y, raw.c[2].z, raw.c[2].w};
    const uint32_t at = uint32_t(reinterpret_cast<uintptr_t>(block)) & 15;
    UNROLL for (int i = 0; i < 10; ++i) w[i] = at & 8 ? w[i + 2] : w[i];
    UNROLL for (int i = 0; i < 9; ++i) w[i] = at & 4 ? w[i + 1] : w[i];
    const uint32_t odd = at & 2;  // the scale is the upper half of the first word
    UNROLL for (int i = 0; i < 8; ++i) codes[i] = odd ? w[i + 1] : __funnelshift_r(w[i], w[i + 1], 16);
    return half_at(odd ? w[0] >> 16 : w[0]);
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

// 16 bytes of NVFP4 codes at p, of which `valid` exist, 8 or 16 or more; the others as zero. p is a multiple of 8.
__device__ __forceinline__ uint4 load_codes(const uint8_t* p, int valid) {
    if (valid <= 0) return make_uint4(0, 0, 0, 0);
    if ((reinterpret_cast<uintptr_t>(p) & 15) == 0 && valid >= 16) return load16(p);
    const uint2 a = *reinterpret_cast<const uint2*>(p), b = valid > 8 ? *reinterpret_cast<const uint2*>(p + 8) : make_uint2(0, 0);
    return make_uint4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float e4m3(uint32_t code) {
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3));
}
// The FP4 numbers in the lower two nibbles of v.
__device__ __forceinline__ __half2 e2m1x2(uint32_t v) {
    uint32_t h;
#if FP4_CONVERSION
    asm("{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(h) : "r"(v));
    return *reinterpret_cast<__half2*>(&h);
#else
    // moved into a float16's bits the numbers are divided by 2^14, and 0.5 is subnormal
    h = (v & 0x7) << 9 | (v & 0x8) << 12 | (v & 0x70) << 21 | (v & 0x80) << 24;
    return __hmul2(*reinterpret_cast<__half2*>(&h), __float2half2_rn(16384.f));
#endif
}

}  // namespace
}  // namespace attention_input_cuda_impl
