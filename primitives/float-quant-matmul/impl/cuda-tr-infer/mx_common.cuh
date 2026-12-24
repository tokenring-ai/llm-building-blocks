// What the kernels share.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "mx_matmul.h"

// Kernels launched with programmatic dependent launch may start while the kernel before them still runs. Each waits for it
// before it reads what that one wrote, and lets the kernel after it start.
#define WAIT()                                                          \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)

#define DEVICE __device__ __forceinline__
#define UNROLL _Pragma("unroll")

namespace mx_matmul {

// One matrix, as the kernels take it: Layout and Strips in device memory.
struct Matrix {
    const uint8_t *codes, *scales;
    int n, k, strips, groups, pitch;
};

DEVICE float e8m0(uint32_t byte) { return __uint_as_float(byte == 255 ? 0x7fc00000u : byte ? byte << 23 : 0x00400000u); }

DEVICE void load_4(uint32_t* r, const void* shared) {
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

template <Format F>
DEVICE uint8_t scale_byte(const Matrix& w, int r, int group) {
    return __ldg(w.scales + (F == MXFP4 ? (size_t(r >> 4) * w.pitch + group) * 16 + (r & 15) : size_t(r) * w.pitch + group));
}

// The codes of row r in the 16 columns from c. MXFP4: 8 bytes, in the order of the columns.
DEVICE uint32_t in_order(uint32_t p) {  // a word of a strip holds columns 0 .. 3 in the low halves of its bytes and 4 .. 7 in the high ones
    const uint32_t low = (p & 0xfu) | (p >> 4 & 0xf0u) | (p >> 8 & 0xf00u) | (p >> 12 & 0xf000u);
    const uint32_t high = (p >> 4 & 0xfu) | (p >> 8 & 0xf0u) | (p >> 12 & 0xf00u) | (p >> 16 & 0xf000u);
    return low | high << 16;
}
template <Format F>
DEVICE uint4 codes_16(const Matrix& w, int r, int c) {
    if constexpr (F == MXFP4) {
        const auto* step = reinterpret_cast<const uint32_t*>(w.codes + (size_t(r >> 4) * w.pitch * 2 + (c >> 4)) * 128) + (r & 15);
        return make_uint4(in_order(__ldg(step)), in_order(__ldg(step + 16)), 0, 0);
    } else {
        return __ldg(reinterpret_cast<const uint4*>(w.codes + (size_t(r >> 4) * w.pitch + (c >> 5)) * 512 + (r & 15) * 32 + (c & 16)));
    }
}
// As numbers. An E2M1 code, moved into the bits of an E4M3 one, is the number divided by 64.
template <Format F>
DEVICE void decode_16(uint4 v, float* q) {
    const auto two = [](uint32_t bytes, float by, float* to) {
        const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(bytes & 0xffffu), __NV_E4M3)));
        to[0] = f.x * by, to[1] = f.y * by;
    };
    if constexpr (F == MXFP8) {
        const uint32_t a[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int i = 0; i < 8; ++i) two(a[i / 2] >> (i % 2 * 16), 1.f, q + 2 * i);
    } else {
        const uint32_t a[2] = {v.x, v.y};
        UNROLL for (int i = 0; i < 8; ++i) {
            const uint32_t b = a[i / 4] >> (i % 4 * 8);
            two((b & 7u) << 2 | (b & 8u) << 4 | (b & 0x70u) << 6 | (b & 0x80u) << 8, 64.f, q + 2 * i);
        }
    }
}

constexpr size_t aligned_256(size_t n) { return (n + 255) / 256 * 256; }

// Activations as MXFP8: codes [m][32 pitch] and scale bytes [m][pitch], filled up with zeros as the weights are.
struct Rounded {
    uint8_t *codes, *scales;
    int pitch;
};


}  // namespace mx_matmul
