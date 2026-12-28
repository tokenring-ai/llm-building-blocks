// What the files of kernels share. Not part of the interface.
#pragma once
#include "dense_ffn_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdexcept>
#include <string>

#define UNROLL _Pragma("unroll")

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT waits for that one's writes and then lets the
// next one in. On older cards both compile to a plain launch.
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

namespace dense_ffn_cuda_impl {

enum { Q8_0 = DFF_Q8_0, Q4_K = DFF_Q4_K, BF16 = DFF_BF16, NVFP4 = DFF_NVFP4 };

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int attribute(cudaDeviceAttr a);  // of the current device; the common ones are asked for once

void allow_shared(const void* kernel, int bytes);  // more than the usual 48 KiB; set once for a device

template <class... KArgs, class... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, cudaStream_t stream, Args... args) {
    if (shared > 32 << 10) allow_shared((const void*)kernel, int(shared));
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = attribute(cudaDevAttrComputeCapabilityMajor) >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }

// ---- Arithmetic between the products ----

struct Activation {
    int act;
    float limit;
};

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

// min and max that keep a NaN, where fminf and fmaxf return the other number.
__device__ __forceinline__ float at_most(float v, float limit) { return v > limit ? limit : v; }
__device__ __forceinline__ float at_least(float v, float limit) { return v < limit ? limit : v; }

// No form of the GELU as 1 + something: that would lose the digits of a gate far below 0.
__device__ __forceinline__ float activate(const Activation& a, float g, float u) {
    if (a.act >= DFF_SILU_CLAMPED) u = at_most(at_least(u, -a.limit), a.limit);
    switch (a.act) {
        case DFF_SILU: return g * sigmoid(g) * u;
        case DFF_GELU: return g * normcdff(g) * u;
        case DFF_GELU_TANH: return g * sigmoid(1.5957691216057308f * (g + 0.044715f * g * g * g)) * u;
        case DFF_SILU_CLAMPED: g = at_most(g, a.limit); return g * sigmoid(g) * u;
        case DFF_SILU_CLAMPED_AFTER: return at_most(g * sigmoid(g), a.limit) * u;
        default: g = at_most(g, a.limit); return g * sigmoid(1.702f * g) * (u + 1.f);
    }
}

__device__ __forceinline__ float to_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float warp_sum(float v) {
    UNROLL for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    UNROLL for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// ---- Reading weights ----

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

__device__ __forceinline__ float e4m3(uint32_t code) {
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3));
}
// The FP4 numbers in the lower two nibbles of v.
__device__ __forceinline__ __half2 e2m1x2(uint32_t v) {
    uint32_t h;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm("{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(h) : "r"(v));
    return *reinterpret_cast<__half2*>(&h);
#else
    // moved into a float16's bits the numbers are divided by 2^14, and 0.5 is subnormal
    h = (v & 0x7) << 9 | (v & 0x8) << 12 | (v & 0x70) << 21 | (v & 0x80) << 24;
    return __hmul2(*reinterpret_cast<__half2*>(&h), __float2half2_rn(16384.f));
#endif
}

template <int F>
__host__ __device__ constexpr size_t row_bytes(int k) {
    return F == Q8_0 ? size_t(k) / 32 * 34 : F == Q4_K ? size_t(k) / 256 * 144 : F == NVFP4 ? size_t(k) / 2 : size_t(k) * 2;
}

// ---- The pieces ----

// What a call is made of, after its arguments were checked.
struct Call {
    dff_block b;
    const float *x, *residual;
    int m;
    bool rounded;
    float* y;
    uint8_t* scratch;
    cudaStream_t s;
};

// dense_ffn_rows.cu: one token, or two of bfloat16. Two launches.
bool rows_take(const dff_block& b, int m, bool rounded);
void rows(const Call& c);
size_t rows_scratch_bytes(const dff_block& b, int m);

// dense_ffn_batch.cu: more. Five launches: x split into numbers the tensor cores can multiply, the products with gate and up, the
// activation and its split, the product with down, the output.
void batch(const Call& c);
size_t batch_scratch_bytes(const dff_block& b, int m, bool rounded);

// dense_ffn_tiles_bf16.cu: x [rows][k] bfloat16 times one or two matrices [n][k] of bfloat16 -> sums [matrix][split][rows][n].
// Returns the number of splits; the caller adds them.
int tiles_bf16(const uint16_t* x, int rows, const uint16_t* const* W, int matrices, int n, int k, float* sums, uint8_t* work, cudaStream_t s);
int most_splits_bf16(int rows, int matrices, int n, int k);
size_t tiles_bf16_work_bytes();

}  // namespace dense_ffn_cuda_impl
