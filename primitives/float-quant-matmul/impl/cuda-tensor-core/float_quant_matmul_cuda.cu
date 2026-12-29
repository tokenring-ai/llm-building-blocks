// See float_quant_matmul_cuda.h.
//
// - One token: `rows_f32`, float32 multiply-adds. A block of threads takes 4 rows of W, a warp every
//   8th group of 256 columns, a lane 32 columns.
// - More: `tile`, 64 rows by up to 64 tokens on the tensor cores, in one of three kinds:
//     HALF   float16 x float16: W decoded to float16, scales of NVFP4 included, without rounding; for
//            `mul` each activation is the sum of two float16 (`prepare`), so two products a tile
//     E4M3   FP8 x FP8, both as they are
//     NVF4   FP4 x FP4 with both sides' FP8 scales applied by the tensor core
//
// A floating-point tensor core truncates when it adds to its accumulator: over thousands of columns
// that drifts (measured: 1.7e-5 of the result at 12,288 columns, 3e-7 when it starts again every 64 to 256).
// So each sum over 128 columns starts at zero, and they are added in float32.
#include "float_quant_matmul_cuda.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdexcept>
#include <string>
#include <utility>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits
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

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(FQM_NO_FP4)
#define FP4_CORES 1
#else
#define FP4_CORES 0
#endif

namespace {

enum { NVFP4 = FQM_NVFP4, FP8_TENSOR = FQM_FP8_TENSOR, FP8_ROW = FQM_FP8_ROW, FP8_BLOCK = FQM_FP8_BLOCK };
enum Kind { HALF, E4M3, NVF4 };
constexpr int SEG = 128;  // columns of a segment

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int attribute(cudaDeviceAttr a) {
    int dev = 0, v = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&v, a, dev), "cudaDeviceGetAttribute");
    return v;
}
int capability() { return attribute(cudaDevAttrComputeCapabilityMajor) * 10 + attribute(cudaDevAttrComputeCapabilityMinor); }

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, cudaStream_t stream, Args&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = attribute(cudaDevAttrComputeCapabilityMajor) >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- Reading codes ----

// 16 bytes at p, those from `valid` on as zero. Only 16-byte pieces with a valid byte are read.
// ALIGNED: p is a multiple of 16.
template <bool ALIGNED>
__device__ __forceinline__ uint4 load16(const uint8_t* p, int valid) {
    if (valid <= 0) return make_uint4(0, 0, 0, 0);
    uint4 v;
    if (ALIGNED) {
        v = *reinterpret_cast<const uint4*>(p);
    } else {
        const uint32_t at = uint32_t(reinterpret_cast<uintptr_t>(p)) & 15;
        const uint4* q = reinterpret_cast<const uint4*>(p - at);
        const uint4 a = q[0], b = at + min(valid, 16) > 16 ? q[1] : make_uint4(0, 0, 0, 0);
        uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 6; ++i) w[i] = at & 8 ? w[i + 2] : w[i];
#pragma unroll
        for (int i = 0; i < 5; ++i) w[i] = at & 4 ? w[i + 1] : w[i];
        const uint32_t sh = (at & 3) * 8;
        v = make_uint4(__funnelshift_r(w[0], w[1], sh), __funnelshift_r(w[1], w[2], sh), __funnelshift_r(w[2], w[3], sh), __funnelshift_r(w[3], w[4], sh));
    }
    if (valid < 16) {
        const auto keep = [&](uint32_t w, int i) { return valid >= 4 * i + 4 ? w : valid <= 4 * i ? 0u : w & ((1u << (valid - 4 * i) * 8) - 1); };
        v = make_uint4(keep(v.x, 0), keep(v.y, 1), keep(v.z, 2), keep(v.w, 3));
    }
    return v;
}

__device__ __forceinline__ float e4m3(uint32_t code) {
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3));
}
// The FP8 numbers in the lower two bytes of v.
__device__ __forceinline__ __half2 e4m3x2(uint32_t v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
    return __half2(h);
}
// The FP4 numbers in the lower two nibbles of v.
__device__ __forceinline__ __half2 e2m1x2(uint32_t v) {
    uint32_t h;
#if FP4_CORES
    asm("{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(h) : "r"(v));
    return *reinterpret_cast<__half2*>(&h);
#else
    // moved into a float16's bits the numbers are divided by 2^14, and 0.5 is subnormal
    h = (v & 0x7) << 9 | (v & 0x8) << 12 | (v & 0x70) << 21 | (v & 0x80) << 24;
    return __hmul2(*reinterpret_cast<__half2*>(&h), __float2half2_rn(16384.f));
#endif
}
__device__ __forceinline__ uint32_t bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// ---- One token ----

constexpr int F_ROWS = 4, F_WARPS = 8;

// Grid (n / 4, m). A lane multiplies 32 columns of one row at a time. The 256 activations of the warp's
// step are copied to shared memory first, in the order that lets every load use all of its banks.
template <int F, bool ALIGNED>
__global__ void __launch_bounds__(F_WARPS * 32) rows_f32(fqm_matrix w, const float* __restrict__ x0, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    __shared__ __align__(16) float4 xs[F_WARPS][64];  // [i * 8 + piece]
    __shared__ float part[F_WARPS][F_ROWS];
    const int n = w.n, k = w.k;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, piece = lane & 7;
    const int r0 = blockIdx.x * F_ROWS, r = min(r0 + (lane >> 3), n - 1);
    const float* x = x0 + size_t(blockIdx.y) * k;
    const uint8_t* row = w.W + size_t(r) * (F == NVFP4 ? k / 2 : k);
    float sum = 0.f;

    for (int j0 = warp * 256; j0 < k; j0 += F_WARPS * 256) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int e = lane + 32 * h, at = j0 + 4 * e;  // columns at .. at + 3
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (at + 4 <= k && (k & 3) == 0) {
                v = *reinterpret_cast<const float4*>(x + at);
            } else {
                if (at < k) v.x = x[at];
                if (at + 1 < k) v.y = x[at + 1];
                if (at + 2 < k) v.z = x[at + 2];
                if (at + 3 < k) v.w = x[at + 3];
            }
            xs[warp][e % 8 * 8 + e / 8] = v;
        }
        __syncwarp();
        const int c = j0 + 32 * piece;
        if (c < k) {
            const auto four = [&](float s, int i, float a, float b, float d, float e) {
                const float4 v = xs[warp][i * 8 + piece];
                return fmaf(e, v.w, fmaf(d, v.z, fmaf(b, v.y, fmaf(a, v.x, s))));
            };
            if constexpr (F == NVFP4) {
                const uint4 q4 = load16<ALIGNED>(row + c / 2, (k - c) / 2);
                const uint32_t q[4] = {q4.x, q4.y, q4.z, q4.w};
                const uint8_t* s = w.scale8 + size_t(r) * (k / 16) + c / 16;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (c + 16 * h >= k) break;
                    float b = 0.f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t v = q[2 * h + i / 2] >> (i % 2 * 16);
                        const __half2 lo = e2m1x2(v & 255), hi = e2m1x2(v >> 8 & 255);
                        b = four(b, 4 * h + i, __low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi));
                    }
                    sum = fmaf(b, e4m3(s[h]), sum);
                }
            } else {
                float b = 0.f;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 q4 = load16<ALIGNED>(row + c + 16 * h, k - c - 16 * h);
                    const uint32_t q[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half2 lo = e4m3x2(q[i] & 0xffff), hi = e4m3x2(q[i] >> 16);
                        b = four(b, 4 * h + i, __low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi));
                    }
                }
                sum = F == FP8_BLOCK ? fmaf(b, w.scale[size_t(r / 128) * divide_up(k, 128) + c / 128], sum) : sum + b;
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int o = 1; o < 8; o *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (piece == 0) part[warp][lane >> 3] = sum;
    __syncthreads();
    if (threadIdx.x < F_ROWS && r0 + int(threadIdx.x) < n) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < F_WARPS; ++i) s += part[i][threadIdx.x];
        const int at = r0 + threadIdx.x;
        y[size_t(blockIdx.y) * ldy + at] = F == NVFP4 ? s / w.global_scale : F == FP8_BLOCK ? s : s * w.scale[F == FP8_ROW ? at : 0];
    }
}

// ---- Activations ----

// v at the nearest number with MANTISSA bits and the smallest normal exponent LOWEST, halves to even:
// adding 2^(exponent + 23 - MANTISSA) leaves no room for the others. v >= 0.
template <int MANTISSA, int LOWEST>
__device__ __forceinline__ float nearest(float v) {
    const uint32_t exponent = max(__float_as_uint(v) & 0x7f800000u, uint32_t(127 + LOWEST) << 23);
    const float big = __uint_as_float(exponent + (uint32_t(23 - MANTISSA) << 23));
    return (v + big) - big;
}
// The codes of such numbers: moved to where a float32 has the same exponent bits.
__device__ __forceinline__ uint32_t e4m3_code(float v) { return __float_as_uint(v * 0x1p-120f) >> 20; }
__device__ __forceinline__ uint32_t e2m1_code(float v) { return __float_as_uint(v * 0x1p-126f) >> 22; }

__device__ __forceinline__ float warp_max(float v, int first) {
    for (int o = first; o; o /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Over each 128 threads of a block of 256.
__device__ __forceinline__ float segment_max(float v) {
    __shared__ float most[8];
    v = warp_max(v, 16);
    if ((threadIdx.x & 31) == 0) most[threadIdx.x >> 5] = v;
    __syncthreads();
    const float* s = most + (threadIdx.x >> 7) * 4;
    return fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
}

// The activation v of a thread, rounded: v ~ scale * value, value >= 0 an FP8 or FP4 number. For NVFP4
// `scale8` is the FP8 part of the scale. `x_scale` as the caller gave it; for FP8_ROW the token's largest.
struct Rounded {
    float value, scale, scale8;
};
template <int F>
__device__ __forceinline__ Rounded round_activation(float v, float x_scale) {
    const float a = fabsf(v);
    Rounded r = {0.f, 0.f, 0.f};
    if (F == NVFP4) {
        r.scale8 = nearest<3, -6>(fminf(warp_max(a, 8) / 6.f * x_scale, 448.f));
        r.scale = r.scale8 / x_scale;
    } else {
        r.scale = F == FP8_TENSOR ? x_scale : (F == FP8_ROW ? x_scale : segment_max(a)) / 448.f;
    }
    if (r.scale > 0.f) r.value = F == NVFP4 ? nearest<1, 0>(fminf(a / r.scale, 6.f)) : nearest<3, -6>(fminf(a / r.scale, 448.f));
    return r;
}

// FP8_ROW: the largest magnitude of each token.
__global__ void __launch_bounds__(256) row_peaks(const float* __restrict__ x, int k, float* __restrict__ peak) {
    PDL_WAIT();
    __shared__ float most[8];
    float v = 0.f;
    for (int j = threadIdx.x; j < k; j += 256) v = fmaxf(v, fabsf(x[size_t(blockIdx.x) * k + j]));
    v = warp_max(v, 16);
    if ((threadIdx.x & 31) == 0) most[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) v = fmaxf(v, most[i]);
        peak[blockIdx.x] = v;
    }
}

// mul_quant for one token: the rounded activations as float32, for rows_f32.
template <int F>
__global__ void __launch_bounds__(256) rounded_f32(const float* __restrict__ x, int k, float x_scale, const float* __restrict__ peak, float* __restrict__ out) {
    PDL_WAIT();
    const int j = blockIdx.x * 256 + threadIdx.x;
    const size_t row = size_t(blockIdx.y) * k;
    const float v = j < k ? x[row + j] : 0.f;
    const Rounded r = round_activation<F>(v, F == FP8_ROW ? peak[blockIdx.y] : x_scale);
    if (j < k) out[row + j] = copysignf(r.value * r.scale, v);
}

// The tiles' activations, by 8 tokens and segment: the fragments of B, 8 bytes for each lane, product and
// part, in the order the lanes take them; and 16 words: a float scale for each token, or for NVF4 the
// FP8 scales of each token's two times 64 columns. For `mul` 8 more floats: see take_large.
__host__ __device__ constexpr int products(Kind kind) { return kind == HALF ? 8 : kind == E4M3 ? 4 : 2; }  // of 128 columns
struct Input {
    uint8_t* fragment;
    float* scale;
};
size_t input_bytes(int k, int m, int each) { return size_t(divide_up(m, 8)) * divide_up(k, SEG) * (each * 256 + 64); }
Input carve(void* scratch, int k, int m, int each) {
    uint8_t* p = static_cast<uint8_t*>(scratch);
    return {p, reinterpret_cast<float*>(p + size_t(divide_up(m, 8)) * divide_up(k, SEG) * each * 256)};
}

// The few activations of a segment beside which the others would lose digits: two float16 have all digits of a number down to 2^-26 of the
// largest, and few far below. It shows where a huge activation meets only zeros. While more than half of those that are not 0 are less
// than 2^-20 of the largest, it is taken out with what is close to it (0 in `v` then, and `top` the largest of the others), and the tiles
// add its products in float32. Returns the smallest that was taken: all from there on were. Infinity: none.
//
// Only if no more than 8 of the 128 reach a 32nd of the largest: beside numbers that are nearly nothing the ordinary ones are no outliers.
__device__ __forceinline__ float take_large(float& v, float& top) {
    const auto small = [&] { return v != 0.f && top <= 3.4e38f && fabsf(v) < top * 0x1p-20f; };
    float from = INFINITY;
    if (!__syncthreads_or(small())) return from;
    int some = 0;
    for (bool first = true;; first = false) {
        // How many are not 0, how many of these are small, and how many near the largest: 10 bits each
        __shared__ uint32_t part[8];
        const int warp = threadIdx.x >> 5;
        const uint32_t n = __popc(__ballot_sync(0xffffffffu, v != 0.f)) | __popc(__ballot_sync(0xffffffffu, small())) << 10 |
                           __popc(__ballot_sync(0xffffffffu, fabsf(v) >= top * 0x1p-5f)) << 20;
        if ((threadIdx.x & 31) == 0) part[warp] = n;
        __syncthreads();
        const uint32_t all = part[warp & 4] + part[(warp & 4) + 1] + part[(warp & 4) + 2] + part[(warp & 4) + 3];
        if (first) some = all & 1023;
        const bool again = 2 * int(all >> 10 & 1023) > some && all >> 20 <= 8;
        if (!__syncthreads_or(again)) break;
        if (again) from = top * 0.125f;
        if (again && fabsf(v) >= from) v = 0.f;
        top = segment_max(fabsf(v));
    }
    return from;
}

// Block (k / 256, tokens rounded up to 8): a thread a column.
// PARTS 2, for `mul`: x = (a + b / 2^11) * scale, a and b float16 and scale a power of two, with the largest
// a of the segment at least 2^14. PARTS 1, for `mul_quant`: the rounded activation, times its FP8 scale for
// NVFP4 as float16.
template <int F, Kind KIND, int PARTS>
__global__ void __launch_bounds__(256) prepare(const float* __restrict__ x, int k, int m, float x_scale, const float* __restrict__ peak, Input out) {
    PDL_WAIT();
    constexpr int WIDTH = SEG / products(KIND), EACH = products(KIND) * PARTS;
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, c = j % SEG;
    float v = j < k && t < m ? x[size_t(t) * k + j] : 0.f;
    float part[2] = {0.f, 0.f}, scale, taken = INFINITY;
    uint32_t code = 0, scale8 = 0;
    if constexpr (PARTS == 2) {
        float top = segment_max(fabsf(v));
        taken = take_large(v, top);
        // in two steps, for neither power of two need be a float32
        const int e = top > 0.f && top <= 3.4e38f ? 14 - ilogbf(top) : 0;
        const float a = scalbnf(v, e);
        part[0] = fabsf(a) < 0x1p-14f ? 0.f : __half2float(__float2half_rn(a));
        part[1] = (a - part[0]) * 2048.f;
        scale = scalbnf(1.f, -e);
    } else {
        const Rounded r = round_activation<F>(v, F == FP8_ROW ? (t < m ? peak[t] : 0.f) : x_scale);
        scale = F == NVFP4 ? 1.f : r.scale;
        part[0] = copysignf(F == NVFP4 ? r.value * r.scale8 : r.value, v);
        code = KIND == NVF4 ? e2m1_code(r.value) | (v < 0.f ? 8 : 0) : e4m3_code(r.value) | (v < 0.f ? 128 : 0);
        scale8 = e4m3_code(r.scale8);
    }
    if (j / SEG >= divide_up(k, SEG)) return;  // whole warps
    const size_t at = size_t(t / 8) * divide_up(k, SEG) + j / SEG;
    const int token = t % 8, u = c % WIDTH, quarter = WIDTH / 8;  // a lane has a quarter of each half of the columns
    const int lane = token * 4 + u % (WIDTH / 2) / quarter, half = u / (WIDTH / 2), in = u % quarter;
    uint8_t* to = out.fragment + (at * EACH + c / WIDTH * PARTS) * 256 + lane * 8 * PARTS + half * 4;
    if constexpr (KIND == HALF) {
#pragma unroll
        for (int p = 0; p < PARTS; ++p) reinterpret_cast<uint16_t*>(to + 8 * p)[in] = __half_as_ushort(__float2half_rn(part[p]));
    } else if constexpr (KIND == E4M3) {
        to[in] = uint8_t(code);
    } else {
        const uint32_t next = __shfl_xor_sync(0xffffffffu, code, 1);
        if (in % 2 == 0) to[in / 2] = uint8_t(code | next << 4);
        if (c % 16 == 0) reinterpret_cast<uint8_t*>(out.scale + at * 16 + c / 64 * 8 + token)[c % 64 / 16] = uint8_t(scale8);
    }
    if (KIND != NVF4 && c == 0) {
        out.scale[at * 16 + token] = scale;
        if (PARTS == 2) out.scale[at * 16 + 8 + token] = taken;
    }
}

// ---- Tiles ----

// c += a (16 rows) . b (8 columns), over 16, 32 or 64 columns of W. The layouts of the fragments are the
// PTX manual's for mma.m16n8k16 (.f16), .m16n8k32 (.e4m3) and .m16n8k64 (.e2m1).
template <Kind KIND>
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint2 b, uint32_t scale_a, uint32_t scale_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (KIND == HALF) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    } else if constexpr (KIND == E4M3) {
#if __CUDA_ARCH__ >= 890
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
        __trap();
#endif
    } else {
#if FP4_CORES
        asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(scale_a), "r"(scale_b), "h"(uint16_t(0)));
#else
        __trap();
#endif
    }
#else
    __trap();
#endif
}

// A tile takes ROWS rows and goes through the columns by segments, of which each of its 128 threads
// decodes 64 columns of a row. Its four warps are ACROSS side by side, each with H times 16 rows and
// G times 8 tokens. Every warp reads its activations itself, and that is most of the memory traffic:
// for many tokens ACROSS is 4, so that a tile reads each only once.
constexpr int ROWS = 64;

template <Kind KIND>
struct alignas(16) Stage {
    uint8_t code[ROWS][products(KIND) * 32 + 16];  // 16 more spread a load over the banks
    uint32_t scale8[KIND == NVF4 ? ROWS : 1][2];
};

// The 64 columns a thread decodes in a segment: as loaded, then into shared memory.
struct Raw {
    uint4 q[4];
    uint32_t scale8;
};
template <int F, bool ALIGNED>
__device__ __forceinline__ void load(Raw& raw, const fqm_matrix& w, int r, int j) {
    const int valid = r < w.n ? w.k - j : 0;
    if constexpr (F == NVFP4) {
        const uint8_t* p = w.W + (size_t(r) * w.k + j) / 2;
        raw.q[0] = load16<ALIGNED>(p, valid / 2);
        raw.q[1] = load16<ALIGNED>(p + 16, valid / 2 - 16);
        const uint8_t* s = w.scale8 + (size_t(r) * w.k + j) / 16;
        raw.scale8 = 0;
        if (w.k % 64 == 0) {
            if (valid > 0) raw.scale8 = *reinterpret_cast<const uint32_t*>(s);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (16 * i < valid) raw.scale8 |= uint32_t(s[i]) << (8 * i);
        }
    } else {
        const uint8_t* p = w.W + size_t(r) * w.k + j;
#pragma unroll
        for (int i = 0; i < 4; ++i) raw.q[i] = load16<ALIGNED>(p + 16 * i, valid - 16 * i);
    }
}
template <int F, Kind KIND>
__device__ __forceinline__ void decode(const Raw& raw, int r, int half, Stage<KIND>& s) {
    uint4* to = reinterpret_cast<uint4*>(s.code[r] + half * products(KIND) * 16);
    if constexpr (KIND == NVF4) {
        to[0] = raw.q[0], to[1] = raw.q[1];
        s.scale8[r][half] = raw.scale8;
    } else if constexpr (KIND == E4M3) {
#pragma unroll
        for (int i = 0; i < 4; ++i) to[i] = raw.q[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {  // 8 numbers
            uint32_t h[4];
            if constexpr (F == NVFP4) {
                const uint4 q = raw.q[i / 4];
                const uint32_t v = i % 4 == 0 ? q.x : i % 4 == 1 ? q.y : i % 4 == 2 ? q.z : q.w;
                const __half2 by = __float2half2_rn(e4m3(raw.scale8 >> (i / 2 * 8) & 255));
#pragma unroll
                for (int b = 0; b < 4; ++b) h[b] = bits(__hmul2(e2m1x2(v >> (8 * b) & 255), by));  // exact
            } else {
                const uint4 q = raw.q[i / 2];
                const uint32_t v[2] = {i % 2 ? q.z : q.x, i % 2 ? q.w : q.y};
#pragma unroll
                for (int b = 0; b < 4; ++b) h[b] = bits(e4m3x2(v[b / 2] >> (b % 2 * 16) & 0xffff));
            }
            to[i] = make_uint4(h[0], h[1], h[2], h[3]);
        }
    }
}

// The segments of a tile, one bit each, in which activations of any of its `groups` times 8 tokens were taken out. By a loop of its own,
// for the loop over the segments has no registers to spare. part: shared memory for a word a warp.
__device__ __forceinline__ uint32_t segments_taken(const Input& x, int g0, int groups, int segments, int first, int last, uint32_t* part) {
    const int me = threadIdx.x;
    uint32_t which = 0;
    for (int i = me; i < groups * (last - first); i += 128) {
        const int seg = first + i / groups;
        const float4* from = reinterpret_cast<const float4*>(x.scale + (size_t(g0 + i % groups) * segments + seg) * 16 + 8);
        const float4 a = from[0], b = from[1];
        const float least = fminf(fminf(fminf(a.x, a.y), fminf(a.z, a.w)), fminf(fminf(b.x, b.y), fminf(b.z, b.w)));
        which |= uint32_t(least < INFINITY) << (seg - first) % 32;
    }
    if (!__syncthreads_or(which)) return 0;
#pragma unroll
    for (int off = 16; off; off /= 2) which |= __shfl_xor_sync(0xffffffffu, which, off);
    if ((me & 31) == 0) part[me >> 5] = which;
    __syncthreads();
    return part[0] | part[1] | part[2] | part[3];
}

// The columns of split blockIdx.z. While a segment is multiplied, the codes of the next are on their way.
// `last_scale`: what every output is multiplied by at the end. `all` [m][k]: the activations as they are, for `mul`.
template <int F, Kind KIND, int PARTS, int ACROSS, int H, int G, bool ALIGNED>
__global__ void __launch_bounds__(128) tile(fqm_matrix w, Input x, const float* __restrict__ all, int m, int splits, float last_scale, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    __shared__ Stage<KIND> stage[2];
    constexpr int P = products(KIND), WIDTH = SEG / P;
    static_assert(16 * H * (4 / ACROSS) == ROWS, "the warps cover the tile's rows");
    const int n = w.n, k = w.k, segments = divide_up(k, SEG), lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int first = int(size_t(segments) * blockIdx.z / splits);
    const int last = int(size_t(segments) * (blockIdx.z + 1) / splits);
    const int r0 = blockIdx.x * ROWS, rows = warp / ACROSS * 16 * H + (lane >> 2);
    const int my_row = threadIdx.x / 2, my_half = threadIdx.x % 2;
    const int g0 = blockIdx.y * ACROSS * G + warp % ACROSS * G, groups = divide_up(m, 8);

    float sum[H][G][4];
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int e = 0; e < 4; ++e) sum[h][g][e] = 0.f;

    Raw raw;
    load<F, ALIGNED>(raw, w, r0 + my_row, first * SEG + my_half * 64);
    decode<F, KIND>(raw, my_row, my_half, stage[0]);
    int now = 0;
    for (int seg = first; seg < last; ++seg, now ^= 1) {
        const bool more = seg + 1 < last;
        if (more) load<F, ALIGNED>(raw, w, r0 + my_row, (seg + 1) * SEG + my_half * 64);
        // all of the segment's activations before the barrier, so that they are waited for once
        uint2 b[P][G][PARTS];
        uint32_t scale_b[P][G];
        float2 by[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const bool there = g0 + g < groups;
            const size_t at = size_t(min(g0 + g, groups - 1)) * segments + seg;
#pragma unroll
            for (int i = 0; i < P; ++i) {
                const uint8_t* from = x.fragment + (at * P + i) * PARTS * 256 + lane * 8 * PARTS;
                if constexpr (PARTS == 2) {
                    const uint4 v = there ? *reinterpret_cast<const uint4*>(from) : make_uint4(0, 0, 0, 0);
                    b[i][g][0] = make_uint2(v.x, v.y), b[i][g][1] = make_uint2(v.z, v.w);
                } else {
                    b[i][g][0] = there ? *reinterpret_cast<const uint2*>(from) : make_uint2(0, 0);
                }
                scale_b[i][g] = 0;
                if constexpr (KIND == NVF4) {
                    if (there) scale_b[i][g] = reinterpret_cast<const uint32_t*>(x.scale + at * 16 + i * 8)[lane >> 2];
                }
            }
            by[g] = make_float2(1.f, 1.f);
            if constexpr (KIND != NVF4) {
                by[g] = reinterpret_cast<const float2*>(x.scale + at * 16)[lane & 3];
            }
        }
        const float block = F == FP8_BLOCK ? w.scale[size_t(r0 / 128) * segments + seg] : 1.f;
        __syncthreads();
        const Stage<KIND>& s = stage[now];
        float c[H][G][PARTS][4];
#pragma unroll
        for (int h = 0; h < H; ++h)
#pragma unroll
            for (int g = 0; g < G; ++g)
#pragma unroll
                for (int p = 0; p < PARTS; ++p)
#pragma unroll
                    for (int e = 0; e < 4; ++e) c[h][g][p][e] = 0.f;
#pragma unroll
        for (int i = 0; i < P; ++i) {
            if (seg * SEG + i * WIDTH >= k) break;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const int r = rows + 16 * h;
                const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                const uint32_t a[4] = {c0[0], c1[0], c0[4], c1[4]};
                uint32_t scale_a = 0;
                if constexpr (KIND == NVF4) {
                    scale_a = s.scale8[r + (lane & 1) * 8][i];  // lanes 0 and 1 of four give the two rows' scales
                }
#pragma unroll
                for (int g = 0; g < G; ++g)
#pragma unroll
                    for (int p = 0; p < PARTS; ++p) mma<KIND>(c[h][g][p], a, b[i][g][p], scale_a, scale_b[i][g]);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int h = 0; h < H; ++h)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v = c[h][g][0][e];
                    if constexpr (PARTS == 2) {
                        v = fmaf(c[h][g][1][e], 1.f / 2048.f, v);
                    }
                    sum[h][g][e] = fmaf(v, (e & 1 ? by[g].y : by[g].x) * block, sum[h][g][e]);
                }
        if (more) decode<F, KIND>(raw, my_row, my_half, stage[now ^ 1]);
    }
    if constexpr (PARTS == 2) {
        // What was taken out: the segment's weights once more, and a product at a time.
        __syncthreads();
        const int g1 = blockIdx.y * ACROSS * G;
        const uint32_t which = segments_taken(x, g1, min(ACROSS * G, groups - g1), segments, first, last, reinterpret_cast<uint32_t*>(stage[0].code));
#pragma unroll 1
        for (int seg = which ? first : last; seg < last; ++seg) {
            if (!(which >> (seg - first) % 32 & 1)) continue;
            __syncthreads();
            load<F, ALIGNED>(raw, w, r0 + my_row, seg * SEG + my_half * 64);
            decode<F, KIND>(raw, my_row, my_half, stage[0]);
            __syncthreads();
            const float block = F == FP8_BLOCK ? w.scale[size_t(r0 / 128) * segments + seg] : 1.f;
#pragma unroll 1
            for (int e = 0; e < 2 * G; ++e) {
                const int g = g0 + e / 2, t = g * 8 + (lane & 3) * 2 + e % 2;
                const float from = t < m ? x.scale[(size_t(g) * segments + seg) * 16 + 8 + t % 8] : INFINITY;
                if (!(from < INFINITY)) continue;
#pragma unroll 1
                for (int c = 0; c < min(SEG, k - seg * SEG); ++c) {
                    const float v = all[size_t(t) * k + seg * SEG + c];
                    if (!(fabsf(v) >= from)) continue;
#pragma unroll
                    for (int o = 0; o < 2 * H; ++o) {
                        const float code = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(stage[0].code[rows + 8 * o])[c]));
#pragma unroll
                        for (int i = 0; i < 2 * G; ++i) {
                            float& to = sum[o / 2][i / 2][o % 2 * 2 + i % 2];
                            if (i == e) to = fmaf(code * block, v, to);
                        }
                    }
                }
            }
        }
    }
    float* out = y + (splits > 1 ? size_t(blockIdx.z) * m * n : 0);
    const size_t ld = splits > 1 ? size_t(n) : ldy;
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + rows + 16 * h + (e >> 1) * 8;
            if (r >= n) continue;
            const float to = F == FP8_TENSOR ? w.scale[0] : F == FP8_ROW ? w.scale[r] : last_scale;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int t = (g0 + g) * 8 + (lane & 3) * 2 + (e & 1);
                if (t < m) out[size_t(t) * ld + r] = sum[h][g][e] * to;
            }
        }
}

__global__ void __launch_bounds__(256) add_splits(const float* __restrict__ part, int splits, int n, int m, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= n) return;
    float s = 0.f;
    for (int i = 0; i < splits; ++i) s += part[(size_t(i) * m + t) * n + r];
    y[size_t(t) * ldy + r] = s;
}

// ---- Launching ----

constexpr int TILE_MIN = 2;       // tokens from which tiles are faster

int tile_tokens(int m) { return m <= 16 ? 16 : m <= 32 ? 32 : 64; }
// Into how many parts the columns are split: until a processor has 6 tiles, or 3 with the shorter products.
int tile_splits(Kind kind, int n, int k, int m) {
    const int tiles = divide_up(n, ROWS) * divide_up(m, tile_tokens(m));
    const int want = divide_up(attribute(cudaDevAttrMultiProcessorCount) * (kind == HALF ? 6 : 3), tiles);
    const int most = divide_up(k, SEG * 2);
    return want < most ? want : most;
}
bool tiles(int m) { return m >= TILE_MIN && capability() >= 80; }

// Whether the code the current device runs has the FP4 product: only an sm_120a image does, and a
// binary may hold just sm_120. Never launched; the shared memory it asks for is the answer.
__global__ void fp4_marker(int* out) {
#if FP4_CORES
    __shared__ int mark[256];
    mark[threadIdx.x] = out[threadIdx.x];
    __syncthreads();
    out[threadIdx.x] = mark[threadIdx.x ^ 1];
#else
    *out = 0;
#endif
}
bool fp4_cores() {
    cudaFuncAttributes a;
    check(cudaFuncGetAttributes(&a, fp4_marker), "cudaFuncGetAttributes");
    return a.sharedSizeBytes >= 1024;
}

template <int F>
Kind kind_of(bool quant) {
    if (!quant) return HALF;
    if (F == NVFP4) return fp4_cores() ? NVF4 : HALF;
    return capability() >= 89 ? E4M3 : HALF;
}

struct Call {
    fqm_matrix w;
    const float* x;
    int m;
    float x_scale;
    float* y;
    size_t ldy;
    void* scratch;
    cudaStream_t s;
};

template <int F, Kind KIND, int PARTS>
void run_tiles(const Call& c, const float* peak) {
    const int n = c.w.n, k = c.w.k, m = c.m, tokens = tile_tokens(m), splits = tile_splits(KIND, n, k, m), each = products(KIND) * PARTS;
    const Input in = carve(c.scratch, k, m, each);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(c.scratch) + input_bytes(k, m, each));
    launch(prepare<F, KIND, PARTS>, dim3(divide_up(k, 256), divide_up(m, 8) * 8), 256, c.s, c.x, k, m, c.x_scale, peak, in);
    const bool aligned = (F == NVFP4 ? k / 2 : k) % 16 == 0;
    const auto kernel = tokens == 16   ? (aligned ? tile<F, KIND, PARTS, 2, 2, 1, true> : tile<F, KIND, PARTS, 2, 2, 1, false>)
                        : tokens == 32 ? (aligned ? tile<F, KIND, PARTS, 4, 4, 1, true> : tile<F, KIND, PARTS, 4, 4, 1, false>)
                                       : (aligned ? tile<F, KIND, PARTS, 4, 4, 2, true> : tile<F, KIND, PARTS, 4, 4, 2, false>);
    const float last = F == NVFP4 ? 1.f / c.w.global_scale / (PARTS == 1 ? c.x_scale : 1.f) : 1.f;
    launch(kernel, dim3(divide_up(n, ROWS), divide_up(m, tokens), splits), 128, c.s, c.w, in, c.x, m, splits, last, splits > 1 ? part : c.y, c.ldy);
    if (splits > 1) launch(add_splits, dim3(divide_up(n, 256), m), 256, c.s, part, splits, n, m, c.y, c.ldy);
}

// Bytes for the largest activation of each token, at the end of the scratch memory.
size_t peak_bytes(const fqm_matrix& w, int m, bool quant) { return quant && w.format == FP8_ROW ? size_t(m) * 4 : 0; }

size_t scratch_before_peaks(const fqm_matrix& w, int m, bool quant) {
    if (!tiles(m)) return quant ? (size_t(m) * w.k * 4 + 15) & ~size_t(15) : 16;
    const Kind kind = w.format == NVFP4 ? kind_of<NVFP4>(quant) : kind_of<FP8_ROW>(quant);
    const int splits = tile_splits(kind, w.n, w.k, m);
    return input_bytes(w.k, m, products(kind) * (quant ? 1 : 2)) + (splits > 1 ? (size_t(splits) * m * w.n * 4 + 15) & ~size_t(15) : 0);
}

template <int F>
void run(bool quant, Call c) {
    float* peak = reinterpret_cast<float*>(static_cast<uint8_t*>(c.scratch) + scratch_before_peaks(c.w, c.m, quant));
    if (quant && F == FP8_ROW) launch(row_peaks, dim3(c.m), 256, c.s, c.x, c.w.k, peak);
    if (tiles(c.m)) {
        if (!quant) return run_tiles<F, HALF, 2>(c, peak);
        const Kind kind = kind_of<F>(quant);
        if (kind == HALF) return run_tiles<F, HALF, 1>(c, peak);
        if constexpr (F == NVFP4) {
            return run_tiles<F, NVF4, 1>(c, peak);
        } else {
            return run_tiles<F, E4M3, 1>(c, peak);
        }
    }
    if (quant) {
        launch(rounded_f32<F>, dim3(divide_up(c.w.k, 256), c.m), 256, c.s, c.x, c.w.k, c.x_scale, peak, static_cast<float*>(c.scratch));
        c.x = static_cast<const float*>(c.scratch);
    }
    const bool aligned = (F == NVFP4 ? c.w.k / 2 : c.w.k) % 16 == 0;
    launch(aligned ? rows_f32<F, true> : rows_f32<F, false>, dim3(divide_up(c.w.n, F_ROWS), c.m), F_WARPS * 32, c.s, c.w, c.x, c.y, c.ldy);
}

int guarded(bool quant, const Call& c) {
    try {
        const fqm_matrix& w = c.w;
        if (w.format < NVFP4 || w.format > FP8_BLOCK) throw std::runtime_error("format 0 (NVFP4), 1, 2 or 3 (FP8)");
        if (w.n < 1 || w.k < 1 || c.m < 1 || (w.format == NVFP4 && w.k % 16)) throw std::runtime_error("k is not a whole number of groups of 16");
        if (c.m > 65528) throw std::runtime_error("at most 65,528 tokens a call");
        if ((reinterpret_cast<uintptr_t>(w.W) | reinterpret_cast<uintptr_t>(c.x) | reinterpret_cast<uintptr_t>(c.scratch)) & 15)
            throw std::runtime_error("W, x and scratch must be aligned to 16 bytes");
        if ((reinterpret_cast<uintptr_t>(w.scale8) | reinterpret_cast<uintptr_t>(w.scale)) & 3) throw std::runtime_error("the scales must be aligned to 4 bytes");
        (w.format == NVFP4 ? run<NVFP4> : w.format == FP8_TENSOR ? run<FP8_TENSOR> : w.format == FP8_ROW ? run<FP8_ROW> : run<FP8_BLOCK>)(quant, c);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {
const char* float_quant_matmul_cuda_error() { return g_err.c_str(); }

size_t float_quant_matmul_cuda_scratch_bytes(const fqm_matrix* w, int m, bool quant) {
    return scratch_before_peaks(*w, m, quant) + peak_bytes(*w, m, quant);
}

int float_quant_matmul_cuda_mul(const fqm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guarded(false, {*w, x, m, 1.f, y, ldy, scratch, stream});
}
int float_quant_matmul_cuda_mul_quant(const fqm_matrix* w, float x_scale, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guarded(true, {*w, x, m, x_scale, y, ldy, scratch, stream});
}
}
