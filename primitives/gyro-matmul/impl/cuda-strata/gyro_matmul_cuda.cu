// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// See gyro_matmul_cuda.h.
//
// - Few tokens: `rows`. From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67, engine/src/kernels/cuda/iq_kernels.cu:
//   row_dot_160_sub8 and native_gu_multi_kernel, with the reading of the states by Laurent Zuijdwijk (tq_states4, tq_load, tq_apply)
//   and Kevin Read (tqp_states8). Several rows a warp, each on a few lanes; the codebook in shared memory; a group of columns is
//   decoded once for up to 4 tokens.
// - More: `tile`, 64 rows by up to 128 tokens on the tensor cores: those for 8-bit integers, or for `mul` those for float16, with each
//   activation as the sum of two float16 numbers, so that every product is exact. The decoding is that of convert() in Strata's
//   engine/src/prefill/moe_fused_iq.cu; the tile around it is that of ../../../quantized-matmul/impl/cuda-tables (MIT).
//
// Changed for llm-building-blocks: any width (the original's row kernel takes 2560 columns only), all six types in both kernels, a
// matrix instead of a layer's experts, the columns shared out among warps where there are few rows, and a lane reads 32 columns with
// one window of the ring. New here: `mul` with the codebook's own float16 values, and `decode`.
#include "gyro_matmul_cuda.h"

#include <cuda_fp16.h>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "gyro_codebook.h"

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

namespace {

enum { TQ2_T = 144, TQK6, TQK7, TQP5, TQP6, TQP7 };
enum Mode { Q8X1, F16, EXACT };  // mul_q8x1, mul_f16, mul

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

// ---- The format ----

constexpr int BLOCK = 128, GROUP = 32;  // columns of a block, and of what a lane decodes at a time

__host__ __device__ constexpr int bits(int f) { return f == TQ2_T ? 8 : f == TQK6 || f == TQP6 ? 6 : f == TQP5 ? 5 : 7; }
__host__ __device__ constexpr bool pairs(int f) { return f >= TQP5; }                       // two weights a state
__host__ __device__ constexpr int states(int f) { return pairs(f) ? 16 : 8; }               // for 32 columns
__host__ __device__ constexpr int ring(int f) { return BLOCK / GROUP * states(f) * bits(f) / 8; }  // bytes
__host__ __device__ constexpr int block_bytes(int f) { return 2 + ring(f); }
__host__ __device__ constexpr int window(int f) { return divide_up((states(f) - 1) * bits(f) + 15, 32) + (f == TQ2_T); }  // words

__device__ __forceinline__ uint32_t load2(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }

// The part of the ring that the states of 32 columns are in; the last state begins at bit 0 of w[0].
template <int F>
struct Raw {
    uint32_t w[window(F)];
    uint32_t d;
};
template <int F>
__device__ __forceinline__ void load(Raw<F>& r, const uint8_t* block, int group) {
    const uint8_t* q = block + 2;
    r.d = load2(block);
    if constexpr (F == TQ2_T) {  // the bytes run the other way
        const uint8_t* at = q + 8 * group;
        r.w[0] = __byte_perm(load2(at + 6), load2(at + 4), 0x4501);
        r.w[1] = __byte_perm(load2(at + 2), load2(at), 0x4501);
        r.w[2] = q[(8 * group + 31) & 31];
    } else {
        constexpr int WORDS = window(F), STEP = states(F) * bits(F) / 8, HALVES = divide_up((states(F) - 1) * bits(F) + 15 + (STEP & 1) * 8, 16);
        const int first = (3 - group) * STEP, from = first & ~1;
        uint32_t h[2 * WORDS + 2] = {};
#pragma unroll
        for (int i = 0; i < HALVES; ++i) {
            const int at = from + 2 * i;
            h[i] = load2(q + (at < ring(F) ? at : at - ring(F)));
        }
#pragma unroll
        for (int i = 0; i < WORDS; ++i) {
            r.w[i] = h[2 * i] | h[2 * i + 1] << 16;
            if constexpr (STEP & 1) { r.w[i] = __funnelshift_r(r.w[i], h[2 * i + 2], (first & 1) * 8); }
        }
    }
}
// The hash of state j; its bits 21-31 and 10-20 are the two points.
template <int F>
__device__ __forceinline__ uint32_t hashed(const Raw<F>& r, int j) {
    const int at = (states(F) - 1 - j) * bits(F), i = at >> 5;
    const uint32_t s = i + 1 < window(F) ? __funnelshift_r(r.w[i], r.w[i + 1 < window(F) ? i + 1 : i], at & 31) : r.w[i] >> (at & 31);
    return (s & 0x7fff) * 0x9e3779b1u;
}
// The table's entries for columns 2 i, 2 i + 1 of the 32, i = 0 .. 15.
template <int F, class T>
__device__ __forceinline__ void look_up(const Raw<F>& r, const T* table, T (&two)[16]) {
#pragma unroll
    for (int j = 0; j < states(F); ++j) {
        const uint32_t x = hashed<F>(r, j);
        if constexpr (pairs(F)) {
            two[j] = table[x >> 21];
        } else {
            two[2 * j] = table[x >> 21];
            two[2 * j + 1] = table[x >> 10 & 2047];
        }
    }
}
template <int F>
__device__ __forceinline__ float scale_of(const Raw<F>& r) {
    return __half2float(__ushort_as_half(uint16_t(r.d)));
}

// ---- The codebook, as each kernel wants it ----

constexpr int POINTS = 2048;
constexpr float LARGEST = 3.984375f;

// The value of a float16 (no infinity) times 2^24: an integer.
constexpr int64_t fixed(uint16_t h) {
    const int e = h >> 10 & 31, f = h & 1023;
    const int64_t v = e ? int64_t(f + 1024) << (e - 1) : f;
    return h & 0x8000 ? -v : v;
}
constexpr int64_t divide_near(int64_t a, int64_t b) { return a < 0 ? -((-a + b / 2) / b) : (a + b / 2) / b; }

struct Table8 {  // two int8 a point
    uint16_t v[POINTS];
};
constexpr Table8 make8() {
    Table8 t{};
    for (int i = 0; i < POINTS; ++i)
        for (int j = 0; j < 2; ++j) t.v[i] |= uint16_t((divide_near(fixed(gyro_codebook[2 * i + j]) * 127, int64_t(LARGEST * (1 << 24))) & 255) << 8 * j);
    return t;
}
struct Table16 {  // two float16 a point
    uint32_t v[POINTS];
};
constexpr Table16 make16() {
    Table16 t{};
    for (int i = 0; i < POINTS; ++i) t.v[i] = gyro_codebook[2 * i] | uint32_t(gyro_codebook[2 * i + 1]) << 16;
    return t;
}
alignas(16) __device__ constexpr Table8 TABLE8 = make8();
alignas(16) __device__ constexpr Table16 TABLE16 = make16();

// The block's copy; every thread takes part. A barrier must follow.
__device__ __forceinline__ void copy(void* to, const void* from, int bytes) {
    for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) static_cast<uint4*>(to)[i] = static_cast<const uint4*>(from)[i];
}

// ---- Activations ----

// Q8X1: rounded to integers of 8 bits, with a scale by 32 columns. F16: rounded to float16. EXACT: the sum of two float16 numbers, the
// nearest one and the rest, times a scale by 128 columns, a power of two that brings their largest to 2^14 .. 2^15.
//  - for `rows`, Q8X1 only: [m][k] bytes, [m][k / 32] scales.
//  - for `tile`: by 8 tokens and 32 columns [16 columns][number] in the order the lanes of a warp take them for the tensor
//    cores (Q8X1: all 32 columns at once); and [8] scales.
struct Digits {
    uint8_t* digit;
    float* scale;
};
__host__ __device__ constexpr int parts(Mode q) { return q == EXACT ? 2 : 1; }
__host__ __device__ constexpr int group_bytes(Mode q) { return q == Q8X1 ? 256 : 512 * parts(q); }  // of 8 tokens and 32 columns
int padded(int m, bool tiles) { return tiles ? divide_up(m, 8) * 8 : m; }
size_t digits_only(int k, int m, Mode q, bool tiles) { return size_t(padded(m, tiles)) * k * (group_bytes(q) / 256); }
size_t digits_bytes(int k, int m, Mode q, bool tiles) { return digits_only(k, m, q, tiles) + size_t(padded(m, tiles)) * (k / GROUP) * 4; }
Digits carve(void* scratch, int k, int m, Mode q, bool tiles) {
    uint8_t* p = static_cast<uint8_t*>(scratch);
    return {p, reinterpret_cast<float*>(p + digits_only(k, m, q, tiles))};
}

// Grid (k / 128, tokens), a warp 32 columns of a token.
template <Mode Q, bool TILES>
__global__ void __launch_bounds__(BLOCK) digits(const float* __restrict__ x, int k, int m, Digits out) {
    PDL_WAIT();
    __shared__ float peaks[BLOCK / GROUP];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = blockIdx.y, j = blockIdx.x * BLOCK + threadIdx.x;
    const float v = t < m ? x[size_t(t) * k + j] : 0.f;
    float peak = isfinite(v) ? fabsf(v) : INFINITY;
#pragma unroll
    for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
    const size_t at = (TILES ? size_t(t / 8) : size_t(t)) * (k / GROUP) + j / GROUP;
    float scale = 1.f;
    if constexpr (Q == Q8X1) {
        const uint8_t b = uint8_t(min(127, max(-127, int(rintf(v * (peak > 0.f ? 127.f / peak : 0.f))))));
        scale = peak / 127.f;
        if constexpr (TILES) {
            const int word = lane / 4;
            out.digit[at * 256 + ((t % 8 * 4 + word % 4) * 2 + word / 4) * 4 + lane % 4] = b;
        } else {
            out.digit[at * GROUP + lane] = b;
        }
    } else {
        float whole = v;
        if constexpr (Q == EXACT) {
            if (lane == 0) peaks[warp] = peak;
            __syncthreads();
            peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
            const bool finite = isfinite(peak);
            const int e = finite && peak > 0.f ? min(126, 14 - ilogbf(peak)) : 0;
            whole = finite ? scalbnf(v, e) : 0.f;
            scale = finite ? scalbnf(1.f, -e) : NAN;
        }
        const __half first = __float2half_rn(whole), rest = __float2half_rn(whole - __half2float(first));
        const int two = lane % 16 / 2, place = ((t % 8 * 4 + two % 4) * 2 + two / 4) * 2 + lane % 2;
        __half* to = reinterpret_cast<__half*>(out.digit + at * group_bytes(Q)) + lane / 16 * 128 * parts(Q) + place;
        to[0] = first;
        if constexpr (Q == EXACT) { to[128] = rest; }
    }
    if (lane == 0) out.scale[TILES ? at * 8 + t % 8 : at] = scale;
}

// ---- Few tokens ----

constexpr int F_WARPS = 8, F_ROWS = 8;  // warps of a block, rows of a warp

__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Grid (rows, tokens / M). A lane has 32 columns of one row in each block of W. `share` warps, a divisor of F_WARPS, divide the
// blocks of a row among them.
template <int F, Mode Q, int M>
__global__ void __launch_bounds__(F_WARPS * 32) rows(const uint8_t* __restrict__ W, int n, int k, const float* __restrict__ x, Digits q, int m,
                                                     int share, float* __restrict__ y) {
    PDL_WAIT();
    constexpr bool Q8 = Q == Q8X1;
    using Entry = std::conditional_t<Q8, uint16_t, uint32_t>;
    __shared__ __align__(16) Entry table[POINTS];
    __shared__ float part[F_WARPS][M][F_ROWS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane & 3, mine = warp % share;
    const int r0 = (blockIdx.x * (F_WARPS / share) + warp / share) * F_ROWS, r = r0 + (lane >> 2), t0 = blockIdx.y * M;
    const uint8_t* row = W + size_t(min(r, n - 1)) * (size_t(k / BLOCK) * block_bytes(F));
    copy(table, Q8 ? static_cast<const void*>(TABLE8.v) : static_cast<const void*>(TABLE16.v), sizeof table);
    float sum[M];
#pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.f;
    __syncthreads();
    for (int b = mine; b < k / BLOCK; b += share) {
        Raw<F> raw;
        load(raw, row + size_t(b) * block_bytes(F), group);
        const size_t at = size_t(b) * BLOCK + group * GROUP;
        Entry two[16];
        look_up<F>(raw, table, two);
        const float d = scale_of(raw);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const size_t token = min(t0 + t, m - 1);
            if constexpr (Q8) {
                const uint4* p = reinterpret_cast<const uint4*>(q.digit + token * k + at);
                const uint4 a = p[0], c = p[1];
                const uint32_t v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
                int s = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) s = dot4(two[2 * i] | uint32_t(two[2 * i + 1]) << 16, v[i], s);
                sum[t] = fmaf(float(s), q.scale[(token * k + at) / GROUP] * d, sum[t]);
            } else {
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 v = reinterpret_cast<const float4*>(x + token * k + at)[i];
                    if constexpr (Q == F16) {
                        const auto near = [](float f) { return __half2float(__float2half_rn(f)); };
                        v = make_float4(near(v.x), near(v.y), near(v.z), near(v.w));
                    }
                    const float2 c0 = __half22float2(reinterpret_cast<const __half2&>(two[2 * i])), c1 = __half22float2(reinterpret_cast<const __half2&>(two[2 * i + 1]));
                    s = fmaf(c1.y, v.w, fmaf(c1.x, v.z, fmaf(c0.y, v.y, fmaf(c0.x, v.x, s))));
                }
                sum[t] = fmaf(s, d, sum[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], 1);
        sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], 2);
        if (group == 0) part[warp][t][lane >> 2] = sum[t];
    }
    __syncthreads();
    if (mine) return;
#pragma unroll
    for (int t = lane / F_ROWS; t < M; t += 32 / F_ROWS) {
        const int i = lane % F_ROWS;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < F_WARPS; ++w)
            if (w < share) s += part[(warp + w) % F_WARPS][t][i];
        if (r0 + i < n && t0 + t < m) y[size_t(t0 + t) * n + r0 + i] = s * (Q8 ? LARGEST / 127.f : 1.f);
    }
}

// ---- Tiles ----

// The tensor cores' products of 16 rows by 8 tokens, c += a b; the layout of the fragments is the PTX manual's.
// 32 columns of signed bytes
__device__ __forceinline__ void mma(uint32_t (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}
// 16 columns of float16
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}

// Sums start here: 1.5 * 2^23 as float32 bits. A sum below 2^22 then is the float 1.5 * 2^23 + sum,
// which saves the conversion.
constexpr uint32_t BIAS_BITS = 0x4b400000u;
constexpr float BIAS = 12582912.f;

constexpr int T_ROWS = 64, STEP = BLOCK / GROUP;
constexpr int T_WARPS = 4;  // 2 of rows by 2 of tokens

template <bool Q8>
struct alignas(16) Stage {
    static constexpr int BYTES = Q8 ? 1 : 2, PITCH = BLOCK * BYTES + 16;  // 16 bytes more spread a load over the banks
    uint8_t code[T_ROWS][PITCH];
    float scale[T_ROWS];
};

// 64 rows by 16 * G tokens and the columns of split blockIdx.z, on 2 x 2 warps of 32 rows by 8 G tokens. A thread decodes half a
// block of W while the block before it is multiplied.
template <int F, Mode Q, int G>
__global__ void __launch_bounds__(T_WARPS * 32) tile(const uint8_t* __restrict__ W, int n, int k, Digits x, int m, int splits, float* __restrict__ y) {
    PDL_WAIT();
    constexpr bool Q8 = Q == Q8X1;
    using Entry = std::conditional_t<Q8, uint16_t, uint32_t>;
    __shared__ __align__(16) Entry table[POINTS];
    __shared__ __align__(16) Stage<Q8> stage[2];
    const int nb = k / GROUP, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blocks = k / BLOCK, begin = blocks * int(blockIdx.z) / splits, end = blocks * int(blockIdx.z + 1) / splits;
    const int r0 = blockIdx.x * T_ROWS, t0 = blockIdx.y * 16 * G;

    const int my_row = threadIdx.x / 2, my_half = threadIdx.x % 2 * 2;
    const uint8_t* row = r0 + my_row < n ? W + size_t(r0 + my_row) * (size_t(blocks) * block_bytes(F)) : nullptr;
    const int first_row = (warp >> 1) * 32 + (lane >> 2), g0 = t0 / 8 + (warp & 1) * G, groups = divide_up(m, 8);

    float sum[2][G][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int c = 0; c < 4; ++c) sum[i][g][c] = 0.f;

    Raw<F> raw[2];
    const auto fetch = [&](int b) {
        if (row)
#pragma unroll
            for (int h = 0; h < 2; ++h) load(raw[h], row + size_t(b) * block_bytes(F), my_half + h);
    };
    const auto decode = [&](Stage<Q8>& s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            Entry two[16] = {};
            if (row) look_up<F>(raw[h], table, two);
            uint4* to = reinterpret_cast<uint4*>(s.code[my_row] + (my_half + h) * GROUP * Stage<Q8>::BYTES);
            if constexpr (Q8) {
                const auto four = [&](int i) { return two[2 * i] | uint32_t(two[2 * i + 1]) << 16; };
                to[0] = make_uint4(four(0), four(1), four(2), four(3));
                to[1] = make_uint4(four(4), four(5), four(6), four(7));
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) to[i] = make_uint4(two[4 * i], two[4 * i + 1], two[4 * i + 2], two[4 * i + 3]);
            }
        }
        if (my_half == 0) s.scale[my_row] = row ? scale_of(raw[0]) : 0.f;
    };
    copy(table, Q8 ? static_cast<const void*>(TABLE8.v) : static_cast<const void*>(TABLE16.v), sizeof table);
    if (begin < end) fetch(begin);
    __syncthreads();
    decode(stage[0]);
    int now = 0;
    for (int b0 = begin; b0 < end; ++b0, now ^= 1) {
        const bool more = b0 + 1 < end;
        if (more) fetch(b0 + 1);
        __syncthreads();
        const Stage<Q8>& s = stage[now];
        float part[2][G][4];
        float2 scale[G];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int g = 0; g < G; ++g)
#pragma unroll
                for (int c = 0; c < 4; ++c) part[i][g][c] = 0.f;
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            constexpr int KS = Q8 ? 1 : 2, D = parts(Q);  // times that the tensor core's columns go into 32
            uint2 b[G][KS][D];                           // [columns][number]
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const bool there = g0 + g < groups;
                const size_t at = size_t(min(g0 + g, groups - 1)) * nb + b0 * STEP + i;
                const uint2* p = reinterpret_cast<const uint2*>(x.digit + at * group_bytes(Q)) + lane;
#pragma unroll
                for (int h = 0; h < KS; ++h)
#pragma unroll
                    for (int d = 0; d < D; ++d) b[g][h][d] = there ? p[(h * D + d) * 32] : make_uint2(0, 0);
                if (Q8 || i == 0) scale[g] = reinterpret_cast<const float2*>(x.scale + at * 8)[lane & 3];
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < KS; ++q) {
                    const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[first_row + 16 * h] + (i * KS + q) * 32) + (lane & 3);
                    const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[first_row + 16 * h + 8] + (i * KS + q) * 32) + (lane & 3);
                    const uint32_t a[4] = {c0[0], c1[0], c0[4], c1[4]};
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        if constexpr (Q8) {
                            uint32_t c[4] = {BIAS_BITS, BIAS_BITS, BIAS_BITS, BIAS_BITS};
                            mma(c, a, b[g][0][0]);
#pragma unroll
                            for (int e = 0; e < 4; ++e) part[h][g][e] = fmaf(__uint_as_float(c[e]) - BIAS, e & 1 ? scale[g].y : scale[g].x, part[h][g][e]);
                        } else {
                            float c[4] = {};  // a sum that goes on in the tensor core for all 128 columns has five times the error
#pragma unroll
                            for (int d = 0; d < D; ++d) mma(c, a, b[g][q][d]);
#pragma unroll
                            for (int e = 0; e < 4; ++e) part[h][g][e] += c[e];
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float d[2] = {s.scale[first_row + 16 * h], s.scale[first_row + 16 * h + 8]};
#pragma unroll
            for (int g = 0; g < G; ++g)
#pragma unroll
                for (int e = 0; e < 4; ++e) sum[h][g][e] = fmaf(part[h][g][e], Q8 ? d[e >> 1] : d[e >> 1] * (e & 1 ? scale[g].y : scale[g].x), sum[h][g][e]);
        }
        if (more) decode(stage[now ^ 1]);
    }
    float* out = y + (splits > 1 ? size_t(blockIdx.z) * m * n : 0);
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = r0 + first_row + 16 * h + (e >> 1) * 8, t = (g0 + g) * 8 + (lane & 3) * 2 + (e & 1);
                if (r < n && t < m) out[size_t(t) * n + r] = sum[h][g][e] * (Q8 ? LARGEST / 127.f : 1.f);
            }
}

__global__ void __launch_bounds__(256) add_splits(const float* __restrict__ part, int splits, int n, int m, float* __restrict__ y) {
    PDL_WAIT();
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= n) return;
    float s = 0.f;
    for (int i = 0; i < splits; ++i) s += part[(size_t(i) * m + t) * n + r];
    y[size_t(t) * n + r] = s;
}

// ---- Decoding ----

template <int F>
__global__ void __launch_bounds__(256) decode_blocks(const uint8_t* __restrict__ W, size_t blocks, float4* __restrict__ w) {
    PDL_WAIT();
    __shared__ __align__(16) uint32_t table[POINTS];
    copy(table, TABLE16.v, sizeof table);
    __syncthreads();
    const size_t b = size_t(blockIdx.x) * 64 + threadIdx.x / 4;
    const int group = threadIdx.x % 4;
    if (b >= blocks) return;
    Raw<F> raw;
    load(raw, W + b * block_bytes(F), group);
    uint32_t two[16];
    look_up<F>(raw, table, two);
    const float d = scale_of(raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 c0 = __half22float2(reinterpret_cast<const __half2&>(two[2 * i])), c1 = __half22float2(reinterpret_cast<const __half2&>(two[2 * i + 1]));
        w[b * 32 + group * 8 + i] = make_float4(c0.x * d, c0.y * d, c1.x * d, c1.y * d);
    }
}

// ---- Launching ----

bool few(int m, Mode q) { return m <= (q == Q8X1 ? 4 : 1); }

// How many tokens / 16 a tile has, and into how many shares the columns are split. A block costs its setup and the decoding of its
// rows, so tiles should be large; but the GPU has to be full, which takes 1.6 blocks for each SM or more. Measured on 188 SMs.
struct Shape {
    int groups, splits;
};
Shape shape(int n, int k, int m, Mode q) {
    const long long wanted = attribute(cudaDevAttrMultiProcessorCount) * 8 / 5, small = (long long)divide_up(n, T_ROWS) * divide_up(m, 16);
    const int most_groups = m <= 16 ? 1 : m <= 32 ? 2 : m <= 64 || q == EXACT ? 4 : 8;
    Shape s{1, 1};
    while (s.groups < most_groups && small * (k + 800) / 1440 > (wanted + 25) * s.groups) s.groups *= 2;
    const int blocks = k / BLOCK, most = m <= 16 ? blocks : blocks >= 8 ? blocks / 4 : 1;
    const long long tiles = (long long)divide_up(n, T_ROWS) * divide_up(m, 16 * s.groups), want = (wanted + tiles - 1) / tiles;
    s.splits = want < most ? int(want) : most;
    while (blocks % s.splits) ++s.splits;  // equal shares
    return s;
}

template <int F, Mode Q>
void run(const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t s) {
    if (few(m, Q)) {
        const Digits in = carve(scratch, k, m, Q8X1, false);
        if (Q == Q8X1) launch(digits<Q8X1, false>, dim3(k / BLOCK, m), BLOCK, s, x, k, m, in);
        int share = 1;
        while (share < F_WARPS && divide_up(n * share, F_WARPS * F_ROWS) < 3 * attribute(cudaDevAttrMultiProcessorCount)) share *= 2;
        auto kernel = rows<F, Q, 1>;
        if constexpr (Q == Q8X1) { kernel = m == 1 ? kernel : m == 2 ? rows<F, Q, 2> : m == 3 ? rows<F, Q, 3> : rows<F, Q, 4>; }
        launch(kernel, dim3(divide_up(n, F_WARPS / share * F_ROWS), 1), F_WARPS * 32, s, W, n, k, x, in, m, share, y);
        return;
    }
    const Digits in = carve(scratch, k, m, Q, true);
    const auto [groups, splits] = shape(n, k, m, Q);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + digits_bytes(k, m, Q, true));
    launch(digits<Q, true>, dim3(k / BLOCK, padded(m, true)), BLOCK, s, x, k, m, in);
    const auto kernel = groups == 1 ? tile<F, Q, 1> : groups == 2 ? tile<F, Q, 2> : groups == 4 ? tile<F, Q, 4> : tile<F, Q, 8>;
    launch(kernel, dim3(divide_up(n, T_ROWS), divide_up(m, 16 * groups), splits), T_WARPS * 32, s, W, n, k, in, m, splits, splits > 1 ? part : y);
    if (splits > 1) launch(add_splits, dim3(divide_up(n, 256), m), 256, s, part, splits, n, m, y);
}

template <class F>
int guarded(int type, int n, int k, const void* W, std::initializer_list<const void*> others, F&& f) {
    try {
        if (n < 1 || k < 1 || k % BLOCK) throw std::runtime_error("k is not a whole number of blocks");
        if (k > 1 << 20) throw std::runtime_error("at most 1,048,576 columns");
        if (reinterpret_cast<uintptr_t>(W) & 1) throw std::runtime_error("W must be aligned to 2 bytes");
        for (const void* p : others)
            if (reinterpret_cast<uintptr_t>(p) & 15) throw std::runtime_error("x, y, w and scratch must be aligned to 16 bytes");
        switch (type) {
            case TQ2_T: f(std::integral_constant<int, TQ2_T>{}); break;
            case TQK6: f(std::integral_constant<int, TQK6>{}); break;
            case TQK7: f(std::integral_constant<int, TQK7>{}); break;
            case TQP5: f(std::integral_constant<int, TQP5>{}); break;
            case TQP6: f(std::integral_constant<int, TQP6>{}); break;
            case TQP7: f(std::integral_constant<int, TQP7>{}); break;
            default: throw std::runtime_error("a Gyro type: 144 to 149");
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

template <Mode Q>
int multiply(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t s) {
    return guarded(type, n, k, W, {x, y, scratch}, [&](auto f) {
        if (m < 1 || m > 65528) throw std::runtime_error("1 to 65,528 tokens a call");
        if (attribute(cudaDevAttrComputeCapabilityMajor) < 8) throw std::runtime_error("compute capability 8.0 or later is needed");
        run<f(), Q>(W, n, k, x, m, y, scratch, s);
    });
}

}  // namespace

extern "C" {
const char* gyro_matmul_cuda_error() { return g_err.c_str(); }

size_t gyro_matmul_cuda_scratch_bytes(int n, int k, int m) {
    size_t most = 16;
    for (Mode q : {Q8X1, F16, EXACT}) {
        const int splits = few(m, q) ? 1 : shape(n, k, m, q).splits;
        const size_t bytes = digits_bytes(k, m, q, !few(m, q)) + (splits > 1 ? size_t(splits) * m * n * 4 : 0);
        most = bytes > most ? bytes : most;
    }
    return most;
}
int gyro_matmul_cuda_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return multiply<EXACT>(type, W, n, k, x, m, y, scratch, stream);
}
int gyro_matmul_cuda_mul_f16(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return multiply<F16>(type, W, n, k, x, m, y, scratch, stream);
}
int gyro_matmul_cuda_mul_q8x1(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return multiply<Q8X1>(type, W, n, k, x, m, y, scratch, stream);
}
int gyro_matmul_cuda_decode(int type, const uint8_t* W, int n, int k, float* w, cudaStream_t stream) {
    return guarded(type, n, k, W, {w}, [&](auto f) {
        const size_t blocks = size_t(n) * (k / BLOCK);
        launch(decode_blocks<f()>, dim3(unsigned((blocks + 63) / 64)), 256, stream, W, blocks, reinterpret_cast<float4*>(w));
    });
}
}
