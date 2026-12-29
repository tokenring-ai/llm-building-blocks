// See quantized_matmul_cuda.h.
//
// - One token: `rows_f32`, float32 multiply-adds. A block of threads takes 4 rows of W, a warp every
//   8th group of 256 columns, a lane 32 columns.
// - More: `tile`, 64 rows by up to 64 tokens on the integer tensor cores. The codes of W are already
//   8-bit integers. The activations are split into 8-bit digits first (`digits`): three for `mul`,
//   one for `mul_q8`. The products of 32 columns add up exactly in int32; then the digits' sums are
//   put together and scaled in float32.
//
// The block layouts, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include "quantized_matmul_cuda.h"

#include <cmath>
#include <cuda_fp16.h>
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

namespace {

enum { Q8_0 = 8, Q4_K = 12 };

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

// ---- Reading blocks ----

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
#pragma unroll
    for (int i = 0; i < 10; ++i) w[i] = at & 8 ? w[i + 2] : w[i];
#pragma unroll
    for (int i = 0; i < 9; ++i) w[i] = at & 4 ? w[i + 1] : w[i];
    const uint32_t odd = at & 2;  // the scale is the upper half of the first word
#pragma unroll
    for (int i = 0; i < 8; ++i) codes[i] = odd ? w[i + 1] : __funnelshift_r(w[i], w[i + 1], 16);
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

// ---- One token ----

constexpr int F_ROWS = 4, F_WARPS = 8;

// Grid (n / 4, m). A lane multiplies 32 columns of one row at a time: a Q8_0 block, or 16 bytes of a
// Q4_K block, which are 16 columns of each of two sub-blocks. The 256 activations of the warp's step
// are copied to shared memory first, in the order that lets every load use all of its banks: read
// from global memory by the lanes themselves they took longer than the weights.
template <int F>
__global__ void __launch_bounds__(F_WARPS * 32) rows_f32(const uint8_t* __restrict__ W, int n, int k, const float* __restrict__ x0,
                                                         float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    __shared__ __align__(16) float4 xs[F_WARPS][64];  // [i * 8 + piece]
    __shared__ float part[F_WARPS][F_ROWS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, piece = lane & 7;
    const int r0 = blockIdx.x * F_ROWS, r = r0 + (lane >> 3);
    const size_t stride = F == Q8_0 ? size_t(k) / 32 * 34 : size_t(k) / 256 * 144;
    const uint8_t* row = W + size_t(min(r, n - 1)) * stride;
    const float4* x = reinterpret_cast<const float4*>(x0 + size_t(blockIdx.y) * k);
    float sum = 0.f;

    for (int j0 = warp * 256; j0 < k; j0 += F_WARPS * 256) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int e = lane + 32 * h;  // columns 4 e .. 4 e + 3 of the step
            const int slot = F == Q8_0 ? e % 8 * 8 + e / 8 : (e / 8 % 2 * 4 + e % 4) * 8 + e / 16 * 2 + e / 4 % 2;
            if (j0 + 4 * e < k) xs[warp][slot] = x[j0 / 4 + e];
        }
        __syncwarp();
        float w[32];
        bool there = true;
        if (F == Q8_0) {
            const int c = j0 + 32 * piece;
            there = c < k;
            const uint8_t* block = row + size_t((there ? c : j0) / 32) * 34;
            uint32_t q[8];
            const float d = unpack_q8(load_q8(block), block, q);
#pragma unroll
            for (int i = 0; i < 32; ++i) w[i] = d * float(int8_t(q[i / 4] >> (i % 4 * 8)));
        } else {
            const uint8_t* block = row + size_t(j0 / 256) * 144;
            const uint4 head = load16(block), q4 = load16(block + 16 + 16 * piece);
            const uint32_t q[4] = {q4.x, q4.y, q4.z, q4.w};
            float s0, m0, s1, m1;
            q4k_scale(head, piece & 6, s0, m0);
            q4k_scale(head, piece | 1, s1, m1);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t b = q[i / 4] >> (i % 4 * 8);
                w[i] = fmaf(s0, float(b & 15), -m0);
                w[16 + i] = fmaf(s1, float(b >> 4 & 15), -m1);
            }
        }
        if (there)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v = xs[warp][i * 8 + piece];
                sum = fmaf(w[4 * i], v.x, sum);
                sum = fmaf(w[4 * i + 1], v.y, sum);
                sum = fmaf(w[4 * i + 2], v.z, sum);
                sum = fmaf(w[4 * i + 3], v.w, sum);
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
        for (int w = 0; w < F_WARPS; ++w) s += part[w][threadIdx.x];
        y[size_t(blockIdx.y) * ldy + r0 + threadIdx.x] = s;
    }
}

// ---- Activations as integers ----

// 256 columns of one token, a thread each: rounded to 8 bits as ggml does. Returns code * scale.
template <int F>
__device__ __forceinline__ float round_q8(float v, int& code) {
    __shared__ float most[8], signed_most[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float peak = fabsf(v);
#pragma unroll
    for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
    if (F == Q8_0) {  // by 32 columns: max|x| / 127, halves away from zero, the scale kept as float16
        const float d = peak / 127.f, q = roundf(v * (d != 0.f ? 1.f / d : 0.f));
        code = int(q);
        return __half2float(__float2half_rn(d));
    }
    // by 256 columns: the first of the largest becomes -127, halves to even
    const uint32_t at = __ballot_sync(0xffffffffu, fabsf(v) == peak);
    const float first = __shfl_sync(0xffffffffu, v, __ffs(at) - 1);
    if (lane == 0) most[warp] = peak, signed_most[warp] = first;
    __syncthreads();
    int best = 0;
#pragma unroll
    for (int i = 1; i < 8; ++i) best = most[i] > most[best] ? i : best;
    const float top = signed_most[best];
    __syncthreads();
    if (top == 0.f) {
        code = 0;
        return 0.f;
    }
    const float inverse = -127.f / top;
    code = min(127, int(rintf(inverse * v)));
    return 1.f / inverse;
}

// mul_q8 for one token: the rounded activations as float32, for rows_f32.
template <int F>
__global__ void __launch_bounds__(256) rounded_f32(const float* __restrict__ x, int k, float* __restrict__ out) {
    PDL_WAIT();
    const int j = blockIdx.x * 256 + threadIdx.x;
    int code;
    const float d = round_q8<F>(j < k ? x[size_t(blockIdx.y) * k + j] : 0.f, code);
    if (j < k) out[size_t(blockIdx.y) * k + j] = d * float(code);
}

// The tiles' activations, by 8 tokens and 32 columns: D digits of 256 bytes, in the order the lanes of
// a warp take them for mma.m16n8k32; and [8] scales followed by [8] sums over the 32 columns.
struct Digits {
    uint8_t* digit;
    float* scale;
};
Digits carve(void* scratch, int k, int m, int d) {
    return {static_cast<uint8_t*>(scratch), reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + size_t(divide_up(m, 8)) * (k / 32) * d * 256)};
}
size_t digits_bytes(int k, int m, int d) { return size_t(divide_up(m, 8)) * (k / 32) * (d * 256 + 64); }

// The few activations beside which the others of their 32 columns would lose digits, all of them if the difference is large enough (it shows
// where a huge activation meets only zeros): they are taken out, their X is 0 then, and the tiles add their products in float32.
struct Large {
    float* value;    // [token][k]; only what was taken out is written
    uint32_t* mask;  // [token][k / 32], which ones; the scale of the 32 columns is below zero where there are any
};
size_t large_bytes(int k, int m) { return size_t(divide_up(m, 8)) * 8 * (size_t(k) * 4 + k / 32 * 4); }
Large carve_large(void* at, int k, int m) {
    float* value = static_cast<float*>(at);
    return {value, reinterpret_cast<uint32_t*>(value + size_t(divide_up(m, 8)) * 8 * k)};
}

// A warp has 32 columns. While the largest number is more than 32 times as large as more than half of those that are not 0, it is taken out
// with what is close to it, and after that 16 times is enough: the group costs its time already. Returns whether there was any.
//
// Only if no more than 4 of the 32 reach a 32nd of the largest: beside numbers that are nearly nothing the ordinary ones are no outliers.
__device__ __forceinline__ bool take_large(float& v, float& peak, size_t token, int j, bool there, const Large& out) {
    uint32_t taken = 0;
    const int half = __popc(__ballot_sync(0xffffffffu, v != 0.f)) / 2;
    for (;;) {
        const uint32_t small = __ballot_sync(0xffffffffu, v != 0.f && fabsf(v) < peak * (taken ? 0x1p-4f : 0x1p-5f));
        if (__popc(small) <= half || __popc(__ballot_sync(0xffffffffu, fabsf(v) >= peak * 0x1p-5f)) > 4 || !(peak <= 3.4e38f)) {
            if (there && j % 32 == 0) out.mask[token / 32 + j / 32] = taken;
            return taken != 0;
        }
        const bool large = fabsf(v) >= peak * 0.125f;
        taken |= __ballot_sync(0xffffffffu, large);
        if (large) {
            if (there) out.value[token + j] = v;
            v = 0.f;
        }
        peak = fabsf(v);
#pragma unroll
        for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
    }
}

// A warp a token and 32 columns. D = 3: x = X * scale, X a 24-bit integer and scale a power of two,
// the largest |X| at least 2^22; X = d0 * 65536 + d1 * 256 + d2, d0 signed, the others not.
template <int F, int D>
__global__ void __launch_bounds__(256) digits(const float* __restrict__ x, int k, int m, Digits out, Large aside) {
    PDL_WAIT();
    const int lane = threadIdx.x & 31, t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    float v = j < k && t < m ? x[size_t(t) * k + j] : 0.f;
    int X;
    float scale;
    if (D == 1) {
        scale = round_q8<F>(v, X);
    } else {
        float peak = fabsf(v);
#pragma unroll
        for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
        const bool finite = !__any_sync(0xffffffffu, !isfinite(v)), large = take_large(v, peak, size_t(t) * k, j, j < k, aside);
        const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
        X = min((1 << 23) - 1, int(rintf(scalbnf(v, e))));
        scale = finite ? scalbnf(large ? -1.f : 1.f, -e) : NAN;
    }
    if (j >= k) return;  // whole warps
    int sum = X;
#pragma unroll
    for (int o = 16; o; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const size_t at = size_t(t / 8) * (k / 32) + j / 32;
    const int word = lane / 4, byte = ((t % 8 * 4 + word % 4) * 2 + word / 4) * 4 + lane % 4;
#pragma unroll
    for (int d = 0; d < D; ++d) out.digit[(at * D + d) * 256 + byte] = uint8_t(X >> (8 * (D - 1 - d)));
    if (lane == 0) {
        out.scale[at * 16 + t % 8] = scale;
        out.scale[at * 16 + 8 + t % 8] = (D == 1 ? scale : fabsf(scale)) * float(sum);
    }
}

// ---- Tiles ----

// c += a (16 rows, 32 columns) . b (32 rows, 8 columns); the layout of the fragments is the PTX
// manual's for mma.m16n8k32. a is signed, b as `Signed`.
template <bool Signed>
__device__ __forceinline__ void mma(uint32_t (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (Signed)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}

constexpr int T_ROWS = 64, T_STEP = 4;       // rows of a tile; blocks of 32 columns decoded at a time
constexpr int PITCH = T_STEP * 32 + 16;      // bytes of a decoded row; 16 more spread a load over the banks

// Sums start here: 1.5 * 2^23 as float32 bits. A sum below 2^22 then is the float 1.5 * 2^23 + sum,
// which saves the conversion.
constexpr uint32_t BIAS_BITS = 0x4b400000u;
constexpr float BIAS = 12582912.f;

// The digits' sums of one output put together and scaled.
template <int D>
struct Scale {
    float s, s8, s16, bias;
    __device__ __forceinline__ explicit Scale(float scale) : s(scale), s8(256.f * scale), s16(65536.f * scale), bias(BIAS * 65793.f * scale) {}
    // D = 3: scale is a power of two, so the biases of all three come off in the first step without
    // rounding (it leaves a multiple of 2^16 * scale below 2^36 * scale).
    __device__ __forceinline__ float operator()(const uint32_t (&c)[D][4], int e) const {
        if constexpr (D == 1) return (__uint_as_float(c[0][e]) - BIAS) * s;
        else return fmaf(__uint_as_float(c[2][e]), s, fmaf(__uint_as_float(c[1][e]), s8, fmaf(__uint_as_float(c[0][e]), s16, -bias)));
    }
};

struct Stage {
    uint8_t code[T_ROWS][PITCH];
    float scale[T_STEP][T_ROWS], minus[T_STEP][T_ROWS];
};

// The 64 columns a thread decodes in a step: as loaded, then into shared memory.
template <int F>
struct Raw {
    RawQ8 q8[2];
    uint4 head, q4[2];
    const uint8_t* at;
    int blocks;  // 32-column blocks that exist
};
template <int F>
__device__ __forceinline__ void load(Raw<F>& raw, const uint8_t* row, int b, int nb) {
    raw.blocks = row ? min(2, nb - b) : 0;
    if (F == Q8_0) {
        raw.at = row + size_t(b) * 34;
        if (raw.blocks > 0) raw.q8[0] = load_q8(raw.at);
        if (raw.blocks > 1) raw.q8[1] = load_q8(raw.at + 34);
    } else if (raw.blocks > 0) {
        const uint8_t* p = row + size_t(b / 8) * 144;
        raw.head = load16(p);
        raw.q4[0] = load16(p + 16 + b % 8 * 16);
        raw.q4[1] = load16(p + 32 + b % 8 * 16);
    }
}
template <int F>
__device__ __forceinline__ void decode(const Raw<F>& raw, int b, int r, Stage& s) {
    const int i = b % T_STEP;
    uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
    if (F == Q8_0) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q[8] = {};
            float d = 0.f;
            if (h < raw.blocks) d = unpack_q8(raw.q8[h], raw.at + 34 * h, q);
            to[2 * h] = make_uint4(q[0], q[1], q[2], q[3]);
            to[2 * h + 1] = make_uint4(q[4], q[5], q[6], q[7]);
            s.scale[i + h][r] = d;
        }
    } else {
        const auto low = [](uint4 v, int sh) {
            return make_uint4(v.x >> sh & 0x0f0f0f0fu, v.y >> sh & 0x0f0f0f0fu, v.z >> sh & 0x0f0f0f0fu, v.w >> sh & 0x0f0f0f0fu);
        };
        to[0] = low(raw.q4[0], 0), to[1] = low(raw.q4[1], 0);
        to[2] = low(raw.q4[0], 4), to[3] = low(raw.q4[1], 4);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float d = 0.f, m = 0.f;
            if (raw.blocks > 0) q4k_scale(raw.head, b % 8 + h, d, m);
            s.scale[i + h][r] = d;
            s.minus[i + h][r] = m;
        }
    }
}

// The steps, one bit each, that any of a tile's 128 threads has.
__device__ __forceinline__ uint32_t any_step(uint32_t steps) {
    __shared__ uint32_t part[4];
    if (!__syncthreads_or(steps)) return 0;
#pragma unroll
    for (int o = 16; o; o /= 2) steps |= __shfl_xor_sync(0xffffffffu, steps, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = steps;
    __syncthreads();
    return part[0] | part[1] | part[2] | part[3];
}

// 64 rows by 16 * G tokens and the columns of split blockIdx.z, on 2 x 2 warps of 32 rows by 8 G
// tokens. While a step is multiplied, the bytes of the next are on their way.
template <int F, int D, int G>
__global__ void __launch_bounds__(128) tile(const uint8_t* __restrict__ W, int n, int k, Digits x, Large aside, int m, int splits,
                                            float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    __shared__ __align__(16) Stage stage[2];
    const int nb = k / 32, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int steps = divide_up(nb, 8), first = steps * int(blockIdx.z) / splits * 8, last = min(nb, steps * int(blockIdx.z + 1) / splits * 8);
    const int r0 = blockIdx.x * T_ROWS, t0 = blockIdx.y * 16 * G;
    const size_t stride = F == Q8_0 ? size_t(nb) * 34 : size_t(nb / 8) * 144;

    const int my_row = threadIdx.x / 2, my_half = threadIdx.x % 2 * 2;
    const uint8_t* row = r0 + my_row < n ? W + size_t(r0 + my_row) * stride : nullptr;
    const int rows = (warp >> 1) * 32 + (lane >> 2), g0 = t0 / 8 + (warp & 1) * G, groups = divide_up(m, 8);

    float sum[2][G][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int c = 0; c < 4; ++c) sum[i][g][c] = 0.f;

    Raw<F> raw;
    load<F>(raw, row, first + my_half, nb);
    decode<F>(raw, first + my_half, my_row, stage[0]);
    int now = 0;
    uint32_t large = 0;  // the steps where numbers of this lane's tokens were taken out
    for (int b0 = first; b0 < last; b0 += T_STEP, now ^= 1) {
        const bool more = b0 + T_STEP < last;
        if (more) load<F>(raw, row, b0 + T_STEP + my_half, nb);
        __syncthreads();
        const Stage& s = stage[now];
#pragma unroll
        for (int i = 0; i < T_STEP; ++i) {
            if (b0 + i >= nb) break;
            uint2 b[G][D];
            float2 scale[G], total[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const bool there = g0 + g < groups;
                const size_t at = size_t(min(g0 + g, groups - 1)) * nb + b0 + i;
#pragma unroll
                for (int d = 0; d < D; ++d)
                    b[g][d] = there ? reinterpret_cast<const uint2*>(x.digit + (at * D + d) * 256)[lane] : make_uint2(0, 0);
                scale[g] = reinterpret_cast<const float2*>(x.scale + at * 16)[lane & 3];
                if constexpr (D > 1) {
                    if (scale[g].x < 0.f || scale[g].y < 0.f) large |= 1u << (b0 - first) / T_STEP % 32;
                    scale[g].x = fabsf(scale[g].x), scale[g].y = fabsf(scale[g].y);
                }
                if (F == Q4_K) total[g] = reinterpret_cast<const float2*>(x.scale + at * 16 + 8)[lane & 3];
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = rows + 16 * h;
                const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                const uint32_t a[4] = {c0[0], c1[0], c0[4], c1[4]};
                const float w[2] = {s.scale[i][r], s.scale[i][r + 8]};
                const float less[2] = {F == Q4_K ? s.minus[i][r] : 0.f, F == Q4_K ? s.minus[i][r + 8] : 0.f};
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const Scale<D> even(scale[g].x), odd(scale[g].y);
                    uint32_t c[D][4];
#pragma unroll
                    for (int d = 0; d < D; ++d) {
                        c[d][0] = c[d][1] = c[d][2] = c[d][3] = BIAS_BITS;
                        if (d == 0)
                            mma<true>(c[d], a, b[g][d]);
                        else
                            mma<false>(c[d], a, b[g][d]);
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = (e & 1 ? odd : even)(c, e);
                        sum[h][g][e] = fmaf(v, w[e >> 1], sum[h][g][e]);
                        if (F == Q4_K) sum[h][g][e] = fmaf(e & 1 ? total[g].y : total[g].x, -less[e >> 1], sum[h][g][e]);
                    }
                }
            }
        }
        if (more) decode<F>(raw, b0 + T_STEP + my_half, my_row, stage[now ^ 1]);
    }
    // What was taken out: the step's weights once more, and a product at a time.
    if (const uint32_t which = D > 1 ? any_step(large) : 0) {
        const int count = divide_up(last - first, T_STEP);
#pragma unroll 1
        for (int step = 0; step < count; ++step) {
            if (!(which >> step % 32 & 1)) continue;
            const int b0 = first + step * T_STEP;
            __syncthreads();
            load<F>(raw, row, b0 + my_half, nb);
            decode<F>(raw, b0 + my_half, my_row, stage[0]);
            __syncthreads();
            const Stage& s = stage[0];
#pragma unroll 1
            for (int i = 0; i < min(T_STEP, nb - b0); ++i) {
                uint32_t mask[2 * G], left = 0;
                size_t token[2 * G];
#pragma unroll
                for (int e = 0; e < 2 * G; ++e) {
                    token[e] = (size_t(min(g0 + e / 2, groups - 1)) * 8 + (lane & 3) * 2 + e % 2) * nb + b0 + i;
                    mask[e] = aside.mask[token[e]];
                }
#pragma unroll
                for (int e = 0; e < 2 * G; ++e) left |= mask[e];
                for (; left; left &= left - 1) {
                    const int c = __ffs(left) - 1;
                    float v[2 * G], w[4];
#pragma unroll
                    for (int e = 0; e < 2 * G; ++e) v[e] = mask[e] >> c & 1 ? aside.value[token[e] * 32 + c] : 0.f;
#pragma unroll
                    for (int o = 0; o < 4; ++o) {
                        const int r = rows + 8 * o;
                        const uint8_t q = s.code[r][i * 32 + c];
                        w[o] = F == Q8_0 ? float(int8_t(q)) * s.scale[i][r] : fmaf(float(q), s.scale[i][r], -s.minus[i][r]);
                    }
#pragma unroll
                    for (int e = 0; e < 2 * G; ++e)
#pragma unroll
                        for (int o = 0; o < 4; ++o) sum[o / 2][e / 2][o % 2 * 2 + e % 2] = fmaf(w[o], v[e], sum[o / 2][e / 2][o % 2 * 2 + e % 2]);
                }
            }
        }
    }
    float* out = y + (splits > 1 ? size_t(blockIdx.z) * m * n : 0);
    const size_t ld = splits > 1 ? size_t(n) : ldy;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = r0 + rows + 16 * h + (e >> 1) * 8, t = (g0 + g) * 8 + (lane & 3) * 2 + (e & 1);
                if (r < n && t < m) out[size_t(t) * ld + r] = sum[h][g][e];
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
constexpr int BLOCKS_PER_SM = 6;  // the columns are split until there are this many tiles

int tile_groups(int m) { return m <= 16 ? 1 : m <= 32 ? 2 : 4; }
int tile_splits(int n, int k, int m) {
    const int tiles = divide_up(n, T_ROWS) * divide_up(m, 16 * tile_groups(m));
    const int want = divide_up(attribute(cudaDevAttrMultiProcessorCount) * BLOCKS_PER_SM, tiles);
    const int most = divide_up(k, 256);
    int splits = want < most ? want : most;
    while (most % splits) ++splits;  // equal shares
    return splits;
}
bool tiles(int m) { return m >= TILE_MIN && attribute(cudaDevAttrComputeCapabilityMajor) >= 8; }

template <int F, int D>
void run_tiles(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t s) {
    const Digits in = carve(scratch, k, m, D);
    const int groups = tile_groups(m), splits = tile_splits(n, k, m);
    uint8_t* after = static_cast<uint8_t*>(scratch) + digits_bytes(k, m, D);
    const Large aside = carve_large(after, k, m);
    float* part = reinterpret_cast<float*>(after + (D > 1 ? large_bytes(k, m) : 0));
    launch(digits<F, D>, dim3(divide_up(k, 256), divide_up(m, 8) * 8), 256, s, x, k, m, in, aside);
    const auto kernel = groups == 1 ? tile<F, D, 1> : groups == 2 ? tile<F, D, 2> : tile<F, D, 4>;
    launch(kernel, dim3(divide_up(n, T_ROWS), divide_up(m, 16 * groups), splits), 128, s, W, n, k, in, aside, m, splits, splits > 1 ? part : y, ldy);
    if (splits > 1) launch(add_splits, dim3(divide_up(n, 256), m), 256, s, part, splits, n, m, y, ldy);
}

template <int F>
void run(bool q8, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t s) {
    if (tiles(m)) return q8 ? run_tiles<F, 1>(W, n, k, x, m, y, ldy, scratch, s) : run_tiles<F, 3>(W, n, k, x, m, y, ldy, scratch, s);
    if (q8) {
        launch(rounded_f32<F>, dim3(divide_up(k, 256), m), 256, s, x, k, static_cast<float*>(scratch));
        x = static_cast<const float*>(scratch);
    }
    launch(rows_f32<F>, dim3(divide_up(n, F_ROWS), m), F_WARPS * 32, s, W, n, k, x, y, ldy);
}

int guarded(bool q8, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t s) {
    try {
        if (type != Q8_0 && type != Q4_K) throw std::runtime_error("type 8 (Q8_0) or 12 (Q4_K)");
        if (n < 1 || m < 1 || k < 1 || k % (type == Q8_0 ? 32 : 256)) throw std::runtime_error("k is not a whole number of blocks");
        if (m > 65528) throw std::runtime_error("at most 65,528 tokens a call");
        if ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15)
            throw std::runtime_error("W, x and scratch must be aligned to 16 bytes");
        (type == Q8_0 ? run<Q8_0> : run<Q4_K>)(q8, W, n, k, x, m, y, ldy, scratch, s);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {
const char* quantized_matmul_cuda_error() { return g_err.c_str(); }

size_t quantized_matmul_cuda_scratch_bytes(int, int n, int k, int m, bool q8) {
    if (!tiles(m)) return q8 ? size_t(m) * k * 4 : 16;
    const int splits = tile_splits(n, k, m);
    return digits_bytes(k, m, q8 ? 1 : 3) + (q8 ? 0 : large_bytes(k, m)) + (splits > 1 ? size_t(splits) * m * n * 4 : 0);
}

int quantized_matmul_cuda_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                              void* scratch, cudaStream_t stream) {
    return guarded(false, type, W, n, k, x, m, y, ldy, scratch, stream);
}
int quantized_matmul_cuda_mul_q8(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                                 void* scratch, cudaStream_t stream) {
    return guarded(true, type, W, n, k, x, m, y, ldy, scratch, stream);
}
}
