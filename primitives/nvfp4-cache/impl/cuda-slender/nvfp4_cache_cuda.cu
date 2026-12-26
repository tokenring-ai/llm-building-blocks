// See nvfp4_cache_cuda.h. From SlenderEngine (src/kernels/cuda/qsa_prompt_attn_nvfp4.cu, kv_nvfp4.cu; MIT, see LICENSE), changed:
// impl.json says how.
//
// A thread block takes one head of the cache and up to 16 queries that use it, all of one token or, if the caller says that the
// lists are nested, of several, and walks over the list, or a piece of it, 64
// positions at a time: logits, exponentials, weighted sum of the values. Tensor cores compute both products:
//
//   logits           On compute capability 12.x the keys go into the FP4 tensor cores as they are stored. A query is cut into 8
//                    digits of base 9, -4 .. 4, each of which is an E2M1 number: 9^8 steps, 25 bits, for the largest channel
//                    of 16. The eight products are added up by Horner's rule. On older cards the keys become float16, which
//                    is exact, and a query is the sum of two float16 numbers.
//   weights * values Values become float16, exactly; a weight is the sum of two float16 numbers.
//
// A tensor core that adds to a float32 number cuts off what does not fit. Over a long list that would add up, so every 64 positions
// start from zero and are added to the sums outside.
#include "nvfp4_cache_cuda.h"

#include <algorithm>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define FP4 1
#else
#define FP4 0
#endif

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the stream
// runs its last blocks. PDL_WAIT, the first statement of every kernel, waits for that one's writes and then lets the next one in.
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

constexpr unsigned ALL = 0xffffffffu;
constexpr int STEP = 64;             // positions taken together
constexpr int THREADS = 128;
constexpr int NOTHING = -(1 << 28);  // the exponent of a sum that has seen nothing yet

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
constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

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

// ---- The format ----

// x >= 0 to the nearest E4M3 number, halves to even, as its code; 126 at most.
__device__ __forceinline__ uint32_t scale_code(float x) {
    if (!(x < 448.f)) return 126;
    if (x < 0x1p-6f) return uint32_t(__float2int_rn(x * 512.f));  // 8 is the code of 2^-6
    const uint32_t u = __float_as_uint(x);
    return min((u + 0x7ffffu + (u >> 20 & 1)) >> 20, 126u + (120u << 3)) - (120u << 3);
}
__device__ __forceinline__ float scale_of(uint32_t code) {
    return code < 8 ? float(code) * 0x1p-9f : __uint_as_float((code + (120u << 3)) << 20);
}

// |x| to the nearest E2M1 number, halves to even, with the sign of x.
__device__ __forceinline__ uint32_t code_of(float x) {
    const float a = fabsf(x);
    const uint32_t size = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return size + (__float_as_uint(x) >> 31 << 3);
}

// Two codes in a byte, and their scales as scales() gives them, -> two float16 numbers, exactly.
#if FP4
__device__ __forceinline__ uint32_t scales(uint32_t first, uint32_t second) {
    uint32_t x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(x) : "h"((unsigned short)(first | second << 8)));
    return x;
}
__device__ __forceinline__ uint32_t codes(uint32_t pair) {
    uint32_t x;
    asm("{ .reg .b8 low, high; mov.b16 {low, high}, %1; cvt.rn.f16x2.e2m1x2 %0, low; }" : "=r"(x) : "h"((unsigned short)pair));
    return x;
}
#else
// E4M3's bits, read as those of a float16 number, are 2^-8 of it, below 2^-6 as well; so the table holds the magnitudes times 256.
__device__ __forceinline__ uint32_t scales(uint32_t first, uint32_t second) { return first << 7 | second << 23; }
__device__ __forceinline__ uint32_t codes(uint32_t pair) {
    const uint32_t high = __byte_perm(0x5e5c5800u, 0x66646260u, (pair & 7) << 4 | (pair >> 4 & 7) << 12);  // the high byte of each
    return (high & 0xff00ff00u) | (pair & 8) << 12 | (pair & 0x80) << 24;
}
#endif
__device__ __forceinline__ uint32_t numbers(uint32_t pair, uint32_t scale) {
    const uint32_t c = codes(pair);
    const __half2 x = __hmul2(*reinterpret_cast<const __half2*>(&c), *reinterpret_cast<const __half2*>(&scale));
    return *reinterpret_cast<const uint32_t*>(&x);
}

// A thread a block of 16 channels.
__global__ void encode_kernel(const float* x, int64_t blocks, int dim, uint8_t* out) {
    PDL_WAIT();
    const int64_t i = int64_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= blocks) return;
    const int each = dim / 16, b = int(i % each);
    uint8_t* row = out + i / each * (9 * each);
    float v[16], top = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 f = reinterpret_cast<const float4*>(x)[i * 4 + j];
        v[4 * j] = f.x, v[4 * j + 1] = f.y, v[4 * j + 2] = f.z, v[4 * j + 3] = f.w;
    }
#pragma unroll
    for (int c = 0; c < 16; ++c) top = fmaxf(top, fabsf(v[c]));
    const uint32_t scale = scale_code(top * (1.f / 6.f));
    const float by = scale ? 1.f / scale_of(scale) : 0.f;
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int c = 0; c < 16; ++c) w[c / 8] |= code_of(v[c] * by) << (c % 8 * 4);
    if (each % 8 == 0) {
        *reinterpret_cast<uint2*>(row + 8 * b) = {w[0], w[1]};
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) row[8 * b + j] = uint8_t(w[j / 4] >> (j % 4 * 8));
    }
    row[8 * each + b] = uint8_t(scale);
}

__global__ void decode_kernel(const uint8_t* in, int64_t blocks, int dim, float* x) {
    PDL_WAIT();
    const int64_t i = int64_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= blocks) return;
    const int each = dim / 16, b = int(i % each);
    const uint8_t* row = in + i / each * (9 * each);
    uint32_t w[2] = {0, 0};
    if (each % 8 == 0) {
        const uint2 u = *reinterpret_cast<const uint2*>(row + 8 * b);
        w[0] = u.x, w[1] = u.y;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j / 4] |= uint32_t(row[8 * b + j]) << (j % 4 * 8);
    }
    const uint32_t scale = scales(row[8 * each + b], row[8 * each + b]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p = w[j / 2] >> (j % 2 * 16), a = numbers(p & 0xff, scale), c = numbers(p >> 8 & 0xff, scale);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&a)), g = __half22float2(*reinterpret_cast<const __half2*>(&c));
        reinterpret_cast<float4*>(x)[i * 4 + j] = {f.x, f.y, g.x, g.y};
    }
}

// ---- Attention ----

struct Head {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};

struct Job {
    Nvfp4AttendShape s;
    const float* q;
    const uint8_t *k, *v;
    const int32_t* idx;
    float* y;
    int piece, pieces;  // places in a piece of the list, a multiple of 64
    float* part;        // [pieces][m * heads][dim], the sums of a piece, if there are several
    Head* head;         // [pieces][m * heads]
    int together;       // tokens in a block
};

// 2^e for e <= 0; zero where float32 has no normal number for it
__device__ __forceinline__ float power(int e) { return e < -126 ? 0.f : __uint_as_float(uint32_t(e + 127) << 23); }

template <int BYTES>
__device__ __forceinline__ void copy_async(void* shared, const void* from, bool valid) {  // zeros if not valid
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // `ca`, by way of the first cache: neighbouring tokens read mostly the same rows, and 7% faster than past it
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(uint32_t(__cvta_generic_to_shared(shared))),
                 "l"(from), "n"(BYTES), "r"(valid ? BYTES : 0));
#endif
}
__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::);
#endif
}
__device__ __forceinline__ void wait_but_one() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;" ::);
#endif
}

// c[16][8] += a[16][16] b[16][8]
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t half_bits(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ __forceinline__ float half_at(uint32_t bits) { return __half2float(__ushort_as_half(uint16_t(bits))); }
// Two numbers -> their high parts and their low parts.
__device__ __forceinline__ void split(float x, float y, uint32_t& high, uint32_t& low) {
    const uint32_t a = half_bits(x), b = half_bits(y);
    high = a | b << 16;
    low = half_bits(x - half_at(a)) | half_bits(y - half_at(b)) << 16;
}

#if FP4
constexpr int DIGITS = 8, MOST = 21523360;  // (9^8 - 1) / 2

// c[16][8] += a[16][64] b[64][8], both in NVFP4
__device__ __forceinline__ void mma_fp4(float (&c)[4], const uint32_t (&a)[4], uint2 b, uint32_t scale_a, uint32_t scale_b) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %11}, {%12}, {%11, %11};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(scale_a), "h"((unsigned short)0), "r"(scale_b));
}

// Eight channels, none above `top` in magnitude -> their digits, the highest first, as codes. Digit d becomes d / 2.
__device__ __forceinline__ void digits(const float (&x)[8], float top, uint32_t (&out)[DIGITS]) {
    const float up = top > 0.f ? float(MOST) / top : 0.f;
#pragma unroll
    for (int u = 0; u < DIGITS; ++u) out[u] = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        uint32_t n = uint32_t(max(-MOST, min(MOST, __float2int_rn(x[e] * up))) + MOST);
#pragma unroll
        for (int u = DIGITS - 1; u >= 0; --u) {
            const uint32_t rest = n / 9, d = n - rest * 9;
            n = rest;
            out[u] |= uint32_t(0x432109abcull >> (d * 4) & 15) << (4 * e);
        }
    }
}
#endif

__host__ __device__ constexpr int row_bytes(int w) { return 36 * w; }
__host__ __device__ constexpr int row_stride(int w) { return (36 * w + 7) & ~7; }  // in shared memory

template <int W, int PARTS>
struct Shared {
    alignas(16) uint8_t kv[2][STEP][row_stride(W)];  // keys and values
#if FP4
    uint2 q[PARTS][W][DIGITS][32];                   // as a lane needs them
    uint32_t q_scales[PARTS][W][8];
#else
    alignas(4) uint16_t q[2][PARTS * 8][W * 64];     // high and low parts
#endif
    float q_top[W][PARTS * 8], q_unit[PARTS * 8];
    alignas(16) float s[PARTS * 8][STEP + 4];        // logits; the rows start in different banks
    alignas(8) uint16_t p[2][PARTS * 8][STEP + 8];   // weights
    int32_t at[2][STEP];                             // positions
    uint16_t seen[2][STEP];                          // a bit for each token of the block that has it on its list
    float down[PARTS * 8], sum[PARTS * 8];
    int exponent[PARTS * 8];
};

// Grid (groups of `together` tokens, kv_heads * tiles of 8 * PARTS query heads, pieces). dim = 64 W. Several tokens or several tiles, not both.
template <int W, int PARTS, bool SHARED>
__global__ void __launch_bounds__(THREADS, PARTS == 1 ? 3 : 2) walk(Job job) {
    PDL_WAIT();
    __shared__ Shared<W, PARTS> S;
    constexpr int R = PARTS * 8, WIDTH = W * 64;
    const int me = threadIdx.x, lane = me & 31, warp = me >> 5, g = lane >> 2, t = lane & 3;
    const int group = job.s.heads / job.s.kv_heads, tiles = (group + R - 1) / R;
    const int kv = blockIdx.y / tiles, h0 = blockIdx.y % tiles * R;
    const int token = blockIdx.x * job.together, tokens = min(job.together, job.s.m - token), rows = min(R, tokens * group - h0);
    const auto of = [&](int r) { return SHARED ? r / group : 0; };  // the token of query r, within the block
    const auto output = [&](int r) { return size_t(token + of(r)) * job.s.heads + kv * group + h0 + r - of(r) * group; };
    const int first = blockIdx.z * job.piece, end = min(first + job.piece, job.s.k);

    const auto fill = [&](int c, int buffer) {
        if (me >= STEP) return;
        int at = -1;
        uint32_t seen = 0;
        if (c + me < end) {
            for (int i = 0; i < tokens; ++i) {  // the last token has the longest list
                at = job.idx[size_t(token + i) * job.s.k + c + me];
                seen |= uint32_t(at >= 0) << i;
            }
        }
        S.at[buffer][me] = at;
        S.seen[buffer][me] = uint16_t(seen);
    };
    const auto stage = [&](int plane, int buffer) {
        constexpr int BYTES = W == 4 ? 16 : W == 2 ? 8 : 4, EACH = row_bytes(W) / BYTES;
        const uint8_t* cache = plane ? job.v : job.k;
#pragma unroll
        for (int i = me; i < STEP * EACH; i += THREADS) {
            const int cell = i / EACH, b = i % EACH * BYTES, j = S.at[buffer][cell];
            copy_async<BYTES>(&S.kv[plane][cell][b], cache + (j < 0 ? 0 : (size_t(j) * job.s.kv_heads + kv) * row_bytes(W) + b), j >= 0);
        }
        commit();
    };

    if (me < R) S.sum[me] = 0.f, S.exponent[me] = NOTHING;
    fill(first, 0);
    __syncthreads();
    stage(0, 0);
    stage(1, 0);
    fill(first + STEP, 1);

    // The queries: a warp takes 64 channels.
#if FP4
    if (warp < W) {
        float x[PARTS][2][8];
#pragma unroll
        for (int n = 0; n < PARTS; ++n) {
            const int h = n * 8 + g;
            float top = 0.f;
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int e = 0; e < 8; e += 4) {
                    float4 f = {0.f, 0.f, 0.f, 0.f};
                    if (h < rows) f = *reinterpret_cast<const float4*>(job.q + output(h) * WIDTH + warp * 64 + i * 32 + t * 8 + e);
                    x[n][i][e] = f.x, x[n][i][e + 1] = f.y, x[n][i][e + 2] = f.z, x[n][i][e + 3] = f.w;
                    top = fmaxf(top, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
                }
            top = fmaxf(top, __shfl_xor_sync(ALL, top, 1));
            top = fmaxf(top, __shfl_xor_sync(ALL, top, 2));
            if (t == 0) S.q_top[warp][h] = top;
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < PARTS; ++n) {
            const int h = n * 8 + g;
            float top = 0.f;
#pragma unroll
            for (int w = 0; w < W; ++w) top = fmaxf(top, S.q_top[w][h]);
            // Scales are E4M3 numbers times `unit`, rounded up: no channel may be above its scale.
            const float unit = top * (1.0001f / 448.f), up = unit >= 0x1p-120f ? 1.f / unit : 0.f;
            if (warp == 0 && t == 0) S.q_unit[h] = up > 0.f ? unit * (2.f / float(MOST)) * job.s.scale * 1.44269504f : 0.f;
            uint32_t code[2], w[2][DIGITS];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float most = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) most = fmaxf(most, fabsf(x[n][i][e]));
                most = fmaxf(most, __shfl_xor_sync(ALL, most, 1));
                code[i] = scale_code(most * up);
                if (scale_of(code[i]) * unit < most && code[i] < 126) ++code[i];
                digits(x[n][i], up > 0.f ? scale_of(code[i]) * unit : 0.f, w[i]);
            }
#pragma unroll
            for (int u = 0; u < DIGITS; ++u) S.q[n][warp][u][lane] = {w[0][u], w[1][u]};
            const uint32_t two = code[0] | code[1] << 16, all = two | __shfl_xor_sync(ALL, two, 2) << 8;
            if (t == 0) S.q_scales[n][warp][g] = all;
        }
    } else {
        __syncthreads();
    }
#else
    // Times a power of two that brings the largest channel to between 2^14 and 2^15
    for (int h = warp; h < R; h += THREADS / 32) {
        float x[W * 2];
        uint32_t top = 0;
#pragma unroll
        for (int e = 0; e < W * 2; ++e) {
            x[e] = h < rows ? job.q[output(h) * WIDTH + lane + 32 * e] : 0.f;
            top = max(top, __float_as_uint(x[e]) & 0x7fffffffu);
        }
#pragma unroll
        for (int i = 16; i; i /= 2) top = max(top, __shfl_xor_sync(ALL, top, i));
        const int e = int(top >> 23) - 127;                       // below 2^-100 a query counts as zero
        const float up = e < -100 ? 0.f : __uint_as_float(uint32_t(14 - min(e, 100) + 127) << 23);
        if (lane == 0) S.q_unit[h] = e < -100 ? 0.f : __uint_as_float(uint32_t(min(e, 100) - 14 + 127) << 23) * job.s.scale * 1.44269504f;
#pragma unroll
        for (int i = 0; i < W * 2; ++i) {
            const uint32_t a = half_bits(x[i] * up);
            S.q[0][h][lane + 32 * i] = uint16_t(a);
            S.q[1][h][lane + 32 * i] = uint16_t(half_bits(x[i] * up - half_at(a)));
        }
    }
    __syncthreads();
#endif

    int token_of[PARTS][2];  // of the lane's queries
#pragma unroll
    for (int i = 0; i < 2 * PARTS; ++i) token_of[i / 2][i % 2] = of(i / 2 * 8 + 2 * t + i % 2);
    float acc[W][PARTS][4];  // [16 channels][8 heads][the lane's 2 x 2 of them]
#pragma unroll
    for (int i = 0; i < W * PARTS * 4; ++i) acc[i / (PARTS * 4)][i / 4 % PARTS][i % 4] = 0.f;

#pragma unroll 1
    for (int c = first, now = 0; c < end; c += STEP, now ^= 1) {
        wait_but_one();  // the keys are here
        __syncthreads();
        if (S.at[now][0] < 0) break;
        const bool more = S.at[now ^ 1][0] >= 0;

        // Logits of 16 positions
        {
            const int cell[2] = {warp * 16 + g, warp * 16 + g + 8};
            const uint32_t seen[2] = {S.seen[now][cell[0]], S.seen[now][cell[1]]};
            float s[PARTS][2][4];
#pragma unroll
            for (int i = 0; i < PARTS * 8; ++i) s[i / 8][i / 4 % 2][i % 4] = 0.f;
#if FP4
            uint32_t a[W][4], a_scales[W];
#pragma unroll
            for (int w = 0; w < W; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) a[w][i] = *reinterpret_cast<const uint32_t*>(&S.kv[0][cell[i % 2]][w * 32 + i / 2 * 16 + 4 * t]);
                a_scales[w] = *reinterpret_cast<const uint32_t*>(&S.kv[0][cell[lane & 1]][W * 32 + w * 4]);
            }
#pragma unroll
            for (int n = 0; n < PARTS; ++n)
#pragma unroll
                for (int u = 0; u < DIGITS; ++u) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) s[n][i / 4][i % 4] *= 9.f;
#pragma unroll
                    for (int w = 0; w < W; ++w) mma_fp4(s[n][w % 2], a[w], S.q[n][w][u][lane], a_scales[w], S.q_scales[n][w][g]);
                }
#else
#pragma unroll
            for (int b = 0; b < W * 4; ++b) {
                uint32_t a[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint8_t* row = S.kv[0][cell[i % 2]];
                    a[i] = numbers(row[b * 8 + i / 2 * 4 + t], scales(row[W * 32 + b], row[W * 32 + b]));
                }
#pragma unroll
                for (int n = 0; n < PARTS; ++n)
#pragma unroll
                    for (int i = 1; i >= 0; --i) {
                        const uint16_t* q = &S.q[i][n * 8 + g][b * 16 + 2 * t];
                        mma(s[n][b % 2], a, *reinterpret_cast<const uint32_t*>(q), *reinterpret_cast<const uint32_t*>(q + 8));
                    }
            }
#endif
#pragma unroll
            for (int n = 0; n < PARTS; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int h = n * 8 + 2 * t + i % 2;
                    S.s[h][cell[i / 2]] = (SHARED ? seen[i / 2] >> token_of[n][i % 2] & 1 : seen[i / 2]) ? (s[n][0][i] + s[n][1][i]) * S.q_unit[h] : -INFINITY;
                }
        }
        __syncthreads();
        if (more) stage(0, now ^ 1);
        else commit();

        // Exponentials, 2^s relative to a power of two not below the largest so far. When that grows, the sums
        // shrink by a power of two, which is exact.
        {
            constexpr int LANES = THREADS / R, EACH = STEP / LANES;
            const int h = me / LANES, i0 = me % LANES * EACH;
            float s[EACH], most = -INFINITY;
#pragma unroll
            for (int i = 0; i < EACH; ++i) s[i] = S.s[h][i0 + i], most = fmaxf(most, s[i]);
#pragma unroll
            for (int i = 1; i < LANES; i *= 2) most = fmaxf(most, __shfl_xor_sync(ALL, most, i));
            const int old = S.exponent[h], top = max(old, int(ceilf(most)));
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < EACH; i += 2) {
                const float a = exp2f(s[i] - float(top)), b = exp2f(s[i + 1] - float(top));
                sum += a + b;
                uint32_t high, low;
                split(a * 32768.f, b * 32768.f, high, low);
                *reinterpret_cast<uint32_t*>(&S.p[0][h][i0 + i]) = high;
                *reinterpret_cast<uint32_t*>(&S.p[1][h][i0 + i]) = low;
            }
#pragma unroll
            for (int i = 1; i < LANES; i *= 2) sum += __shfl_xor_sync(ALL, sum, i);
            if (i0 == 0) {
                const float down = power(old - top);
                S.down[h] = down;
                S.sum[h] = S.sum[h] * down + sum;
                S.exponent[h] = top;
            }
        }
        wait_but_one();  // the values are here
        __syncthreads();

        // Weights times values: 16 W channels
        {
            uint32_t p[4][PARTS][2][2];
            float down[PARTS][2];
#pragma unroll
            for (int i = 0; i < 2 * PARTS; ++i) down[i / 2][i % 2] = S.down[i / 2 * 8 + 2 * t + i % 2];
#pragma unroll
            for (int i = 0; i < 16 * PARTS; ++i)
                p[i / 4 % 4][i / 16][i / 2 % 2][i % 2] =
                    *reinterpret_cast<const uint32_t*>(&S.p[i / 2 % 2][i / 16 * 8 + g][i / 4 % 4 * 16 + i % 2 * 8 + 2 * t]);
#pragma unroll
            for (int b = 0; b < W; ++b) {
                const int block = warp * W + b;
                float c16[PARTS][4];
#pragma unroll
                for (int i = 0; i < PARTS * 4; ++i) c16[i / 4][i % 4] = 0.f;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint8_t *x = S.kv[1][n * 16 + i * 8 + 2 * t], *z = x + row_stride(W);
                        const uint32_t scale = scales(x[W * 32 + block], z[W * 32 + block]);
                        const uint2 cx = *reinterpret_cast<const uint2*>(x + block * 8), cz = *reinterpret_cast<const uint2*>(z + block * 8);
                        a[2 * i] = numbers((cx.x >> (g * 4) & 15) | (cz.x >> (g * 4) & 15) << 4, scale);
                        a[2 * i + 1] = numbers((cx.y >> (g * 4) & 15) | (cz.y >> (g * 4) & 15) << 4, scale);
                    }
#pragma unroll
                    for (int m = 0; m < PARTS; ++m) {
                        mma(c16[m], a, p[n][m][1][0], p[n][m][1][1]);
                        mma(c16[m], a, p[n][m][0][0], p[n][m][0][1]);
                    }
                }
#pragma unroll
                for (int m = 0; m < PARTS; ++m)
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[b][m][i] = fmaf(acc[b][m][i], down[m][i % 2], c16[m][i]);
            }
        }
        __syncthreads();
        if (more) {
            stage(1, now ^ 1);
            fill(c + 2 * STEP, now);
        } else {
            break;
        }
    }

    __syncthreads();
    const size_t before = size_t(blockIdx.z) * job.s.m * job.s.heads;  // rows of the pieces before this one
#pragma unroll
    for (int n = 0; n < PARTS; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = n * 8 + 2 * t + i;
            if (h >= rows) continue;
            const float by = job.pieces > 1 ? 1.f : S.sum[h] > 0.f ? 0x1p-15f / S.sum[h] : 0.f;
            float* y = job.pieces > 1 ? job.part + (before + output(h)) * WIDTH : job.y + output(h) * WIDTH;
#pragma unroll
            for (int b = 0; b < W; ++b)
#pragma unroll
                for (int j = 0; j < 2; ++j) y[(warp * W + b) * 16 + j * 8 + g] = acc[b][n][2 * j + i] * by;
        }
    if (job.pieces > 1 && me < rows) job.head[before + output(me)] = {S.exponent[me], S.sum[me]};
}

// Adds up the pieces. A block an output row, a thread a channel.
__global__ void __launch_bounds__(256) merge(Job job) {
    PDL_WAIT();
    const size_t rows = size_t(job.s.m) * job.s.heads, row = blockIdx.x;
    int most = NOTHING;
#pragma unroll 4
    for (int c = 0; c < job.pieces; ++c) most = max(most, job.head[c * rows + row].exponent);
    float sum = 0.f, total = 0.f;
#pragma unroll 4
    for (int c = 0; c < job.pieces; ++c) {
        const Head h = job.head[c * rows + row];
        const float f = power(h.exponent - most);
        total += h.sum * f;
        sum = fmaf(job.part[(c * rows + row) * job.s.dim + threadIdx.x], f, sum);
    }
    job.y[row * job.s.dim + threadIdx.x] = total > 0.f ? sum * 0x1p-15f / total : 0.f;
}

// ---- Choosing ----

// Tokens that share a walk
int together(const Nvfp4AttendShape& s) { return s.nested ? std::max(1, std::min(s.m, 16 / (s.heads / s.kv_heads))) : 1; }
int parts(const Nvfp4AttendShape& s) { return s.heads / s.kv_heads * together(s) > 8 ? 2 : 1; }
int tiles(const Nvfp4AttendShape& s) { return divide_up(s.heads / s.kv_heads, 8 * parts(s)); }

// Places in a piece of the list. Pieces fill the card when there are few tokens. Two blocks for each multiprocessor were best on an RTX PRO
// 6000 Blackwell, four on an RTX 4070, within 20% of the best cut for 1 to 40 tokens.
int piece(const Nvfp4AttendShape& s) {
    const int steps = divide_up(s.k, STEP);
    const long blocks = long(divide_up(s.m, together(s))) * s.kv_heads * tiles(s), each = attribute(cudaDevAttrComputeCapabilityMajor) >= 12 ? 2 : 4;
    const long room = attribute(cudaDevAttrMultiProcessorCount) * each;
    const int most = steps > 32 ? divide_up(steps, 2) : steps;  // a piece of 64 places is mostly starting and adding up
    return divide_up(steps, int(std::max(1L, std::min(long(most), room / blocks)))) * STEP;
}

template <int W>
void launch_walk(const Job& job, cudaStream_t stream) {
    const dim3 grid(divide_up(job.s.m, job.together), job.s.kv_heads * tiles(job.s), job.pieces);
    const auto kernel = job.together > 1 ? parts(job.s) == 1 ? walk<W, 1, true> : walk<W, 2, true>
                                         : parts(job.s) == 1 ? walk<W, 1, false> : walk<W, 2, false>;
    launch(kernel, grid, THREADS, stream, job);
}

template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

const char* nvfp4_cache_cuda_error() { return g_err.c_str(); }

int nvfp4_cache_cuda_encode(const float* x, int64_t rows, int dim, uint8_t* out, cudaStream_t stream) {
    return guarded([&] {
        if (dim < 16 || dim % 16 || rows < 1) throw std::runtime_error("dim has to be a multiple of 16");
        launch(encode_kernel, dim3(unsigned((rows * (dim / 16) + THREADS - 1) / THREADS)), THREADS, stream, x, rows * (dim / 16), dim, out);
    });
}

int nvfp4_cache_cuda_decode(const uint8_t* in, int64_t rows, int dim, float* x, cudaStream_t stream) {
    return guarded([&] {
        if (dim < 16 || dim % 16 || rows < 1) throw std::runtime_error("dim has to be a multiple of 16");
        launch(decode_kernel, dim3(unsigned((rows * (dim / 16) + THREADS - 1) / THREADS)), THREADS, stream, in, rows * (dim / 16), dim, x);
    });
}

size_t nvfp4_cache_cuda_scratch_bytes(const Nvfp4AttendShape& s) {
    const int n = divide_up(s.k, piece(s));
    return n == 1 ? 16 : size_t(n) * s.m * s.heads * (s.dim * sizeof(float) + sizeof(Head));
}

int nvfp4_cache_cuda_attend(const Nvfp4AttendShape& s, const float* q, const uint8_t* k, const uint8_t* v, const int32_t* idx, float* y,
                            void* scratch, cudaStream_t stream) {
    return guarded([&] {
        if (s.dim < 64 || s.dim > 256 || s.dim % 64) throw std::runtime_error("dim has to be 64, 128, 192 or 256");
        if (s.m < 1 || s.k < 1 || s.kv_heads < 1 || s.heads < 1 || s.heads % s.kv_heads) throw std::runtime_error("bad shape");
        if (attribute(cudaDevAttrComputeCapabilityMajor) < 8) throw std::runtime_error("compute capability 8.0 or later is needed");
        Job job = {s, q, k, v, idx, y};
        job.piece = piece(s);
        job.pieces = divide_up(s.k, job.piece);
        job.together = together(s);
        job.part = static_cast<float*>(scratch);
        job.head = reinterpret_cast<Head*>(job.part + size_t(job.pieces) * s.m * s.heads * s.dim);
        if (s.dim == 64) launch_walk<1>(job, stream);
        else if (s.dim == 128) launch_walk<2>(job, stream);
        else if (s.dim == 192) launch_walk<3>(job, stream);
        else launch_walk<4>(job, stream);
        if (job.pieces > 1) launch(merge, dim3(s.m * s.heads), s.dim, stream, job);
    });
}
