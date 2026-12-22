// See iq_matmul_cuda.h.
//
// The codes of these formats are small integers times a scale by 16 or 32 columns, so all products are
// integer products. The activations are split into 8-bit digits first (`digits`): three for `mul`, one
// for `mul_q8`. The products of a group of columns add up exactly in int32; then the digits' sums are put
// together and scaled in float32.
//
// - One token: `rows`, with the four-way dot product dp4a. A block of threads takes 4 rows of W, a warp
//   every 4th group of 256 columns, a lane 32 columns of one row.
// - More: `tile`, 64 rows by up to 64 tokens on the integer tensor cores. Each block of W is unpacked once
//   for all tokens of the tile, into shared memory.
//
// Unpacking (`unpack`): the table of the format is copied to shared memory by every block of threads,
// already as the magnitudes' bytes, 4 or 8 columns an entry; the signs are put on 4 columns at a time.
// IQ4_XS needs no table in memory: its 16 values are the bytes of four registers, and the `prmt`
// instruction selects by nibbles.
//
// The block layouts, the tables, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include "iq_matmul_cuda.h"

#include <cmath>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "iq_tables.h"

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

enum { IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23 };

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

// ---- Formats ----

__host__ __device__ constexpr int block_bytes(int f) {
    return f == IQ2_XXS ? 66 : f == IQ2_XS ? 74 : f == IQ2_S ? 82 : f == IQ3_XXS ? 98 : f == IQ3_S ? 110 : 136;
}
// Scales for 32 columns: two for these, one for the others.
__host__ __device__ constexpr int scales(int f) { return f == IQ2_XS || f == IQ2_S ? 2 : 1; }
// What a block's float16 is multiplied with, next to the integer scale.
__host__ __device__ constexpr float unit(int f) { return f == IQ3_S || f == IQ4_XS ? 1.f : f == IQ3_XXS ? 0.25f : 0.125f; }

// A table as 32-bit words of four magnitudes: two words an entry for IQ2, one for IQ3.
template <int WORDS>
struct Table {
    uint32_t w[WORDS];
};
template <int N>
constexpr Table<2 * N> bytes_iq2(const uint16_t (&grid)[N]) {
    Table<2 * N> t{};
    for (int i = 0; i < 8 * N; ++i) {
        const int c = grid[i / 8] >> 2 * (i % 8) & 3;
        t.w[i / 4] |= uint32_t(c == 0 ? 8 : c == 1 ? 25 : 43) << 8 * (i % 4);
    }
    return t;
}
template <int N>
constexpr Table<N> bytes_iq3(const uint16_t (&grid)[N], bool odd) {
    Table<N> t{};
    for (int i = 0; i < 4 * N; ++i) {
        const int c = grid[i / 4] >> 3 * (i % 4) & 7;
        t.w[i / 4] |= uint32_t(odd ? 2 * c + 1 : c == 7 ? 62 : 8 * c + 4) << 8 * (i % 4);
    }
    return t;
}
__device__ constexpr Table<512> TABLE_IQ2_XXS = bytes_iq2(iq_tables::GRID_IQ2_XXS);
__device__ constexpr Table<1024> TABLE_IQ2_XS = bytes_iq2(iq_tables::GRID_IQ2_XS);
__device__ constexpr Table<2048> TABLE_IQ2_S = bytes_iq2(iq_tables::GRID_IQ2_S);
__device__ constexpr Table<256> TABLE_IQ3_XXS = bytes_iq3(iq_tables::GRID_IQ3_XXS, false);
__device__ constexpr Table<512> TABLE_IQ3_S = bytes_iq3(iq_tables::GRID_IQ3_S, true);

__host__ __device__ constexpr int table_words(int f) {
    return f == IQ2_XXS ? 512 : f == IQ2_XS ? 1024 : f == IQ2_S ? 2048 : f == IQ3_XXS ? 256 : f == IQ3_S ? 512 : 4;
}
// The block's copy; every thread takes part.
template <int F>
__device__ __forceinline__ void copy_table(uint32_t* to) {
    if constexpr (F != IQ4_XS) {
        const uint32_t* from = F == IQ2_XXS ? TABLE_IQ2_XXS.w : F == IQ2_XS ? TABLE_IQ2_XS.w : F == IQ2_S ? TABLE_IQ2_S.w
                             : F == IQ3_XXS ? TABLE_IQ3_XXS.w : TABLE_IQ3_S.w;
        for (int i = threadIdx.x; i < table_words(F) / 4; i += blockDim.x)
            reinterpret_cast<uint4*>(to)[i] = make_uint4(from[4 * i], from[4 * i + 1], from[4 * i + 2], from[4 * i + 3]);
    }
}

// ---- Reading blocks ----

// Blocks start at even addresses.
__device__ __forceinline__ uint32_t load2(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ uint32_t load4(const uint8_t* p) { return load2(p) | load2(p + 2) << 16; }
__device__ __forceinline__ uint2 load8(const uint8_t* p) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(p);
    const auto word = [](uintptr_t a) { return *reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3)); };
    const uint32_t a = word(at), b = word(at + 4), c = word(at + 7), sh = uint32_t(at & 2) * 8;
    return make_uint2(__funnelshift_r(a, b, sh), __funnelshift_r(b, c, sh));
}

// 32 columns as they are in the file.
struct Raw {
    uint2 a, b;        // indices or codes; signs
    uint32_t c, e, d;  // high bits of indices, scale bits, the float16
};
template <int F>
__device__ __forceinline__ void load(Raw& r, const uint8_t* block, int i) {
    if constexpr (F == IQ4_XS) {
        const uint2 head = *reinterpret_cast<const uint2*>(block);
        r.d = head.x & 0xffff, r.c = head.x >> 16, r.e = head.y;
        r.a = reinterpret_cast<const uint2*>(block + 8)[2 * i];
        r.b = reinterpret_cast<const uint2*>(block + 8)[2 * i + 1];
        return;
    }
    r.d = load2(block);
    if constexpr (F == IQ2_XXS) {
        r.a = load8(block + 2 + 8 * i);
    } else if constexpr (F == IQ2_XS) {
        r.a = load8(block + 2 + 8 * i);
        r.e = block[66 + i];
    } else if constexpr (F == IQ2_S) {
        r.a.x = load4(block + 2 + 4 * i);
        r.b.x = load4(block + 34 + 4 * i);
        r.c = block[66 + i];
        r.e = block[74 + i];
    } else if constexpr (F == IQ3_XXS) {
        r.a = load8(block + 2 + 8 * i);
        r.b.x = load4(block + 66 + 4 * i);
    } else {
        r.a = load8(block + 2 + 8 * i);
        r.b.x = load4(block + 74 + 4 * i);
        r.c = block[66 + i];
        r.e = block[106 + i / 2];
    }
}

// Four bytes, none of them zero, negated where the lowest four bits of s are set.
__device__ __forceinline__ uint32_t negate(uint32_t g, uint32_t s) {
    const uint32_t ones = (s & 15) * 0x00204081u & 0x01010101u;
    return (g ^ ones * 255u) + ones;
}
__device__ __forceinline__ uint32_t eighth_sign(uint32_t seven) { return seven | __popc(seven) << 7; }  // bits above 7 are not read

__device__ __forceinline__ uint32_t permute(uint32_t low, uint32_t high, uint32_t select) {
    // bit 3 of a selector: eight copies of the byte's highest bit instead of the byte
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(low), "r"(high), "r"(select));
    return r;
}
// IQ4_XS: the values for the nibbles in the lower 16 bits of q. The tables hold seven bits of each value, so
// that a selector of the other half gives zero; the sign is bit 3 of the nibble, inverted.
__device__ __forceinline__ uint32_t iq4_values(uint32_t q) {
    constexpr auto four = [](int i) {
        uint32_t w = 0;
        for (int j = 0; j < 4; ++j) w |= uint32_t(iq_tables::IQ4_VALUES[4 * i + j] & 127) << 8 * j;
        return w;
    };
    constexpr uint32_t t0 = four(0), t1 = four(1), t2 = four(2), t3 = four(3);
    const uint32_t high = permute(q << 4, q, 0x5140);  // bit 3 of nibble i -> bit 7 of byte i
    return permute(t0, t1, q) | permute(t2, t3, q ^ 0x8888) | (~high & 0x80808080u);
}

// -> 32 signed codes in the order of the columns, and the integer scales.
template <int F>
__device__ __forceinline__ void unpack(const Raw& r, int i, const uint32_t* table, uint32_t (&code)[8], int (&scale)[2]) {
    if constexpr (F == IQ4_XS) {
        const uint32_t q[4] = {r.a.x, r.a.y, r.b.x, r.b.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a = iq4_values(q[j]), b = iq4_values(q[j] >> 16);  // columns 0, 16, 1, 17 and 2, 18, 3, 19
            code[j] = __byte_perm(a, b, 0x6420);
            code[4 + j] = __byte_perm(a, b, 0x7531);
        }
        scale[0] = int((r.e >> 4 * i & 15) | (r.c >> 2 * i & 3) << 4) - 32;
    } else {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t at0, at1, s;  // the words for 4 columns each, and 8 signs
            if constexpr (F == IQ2_XXS) {
                at0 = (r.a.x >> 8 * l & 255) * 2;
                s = eighth_sign(r.a.y >> 7 * l & 127);
            } else if constexpr (F == IQ2_XS) {
                const uint32_t v = (l & 2 ? r.a.y : r.a.x) >> 16 * (l & 1) & 0xffff;
                at0 = (v & 511) * 2;
                s = eighth_sign(v >> 9);
            } else if constexpr (F == IQ2_S) {
                at0 = ((r.a.x >> 8 * l & 255) | (r.c >> 2 * l & 3) << 8) * 2;
                s = r.b.x >> 8 * l;
            } else {
                const uint32_t two = (l & 2 ? r.a.y : r.a.x) >> 16 * (l & 1);
                at0 = two & 255;
                at1 = two >> 8 & 255;
                if constexpr (F == IQ3_XXS) {
                    s = eighth_sign(r.b.x >> 7 * l & 127);
                } else {
                    at0 |= (r.c >> 2 * l & 1) << 8;
                    at1 |= (r.c >> (2 * l + 1) & 1) << 8;
                    s = r.b.x >> 8 * l;
                }
            }
            uint32_t g0, g1;
            if constexpr (F == IQ3_XXS || F == IQ3_S) {
                g0 = table[at0], g1 = table[at1];
            } else {
                const uint2 g = *reinterpret_cast<const uint2*>(table + at0);
                g0 = g.x, g1 = g.y;
            }
            code[2 * l] = negate(g0, s);
            code[2 * l + 1] = negate(g1, s >> 4);
        }
        if constexpr (F == IQ2_XXS) { scale[0] = 2 * int(r.a.y >> 28) + 1; }
        if constexpr (F == IQ3_XXS) { scale[0] = 2 * int(r.b.x >> 28) + 1; }
        if constexpr (F == IQ3_S) { scale[0] = 2 * int(r.e >> 4 * (i & 1) & 15) + 1; }
        if constexpr (scales(F) == 2) { scale[0] = 2 * int(r.e & 15) + 1, scale[1] = 2 * int(r.e >> 4) + 1; }
    }
    if constexpr (scales(F) == 1) { scale[1] = scale[0]; }
}
__device__ __forceinline__ float block_scale(const Raw& r, float unit) { return __half2float(__ushort_as_half(uint16_t(r.d))) * unit; }

// ---- Activations as integers ----

// 256 columns of one token, a thread each: rounded to 8 bits as ggml's Q8_K. The first of the largest
// becomes -127, halves to even. Returns the scale.
__device__ __forceinline__ float round_q8(float v, int& code) {
    __shared__ float most[8], signed_most[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float peak = fabsf(v);
#pragma unroll
    for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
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

// D digits of each activation, the highest first, and a scale by 32 columns.
//  - for `rows` (one token): by 256 columns D times 256 bytes in the order of the columns; [k / 32] scales.
//  - for `tile`: by 8 tokens and 32 columns D times 256 bytes, in the order the lanes of a warp take them
//    for mma.m16n8k32; and [8] scales.
struct Digits {
    uint8_t* digit;
    float* scale;
};
size_t digits_bytes(int k, int m, int d) { return size_t(m == 1 ? 1 : divide_up(m, 8) * 8) * (size_t(k) * d + size_t(k / 32) * 4); }
Digits carve(void* scratch, int k, int m, int d) {
    uint8_t* p = static_cast<uint8_t*>(scratch);
    return {p, reinterpret_cast<float*>(p + size_t(m == 1 ? 1 : divide_up(m, 8) * 8) * k * d)};
}

// Grid (k / 256, tokens), a warp a token and 32 columns. D = 3: x = X * scale, X a 24-bit integer and scale
// a power of two, the largest |X| at least 2^22; X = d0 * 65536 + d1 * 256 + d2, d0 signed, the others not.
template <int D, bool ONE>
__global__ void __launch_bounds__(256) digits(const float* __restrict__ x, int k, int m, Digits out) {
    PDL_WAIT();
    const int lane = threadIdx.x & 31, t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    const float v = t < m ? x[size_t(t) * k + j] : 0.f;
    int X;
    float scale;
    if constexpr (D == 1) {
        scale = round_q8(v, X);
    } else {
        float peak = fabsf(v);
#pragma unroll
        for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
        const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
        X = min((1 << 23) - 1, int(rintf(scalbnf(v, e))));
        scale = __any_sync(0xffffffffu, !isfinite(v)) ? NAN : scalbnf(1.f, -e);
    }
    const size_t at = ONE ? j / 32 : size_t(t / 8) * (k / 32) + j / 32;
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const uint8_t b = uint8_t(X >> (8 * (D - 1 - d)));
        if constexpr (ONE) {
            out.digit[(size_t(blockIdx.x) * D + d) * 256 + threadIdx.x] = b;
        } else {
            const int word = lane / 4, byte = ((t % 8 * 4 + word % 4) * 2 + word / 4) * 4 + lane % 4;
            out.digit[(at * D + d) * 256 + byte] = b;
        }
    }
    if (lane == 0) out.scale[ONE ? at : at * 8 + t % 8] = scale;
}

// ---- One token ----

constexpr int F_ROWS = 4, F_WARPS = 4;

// a: signed bytes, b: signed or not
template <bool Signed>
__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
    int r;
    if constexpr (Signed) {
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    } else {
        asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    }
    return r;
}

// Grid n / 4. The digits of the 256 columns of the warp's step are copied to shared memory first.
template <int F, int D>
__global__ void __launch_bounds__(F_WARPS * 32) rows(const uint8_t* __restrict__ W, int n, int k, Digits x, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ __align__(16) uint32_t table[table_words(F)];
    __shared__ __align__(16) uint4 xs[F_WARPS][D][2][8];  // [digit][16 columns of][group of 32]
    __shared__ float part[F_WARPS][F_ROWS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane & 7;
    const int r0 = blockIdx.x * F_ROWS, r = r0 + (lane >> 3);
    const uint8_t* row = W + size_t(min(r, n - 1)) * (size_t(k / 256) * block_bytes(F));
    copy_table<F>(table);
    float sum = 0.f;
    bool first = true;
    for (int b = warp; b < k / 256; b += F_WARPS) {
        Raw raw;
        load<F>(raw, row + size_t(b) * block_bytes(F), group);
        const float scale = x.scale[b * 8 + group];
#pragma unroll
        for (int d = 0; d < D; ++d)
            reinterpret_cast<uint2*>(&xs[warp][d][lane >> 1 & 1][lane >> 2])[lane & 1] =
                reinterpret_cast<const uint2*>(x.digit + (size_t(b) * D + d) * 256)[lane];
        if (first && F != IQ4_XS) __syncthreads();  // the table
        else __syncwarp();
        first = false;
        uint32_t code[8];
        int e[2];
        unpack<F>(raw, group, table, code, e);
        float v = 0.f;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            int s = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 q = xs[warp][d][h][group];
                const uint32_t w[4] = {q.x, q.y, q.z, q.w};
                int c = scales(F) == 2 ? 0 : s;
#pragma unroll
                for (int i = 0; i < 4; ++i) c = d == 0 ? dot4<true>(code[4 * h + i], w[i], c) : dot4<false>(code[4 * h + i], w[i], c);
                s = scales(F) == 2 ? s + c * e[h] : c;
            }
            if (scales(F) == 1) s *= e[0];
            v = d == 0 ? float(s) : fmaf(v, 256.f, float(s));
        }
        sum = fmaf(v, scale * block_scale(raw, unit(F)), sum);
        __syncwarp();
    }
    if (first && F != IQ4_XS) __syncthreads();  // warps without columns
#pragma unroll
    for (int o = 1; o < 8; o *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (group == 0) part[warp][lane >> 3] = sum;
    __syncthreads();
    if (threadIdx.x < F_ROWS && r0 + int(threadIdx.x) < n) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < F_WARPS; ++w) s += part[w][threadIdx.x];
        y[r0 + threadIdx.x] = s;
    }
}

// ---- Tiles ----

// c += a (16 rows, 32 columns) . b (32 rows, 8 columns); the layout of the fragments is the PTX
// manual's for mma.m16n8k32. a is signed, b as `Signed`.
template <bool Signed>
__device__ __forceinline__ void mma(uint32_t (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (Signed) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    }
#else
    __trap();
#endif
}

constexpr int T_ROWS = 64, T_STEP = 4;   // rows of a tile; groups of 32 columns unpacked at a time
constexpr int PITCH = T_STEP * 32 + 16;  // bytes of an unpacked row; 16 more spread a load over the banks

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
        if constexpr (D == 1) {
            return (__uint_as_float(c[0][e]) - BIAS) * s;
        } else {
            return fmaf(__uint_as_float(c[2][e]), s, fmaf(__uint_as_float(c[1][e]), s8, fmaf(__uint_as_float(c[0][e]), s16, -bias)));
        }
    }
};

template <int F, int D>
struct alignas(16) Stage {
    uint8_t code[T_ROWS][PITCH];
    std::conditional_t<D == 1, int, float> scale[T_STEP][scales(F)][T_ROWS];  // D = 3: times the block's
    float block[D == 1 ? T_ROWS : 1];                                         // D = 1: the block's
};

// 64 rows by 16 * G tokens and the columns of split blockIdx.z, on 2 x 2 warps of 32 rows by 8 G
// tokens. A thread unpacks 64 of a step's 128 columns of one row. While a step is multiplied, the bytes of
// the next are on their way.
template <int F, int D, int G>
__global__ void __launch_bounds__(128) tile(const uint8_t* __restrict__ W, int n, int k, Digits x, int m, int splits,
                                            float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    constexpr int S = scales(F);
    __shared__ __align__(16) uint32_t table[table_words(F)];
    __shared__ __align__(16) Stage<F, D> stage[2];
    const int nb = k / 32, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blocks = k / 256, begin = blocks * int(blockIdx.z) / splits * 8, end = blocks * int(blockIdx.z + 1) / splits * 8;
    const int r0 = blockIdx.x * T_ROWS, t0 = blockIdx.y * 16 * G;

    const int my_row = threadIdx.x / 2, my_half = threadIdx.x % 2 * 2;
    const uint8_t* row = r0 + my_row < n ? W + size_t(r0 + my_row) * (size_t(blocks) * block_bytes(F)) : nullptr;
    const int rows = (warp >> 1) * 32 + (lane >> 2), g0 = t0 / 8 + (warp & 1) * G, groups = divide_up(m, 8);

    float sum[2][G][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int c = 0; c < 4; ++c) sum[i][g][c] = 0.f;

    Raw raw[2];
    const auto fetch = [&](int b) {
        if (row)
#pragma unroll
            for (int h = 0; h < 2; ++h) load<F>(raw[h], row + size_t(b / 8) * block_bytes(F), b % 8 + my_half + h);
    };
    const auto decode = [&](int b, Stage<F, D>& s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q[8] = {};
            int e[2] = {};
            float d = 0.f;
            if (row) {
                unpack<F>(raw[h], b % 8 + my_half + h, table, q, e);
                d = block_scale(raw[h], unit(F));
            }
            uint4* to = reinterpret_cast<uint4*>(s.code[my_row] + (my_half + h) * 32);
            to[0] = make_uint4(q[0], q[1], q[2], q[3]);
            to[1] = make_uint4(q[4], q[5], q[6], q[7]);
#pragma unroll
            for (int i = 0; i < S; ++i) {
                if constexpr (D == 1) {
                    s.scale[my_half + h][i][my_row] = e[i];
                } else {
                    s.scale[my_half + h][i][my_row] = d * float(e[i]);
                }
            }
            if (D == 1 && h == 0 && my_half == 0) s.block[my_row] = d;
        }
    };
    copy_table<F>(table);
    fetch(begin);
    if (F != IQ4_XS) __syncthreads();
    decode(begin, stage[0]);
    int now = 0;
    for (int b0 = begin; b0 < end; b0 += T_STEP, now ^= 1) {
        const bool more = b0 + T_STEP < end;
        if (more) fetch(b0 + T_STEP);
        __syncthreads();
        const Stage<F, D>& s = stage[now];
        // D = 1: a step has one scale of x and one float16 of W, so its sums stay integers, below 2^26
        int whole[2][G][4] = {};
        float2 step_scale[G];
#pragma unroll
        for (int i = 0; i < T_STEP; ++i) {
            uint2 b[G][D];
            float2 scale[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const bool there = g0 + g < groups;
                const size_t at = size_t(min(g0 + g, groups - 1)) * nb + b0 + i;
#pragma unroll
                for (int d = 0; d < D; ++d)
                    b[g][d] = there ? reinterpret_cast<const uint2*>(x.digit + (at * D + d) * 256)[lane] : make_uint2(0, 0);
                if (D == 3 || i == 0) scale[g] = step_scale[g] = reinterpret_cast<const float2*>(x.scale + at * 8)[lane & 3];
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = rows + 16 * h;
                const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                const uint32_t all[4] = {c0[0], c1[0], c0[4], c1[4]};
#pragma unroll
                for (int u = 0; u < S; ++u) {  // columns 0-15 and 16-31 apart where their scales differ
                    const uint32_t a[4] = {u == 0 ? all[0] : 0, u == 0 ? all[1] : 0, u == S - 1 ? all[2] : 0, u == S - 1 ? all[3] : 0};
                    if constexpr (D == 1) {
                        const int f[2] = {s.scale[i][u][r], s.scale[i][u][r + 8]};
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            uint32_t c[4] = {};
                            mma<true>(c, a, b[g][0]);
#pragma unroll
                            for (int e = 0; e < 4; ++e) whole[h][g][e] += int(c[e]) * f[e >> 1];
                        }
                        continue;
                    }
                    const float w[2] = {float(s.scale[i][u][r]), float(s.scale[i][u][r + 8])};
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
                        for (int e = 0; e < 4; ++e) sum[h][g][e] = fmaf((e & 1 ? odd : even)(c, e), w[e >> 1], sum[h][g][e]);
                    }
                }
            }
        }
        if constexpr (D == 1) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float w[2] = {s.block[rows + 16 * h], s.block[rows + 16 * h + 8]};
#pragma unroll
                for (int g = 0; g < G; ++g)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        sum[h][g][e] = fmaf(float(whole[h][g][e]), (e & 1 ? step_scale[g].y : step_scale[g].x) * w[e >> 1], sum[h][g][e]);
            }
        }
        if (more) decode(b0 + T_STEP, stage[now ^ 1]);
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

constexpr int BLOCKS_PER_SM = 6;  // the columns are split until there are this many tiles

int tile_groups(int m) { return m <= 16 ? 1 : m <= 32 ? 2 : 4; }
int tile_splits(int n, int k, int m) {
    const int tiles = divide_up(n, T_ROWS) * divide_up(m, 16 * tile_groups(m));
    const int want = divide_up(attribute(cudaDevAttrMultiProcessorCount) * BLOCKS_PER_SM, tiles);
    const int most = k / 256;
    int splits = want < most ? want : most;
    while (most % splits) ++splits;  // equal shares
    return splits;
}

template <int F, int D>
void run(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t s) {
    const Digits in = carve(scratch, k, m, D);
    if (m == 1) {
        launch(digits<D, true>, dim3(k / 256), 256, s, x, k, 1, in);
        launch(rows<F, D>, dim3(divide_up(n, F_ROWS)), F_WARPS * 32, s, W, n, k, in, y);
        return;
    }
    const int groups = tile_groups(m), splits = tile_splits(n, k, m);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + digits_bytes(k, m, D));
    launch(digits<D, false>, dim3(k / 256, divide_up(m, 8) * 8), 256, s, x, k, m, in);
    const auto kernel = groups == 1 ? tile<F, D, 1> : groups == 2 ? tile<F, D, 2> : tile<F, D, 4>;
    launch(kernel, dim3(divide_up(n, T_ROWS), divide_up(m, 16 * groups), splits), 128, s, W, n, k, in, m, splits, splits > 1 ? part : y, ldy);
    if (splits > 1) launch(add_splits, dim3(divide_up(n, 256), m), 256, s, part, splits, n, m, y, ldy);
}

int guarded(bool q8, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t s) {
    try {
        if (n < 1 || m < 1 || k < 1 || k % 256) throw std::runtime_error("k is not a whole number of blocks");
        if (m > 65528) throw std::runtime_error("at most 65,528 tokens a call");
        if ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15)
            throw std::runtime_error("W, x and scratch must be aligned to 16 bytes");
        if (attribute(cudaDevAttrComputeCapabilityMajor) < 8) throw std::runtime_error("compute capability 8.0 or later is needed");
        const auto go = [&](auto three, auto one) { (q8 ? one : three)(W, n, k, x, m, y, ldy, scratch, s); };
        switch (type) {
            case IQ2_XXS: go(run<IQ2_XXS, 3>, run<IQ2_XXS, 1>); break;
            case IQ2_XS: go(run<IQ2_XS, 3>, run<IQ2_XS, 1>); break;
            case IQ2_S: go(run<IQ2_S, 3>, run<IQ2_S, 1>); break;
            case IQ3_XXS: go(run<IQ3_XXS, 3>, run<IQ3_XXS, 1>); break;
            case IQ3_S: go(run<IQ3_S, 3>, run<IQ3_S, 1>); break;
            case IQ4_XS: go(run<IQ4_XS, 3>, run<IQ4_XS, 1>); break;
            default: throw std::runtime_error("an IQ type: 16, 17, 18, 21, 22 or 23");
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {
const char* iq_matmul_cuda_error() { return g_err.c_str(); }

size_t iq_matmul_cuda_scratch_bytes(int, int n, int k, int m, bool q8) {
    const int splits = m == 1 ? 1 : tile_splits(n, k, m);
    return digits_bytes(k, m, q8 ? 1 : 3) + (splits > 1 ? size_t(splits) * m * n * 4 : 0);
}

int iq_matmul_cuda_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch,
                       cudaStream_t stream) {
    return guarded(false, type, W, n, k, x, m, y, ldy, scratch, stream);
}
int iq_matmul_cuda_mul_q8(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch,
                          cudaStream_t stream) {
    return guarded(true, type, W, n, k, x, m, y, ldy, scratch, stream);
}
}
