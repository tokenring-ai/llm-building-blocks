// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// See gyro_matmul_rocm.h.
//
// - Few tokens: `rows`. A wave takes 4 or 8 rows of W, a lane every 32nd group of 32 columns, decoded once for up to 4 tokens
//   (mul_q8x1) or 2 (the others).
// - More: `tile` on the matrix instructions (WMMA), 16 rows a wave. mul_q8x1 has integers of 8 bits on both sides and int32 sums.
//   mul_f16 uses the instruction for float16 with float32 sums, with the codebook as it is, and so does mul, for which each activation
//   is the sum of two float16 numbers. All products are exact.
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67, engine/src/prefill/moe_fused_iq.cu: what a lane decodes (load_unit and
// convert: 32 columns, the 8-bit codebook in shared memory) and the operands' layout, from native_w11_kernel. The trellis formats there are the work of
// Laurent Zuijdwijk. Changed for llm-building-blocks: any width, all six types, a matrix instead of a layer's experts. The kernels around it,
// in which the two lanes of a row decode into registers and exchange the codes, and wait for no other wave, are those of
// ../../../quantized-matmul/impl/rocm-tables (MIT). New here: `mul` and `mul_f16`
// with the codebook's own float16 values, and `decode`.
#include "gyro_matmul_rocm.h"

#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "gyro_codebook.h"

namespace {

enum { TQ2_T = 144, TQK6, TQK7, TQP5, TQP6, TQP7 };
enum Mode { Q8X1, F16, EXACT };  // mul_q8x1, mul_f16, mul

thread_local std::string g_err;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Int4 = int __attribute__((ext_vector_type(4)));
using Int8 = int __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O, class T>
__device__ __forceinline__ T across(T x) {
    static_assert(sizeof(T) == 4, "one register");
    const unsigned u = __builtin_bit_cast(unsigned, x);
    unsigned r;
    if constexpr (O == 1) {
        r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    } else if constexpr (O == 8) {
        r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    } else {
        static_assert(O == 16, "a wave has 32 lanes");
        r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    }
    return __builtin_bit_cast(T, r);
}

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

template <class F>
__device__ __forceinline__ float over_lanes(float x, F op) {
    x = op(x, across<1>(x)), x = op(x, across<2>(x)), x = op(x, across<4>(x)), x = op(x, across<8>(x));
    return op(x, across<16>(x));
}

// Waits for the block's other waves and for what they wrote to the LDS. __syncthreads() would also throw away
// the first-level cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ---- The format ----

constexpr int BLOCK = 128, GROUP = 32;  // columns of a block, and of what a lane decodes at a time

__host__ __device__ constexpr int bits(int f) { return f == TQ2_T ? 8 : f == TQK6 || f == TQP6 ? 6 : f == TQP5 ? 5 : 7; }
__host__ __device__ constexpr bool pairs(int f) { return f >= TQP5; }                       // two weights a state
__host__ __device__ constexpr int states(int f) { return pairs(f) ? 16 : 8; }               // for 32 columns
__host__ __device__ constexpr int ring(int f) { return BLOCK / GROUP * states(f) * bits(f) / 8; }  // bytes
__host__ __device__ constexpr int block_bytes(int f) { return 2 + ring(f); }
__host__ __device__ constexpr int window(int f) { return divide_up((states(f) - 1) * bits(f) + 15, 32) + (f == TQ2_T); }  // words

struct Word {  // at any address
    uint32_t w;
} __attribute__((packed));
__device__ __forceinline__ uint32_t load4(const uint8_t* p) { return reinterpret_cast<const Word*>(p)->w; }

// The part of the ring that the states of 32 columns are in; the last state begins at bit 0 of w[0].
template <int F>
struct Raw {
    uint32_t w[window(F)];
    uint32_t head[2];  // the first bytes of the ring, for the group that reaches over its end
    uint32_t d;
};
template <int F>
__device__ __forceinline__ void load(Raw<F>& r, const uint8_t* block, int group) {
    const uint8_t* q = block + 2;
    r.d = *reinterpret_cast<const uint16_t*>(block);
    if constexpr (F == TQ2_T) {
        r.w[0] = load4(q + 8 * group + 4);
        r.w[1] = load4(q + 8 * group);
        r.w[2] = q[(8 * group + 31) & 31];
    } else {
        constexpr int STEP = states(F) * bits(F) / 8;
        const int first = (3 - group) * STEP;
#pragma unroll
        for (int i = 0; i < window(F); ++i) {
            const int at = first + 4 * i;
            r.w[i] = load4(q + (at < ring(F) ? at : 0));  // `finish` puts right what is past the end
        }
        r.head[0] = load4(q);
        if constexpr (pairs(F)) { r.head[1] = load4(q + 4); }
    }
}
// When the loads have arrived.
template <int F>
__device__ __forceinline__ void finish(Raw<F>& r, int group) {
#pragma unroll
    for (int i = 0; i < window(F); ++i) loaded(r.w[i]);
    loaded(r.d);
    if constexpr (F == TQ2_T) {  // the bytes run the other way
        r.w[0] = __builtin_bswap32(r.w[0]);
        r.w[1] = __builtin_bswap32(r.w[1]);
    } else {
        loaded(r.head[0]);
        if constexpr (pairs(F)) { loaded(r.head[1]); }
        // Group 0 begins STEP bytes before the end: the words from there on are the ring's first bytes.
        constexpr int STEP = states(F) * bits(F) / 8, WHOLE = STEP / 4, PART = STEP % 4;
        const bool over = group == 0;
        if constexpr (PART != 0) {
            const uint32_t both = (r.w[WHOLE] & ((1u << 8 * PART) - 1)) | r.head[0] << 8 * PART;
            if constexpr (WHOLE < window(F)) { r.w[WHOLE] = over ? both : r.w[WHOLE]; }
            if constexpr (WHOLE + 1 < window(F)) {
                const uint32_t next = __builtin_amdgcn_alignbyte(pairs(F) ? r.head[1] : 0, r.head[0], 4 - PART);
                r.w[WHOLE + 1] = over ? next : r.w[WHOLE + 1];
            }
        } else if constexpr (WHOLE < window(F)) {
            r.w[WHOLE] = over ? r.head[0] : r.w[WHOLE];
        }
    }
}
// The table's entries for columns 2 i, 2 i + 1 of the 32, i = 0 .. 15. The hash of a state has the two points in bits 21-31 and 10-20.
template <int F, class T>
__device__ __forceinline__ void look_up(const Raw<F>& r, const T* table, T (&two)[16]) {
#pragma unroll
    for (int j = 0; j < states(F); ++j) {
        const int at = (states(F) - 1 - j) * bits(F), i = at >> 5;
        const uint32_t s = i + 1 < window(F) ? __builtin_amdgcn_alignbit(r.w[i + 1 < window(F) ? i + 1 : i], r.w[i], at & 31) : r.w[i] >> (at & 31);
        const uint32_t x = (s & 0x7fff) * 0x9e3779b1u;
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
    return float(__builtin_bit_cast(_Float16, uint16_t(r.d)));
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

struct alignas(16) Table8 {  // two int8 a point
    uint16_t v[POINTS];
};
constexpr Table8 make8() {
    Table8 t{};
    for (int i = 0; i < POINTS; ++i)
        for (int j = 0; j < 2; ++j) t.v[i] |= uint16_t((divide_near(fixed(gyro_codebook[2 * i + j]) * 127, int64_t(LARGEST * (1 << 24))) & 255) << 8 * j);
    return t;
}
struct alignas(16) Table16 {  // two float16 a point
    uint32_t v[POINTS];
};
constexpr Table16 make16() {
    Table16 t{};
    for (int i = 0; i < POINTS; ++i) t.v[i] = gyro_codebook[2 * i] | uint32_t(gyro_codebook[2 * i + 1]) << 16;
    return t;
}
__device__ constexpr Table8 TABLE8 = make8();
__device__ constexpr Table16 TABLE16 = make16();

template <bool Q8>
using Entry = std::conditional_t<Q8, uint16_t, uint32_t>;
// The block's copy; every thread takes part. A barrier must follow.
template <class E>
__device__ __forceinline__ void copy_table(E* to) {
    const void* from;
    if constexpr (sizeof(E) == 2) {
        from = TABLE8.v;
    } else {
        from = TABLE16.v;
    }
    for (int i = threadIdx.x; i < POINTS * int(sizeof(E)) / 16; i += blockDim.x) reinterpret_cast<uint4*>(to)[i] = static_cast<const uint4*>(from)[i];
}

// ---- Activations ----

// The tiles' activations, by 16 tokens and 32 columns: 2 x 16 x 16 numbers (half the columns, token, column), in the order of WMMA's
// operands, and 16 scales, a lane's 8 tokens together. The numbers are int8; or float16; or twice as many float16, two of which
// add up to an activation.
//
// For `rows`, Q8X1 only: [m][k] bytes in the order of the columns, and [m][k / 32] scales.
__host__ __device__ constexpr int parts(Mode q) { return q == EXACT ? 2 : 1; }
__host__ __device__ constexpr int group_bytes(Mode q) { return q == Q8X1 ? 512 : 1024 * parts(q); }  // of 16 tokens and 32 columns
constexpr int few(Mode q) { return q == Q8X1 ? 4 : 2; }  // tokens for `rows`
struct Digits {
    uint8_t* digit;
    float* scale;
};
size_t digits_only(int k, int m, Mode q) { return m <= few(q) ? size_t(m) * k : size_t(divide_up(m, 16)) * (k / GROUP) * group_bytes(q); }
size_t digits_bytes(int k, int m, Mode q) { return digits_only(k, m, q) + size_t(divide_up(m, 16) * 16) * (k / GROUP) * 4; }
Digits carve(void* scratch, int k, int m, Mode q) {
    uint8_t* p = static_cast<uint8_t*>(scratch);
    return {p, reinterpret_cast<float*>(p + digits_only(k, m, q))};
}

// The LDS has 32 banks of 4 bytes. With the halves of these tokens' 32 bytes swapped, the 16 rows of an operand
// are spread over all of them.
__device__ __forceinline__ int flip(int token) { return token >> 2 & 1; }

// Grid (k / 128, tokens / 2), a wave a token and 32 columns. EXACT: x = (d0 + d1) * scale, scale a power of two that brings the
// largest of the 32 to 2^14 .. 2^15; d0 is the nearest float16, d1 the rest as float16.
template <Mode Q, bool TILES>
__global__ void __launch_bounds__(2 * BLOCK) digits(const float* __restrict__ x, int k, int m, Digits out) {
    const int lane = threadIdx.x & 31, t = blockIdx.y * 2 + threadIdx.x / BLOCK, token = t % 16, j = blockIdx.x * BLOCK + threadIdx.x % BLOCK;
    const float v = t < m ? x[size_t(t) * k + j] : 0.f;
    if (!TILES && t >= m) return;
    const float peak = over_lanes(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
    float digit[2] = {}, scale = 1.f;
    if constexpr (Q == Q8X1) {
        digit[0] = fminf(127.f, fmaxf(-127.f, rintf(v * (peak > 0.f ? 127.f / peak : 0.f))));
        scale = peak / 127.f;
    } else if constexpr (Q == F16) {
        digit[0] = v;
    } else {
        const int e = min(126, peak > 0.f ? 14 - ilogbf(peak) : 0);
        const float whole = scalbnf(v, e);
        digit[0] = float(_Float16(whole));
        digit[1] = whole - digit[0];
        scale = __builtin_amdgcn_ballot_w32(!isfinite(v)) ? NAN : scalbnf(1.f, -e);
    }
    const size_t at = size_t(TILES ? t / 16 : t) * (k / GROUP) + j / GROUP;
    if constexpr (!TILES) {
        out.digit[at * GROUP + lane] = uint8_t(int(digit[0]));
        if (lane == 0) out.scale[at] = scale;
    } else {
        uint8_t* group = out.digit + at * group_bytes(Q);
        const int row = ((lane >> 4) * 16 + token) * 16;
        if constexpr (Q == Q8X1) {
            group[row + (lane & 15)] = uint8_t(int(digit[0]));
        } else {
#pragma unroll
            for (int d = 0; d < parts(Q); ++d) reinterpret_cast<_Float16*>(group)[d * 512 + row + ((lane & 15) ^ flip(token) * 8)] = _Float16(digit[d]);
        }
        if (lane == 0) out.scale[at * 16 + token % 2 * 8 + token / 2] = scale;
    }
}

// ---- Few tokens ----

constexpr int F_THREADS = 256, F_WAVES = F_THREADS / 32;
__host__ __device__ constexpr int wave_rows(bool q8) { return q8 ? 4 : 8; }

// Grid n / (8 * wave_rows), for M tokens or M - 1. x in shared memory, F_COLUMNS of it at a time.
template <int F, Mode MODE, int M>
__global__ void __launch_bounds__(F_THREADS) rows(const uint8_t* __restrict__ W, int n, int k, const float* __restrict__ x, Digits q, int m, float* __restrict__ y) {
    constexpr bool Q8 = MODE == Q8X1;
    constexpr int F_ROWS = wave_rows(Q8), F_COLUMNS = (Q8 ? 8192 : 4096) / M, PART = Q8 ? 2 : 8, WORDS = F_COLUMNS / GROUP * PART;  // of 16 bytes, PART for 32 columns
    __shared__ __align__(16) Entry<Q8> table[POINTS];
    __shared__ __align__(16) uint4 xs[M][WORDS];
    __shared__ float scales[M][F_COLUMNS / GROUP];
    const int tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5), group = lane & 3;
    const int r0 = (int(blockIdx.x) * F_WAVES + wave) * F_ROWS;
    const size_t stride = size_t(k / BLOCK) * block_bytes(F);
    copy_table(table);
    float sum[F_ROWS][M] = {};
    for (int c0 = 0; c0 < k; c0 += F_COLUMNS) {
        const int columns = min(F_COLUMNS, k - c0);
        barrier();
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const size_t from = size_t(min(t, m - 1)) * k + c0;
            const uint4* p = Q8 ? reinterpret_cast<const uint4*>(q.digit + from) : reinterpret_cast<const uint4*>(x + from);
            for (int i = tid; i < columns / GROUP * PART; i += F_THREADS) {
                if constexpr (MODE == F16) {
                    const Float4 v = __builtin_convertvector(__builtin_convertvector(__builtin_bit_cast(Float4, p[i]), Half4), Float4);
                    xs[t][i] = __builtin_bit_cast(uint4, v);
                } else {
                    xs[t][i] = p[i];
                }
            }
            if (Q8 && tid < columns / GROUP) scales[t][tid] = q.scale[from / GROUP + tid];
        }
        barrier();
        for (int j0 = 0; j0 < columns; j0 += 32 * GROUP) {
            const int at = j0 + GROUP * lane;
            const bool there = at < columns;
            const int mine = there ? at : group * GROUP;
            Raw<F> raw[F_ROWS];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) load<F>(raw[r], W + size_t(r0 + r < n ? r0 + r : 0) * stride + size_t((c0 + mine) / BLOCK) * block_bytes(F), group);
            uint4 v[M][PART];
            float scale[M];
#pragma unroll
            for (int t = 0; t < M; ++t) {
#pragma unroll
                for (int i = 0; i < PART; ++i) v[t][i] = xs[t][mine / GROUP * PART + i];
                scale[t] = Q8 ? scales[t][mine / GROUP] : 1.f;
            }
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) {
                finish(raw[r], group);
                Entry<Q8> two[16];
                look_up(raw[r], table, two);
                const float d = scale_of(raw[r]);
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    float s = 0.f;
                    if constexpr (Q8) {
                        const uint32_t a[8] = {v[t][0].x, v[t][0].y, v[t][0].z, v[t][0].w, v[t][1].x, v[t][1].y, v[t][1].z, v[t][1].w};
                        int whole = 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            whole = __builtin_amdgcn_sudot4(true, two[2 * i] | uint32_t(two[2 * i + 1]) << 16, true, a[i], whole, false);
                        s = float(whole);
                    } else {
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            const uint4 a = v[t][i / 2];
                            const uint32_t w = two[i];
                            s = fmaf(float(__builtin_bit_cast(_Float16, uint16_t(w))), __builtin_bit_cast(float, i & 1 ? a.z : a.x), s);
                            s = fmaf(float(__builtin_bit_cast(_Float16, uint16_t(w >> 16))), __builtin_bit_cast(float, i & 1 ? a.w : a.y), s);
                        }
                    }
                    if (there) sum[r][t] = fmaf(s, scale[t] * d, sum[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < F_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float s = over_lanes(sum[r][t], [](float a, float b) { return a + b; });
            if (lane == 0 && r0 + r < n && t < m) y[size_t(t) * n + r0 + r] = s * (Q8 ? LARGEST / 127.f : 1.f);
        }
}

// ---- Tiles ----

constexpr int WAVES = 4, T_ROWS = WAVES * 16;  // of a tile

// The matrix instructions: 16 rows of W by 16 tokens by 16 columns, a lane's 8 outputs. For float16 numbers
template <Mode Q>
struct Matrix {
    using Codes = Half16;
    using Sum = Float8;
    static constexpr int BIAS = 0;
    static constexpr int WORDS = 2;    // of 16 bytes: a lane's activations
    static constexpr int ENTRIES = 1;  // of the table in a register
    static __device__ __forceinline__ Codes codes(const uint32_t* w) {
        const Int8 v = {int(w[0]), int(w[1]), int(w[2]), int(w[3]), int(w[4]), int(w[5]), int(w[6]), int(w[7])};
        return __builtin_bit_cast(Codes, v);
    }
    static __device__ __forceinline__ Sum add(const uint4* a, int flipped, Codes w, Sum c) {
        const uint4 two[2] = {a[flipped], a[1 - flipped]};
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half16, two), w, c);
    }
    static __device__ __forceinline__ Float8 value(const Sum (&c)[parts(Q)]) {
        if constexpr (Q == EXACT) { return c[0] + c[1]; }
        return c[0];
    }
};
// and for int8.
template <>
struct Matrix<Q8X1> {
    using Codes = Int4;
    using Sum = Int8;
    static constexpr int WORDS = 1, ENTRIES = 2;
    static __device__ __forceinline__ Codes codes(const uint32_t* w) { return Int4{int(w[0]), int(w[1]), int(w[2]), int(w[3])}; }
    static __device__ __forceinline__ Sum add(const uint4* a, int, Codes w, Sum c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, __builtin_bit_cast(Int4, *a), true, w, c, false);
    }
    // A sum that starts at BIAS holds the bits of the float 3 * 2^22 + sum: a subtraction, which the GPU can issue in pairs, makes
    // it a float. The sums stay below 2^19.
    static constexpr int BIAS = 0x4B400000;
    static __device__ __forceinline__ Float8 value(const Sum (&c)[1]) { return __builtin_bit_cast(Float8, c[0]) - Float8(12582912.f); }
};

// 64 rows by 16 * G tokens and the columns of split blockIdx.z. A wave takes 16 rows; lanes l and l + 16 hold
// row l, and the outputs of that row for the even and the odd tokens. Of 64 columns each of the two decodes half,
// and they exchange them. The activations go through shared memory, `CHUNK` groups of 32 columns at a time. While
// 64 columns are multiplied, the next are on their way.
template <int F, Mode Q, int G>
__global__ void __launch_bounds__(WAVES * 32) tile(const uint8_t* __restrict__ W, int n, int k, Digits x, int m, int splits, float* __restrict__ y) {
    using M = Matrix<Q>;
    constexpr bool Q8 = Q == Q8X1, LATE = G <= 4;  // the block's scale once for its 128 columns, if there are registers for one more sum
    constexpr int THREADS = WAVES * 32, D = parts(Q), CODES = 16 / M::ENTRIES, PART = group_bytes(Q) / 16;
    constexpr int CHUNK = Q8 ? (G <= 2 ? 32 / G : 4) : (Q == EXACT ? 8 : 16) / G;
    __shared__ __align__(16) Entry<Q8> table[POINTS];
    __shared__ __align__(16) uint4 digit[G][CHUNK][D][2][16][M::WORDS];  // [digit][half the columns][token]
    __shared__ __align__(16) float4 scales[G][CHUNK][2][2];              // [odd tokens]
    const int nb = k / GROUP, tid = threadIdx.x, lane = tid & 31, r = lane & 15, odd = lane >> 4, wave = uniform(tid >> 5);
    const int steps = divide_up(nb, CHUNK), first = steps * int(blockIdx.z) / splits * CHUNK;
    const int last = min(nb, steps * int(blockIdx.z + 1) / splits * CHUNK);
    const int row = int(blockIdx.x) * T_ROWS + wave * 16 + r, g0 = int(blockIdx.y) * G, groups = divide_up(m, 16);
    const uint8_t* bytes = W + size_t(row < n ? row : 0) * (size_t(k / BLOCK) * block_bytes(F));

    copy_table(table);
    Float8 sum[G], part[G];  // of the columns; of a block's, without its scale
#pragma unroll
    for (int g = 0; g < G; ++g) sum[g] = part[g] = Float8(0.f);
    Raw<F> raw;
    load(raw, bytes + size_t(first / 4) * block_bytes(F), first % 4 + odd);
    for (int c0 = first; c0 < last; c0 += CHUNK) {
        barrier();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g0 + g >= groups) break;
            const size_t from = size_t(g0 + g) * nb + c0;
            const int there = min(CHUNK, last - c0);
            for (int i = tid; i < there * PART; i += THREADS)
                reinterpret_cast<uint4*>(digit[g])[i] = reinterpret_cast<const uint4*>(x.digit + from * group_bytes(Q))[i];
            if (tid < there * 4) reinterpret_cast<float4*>(scales[g])[tid] = reinterpret_cast<const float4*>(x.scale + from * 16)[tid];
        }
        barrier();
#pragma unroll
        for (int at = 0; at < CHUNK; at += 2) {
            const int b = c0 + at;
            if (b >= last) break;
            finish(raw, b % 4 + odd);
            Entry<Q8> two[16];
            look_up(raw, table, two);
            uint32_t code[CODES], other[CODES];
#pragma unroll
            for (int i = 0; i < CODES; ++i) {
                if constexpr (Q8) {
                    code[i] = two[2 * i] | uint32_t(two[2 * i + 1]) << 16;
                } else {
                    code[i] = two[i];
                }
            }
            const float d = scale_of(raw);
            if (b + 2 < last) load(raw, bytes + size_t((b + 2) / 4) * block_bytes(F), (b + 2) % 4 + odd);
#pragma unroll
            for (int i = 0; i < CODES; ++i) other[i] = across<16>(code[i]);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t now[CODES];
#pragma unroll
                for (int i = 0; i < CODES; ++i) now[i] = s == odd ? code[i] : other[i];
                const typename M::Codes w[2] = {M::codes(now), M::codes(now + CODES / 2)};
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (g0 + g >= groups) break;
                    typename M::Sum c[D];
#pragma unroll
                    for (int e = 0; e < D; ++e) {
                        c[e] = M::add(digit[g][at + s][e][0][r], flip(r), w[0], typename M::Sum(M::BIAS));
                        c[e] = M::add(digit[g][at + s][e][1][r], flip(r), w[1], c[e]);
                    }
                    const float4 of[2] = {scales[g][at + s][odd][0], scales[g][at + s][odd][1]};
                    if constexpr (LATE) {
                        part[g] = __builtin_elementwise_fma(M::value(c), __builtin_bit_cast(Float8, of), part[g]);
                    } else {
                        sum[g] = __builtin_elementwise_fma(M::value(c), __builtin_bit_cast(Float8, of) * d, sum[g]);
                    }
                }
            }
            if (LATE && b % 4 == 2)
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    sum[g] = __builtin_elementwise_fma(part[g], Float8(d), sum[g]);
                    part[g] = Float8(0.f);
                }
        }
    }
    if (row >= n) return;
    float* out = y + (splits > 1 ? size_t(blockIdx.z) * m * n : 0);
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = (g0 + g) * 16 + 2 * e + odd;
            if (t < m) out[size_t(t) * n + row] = sum[g][e] * (Q8 ? LARGEST / 127.f : 1.f);
        }
}

__global__ void __launch_bounds__(256) add_splits(const float* __restrict__ part, int splits, int n, int m, float* __restrict__ y) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= n) return;
    float s = 0.f;
    for (int i = 0; i < splits; ++i) s += part[(size_t(i) * m + t) * n + r];
    y[size_t(t) * n + r] = s;
}

// ---- Decoding ----

template <int F>
__global__ void __launch_bounds__(256) decode_blocks(const uint8_t* __restrict__ W, size_t blocks, float4* __restrict__ w) {
    __shared__ __align__(16) uint32_t table[POINTS];
    copy_table(table);
    barrier();
    const size_t b = size_t(blockIdx.x) * 64 + threadIdx.x / 4;
    const int group = threadIdx.x % 4;
    if (b >= blocks) return;
    Raw<F> raw;
    load(raw, W + b * block_bytes(F), group);
    finish(raw, group);
    uint32_t two[16];
    look_up(raw, table, two);
    const float d = scale_of(raw);
    const auto low = [&](int i) { return float(__builtin_bit_cast(_Float16, uint16_t(two[i]))) * d; };
    const auto high = [&](int i) { return float(__builtin_bit_cast(_Float16, uint16_t(two[i] >> 16))) * d; };
#pragma unroll
    for (int i = 0; i < 8; ++i) w[b * 32 + group * 8 + i] = make_float4(low(2 * i), high(2 * i), low(2 * i + 1), high(2 * i + 1));
}

// ---- Launching ----


// Tokens / 16 of a tile, and the shares of the columns. A SIMD needs many waves to hide its waiting; measured on a Radeon 8060S.
int tile_groups(int n, int m, Mode q) {
    if (m <= 16) return 1;
    if (q == Q8X1) return m <= 64 ? 2 : 8;
    return q == F16 && size_t(divide_up(n, T_ROWS)) * divide_up(m, 64) >= 240 ? 4 : 2;
}
int tile_splits(int n, int k, int m, Mode q) {
    const int groups = tile_groups(n, m, q), tiles = divide_up(n, T_ROWS) * divide_up(m, 16 * groups);
    const int want = divide_up(m <= 16 ? 40 : q == Q8X1 || groups == 4 ? 400 : 80, tiles);
    const int most = divide_up(k, 1024);
    int splits = want < most ? want : most;
    while (most % splits) ++splits;  // equal shares
    return splits;
}

template <int F, Mode Q>
void run(const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, hipStream_t s) {
    const Digits in = carve(scratch, k, m, Q);
    if (m <= few(Q)) {
        if constexpr (Q == Q8X1) { digits<Q, false><<<dim3(k / BLOCK, divide_up(m, 2)), 2 * BLOCK, 0, s>>>(x, k, m, in); }
        const int blocks = divide_up(n, F_WAVES * wave_rows(Q == Q8X1));
        if (m == 1) rows<F, Q, 1><<<blocks, F_THREADS, 0, s>>>(W, n, k, x, in, m, y);
        else if (m == 2) rows<F, Q, 2><<<blocks, F_THREADS, 0, s>>>(W, n, k, x, in, m, y);
        else if constexpr (Q == Q8X1) rows<F, Q, 4><<<blocks, F_THREADS, 0, s>>>(W, n, k, x, in, m, y);
        return;
    }
    const int groups = tile_groups(n, m, Q), splits = tile_splits(n, k, m, Q);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + digits_bytes(k, m, Q));
    digits<Q, true><<<dim3(k / BLOCK, divide_up(m, 16) * 8), 2 * BLOCK, 0, s>>>(x, k, m, in);
    const auto launch = [&](auto kernel) {
        kernel<<<dim3(divide_up(n, T_ROWS), divide_up(m, 16 * groups), splits), WAVES * 32, 0, s>>>(W, n, k, in, m, splits, splits > 1 ? part : y);
    };
    if (groups == 1) launch(tile<F, Q, 1>);
    else if (groups == 2) launch(tile<F, Q, 2>);
    else if constexpr (Q == F16) launch(tile<F, Q, 4>);
    else if constexpr (Q == Q8X1) launch(tile<F, Q, 8>);
    if (splits > 1) add_splits<<<dim3(divide_up(n, 256), m), 256, 0, s>>>(part, splits, n, m, y);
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
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

template <Mode Q>
int multiply(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, hipStream_t s) {
    return guarded(type, n, k, W, {x, y, scratch}, [&](auto f) {
        if (m < 1 || m > 65528) throw std::runtime_error("1 to 65,528 tokens a call");
        run<f(), Q>(W, n, k, x, m, y, scratch, s);
    });
}

}  // namespace

extern "C" {
const char* gyro_matmul_rocm_error() { return g_err.c_str(); }

size_t gyro_matmul_rocm_scratch_bytes(int n, int k, int m) {
    size_t most = 0;
    for (Mode q : {Q8X1, F16, EXACT}) {
        const int splits = m <= few(q) ? 1 : tile_splits(n, k, m, q);
        const size_t bytes = digits_bytes(k, m, q) + (splits > 1 ? size_t(splits) * m * n * 4 : 0);
        most = bytes > most ? bytes : most;
    }
    return most;
}
int gyro_matmul_rocm_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream) {
    return multiply<EXACT>(type, W, n, k, x, m, y, scratch, stream);
}
int gyro_matmul_rocm_mul_f16(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream) {
    return multiply<F16>(type, W, n, k, x, m, y, scratch, stream);
}
int gyro_matmul_rocm_mul_q8x1(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream) {
    return multiply<Q8X1>(type, W, n, k, x, m, y, scratch, stream);
}
int gyro_matmul_rocm_decode(int type, const uint8_t* W, int n, int k, float* w, hipStream_t stream) {
    return guarded(type, n, k, W, {w}, [&](auto f) {
        const size_t blocks = size_t(n) * (k / BLOCK);
        decode_blocks<f()><<<dim3(unsigned((blocks + 63) / 64)), 256, 0, stream>>>(W, blocks, reinterpret_cast<float4*>(w));
    });
}
}
