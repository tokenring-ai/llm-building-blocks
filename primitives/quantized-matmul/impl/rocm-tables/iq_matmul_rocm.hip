// See iq_matmul_rocm.h.
//
// The codes of these formats are small integers times a scale by 16 or 32 columns, so all products are
// integer products. The activations are split into digits first. The products of a group of columns add up
// exactly; then the digits' sums are put together and scaled in float32.
//
// - One token: `rows`, with the four-way dot product of bytes and digits of 8 bits: three for `mul`, one for
//   `mul_q8`. A wave takes 8 rows of W, a lane every 32nd group of 32 columns.
// - More: `tile` on the matrix instructions (WMMA). `mul_q8` has integers of 8 bits on both sides and int32
//   sums. `mul` uses the instruction for float16 with float32 sums, also on integers: codes of W below 2^7 and two
//   digits of each activation of at most 2^11, whose 32 products stay within 2^23.
//
// Unpacking (`unpack`): the table of the format is copied to shared memory by every block of threads, already
// as the magnitudes' bytes, 4 or 8 columns an entry; the signs are put on 4 columns at a time. IQ4_XS needs no
// table in memory: its 16 values are the bytes of four registers, which v_perm_b32 selects.
//
// The block layouts, the tables, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include "iq_matmul_rocm.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "iq_tables.h"

namespace {

enum { IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23 };

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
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

// ---- Formats ----

__host__ __device__ constexpr int block_bytes(int f) {
    return f == IQ2_XXS ? 66 : f == IQ2_XS ? 74 : f == IQ2_S ? 82 : f == IQ3_XXS ? 98 : f == IQ3_S ? 110 : 136;
}
// Scales for 32 columns: two for these, one for the others.
__host__ __device__ constexpr int scales_of(int f) { return f == IQ2_XS || f == IQ2_S ? 2 : 1; }
// What a block's float16 is multiplied with, next to the integer scale.
__host__ __device__ constexpr float unit(int f) { return f == IQ3_S || f == IQ4_XS ? 1.f : f == IQ3_XXS ? 0.25f : 0.125f; }

// A table as 32-bit words of four magnitudes: two words an entry for IQ2, one for IQ3.
template <int WORDS>
struct alignas(16) Table {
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
            reinterpret_cast<uint4*>(to)[i] = reinterpret_cast<const uint4*>(from)[i];
    }
}

// ---- Reading blocks ----

template <int N>
struct Words {  // at an even address
    uint32_t w[N];
} __attribute__((packed, aligned(2)));
template <int N>
__device__ __forceinline__ void load_words(const uint8_t* p, uint32_t* to) {
    const Words<N> v = *reinterpret_cast<const Words<N>*>(p);
#pragma unroll
    for (int i = 0; i < N; ++i) to[i] = v.w[i];
}

// 32 columns as they are in the file.
struct Raw {
    uint32_t q[4];     // indices or codes; signs
    uint32_t c, e, d;  // high bits of indices, scale bits, the float16
};
template <int F>
__device__ __forceinline__ void load(Raw& r, const uint8_t* block, int i) {
    if constexpr (F == IQ4_XS) {
        uint32_t head[2];
        load_words<2>(block, head);
        r.d = head[0], r.e = head[1];
        load_words<4>(block + 8 + 16 * i, r.q);
        return;
    }
    r.d = *reinterpret_cast<const uint16_t*>(block);
    if constexpr (F == IQ2_S) {
        load_words<1>(block + 2 + 4 * i, r.q);
        load_words<1>(block + 34 + 4 * i, r.q + 2);
    } else {
        load_words<2>(block + 2 + 8 * i, r.q);
    }
    if constexpr (F == IQ2_XS) r.e = block[66 + i];
    if constexpr (F == IQ2_S) r.c = block[66 + i], r.e = block[74 + i];
    if constexpr (F == IQ3_XXS) load_words<1>(block + 66 + 4 * i, r.q + 2);
    if constexpr (F == IQ3_S) {
        load_words<1>(block + 74 + 4 * i, r.q + 2);
        r.c = block[66 + i];
        r.e = block[106 + i / 2];
    }
}
template <int F>
__device__ __forceinline__ void arrived(Raw& r) {
    loaded(r.d), loaded(r.q[0]);
    if (F != IQ2_S) loaded(r.q[1]);
    if (F != IQ2_XXS && F != IQ2_XS) loaded(r.q[2]);
    if (F == IQ4_XS) loaded(r.q[3]);
    if (F == IQ2_S || F == IQ3_S) loaded(r.c);
    if (F != IQ2_XXS && F != IQ3_XXS) loaded(r.e);
}

// Four bytes, none of them zero, negated where the lowest four bits of s are set.
__device__ __forceinline__ uint32_t negate(uint32_t g, uint32_t s) {
    const uint32_t ones = (s & 15) * 0x00204081u & 0x01010101u;
    return (g ^ ((ones << 8) - ones)) + ones;
}
__device__ __forceinline__ uint32_t eighth_sign(uint32_t seven) { return seven | __builtin_popcount(seven) << 7; }  // bits above 7 are not read

// IQ4_XS: the values for four nibbles, each in a byte of q
__device__ __forceinline__ uint32_t iq4_values(uint32_t q) {
    constexpr auto four = [](int i) {
        uint32_t w = 0;
        for (int j = 0; j < 4; ++j) w |= uint32_t(uint8_t(iq_tables::IQ4_VALUES[4 * i + j])) << 8 * j;
        return w;
    };
    constexpr uint32_t t0 = four(0), t1 = four(1), t2 = four(2), t3 = four(3);
    const uint32_t at = q & 0x07070707u, high = q >> 3 & 0x01010101u, mask = (high << 8) - high;
    return (__builtin_amdgcn_perm(t3, t2, at) & mask) | (__builtin_amdgcn_perm(t1, t0, at) & ~mask);
}

// -> 32 signed codes in the order of the columns, and the integer scales of columns 0-15 and 16-31.
template <int F>
__device__ __forceinline__ void unpack(const Raw& r, int i, const uint32_t* table, uint32_t (&code)[8], int (&scale)[2]) {
    if constexpr (F == IQ4_XS) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            code[j] = iq4_values(r.q[j] & 0x0f0f0f0fu);
            code[4 + j] = iq4_values(r.q[j] >> 4 & 0x0f0f0f0fu);
        }
        scale[0] = scale[1] = int((r.e >> 4 * i & 15) | (r.d >> (16 + 2 * i) & 3) << 4) - 32;
        return;
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t at0, at1 = 0, s;  // the entries for 8 columns, or 4 each, and 8 signs
        if constexpr (F == IQ2_XXS) {
            at0 = r.q[0] >> 8 * l & 255;
            s = eighth_sign(r.q[1] >> 7 * l & 127);
        } else if constexpr (F == IQ2_XS) {
            const uint32_t v = r.q[l >> 1] >> 16 * (l & 1) & 0xffff;
            at0 = v & 511;
            s = eighth_sign(v >> 9);
        } else if constexpr (F == IQ2_S) {
            at0 = (r.q[0] >> 8 * l & 255) | (r.c >> 2 * l & 3) << 8;
            s = r.q[2] >> 8 * l;
        } else {
            const uint32_t two = r.q[l >> 1] >> 16 * (l & 1);
            at0 = two & 255;
            at1 = two >> 8 & 255;
            if constexpr (F == IQ3_XXS) {
                s = eighth_sign(r.q[2] >> 7 * l & 127);
            } else {
                at0 |= (r.c >> 2 * l & 1) << 8;
                at1 |= (r.c >> (2 * l + 1) & 1) << 8;
                s = r.q[2] >> 8 * l;
            }
        }
        if constexpr (F == IQ3_XXS || F == IQ3_S) {
            code[2 * l] = negate(table[at0], s);
            code[2 * l + 1] = negate(table[at1], s >> 4);
        } else {
            const uint2 g = reinterpret_cast<const uint2*>(table)[at0];
            code[2 * l] = negate(g.x, s);
            code[2 * l + 1] = negate(g.y, s >> 4);
        }
    }
    const uint32_t e = F == IQ2_XXS ? r.q[1] >> 28 : F == IQ3_XXS ? r.q[2] >> 28 : F == IQ3_S ? r.e >> 4 * (i & 1) & 15 : r.e & 15;
    scale[0] = 2 * int(e) + 1;
    scale[1] = scales_of(F) == 2 ? 2 * int(r.e >> 4 & 15) + 1 : scale[0];
}
template <int F>
__device__ __forceinline__ float block_scale(const Raw& r) { return float(__builtin_bit_cast(_Float16, uint16_t(r.d))) * unit(F); }

// ---- Activations as integers ----

// 256 columns of one token, a thread each: rounded to 8 bits as ggml does. The value is code * the result.
__device__ __forceinline__ float round_q8(float v, float& code) {
    __shared__ float most[8], signed_most[8];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5);
    const float peak = over_lanes(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
    // by 256 columns: the first of the largest becomes -127, halves to even
    const int at = __builtin_ctz(__builtin_amdgcn_ballot_w32(fabsf(v) == peak));
    if (lane == at) most[wave] = peak, signed_most[wave] = v;
    __syncthreads();
    int best = 0;
#pragma unroll
    for (int i = 1; i < 8; ++i) best = most[i] > most[best] ? i : best;
    const float top = signed_most[best];
    if (top == 0.f) {
        code = 0.f;
        return 0.f;
    }
    const float inverse = -127.f / top;
    code = fminf(127.f, rintf(inverse * v));
    return 1.f / inverse;
}

// 32 columns of one token, a thread each, as 24-bit integers times a power of two: the largest is at least 2^22.
__device__ __forceinline__ int round_24(float v, float& scale) {
    const float peak = over_lanes(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
    const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
    scale = __builtin_amdgcn_ballot_w32(!isfinite(v)) ? NAN : scalbnf(1.f, -e);
    return min((1 << 23) - 1, int(rintf(scalbnf(v, e))));
}

// The tiles' activations, by 16 tokens and 32 columns: D digits of 2 x 16 x 16 (half the columns, token, column), in
// the order of WMMA's operands, and 16 scales, a lane's 8 tokens together. One digit is int8. Two are float16,
// with the middle two of each four columns swapped, as they come out of a word of W by masking.
//
// One token's, for `rows`: B digits of k bytes in the order of the columns, and a scale by 32 columns.
struct Digits {
    uint8_t* digit;
    float* scale;
};
__host__ __device__ constexpr int group_bytes(int d) { return d == 1 ? 512 : 2048; }  // of 16 tokens and 32 columns
size_t digits_bytes(int k, int m, bool q8) {
    if (m == 1) return size_t(k) * (q8 ? 1 : 3) + size_t(k / 32) * 4;
    return size_t(divide_up(m, 16)) * (k / 32) * (group_bytes(q8 ? 1 : 2) + 64);
}
Digits carve(void* scratch, int k, int m, bool q8) {
    uint8_t* p = static_cast<uint8_t*>(scratch);
    return {p, reinterpret_cast<float*>(p + (m == 1 ? size_t(k) * (q8 ? 1 : 3) : size_t(divide_up(m, 16)) * (k / 32) * group_bytes(q8 ? 1 : 2)))};
}

// Grid k / 256. B = 3: X = d0 * 65536 + d1 * 256 + d2, d0 signed, the others not.
template <int B>
__global__ void __launch_bounds__(256) digits_of_one(const float* __restrict__ x, int k, Digits out) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    float scale;
    int X;
    if constexpr (B == 1) {
        float code;
        scale = round_q8(x[j], code);
        X = int(code);
    } else {
        X = round_24(x[j], scale);
    }
#pragma unroll
    for (int d = 0; d < B; ++d) out.digit[size_t(d) * k + j] = uint8_t(X >> 8 * (B - 1 - d));
    if (j % 32 == 0) out.scale[j / 32] = scale;
}

// The LDS has 32 banks of 4 bytes. With the halves of these tokens' 32 bytes swapped, the 16 rows of an operand
// are spread over all of them.
__device__ __forceinline__ int flip(int token) { return token >> 2 & 1; }

// Grid (k / 256, tokens), a wave a token and 32 columns. D = 2: X = d0 * 4096 + d1, both within -2048 .. 2048.
template <int D>
__global__ void __launch_bounds__(256) digits(const float* __restrict__ x, int k, int m, Digits out) {
    const int lane = threadIdx.x & 31, t = blockIdx.y, token = t % 16, j = blockIdx.x * 256 + threadIdx.x;
    const float v = t < m ? x[size_t(t) * k + j] : 0.f;
    float digit[D], scale;
    if constexpr (D == 1) {
        scale = round_q8(v, digit[0]);
    } else {
        const int whole = round_24(v, scale), low = ((whole + 2048) & 4095) - 2048;
        digit[0] = float((whole - low) >> 12);
        digit[1] = float(low);
    }
    const size_t at = size_t(t / 16) * (k / 32) + j / 32;
    uint8_t* group = out.digit + at * group_bytes(D);
    const int row = ((lane >> 4) * 16 + token) * 16;
    if constexpr (D == 1) {
        group[row + (lane & 15)] = uint8_t(int(digit[0]));
    } else {
        const int p = lane & 3, column = ((lane & 12) + (p == 1 ? 2 : p == 2 ? 1 : p)) ^ flip(token) * 8;
#pragma unroll
        for (int d = 0; d < D; ++d) reinterpret_cast<_Float16*>(group)[d * 512 + row + column] = _Float16(digit[d]);
    }
    if (lane == 0) out.scale[at * 16 + token % 2 * 8 + token / 2] = scale;
}

// ---- One token ----

// Of integers below 2^23, which the compiler cannot know: the instruction for 24 bits is four times as fast.
__device__ __forceinline__ int times(int a, int b) { return (a << 8 >> 8) * (b << 8 >> 8); }

constexpr int F_THREADS = 256, F_WAVES = F_THREADS / 32, F_ROWS = 8;  // rows of a wave
constexpr int F_COLUMNS = 8192;                                       // of x in shared memory at a time

// Grid n / 64
template <int F, int B>
__global__ void __launch_bounds__(F_THREADS) rows(const uint8_t* __restrict__ W, int n, int k, Digits x, float* __restrict__ y) {
    __shared__ __align__(16) uint32_t table[table_words(F)];
    __shared__ __align__(16) uint4 xs[B][F_COLUMNS / 16];
    __shared__ float scales[F_COLUMNS / 32];
    const int tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5), group = lane & 7;
    const int r0 = (int(blockIdx.x) * F_WAVES + wave) * F_ROWS;
    const size_t stride = size_t(k / 256) * block_bytes(F);
    copy_table<F>(table);
    float sum[F_ROWS] = {};
    for (int c0 = 0; c0 < k; c0 += F_COLUMNS) {
        const int columns = min(F_COLUMNS, k - c0);
        barrier();
        for (int i = tid; i < columns / 16; i += F_THREADS)
#pragma unroll
            for (int d = 0; d < B; ++d) xs[d][i] = reinterpret_cast<const uint4*>(x.digit + size_t(d) * k + c0)[i];
        if (tid < columns / 32) scales[tid] = x.scale[c0 / 32 + tid];
        barrier();
        for (int j0 = 0; j0 < columns; j0 += 1024) {
            const int at = j0 + 32 * lane;
            const bool there = at < columns;
            const int c = c0 + (there ? at : 0);
            Raw raw[F_ROWS];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r)
                load<F>(raw[r], W + size_t(r0 + r < n ? r0 + r : 0) * stride + size_t(c / 256) * block_bytes(F), group);
            uint32_t v[B][8];
#pragma unroll
            for (int d = 0; d < B; ++d)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 q = xs[d][(there ? at : 0) / 16 + h];
                    v[d][4 * h] = q.x, v[d][4 * h + 1] = q.y, v[d][4 * h + 2] = q.z, v[d][4 * h + 3] = q.w;
                }
            const float scale = scales[(there ? at : 0) / 32];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) {
                arrived<F>(raw[r]);
                uint32_t code[8];
                int e[2];
                unpack<F>(raw[r], group, table, code, e);
                float s = 0.f;
#pragma unroll
                for (int d = 0; d < B; ++d) {
                    int part[2] = {0, 0};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int& to = part[scales_of(F) == 2 ? i / 4 : 0];
                        to = d == 0 ? __builtin_amdgcn_sudot4(true, code[i], true, v[d][i], to, false) : __builtin_amdgcn_sudot4(true, code[i], false, v[d][i], to, false);
                    }
                    int whole = times(part[0], e[0]);
                    if (scales_of(F) == 2) whole += times(part[1], e[1]);
                    s = d == 0 ? float(whole) : fmaf(s, 256.f, float(whole));
                }
                if (there) sum[r] = fmaf(s, scale * block_scale<F>(raw[r]), sum[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < F_ROWS; ++r) {
        const float s = over_lanes(sum[r], [](float a, float b) { return a + b; });
        if (lane == 0 && r0 + r < n) y[r0 + r] = s;
    }
}

// ---- Tiles ----

__host__ __device__ constexpr int waves_of(int d) { return d == 1 ? 4 : 8; }  // of a tile
__host__ __device__ constexpr int rows_of(int d) { return waves_of(d) * 16; }

// The matrix instruction for D digits: 16 rows of W by 16 tokens by 16 columns, a lane's 8 outputs.
template <int D>
struct Matrix {
    using Codes = Half16;
    using Sum = Float8;
    static constexpr int WORDS = 2;  // of 16 bytes: a lane's activations
    // Bytes 0 and 2 of w, each 0 .. 255, less 128: as mantissa bits of 1024 + byte.
    static __device__ __forceinline__ Half2 halves(uint32_t w) {
        return __builtin_bit_cast(Half2, (w & 0x00ff00ffu) | 0x64006400u) - Half2(_Float16(1024.f + 128.f));
    }
    static __device__ __forceinline__ Codes codes(const uint32_t* w) {
        Half2 part[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = w[i] ^ 0x80808080u;
            part[2 * i] = halves(v);
            part[2 * i + 1] = halves(v >> 8);
        }
        return __builtin_bit_cast(Codes, part);
    }
    static __device__ __forceinline__ Sum add(const uint4* a, int flipped, Codes w, Sum c) {
        const uint4 two[2] = {a[flipped], a[1 - flipped]};
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half16, two), w, c);
    }
    static __device__ __forceinline__ Float8 value(const Sum (&c)[D]) {
        return __builtin_elementwise_fma(c[0], Float8(4096.f), c[1]);
    }
};
template <>
struct Matrix<1> {
    using Codes = Int4;
    using Sum = Int8;
    static constexpr int WORDS = 1;
    static __device__ __forceinline__ Codes codes(const uint32_t* w) { return Int4{int(w[0]), int(w[1]), int(w[2]), int(w[3])}; }
    static __device__ __forceinline__ Sum add(const uint4* a, int, Codes w, Sum c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, __builtin_bit_cast(Int4, *a), true, w, c, false);
    }
    static __device__ __forceinline__ Float8 value(const Sum (&c)[1]) { return __builtin_convertvector(c[0], Float8); }
};

// 64 or 128 rows by 16 * G tokens and the columns of split blockIdx.z. A wave takes 16 rows; lanes l and l + 16 hold
// row l, and the outputs of that row for the even and the odd tokens. Of 64 columns each of the two unpacks half,
// and they exchange them. The activations go through shared memory, `CHUNK` groups of 32 columns at a time. While
// 64 columns are multiplied, the next are on their way.
template <int F, int D, int G>
__global__ void __launch_bounds__(waves_of(D) * 32) tile(const uint8_t* __restrict__ W, int n, int k, Digits x, int m, int splits,
                                                  float* __restrict__ y, size_t ldy) {
    using M = Matrix<D>;
    constexpr int T_ROWS = rows_of(D), T_THREADS = waves_of(D) * 32;
    constexpr int S = scales_of(F), CHUNK = D == 1 ? 32 / G : 16 / G, PART = group_bytes(D) / 16;
    __shared__ __align__(16) uint32_t table[table_words(F)];
    __shared__ __align__(16) uint4 digit[G][CHUNK][D][2][16][M::WORDS];  // [digit][half the columns][token]
    __shared__ __align__(16) float4 scales[G][CHUNK][2][2];              // [odd tokens]
    const int nb = k / 32, tid = threadIdx.x, lane = tid & 31, r = lane & 15, odd = lane >> 4, wave = uniform(tid >> 5);
    const int steps = divide_up(nb, 32), first = steps * int(blockIdx.z) / splits * 32;
    const int last = min(nb, steps * int(blockIdx.z + 1) / splits * 32);
    const int row = int(blockIdx.x) * T_ROWS + wave * 16 + r, g0 = int(blockIdx.y) * G, groups = divide_up(m, 16);
    const uint8_t* bytes = W + size_t(row < n ? row : 0) * (size_t(k / 256) * block_bytes(F));

    copy_table<F>(table);
    Float8 sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) sum[g] = Float8(0.f);
    Raw raw;
    load<F>(raw, bytes + size_t(first / 8) * block_bytes(F), first % 8 + odd);
    for (int c0 = first; c0 < last; c0 += CHUNK) {
        barrier();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g0 + g >= groups) break;
            const size_t from = size_t(g0 + g) * nb + c0;
            const int there = min(CHUNK, last - c0);
            for (int i = tid; i < there * PART; i += T_THREADS)
                reinterpret_cast<uint4*>(digit[g])[i] = reinterpret_cast<const uint4*>(x.digit + from * group_bytes(D))[i];
            if (tid < there * 4) reinterpret_cast<float4*>(scales[g])[tid] = reinterpret_cast<const float4*>(x.scale + from * 16)[tid];
        }
        barrier();
#pragma unroll
        for (int at = 0; at < CHUNK; at += 2) {
            const int b = c0 + at;
            if (b >= last) break;
            uint32_t code[8], other[8];
            int e[2];
            arrived<F>(raw);
            unpack<F>(raw, b % 8 + odd, table, code, e);
            const float d = block_scale<F>(raw);
            float scale[2] = {d * float(e[0]), d * float(e[1])}, other_scale[2];
            if (b + 2 < last) load<F>(raw, bytes + size_t((b + 2) / 8) * block_bytes(F), (b + 2) % 8 + odd);
#pragma unroll
            for (int i = 0; i < 8; ++i) other[i] = across<16>(code[i]);
#pragma unroll
            for (int i = 0; i < 2; ++i) other_scale[i] = i < S ? across<16>(scale[i]) : 0.f;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t now[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) now[i] = s == odd ? code[i] : other[i];
                const float f[2] = {s == odd ? scale[0] : other_scale[0], s == odd ? scale[1] : other_scale[1]};
                const typename M::Codes w[2] = {M::codes(now), M::codes(now + 4)};
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (g0 + g >= groups) break;
                    typename M::Sum c[S][D];
#pragma unroll
                    for (int d = 0; d < D; ++d)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                            c[S == 2 ? h : 0][d] = M::add(digit[g][at + s][d][h][r], flip(r), w[h], S == 1 && h ? c[0][d] : typename M::Sum(0));
                    const float4 two[2] = {scales[g][at + s][odd][0], scales[g][at + s][odd][1]};
                    const Float8 of_x = __builtin_bit_cast(Float8, two);
#pragma unroll
                    for (int i = 0; i < S; ++i) sum[g] = __builtin_elementwise_fma(M::value(c[i]), of_x * f[i], sum[g]);
                }
            }
        }
    }
    if (row >= n) return;
    float* out = y + (splits > 1 ? size_t(blockIdx.z) * m * n : 0);
    const size_t ld = splits > 1 ? size_t(n) : ldy;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = (g0 + g) * 16 + 2 * e + odd;
            if (t < m) out[size_t(t) * ld + row] = sum[g][e];
        }
}

__global__ void __launch_bounds__(256) add_splits(const float* __restrict__ part, int splits, int n, int m, float* __restrict__ y, size_t ldy) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= n) return;
    float s = 0.f;
    for (int i = 0; i < splits; ++i) s += part[(size_t(i) * m + t) * n + r];
    y[size_t(t) * ldy + r] = s;
}

// ---- Launching ----

int tiles_wanted(bool q8) { return q8 ? 160 : 80; }  // the columns are split until there are this many

int tile_groups(int m, bool q8) { return m <= 16 ? 1 : m <= 32 || !q8 ? 2 : 4; }
int tile_splits(int n, int k, int m, bool q8) {
    const int tiles = divide_up(n, rows_of(q8 ? 1 : 2)) * divide_up(m, 16 * tile_groups(m, q8)), want = divide_up(tiles_wanted(q8), tiles);
    const int most = divide_up(k, 1024);
    int splits = want < most ? want : most;
    while (most % splits) ++splits;  // equal shares
    return splits;
}

template <int F, int D>
void run(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t s) {
    constexpr bool q8 = D == 1;
    const Digits in = carve(scratch, k, m, q8);
    if (m == 1) {
        constexpr int B = q8 ? 1 : 3;
        digits_of_one<B><<<k / 256, 256, 0, s>>>(x, k, in);
        rows<F, B><<<divide_up(n, F_WAVES * F_ROWS), F_THREADS, 0, s>>>(W, n, k, in, y);
        return;
    }
    const int groups = tile_groups(m, q8), splits = tile_splits(n, k, m, q8);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + digits_bytes(k, m, q8));
    digits<D><<<dim3(k / 256, divide_up(m, 16) * 16), 256, 0, s>>>(x, k, m, in);
    const auto launch = [&](auto kernel) {
        kernel<<<dim3(divide_up(n, rows_of(D)), divide_up(m, 16 * groups), splits), waves_of(D) * 32, 0, s>>>(
            W, n, k, in, m, splits, splits > 1 ? part : y, ldy);
    };
    if (groups == 1) launch(tile<F, D, 1>);
    else if (groups == 2) launch(tile<F, D, 2>);
    else if constexpr (q8) launch(tile<F, D, 4>);
    if (splits > 1) add_splits<<<dim3(divide_up(n, 256), m), 256, 0, s>>>(part, splits, n, m, y, ldy);
}

int guarded(bool q8, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t s) {
    try {
        if (n < 1 || m < 1 || k < 1 || k % 256) throw std::runtime_error("k is not a whole number of blocks");
        if (reinterpret_cast<uintptr_t>(W) & 1) throw std::runtime_error("W must be at an even address");
        if (reinterpret_cast<uintptr_t>(scratch) & 15) throw std::runtime_error("scratch must be aligned to 16 bytes");
        const auto go = [&](auto two, auto one) { (q8 ? one : two)(W, n, k, x, m, y, ldy, scratch, s); };
        switch (type) {
            case IQ2_XXS: go(run<IQ2_XXS, 2>, run<IQ2_XXS, 1>); break;
            case IQ2_XS: go(run<IQ2_XS, 2>, run<IQ2_XS, 1>); break;
            case IQ2_S: go(run<IQ2_S, 2>, run<IQ2_S, 1>); break;
            case IQ3_XXS: go(run<IQ3_XXS, 2>, run<IQ3_XXS, 1>); break;
            case IQ3_S: go(run<IQ3_S, 2>, run<IQ3_S, 1>); break;
            case IQ4_XS: go(run<IQ4_XS, 2>, run<IQ4_XS, 1>); break;
            default: throw std::runtime_error("an IQ type: 16, 17, 18, 21, 22 or 23");
        }
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {
const char* iq_matmul_rocm_error() { return g_err.c_str(); }

size_t iq_matmul_rocm_scratch_bytes(int, int n, int k, int m, bool q8) {
    const int splits = m == 1 ? 1 : tile_splits(n, k, m, q8);
    return digits_bytes(k, m, q8) + (splits > 1 ? size_t(splits) * m * n * 4 : 0);
}

int iq_matmul_rocm_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch,
                       hipStream_t stream) {
    return guarded(false, type, W, n, k, x, m, y, ldy, scratch, stream);
}
int iq_matmul_rocm_mul_q8(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch,
                          hipStream_t stream) {
    return guarded(true, type, W, n, k, x, m, y, ldy, scratch, stream);
}
}
