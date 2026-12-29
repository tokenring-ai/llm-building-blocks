// See float_quant_matmul_rocm.h.
//
// The matrix instructions (WMMA) of this hardware take float16, bfloat16 and int8, no FP8 or FP4. But every weight,
// an NVFP4 one with its group's scale included, is exactly a float16, and decoding is a few operations on 32 bits.
//
// - One token: `rows_f32`, float32 multiply-adds that take the float16 weight as it is. A wave takes 8 rows of W.
// - More: `tile`, float16 x float16 -> float32. For `mul` each activation is the sum of two float16 (`prepare`), so
//   two products a tile; for `mul_quant` and `mul_mxfp8` the rounded activation is one, NVFP4's FP8 scale included.
//
// The scales of the MX formats reach too far for a float16. There the codes alone are the operands, and each sum
// over 32 columns is multiplied by its scale.
//
// The instruction rounds its float32 sums. So each sum over 128 columns starts at zero, and the sums are added in
// float32.
#include "float_quant_matmul_rocm.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

enum { NVFP4 = FQM_NVFP4, FP8_TENSOR = FQM_FP8_TENSOR, FP8_ROW = FQM_FP8_ROW, FP8_BLOCK = FQM_FP8_BLOCK, MXFP4 = FQM_MXFP4, MXFP8 = FQM_MXFP8 };
constexpr bool is_mx(int format) { return format == MXFP4 || format == MXFP8; }
constexpr bool is_fp4(int format) { return format == NVFP4 || format == MXFP4; }
constexpr int SEG = 128;  // columns of a segment

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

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

// ---- Reading codes ----

template <int N>
struct Words {  // at any address
    uint32_t w[N];
} __attribute__((packed, aligned(1)));

// 4 N bytes at p, those from `valid` on as zero and not read. WHOLE: all are valid.
template <int N, bool WHOLE>
__device__ __forceinline__ void load_words(const uint8_t* p, int valid, uint32_t* to) {
    if (WHOLE || valid >= 4 * N) {
        const Words<N> v = *reinterpret_cast<const Words<N>*>(p);
#pragma unroll
        for (int i = 0; i < N; ++i) to[i] = v.w[i];
        return;
    }
#pragma unroll
    for (int i = 0; i < N; ++i) to[i] = 0;
#pragma unroll
    for (int i = 0; i < 4 * N; ++i)
        if (i < valid) to[i / 4] |= uint32_t(p[i]) << 8 * (i % 4);
}

__device__ __forceinline__ Half2 pair(uint32_t bits) { return __builtin_bit_cast(Half2, bits); }

// FP8: the bits of a number moved to where a float16 has the same: the number divided by 256, NaN as 480 / 256.
// Of four codes the first and the third, or the second and the fourth.
__device__ __forceinline__ Half2 e4m3_even(uint32_t v) { return pair((v & 0x007f007fu) << 7 | (v & 0x00800080u) << 8); }
__device__ __forceinline__ Half2 e4m3_odd(uint32_t v) { return pair((v >> 1 & 0x3f803f80u) | (v & 0x80008000u)); }
// Bit 7 of a byte is set if the byte of v is a NaN.
__device__ __forceinline__ uint32_t e4m3_nan(uint32_t v) { return (v & 0x7f7f7f7fu) + 0x01010101u; }
constexpr uint32_t NAN_BITS = 0x80808080u;
// A scale of NVFP4, never negative
__device__ __forceinline__ _Float16 e4m3_scale(uint32_t code) {
    const _Float16 v = __builtin_bit_cast(_Float16, uint16_t((code & 0x7f) << 7)) * _Float16(256.f);
    return (code & 0x7f) == 0x7f ? __builtin_nanf16("") : v;
}

// A scale of the MX formats
__device__ __forceinline__ float e8m0(uint32_t b) {
    return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7fc00000u : b << 23);
}

// FP4: of the lower halves of four bytes the upper bytes of the numbers as float16; the lower ones are zero.
__device__ __forceinline__ uint32_t e2m1_upper(uint32_t v) {
    return __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, v & 0x07070707u) | (v & 0x08080808u) << 4;
}
__device__ __forceinline__ Half2 upper_even(uint32_t u) { return pair((u & 0x00ff00ffu) << 8); }
__device__ __forceinline__ Half2 upper_odd(uint32_t u) { return pair(u & 0xff00ff00u); }

// So the columns of a group of 8 come out in the order 0 4 2 6 1 5 3 7 (FP4) or 0 2 1 3 4 6 5 7 (FP8), and the
// activations are brought into the same. -> where column c comes.
template <int F>
__device__ __forceinline__ int place(int c) {
    return is_fp4(F) ? (c & ~7) | (c & 1) << 2 | (c & 2) | (c >> 2 & 1) : (c & ~3) | (c & 1) << 1 | (c >> 1 & 1);
}

// ---- One token ----

constexpr int F_THREADS = 256, F_WAVES = F_THREADS / 32, F_ROWS = 8;  // rows of a wave
constexpr int F_COLUMNS = 8192;                                       // of x in shared memory at a time

// Grid n / 64. A lane multiplies 32 columns of a row. WHOLE: k is a multiple of 32.
template <int F, bool WHOLE>
__global__ void __launch_bounds__(F_THREADS) rows_f32(fqm_matrix w, const float* __restrict__ x, float last_scale, float* __restrict__ y) {
    __shared__ __align__(16) float xs[F_COLUMNS];
    const int n = w.n, k = w.k, tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5);
    const int r0 = (int(blockIdx.x) * F_WAVES + wave) * F_ROWS;
    constexpr int WORDS = is_fp4(F) ? 4 : 8;
    float sum[F_ROWS] = {};
    uint32_t bad[F_ROWS] = {};
    for (int c0 = 0; c0 < k; c0 += F_COLUMNS) {
        const int columns = min(F_COLUMNS, k - c0);
        barrier();
        if (WHOLE) {
            for (int i = tid; i < columns / 4; i += F_THREADS) reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x + c0)[i];
        } else {
            for (int i = tid; i < divide_up(columns, 32) * 32; i += F_THREADS) xs[i] = i < columns ? x[c0 + i] : 0.f;
        }
        barrier();
        const int steps = divide_up(columns, 1024);
        for (int i = 0; i < steps; ++i) {
            // Rows are often a power of two apart: waves that read the same columns would all wait for one memory channel.
            const int j0 = (i + wave) % steps * 1024;
            const bool there = j0 + 32 * lane < columns;
            const int at = there ? j0 + 32 * lane : 0, c = c0 + at;
            uint32_t q[F_ROWS][WORDS], s8[F_ROWS];
            float block[F_ROWS];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) {
                const size_t row = r0 + r < n ? r0 + r : 0;
                if constexpr (F == NVFP4) {
                    load_words<WORDS, WHOLE>(w.W + (row * k + c) / 2, (k - c) / 2, q[r]);
                    const uint8_t* s = w.scale8 + (row * k + c) / 16;
                    s8[r] = s[0] | (WHOLE || k - c > 16 ? uint32_t(s[1]) << 8 : 0);
                } else if constexpr (is_mx(F)) {  // k is a multiple of 32
                    load_words<WORDS, true>(w.W + (row * k + c) / (F == MXFP4 ? 2 : 1), 4 * WORDS, q[r]);
                    s8[r] = w.scale8[(row * k + c) / 32];
                } else {
                    load_words<WORDS, WHOLE>(w.W + row * k + c, k - c, q[r]);
                }
                if (F == FP8_BLOCK) block[r] = w.scale[row / SEG * divide_up(k, SEG) + c / SEG];
            }
            float4 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = reinterpret_cast<const float4*>(xs)[at / 4 + i];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) {
#pragma unroll
                for (uint32_t& word : q[r]) loaded(word);
                float s = 0.f;
                if (is_mx(F)) loaded(s8[r]);
                if constexpr (is_fp4(F)) {
                    if (F == NVFP4) loaded(s8[r]);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float part = 0.f;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const uint32_t word = q[r][2 * h + i], even = e2m1_upper(word), odd = e2m1_upper(word >> 4);
                            const float4 a = v[4 * h + 2 * i], b = v[4 * h + 2 * i + 1];
                            const Half2 c04 = upper_even(even), c26 = upper_odd(even), c15 = upper_even(odd), c37 = upper_odd(odd);
                            part = fmaf(float(c04.x), a.x, part), part = fmaf(float(c04.y), b.x, part);
                            part = fmaf(float(c26.x), a.z, part), part = fmaf(float(c26.y), b.z, part);
                            part = fmaf(float(c15.x), a.y, part), part = fmaf(float(c15.y), b.y, part);
                            part = fmaf(float(c37.x), a.w, part), part = fmaf(float(c37.y), b.w, part);
                        }
                        // columns that are not there have a zero scale
                        s = F == NVFP4 ? fmaf(part, float(e4m3_scale(s8[r] >> 8 * h & 255)), s) : s + part;
                    }
                } else {
                    uint32_t nan = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const Half2 c02 = e4m3_even(q[r][i]), c13 = e4m3_odd(q[r][i]);
                        s = fmaf(float(c02.x), v[i].x, s), s = fmaf(float(c02.y), v[i].z, s);
                        s = fmaf(float(c13.x), v[i].y, s), s = fmaf(float(c13.y), v[i].w, s);
                        nan |= e4m3_nan(q[r][i]);
                    }
                    if (there) bad[r] |= nan;
                    if (F == FP8_BLOCK) loaded(block[r]), s *= block[r];
                }
                if (is_mx(F)) s *= e8m0(s8[r]);
                if (there) sum[r] += s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < F_ROWS; ++r) {
        if (!is_fp4(F) && bad[r] & NAN_BITS) sum[r] = NAN;
        const float s = over_lanes(sum[r], [](float a, float b) { return a + b; });
        if (lane == 0 && r0 + r < n) y[r0 + r] = s * last_scale * (F == FP8_TENSOR ? w.scale[0] : F == FP8_ROW ? w.scale[r0 + r] : 1.f);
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

__device__ __forceinline__ float larger(float a, float b) { return fmaxf(a, b); }
// Over each 128 threads of a block of 256.
__device__ __forceinline__ float segment_max(float v) {
    __shared__ float most[8];
    v = over_lanes(v, larger);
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
        float most = a;
        most = larger(most, across<1>(most)), most = larger(most, across<2>(most));
        most = larger(most, across<4>(most)), most = larger(most, across<8>(most));
        r.scale8 = nearest<3, -6>(fminf(most / 6.f * x_scale, 448.f));
        r.scale = r.scale8 / x_scale;
    } else if (is_mx(F)) {
        // the least e with a <= 448 * 2^e = 1.75 * 2^(e + 8); below -126 the group is zero
        const uint32_t most = __float_as_uint(over_lanes(a, larger));
        const int e = int(most >> 23) - 127 - 8 + ((most & 0x7fffffu) > 0x600000u);
        if (e < -126) return r;
        r.scale = __builtin_ldexpf(1.f, e), r.value = nearest<3, -6>(__builtin_ldexpf(a, -e));
        return r;
    } else {
        r.scale = F == FP8_TENSOR ? x_scale : (F == FP8_ROW ? x_scale : segment_max(a)) / 448.f;
    }
    if (r.scale > 0.f) r.value = F == NVFP4 ? nearest<1, 0>(fminf(a / r.scale, 6.f)) : nearest<3, -6>(fminf(a / r.scale, 448.f));
    return r;
}

// FP8_ROW: the largest magnitude of each token.
__global__ void __launch_bounds__(256) row_peaks(const float* __restrict__ x, int k, float* __restrict__ peak) {
    __shared__ float most[8];
    float v = 0.f;
    for (int j = threadIdx.x; j < k; j += 256) v = fmaxf(v, fabsf(x[size_t(blockIdx.x) * k + j]));
    v = over_lanes(v, larger);
    if ((threadIdx.x & 31) == 0) most[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) v = fmaxf(v, most[i]);
        peak[blockIdx.x] = v;
    }
}

// mul_quant and mul_mxfp8 for one token: the rounded activations as float32, for rows_f32.
template <int F>
__global__ void __launch_bounds__(256) rounded_f32(const float* __restrict__ x, int k, float x_scale, const float* __restrict__ peak, float* __restrict__ out) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    const float v = j < k ? x[j] : 0.f;
    const Rounded r = round_activation<F>(v, F == FP8_ROW ? peak[0] : x_scale);
    if (j < k) out[j] = copysignf(r.value * r.scale, v);
}

// The tiles' activations, by 16 tokens and segment: float16 numbers [16 columns of][part][token][column], in the order
// of WMMA's operands; and 16 scales, a lane's 8 tokens together, or with activations in MXFP8 16 for each 32 columns.
//
// For `mul` activations so large that the others of the segment would lose digits beside them are left out (it shows where they meet only
// zeros), and the tiles add their products in float32. `taken` [segment][32 columns of][token]: which ones, a bit each, the tokens in the order
// of the scales. The scale is negative where there are any.
struct Input {
    _Float16* part;
    float* scale;
    uint32_t* taken;
};
__host__ __device__ constexpr int segment_bytes(int parts) { return parts * 16 * SEG * 2; }
__host__ __device__ constexpr int scales_of(int format, int parts) { return is_mx(format) && parts == 1 ? SEG / 32 : 1; }
size_t input_bytes(int format, int k, int m, int parts) {
    return size_t(divide_up(m, 16)) * divide_up(k, SEG) * (segment_bytes(parts) + 64 * scales_of(format, parts) + (parts == 2 ? SEG / 32 * 64 : 0));
}
Input carve(void* scratch, int k, int m, int parts) {
    uint8_t* p = static_cast<uint8_t*>(scratch);
    const size_t segments = size_t(divide_up(m, 16)) * divide_up(k, SEG);
    float* scale = reinterpret_cast<float*>(p + segments * segment_bytes(parts));
    return {reinterpret_cast<_Float16*>(p), scale, reinterpret_cast<uint32_t*>(scale + segments * 16)};  // `taken` with two parts only
}

// The LDS has 32 banks of 4 bytes. With the halves of these tokens' 32 bytes swapped, the 16 rows of an operand
// are spread over all of them.
__device__ __forceinline__ int flip(int token) { return token >> 2 & 1; }

// The bits of the lanes for which `yes` holds
__device__ __forceinline__ uint32_t lanes(bool yes) { return __builtin_amdgcn_ballot_w32(yes); }

// Of the 128 numbers of a segment: while more than half of those that are not 0 are smaller than 2^-20 of the largest, it is set to 0 with what
// is close to it. (Two float16 hold all digits of a number down to 2^-27 of the largest.) But no more than 8 may be at or above a 32nd of the
// largest: where the others are nearly nothing, that makes no outliers of many. Returns which of the wave's 32 were, a bit each, and
// in `any` whether any of the segment's were. For all threads of a block of 256, which has two segments.
__device__ __forceinline__ uint32_t take_large(float& v, float& top, bool& any) {
    __shared__ int counts[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, mine = threadIdx.x >> 7;
    int sums[2];
    const auto count = [&](bool yes) {
        const int n = __builtin_popcount(lanes(yes));
        if (lane == 0) counts[wave] = n;
        barrier();
#pragma unroll
        for (int i = 0; i < 2; ++i) sums[i] = counts[4 * i] + counts[4 * i + 1] + counts[4 * i + 2] + counts[4 * i + 3];
        barrier();
    };
    const auto small = [&] { return v != 0.f && top <= 3.4e38f && fabsf(v) < top * 0x1p-20f; };
    uint32_t taken = 0;
    any = false;
    count(small());
    if (sums[0] + sums[1] == 0) return taken;
    int less[2] = {sums[0], sums[1]};
    count(v != 0.f);
    const int some[2] = {sums[0], sums[1]};
    for (;;) {
        count(fabsf(v) >= top * (1.f / 32));
        const bool on[2] = {2 * less[0] > some[0] && sums[0] <= 8, 2 * less[1] > some[1] && sums[1] <= 8};
        if (!on[0] && !on[1]) break;  // both segments go on together
        const bool go = on[mine], large = go && fabsf(v) >= top * 0.125f;
        any |= go;
        taken |= lanes(large);
        if (large) v = 0.f;
        top = segment_max(fabsf(v));
        count(small());
        less[0] = sums[0], less[1] = sums[1];
    }
    return taken;
}

// Block (k / 256, tokens rounded up to 16): a thread a column.
// PARTS 2, for `mul`: x = (a + b / 2^11) * scale, a and b float16 and scale a power of two, with the largest
// a of the segment at least 2^14. PARTS 1, for `mul_quant` and `mul_mxfp8`: the rounded activation, times its FP8
// scale for NVFP4.
template <int F, int PARTS>
__global__ void __launch_bounds__(256) prepare(const float* __restrict__ x, int k, int m, float x_scale, const float* __restrict__ peak, Input out) {
    const int t = blockIdx.y, token = t % 16, j = blockIdx.x * 256 + threadIdx.x, c = j % SEG;
    float v = j < k && t < m ? x[size_t(t) * k + j] : 0.f;
    float part[2] = {0.f, 0.f}, scale;
    uint32_t taken = 0;
    if constexpr (PARTS == 2) {
        float top = segment_max(fabsf(v));
        bool any;
        taken = take_large(v, top, any);
        // in two steps, for neither power of two need be a float32
        const int e = top > 0.f && top <= 3.4e38f ? 14 - ilogbf(top) : 0;
        const float a = scalbnf(v, e);
        part[0] = fabsf(a) < 0x1p-14f ? 0.f : float(_Float16(a));
        part[1] = (a - part[0]) * 2048.f;
        scale = scalbnf(any ? -1.f : 1.f, -e);
    } else {
        const Rounded r = round_activation<F>(v, F == FP8_ROW ? (t < m ? peak[t] : 0.f) : x_scale);
        scale = F == NVFP4 ? 1.f : r.scale;
        part[0] = copysignf(F == NVFP4 ? r.value * r.scale8 : r.value, v);
    }
    if (j / SEG >= divide_up(k, SEG)) return;  // whole waves
    const size_t at = size_t(t / 16) * divide_up(k, SEG) + j / SEG;
#pragma unroll
    for (int p = 0; p < PARTS; ++p)
        out.part[at * (segment_bytes(PARTS) / 2) + ((c / 16 * PARTS + p) * 16 + token) * 16 + (place<F>(c % 16) ^ flip(token) * 8)] = _Float16(part[p]);
    constexpr int SCALES = scales_of(F, PARTS);
    if (c % (SEG / SCALES) == 0) out.scale[(at * SCALES + c / (SEG / SCALES)) * 16 + token % 2 * 8 + token / 2] = scale;
    if (PARTS == 2 && c % 32 == 0) out.taken[(at * (SEG / 32) + c / 32) * 16 + token % 2 * 8 + token / 2] = taken;
}

// ---- Tiles ----

constexpr int T_WAVES = 8, T_ROWS = T_WAVES * 16, T_THREADS = T_WAVES * 32;

// 32 columns of a row as they are in the checkpoint
struct Raw {
    uint32_t q[8], scale8;
};
template <int F, bool WHOLE>
__device__ __forceinline__ void load(Raw& raw, const fqm_matrix& w, int row, int c) {
    const size_t at = size_t(row) * w.k + c;
    const int valid = w.k - c;
    if constexpr (F == NVFP4) {
        load_words<4, WHOLE>(w.W + at / 2, valid / 2, raw.q);
        raw.scale8 = 0;
        if (WHOLE || valid > 0) raw.scale8 = w.scale8[at / 16];
        if (WHOLE || valid > 16) raw.scale8 |= uint32_t(w.scale8[at / 16 + 1]) << 8;
    } else if constexpr (is_mx(F)) {
        load_words<F == MXFP4 ? 4 : 8, WHOLE>(w.W + (F == MXFP4 ? at / 2 : at), F == MXFP4 ? valid / 2 : valid, raw.q);
        raw.scale8 = 127;
        if (WHOLE || valid > 0) raw.scale8 = w.scale8[at / 32];
    } else {
        load_words<8, WHOLE>(w.W + at, valid, raw.q);
    }
}
// -> two operands of the matrix instruction; and the bits of NaN codes are added to `bad`.
template <int F>
__device__ __forceinline__ void decode(Raw& raw, Half16 (&codes)[2], uint32_t& bad) {
#pragma unroll
    for (int i = 0; i < (is_fp4(F) ? 4 : 8); ++i) loaded(raw.q[i]);
    if (F == NVFP4 || is_mx(F)) loaded(raw.scale8);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        Half2 part[8];
        if constexpr (F == MXFP4) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t even = e2m1_upper(raw.q[2 * h + i]), odd = e2m1_upper(raw.q[2 * h + i] >> 4);
                part[4 * i] = upper_even(even), part[4 * i + 1] = upper_odd(even), part[4 * i + 2] = upper_even(odd), part[4 * i + 3] = upper_odd(odd);
            }
        } else if constexpr (F == NVFP4) {
            const Half2 scale = Half2(e4m3_scale(raw.scale8 >> 8 * h & 255));
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t even = e2m1_upper(raw.q[2 * h + i]), odd = e2m1_upper(raw.q[2 * h + i] >> 4);
                part[4 * i] = upper_even(even) * scale, part[4 * i + 1] = upper_odd(even) * scale;  // exact
                part[4 * i + 2] = upper_even(odd) * scale, part[4 * i + 3] = upper_odd(odd) * scale;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = raw.q[4 * h + i];
                part[2 * i] = e4m3_even(v) * Half2(_Float16(256.f)), part[2 * i + 1] = e4m3_odd(v) * Half2(_Float16(256.f));
                bad |= e4m3_nan(v);
            }
        }
        codes[h] = __builtin_bit_cast(Half16, part);
    }
}

// Weight c of a row in float32, without what all of the row's outputs are multiplied by at the end
template <int F>
__device__ __forceinline__ float weight_at(const fqm_matrix& w, int row, int c) {
    const size_t at = size_t(row) * w.k + c;
    if constexpr (is_fp4(F)) {
        const uint32_t v = e2m1_upper(w.W[at / 2] >> c % 2 * 4 & 15);
        return float(upper_even(v).x) * (F == NVFP4 ? float(e4m3_scale(w.scale8[at / 16])) : e8m0(w.scale8[at / 32]));
    } else {
        const float v = float(e4m3_even(w.W[at]).x) * 256.f;
        return F == MXFP8 ? v * e8m0(w.scale8[at / 32]) : F == FP8_BLOCK ? v * w.scale[size_t(row / SEG) * divide_up(w.k, SEG) + c / SEG] : v;
    }
}
// Adds to a lane's sums the products of what was left out of the segments first .. last - 1. `steps`: bit i % 32 is set if there may be some in the
// `each` segments from first + i * each on; each * G <= 4. x: the activations as they came. For a tile's threads.
template <int F, int G>
__device__ __forceinline__ void add_large(const fqm_matrix& w, int row, const Input& in, const float* x, uint32_t steps, int first, int last, int each, int g0, int m,
                                          Float8 (&sum)[G]) {
    __shared__ uint32_t of[T_WAVES];
    constexpr int WORDS = SEG / 32;
    const int lane = threadIdx.x & 31, odd = lane >> 4, segments = divide_up(w.k, SEG), groups = divide_up(m, 16);
    const auto join = [](uint32_t v) {
        v |= across<1>(v), v |= across<2>(v), v |= across<4>(v), v |= across<8>(v);
        return v | across<16>(v);
    };
    steps = join(steps);
    if (lane == 0) of[threadIdx.x >> 5] = steps;
    barrier();
#pragma unroll
    for (const uint32_t v : of) steps |= v;
    if (!steps) return;
    struct Eight {
        uint4 a, b;
    };
    struct Masks {
        uint32_t w[8];
    };
    // Of one half of 16 tokens
    const auto masks = [&](int g, int s, int word, int half) {
        Eight bits = {};
        if (g < groups) bits = *reinterpret_cast<const Eight*>(in.taken + ((size_t(g) * segments + s) * WORDS + word) * 16 + half * 8);
        return __builtin_bit_cast(Masks, bits);
    };
#pragma nounroll
    for (int s0 = first; s0 < last; s0 += each) {
        if (!(steps >> (s0 - first) / each % 32 & 1)) continue;
        // Which words have any: the lanes look at them all at once, for each is waited for.
        const int look = lane / (2 * G);
        uint32_t some = 0;
        if (look < min(each, last - s0) * WORDS) {
            const Masks bits = masks(g0 + lane / 2 % G, s0 + look / WORDS, look % WORDS, lane % 2);
#pragma unroll
            for (const uint32_t v : bits.w) some |= v;
            some = some ? 1u << look : 0;
        }
        for (some = uniform(join(some)); some; some &= some - 1) {
            const int word = __builtin_ctz(some) % WORDS, s = s0 + __builtin_ctz(some) / WORDS;
            Masks bits[G];
            uint32_t left = 0;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                bits[g] = masks(g0 + g, s, word, odd);
#pragma unroll
                for (int e = 0; e < 8; ++e) left |= bits[g].w[e];
            }
            for (left = uniform(join(left)); left; left &= left - 1) {
                const int bit = __builtin_ctz(left), c = s * SEG + word * 32 + bit;
                const float v = weight_at<F>(w, row, c);
#pragma unroll
                for (int g = 0; g < G; ++g)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (bits[g].w[e] >> bit & 1) sum[g][e] = fmaf(v, x[(size_t(g0 + g) * 16 + 2 * e + odd) * w.k + c], sum[g][e]);
            }
        }
    }
}
// A staged scale without its sign, which goes to `seen`
__device__ __forceinline__ float4 unsign(float4 v, bool& seen) {
    seen |= v.x < 0.f || v.y < 0.f || v.z < 0.f || v.w < 0.f;
    return make_float4(fabsf(v.x), fabsf(v.y), fabsf(v.z), fabsf(v.w));
}

// 128 rows by 16 * G tokens and the columns of split blockIdx.z. A wave takes 16 rows; lanes l and l + 16 hold
// row l, and the outputs of that row for the even and the odd tokens. Of 64 columns each of the two decodes half,
// and they exchange them. The activations go through shared memory, `CHUNK` segments at a time. While 64 columns
// are multiplied, the next are on their way. WHOLE: k is a multiple of 64. `last_scale`: what every output is
// multiplied by at the end. `values`: what x was made of.
template <int F, int PARTS, int G, bool WHOLE>
__global__ void __launch_bounds__(T_THREADS) tile(fqm_matrix w, Input x, const float* __restrict__ values, int m, int splits, float last_scale,
                                                     float* __restrict__ y, size_t ldy) {
    constexpr int CHUNK = G * PARTS >= 4 ? 2 : 4, SCALES = scales_of(F, PARTS);
    __shared__ __align__(16) uint4 part[G][CHUNK][SEG / 16][PARTS][16][2];  // [16 columns of][part][token]
    __shared__ __align__(16) float4 scales[G][CHUNK][SCALES][2][2];         // [odd tokens]
    const int n = w.n, k = w.k, segments = divide_up(k, SEG);
    const int tid = threadIdx.x, lane = tid & 31, r = lane & 15, odd = lane >> 4, wave = uniform(tid >> 5);
    const int first = int(size_t(segments) * blockIdx.z / splits), last = int(size_t(segments) * (blockIdx.z + 1) / splits);
    const int row = int(blockIdx.x) * T_ROWS + wave * 16 + r, from_row = row < n ? row : 0;
    const int g0 = int(blockIdx.y) * G, groups = divide_up(m, 16);

    Float8 sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) sum[g] = Float8(0.f);
    uint32_t bad = 0;
    const int chunks = divide_up(last - first, CHUNK);
    const int start = int(blockIdx.x) % chunks;  // as in rows_f32, not all tiles read the same columns at a time
    Raw raw;
    load<F, WHOLE>(raw, w, from_row, (first + start * CHUNK) * SEG + 32 * odd);
    uint32_t large = 0;  // the steps where this thread saw that activations were left out
    for (int i = 0; i < chunks; ++i) {
        const int s0 = first + (start + i) % chunks * CHUNK, after = first + (start + i + 1) % chunks * CHUNK;
        barrier();
        const int here = min(CHUNK, last - s0);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g0 + g >= groups) break;
            const size_t from = size_t(g0 + g) * segments + s0;
            const uint4* parts = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(x.part) + from * segment_bytes(PARTS));
            for (int i = tid; i < here * segment_bytes(PARTS) / 16; i += T_THREADS) reinterpret_cast<uint4*>(part[g])[i] = parts[i];
            if (tid < here * SCALES * 4) {
                float4 v = reinterpret_cast<const float4*>(x.scale + from * SCALES * 16)[tid];
                bool seen = false;
                if (PARTS == 2) v = unsign(v, seen);
                if (seen) large |= 1u << (start + i) % chunks % 32;
                reinterpret_cast<float4*>(scales[g])[tid] = v;
            }
        }
        barrier();
#pragma unroll
        for (int at = 0; at < CHUNK; ++at) {
            const int seg = s0 + at;
            if (seg >= last) break;
            const float block = F == FP8_BLOCK ? w.scale[size_t(from_row / SEG) * segments + seg] : 1.f;
            Float8 c[G][PARTS];
#pragma unroll
            for (int i = 0; i < G * PARTS; ++i) c[i / PARTS][i % PARTS] = Float8(0.f);
            // Adds c times the scales, of which the activations' are number `set`, to the sums.
            const auto add = [&](int set, float weights) {
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (g0 + g >= groups) break;
                    const float4 two[2] = {scales[g][at][set][odd][0], scales[g][at][set][odd][1]};
                    Float8 v = c[g][0];
                    if (PARTS == 2) v = __builtin_elementwise_fma(c[g][PARTS - 1], Float8(1.f / 2048.f), v);
                    sum[g] = __builtin_elementwise_fma(v, __builtin_bit_cast(Float8, two) * weights, sum[g]);
                }
            };
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                Half16 mine[2];
                decode<F>(raw, mine, bad);
                const float scale = is_mx(F) ? e8m0(raw.scale8) : 1.f, others = is_mx(F) ? across<16>(scale) : 1.f;
                const bool turn = q == 1 && (at == CHUNK - 1 || seg + 1 == last);
                const int next = turn ? after * SEG : seg * SEG + 64 * (q + 1);
                // past the end the activations are zero, and the codes of before do no harm
                if (next < k && !(turn && i == chunks - 1)) load<F, WHOLE>(raw, w, from_row, next + 32 * odd);
                struct Bits {
                    uint32_t w[2][8];
                } bits = __builtin_bit_cast(Bits, mine), other;
#pragma unroll
                for (int i = 0; i < 16; ++i) other.w[i / 8][i % 8] = across<16>(bits.w[i / 8][i % 8]);
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    struct One {
                        uint32_t w[8];
                    } one;
#pragma unroll
                    for (int i = 0; i < 8; ++i) one.w[i] = h / 2 == odd ? bits.w[h % 2][i] : other.w[h % 2][i];
                    const Half16 codes = __builtin_bit_cast(Half16, one);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        if (g0 + g >= groups) break;
#pragma unroll
                        for (int p = 0; p < PARTS; ++p) {
                            const uint4* a = part[g][at][q * 4 + h][p][r];
                            const uint4 two[2] = {a[flip(r)], a[1 - flip(r)]};
                            c[g][p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half16, two), codes, c[g][p]);
                        }
                    }
                    if (is_mx(F) && h % 2) {
                        add(SCALES == 1 ? 0 : q * 2 + h / 2, h / 2 == odd ? scale : others);
#pragma unroll
                        for (int i = 0; i < G * PARTS; ++i) c[i / PARTS][i % PARTS] = Float8(0.f);
                    }
                }
            }
            if (!is_mx(F)) add(0, block);
        }
    }
    if constexpr (PARTS == 2) add_large<F, G>(w, from_row, x, values, large, first, last, CHUNK, g0, m, sum);
    bad |= across<16>(bad);
    if (row >= n) return;
    const float to = !is_fp4(F) && bad & NAN_BITS ? NAN : F == FP8_TENSOR ? w.scale[0] : F == FP8_ROW ? w.scale[row] : last_scale;
    float* out = y + (splits > 1 ? size_t(blockIdx.z) * m * n : 0);
    const size_t ld = splits > 1 ? size_t(n) : ldy;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = (g0 + g) * 16 + 2 * e + odd;
            if (t < m) out[size_t(t) * ld + row] = sum[g][e] * to;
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

constexpr int TILES = 80;  // the columns are split until there are this many

int tile_groups(int m) { return m <= 16 ? 1 : 2; }  // of 16 tokens
int tile_splits(int n, int k, int m) {
    const int tiles = divide_up(n, T_ROWS) * divide_up(m, 16 * tile_groups(m)), want = divide_up(TILES, tiles), most = divide_up(k, SEG * 4);
    return want < most ? want : most;
}

struct Call {
    fqm_matrix w;
    const float* x;
    int m;
    float x_scale;
    float* y;
    size_t ldy;
    void* scratch;
    hipStream_t s;
};

template <int F, int PARTS>
void run_tiles(const Call& c, const float* peak) {
    const int n = c.w.n, k = c.w.k, m = c.m, groups = tile_groups(m), splits = tile_splits(n, k, m);
    const Input in = carve(c.scratch, k, m, PARTS);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(c.scratch) + input_bytes(F, k, m, PARTS));
    prepare<F, PARTS><<<dim3(divide_up(k, 256), divide_up(m, 16) * 16), 256, 0, c.s>>>(c.x, k, m, c.x_scale, peak, in);
    const float last = F == NVFP4 ? 1.f / c.w.global_scale / (PARTS == 1 ? c.x_scale : 1.f) : 1.f;
    const auto launch = [&](auto kernel) {
        kernel<<<dim3(divide_up(n, T_ROWS), divide_up(m, 16 * groups), splits), T_THREADS, 0, c.s>>>(c.w, in, c.x, m, splits, last, splits > 1 ? part : c.y, c.ldy);
    };
    if (k % 64 == 0) {
        if (groups == 1) launch(tile<F, PARTS, 1, true>);
        else launch(tile<F, PARTS, 2, true>);
    } else {
        if (groups == 1) launch(tile<F, PARTS, 1, false>);
        else launch(tile<F, PARTS, 2, false>);
    }
    if (splits > 1) add_splits<<<dim3(divide_up(n, 256), m), 256, 0, c.s>>>(part, splits, n, m, c.y, c.ldy);
}

// Bytes for the largest activation of each token, at the end of the scratch memory.
size_t peak_bytes(const fqm_matrix& w, int m, bool quant) { return quant && w.format == FP8_ROW ? size_t(m) * 4 : 0; }

size_t scratch_before_peaks(const fqm_matrix& w, int m, bool quant) {
    if (m == 1) return quant ? (size_t(w.k) * 4 + 15) & ~size_t(15) : 16;
    const int splits = tile_splits(w.n, w.k, m);
    return input_bytes(w.format, w.k, m, quant ? 1 : 2) + (splits > 1 ? size_t(splits) * m * w.n * 4 : 0);
}

template <int F>
void run(bool quant, Call c) {
    float* peak = reinterpret_cast<float*>(static_cast<uint8_t*>(c.scratch) + scratch_before_peaks(c.w, c.m, quant));
    if (quant && F == FP8_ROW) row_peaks<<<c.m, 256, 0, c.s>>>(c.x, c.w.k, peak);
    if (c.m > 1) return quant ? run_tiles<F, 1>(c, peak) : run_tiles<F, 2>(c, peak);
    if (quant) {
        rounded_f32<F><<<divide_up(c.w.k, 256), 256, 0, c.s>>>(c.x, c.w.k, c.x_scale, peak, static_cast<float*>(c.scratch));
        c.x = static_cast<const float*>(c.scratch);
    }
    // the FP8 numbers in rows_f32 are divided by 256
    const float last = F == NVFP4 ? 1.f / c.w.global_scale : F == MXFP4 ? 1.f : 256.f;
    const dim3 grid(divide_up(c.w.n, F_WAVES * F_ROWS));
    if (c.w.k % 32 == 0) rows_f32<F, true><<<grid, F_THREADS, 0, c.s>>>(c.w, c.x, last, c.y);
    else rows_f32<F, false><<<grid, F_THREADS, 0, c.s>>>(c.w, c.x, last, c.y);
}

int guarded(bool quant, const Call& c) {
    try {
        const fqm_matrix& w = c.w;
        if (w.format < NVFP4 || w.format > MXFP8) throw std::runtime_error("format 0 (NVFP4), 1, 2 or 3 (FP8), 4 (MXFP4) or 5 (MXFP8)");
        if (is_mx(w.format) && w.k % 32) throw std::runtime_error("k is not a whole number of groups of 32");
        if (w.n < 1 || w.k < 1 || c.m < 1 || (w.format == NVFP4 && w.k % 16)) throw std::runtime_error("k is not a whole number of groups of 16");
        if ((reinterpret_cast<uintptr_t>(c.x) | reinterpret_cast<uintptr_t>(c.scratch)) & 15) throw std::runtime_error("x and scratch must be aligned to 16 bytes");
        if (reinterpret_cast<uintptr_t>(w.scale) & 3) throw std::runtime_error("the scales must be aligned to 4 bytes");
        (w.format == NVFP4 ? run<NVFP4> : w.format == FP8_TENSOR ? run<FP8_TENSOR> : w.format == FP8_ROW ? run<FP8_ROW> : w.format == FP8_BLOCK ? run<FP8_BLOCK>
         : w.format == MXFP4 ? run<MXFP4> : run<MXFP8>)(quant, c);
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
const char* float_quant_matmul_rocm_error() { return g_err.c_str(); }

size_t float_quant_matmul_rocm_scratch_bytes(const fqm_matrix* w, int m, bool quant) {
    return scratch_before_peaks(*w, m, quant) + peak_bytes(*w, m, quant);
}

int float_quant_matmul_rocm_mul(const fqm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream) {
    return guarded(false, {*w, x, m, 1.f, y, ldy, scratch, stream});
}
int float_quant_matmul_rocm_mul_quant(const fqm_matrix* w, float x_scale, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream) {
    if (is_mx(w->format)) return g_err = "mul_quant is for the formats 0 to 3", 1;
    return guarded(true, {*w, x, m, x_scale, y, ldy, scratch, stream});
}
int float_quant_matmul_rocm_mul_mxfp8(const fqm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream) {
    if (!is_mx(w->format)) return g_err = "mul_mxfp8 is for the formats 4 and 5", 1;
    return guarded(true, {*w, x, m, 1.f, y, ldy, scratch, stream});
}
}
