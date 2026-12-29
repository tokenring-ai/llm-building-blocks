// See quantized_matmul_rocm.h.
//
// - One token: `rows_f32`, float32 multiply-adds. A wave takes a row of W at a time, a lane 32 columns.
// - More: `tile`, 128 rows by up to 64 tokens on the matrix instructions (WMMA). The products of 32 columns
//   add up without rounding; only then come the scales, in float32. `mul_q8` has integers of 8 bits on both
//   sides and int32 sums. `mul` uses the instruction for float16 with float32 sums, also on integers: codes
//   of W of at most 2^7 and two digits of each activation of at most 2^11, whose 32 products stay within
//   2^23. Digits of 8 bits would take three products of the same cost.
// - Activations far larger than the others of their 32 columns would take those' digits, which shows where they meet only zeros.
//   They are taken out, and the tiles add their products in float32.
//
// The block layouts, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include "quantized_matmul_rocm.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

enum { Q8_0 = 8, Q4_K = 12 };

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

// ---- Reading blocks ----

struct Words {  // 16 bytes at an even address
    uint32_t w[4];
} __attribute__((packed, aligned(2)));

__device__ __forceinline__ void load16(const uint8_t* p, uint32_t* to) {
    const Words v = *reinterpret_cast<const Words*>(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) to[i] = v.w[i];
}
__device__ __forceinline__ float half_at(uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); }

// Scale and minimum of sub-block i of a Q4_K block, from its first 16 bytes.
__device__ __forceinline__ void q4k_scale(const uint32_t (&head)[4], int i, float& scale, float& minus) {
    const int sh = (i & 3) * 8;
    const uint32_t a = head[1] >> sh, b = head[2] >> sh, c = head[3] >> sh;
    const uint32_t s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint32_t m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    scale = half_at(head[0]) * float(s);
    minus = half_at(head[0] >> 16) * float(m);
}

// ---- One token ----

constexpr int F_THREADS = 256, F_WAVES = F_THREADS / 32, F_ROWS = 8;  // rows of a wave
constexpr int F_COLUMNS = 8192;                                       // of x in shared memory at a time

// Grid (n / 64, m). A lane multiplies 32 columns of a row: a Q8_0 block, or 16 bytes of a Q4_K block, which
// are 16 columns of each of two sub-blocks.
template <int F>
__global__ void __launch_bounds__(F_THREADS) rows_f32(const uint8_t* __restrict__ W, int n, int k, const float* __restrict__ x0,
                                                      float* __restrict__ y, size_t ldy) {
    __shared__ __align__(16) float4 xs[F_COLUMNS / 4];
    const int tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5), piece = lane & 7;
    const int r0 = (int(blockIdx.x) * F_WAVES + wave) * F_ROWS;
    const size_t stride = F == Q8_0 ? size_t(k) / 32 * 34 : size_t(k) / 256 * 144;
    struct Four {
        float v[4];
    };
    const float* x = x0 + size_t(blockIdx.y) * k;
    float sum[F_ROWS] = {};
    for (int c0 = 0; c0 < k; c0 += F_COLUMNS) {
        const int columns = min(F_COLUMNS, k - c0);
        __syncthreads();
        for (int i = tid; i < columns / 4; i += F_THREADS) {
            const Four f = *reinterpret_cast<const Four*>(x + c0 + 4 * i);
            xs[i] = make_float4(f.v[0], f.v[1], f.v[2], f.v[3]);
        }
        __syncthreads();
        for (int j0 = 0; j0 < columns; j0 += 1024) {
            // Which columns these are: 32 from `at` on, or in Q4_K 16 from `at` and 16 from at + 32.
            const int at = F == Q8_0 ? j0 + 32 * lane : j0 + lane / 8 * 256 + piece / 2 * 64 + piece % 2 * 16;
            const bool there = at < columns;
            uint32_t q[F_ROWS][8], head[F_ROWS][4];
            float d[F_ROWS];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) {
                const uint8_t* row = W + size_t(r0 + r < n ? r0 + r : 0) * stride;
                const int c = c0 + (there ? at : 0);
                if (F == Q8_0) {
                    const uint8_t* block = row + size_t(c / 32) * 34;
                    d[r] = __uint_as_float(*reinterpret_cast<const uint16_t*>(block));
                    load16(block + 2, q[r]);
                    load16(block + 18, q[r] + 4);
                } else {
                    const uint8_t* block = row + size_t(c / 256) * 144;
                    load16(block, head[r]);
                    load16(block + 16 + 16 * piece, q[r]);
                }
            }
            float4 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = xs[(there ? at : 0) / 4 + (F == Q8_0 ? i : i % 4 + i / 4 * 8)];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) {
#pragma unroll
                for (int i = 0; i < (F == Q8_0 ? 8 : 4); ++i) loaded(q[r][i]);
                float s = 0.f;
                if (F == Q8_0) {
                    loaded(d[r]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t w = q[r][i];
                        s = fmaf(float(int8_t(w)), v[i].x, s);
                        s = fmaf(float(int8_t(w >> 8)), v[i].y, s);
                        s = fmaf(float(int8_t(w >> 16)), v[i].z, s);
                        s = fmaf(float(int8_t(w >> 24)), v[i].w, s);
                    }
                    s *= half_at(__float_as_uint(d[r]));
                } else {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float scale, minus, part = 0.f, total = 0.f;
                        q4k_scale(head[r], (piece & 6) + h, scale, minus);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t w = q[r][i] >> (4 * h) & 0x0f0f0f0fu;
                            const float4 u = v[4 * h + i];
                            part = fmaf(float(w & 255), u.x, part);
                            part = fmaf(float(w >> 8 & 255), u.y, part);
                            part = fmaf(float(w >> 16 & 255), u.z, part);
                            part = fmaf(float(w >> 24), u.w, part);
                            total += u.x + u.y + (u.z + u.w);
                        }
                        s = fmaf(part, scale, fmaf(total, -minus, s));
                    }
                }
                if (there) sum[r] += s;
            }
        }
    }
    float* out = y + size_t(blockIdx.y) * ldy + r0;
#pragma unroll
    for (int r = 0; r < F_ROWS; ++r) {
        const float s = over_lanes(sum[r], [](float a, float b) { return a + b; });
        if (lane == 0 && r0 + r < n) out[r] = s;
    }
}

// ---- Activations as integers ----

// 256 columns of one token, a thread each: rounded to 8 bits as ggml does. The value is code * the result.
template <int F>
__device__ __forceinline__ float round_q8(float v, float& code) {
    __shared__ float most[8], signed_most[8];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5);
    const float peak = over_lanes(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
    if (F == Q8_0) {  // by 32 columns: max|x| / 127, halves away from zero, the scale kept as float16
        const float d = peak / 127.f;
        code = roundf(v * (d != 0.f ? 1.f / d : 0.f));
        return float(_Float16(d));
    }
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

// mul_q8 for one token: the rounded activations as float32, for rows_f32.
template <int F>
__global__ void __launch_bounds__(256) rounded_f32(const float* __restrict__ x, int k, float* __restrict__ out) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    float code;
    const float d = round_q8<F>(j < k ? x[size_t(blockIdx.y) * k + j] : 0.f, code);
    if (j < k) out[size_t(blockIdx.y) * k + j] = d * code;
}

// The tiles' activations, by 16 tokens and 32 columns: D digits of 2 x 16 x 16 (half the columns, token, column), in
// the order of WMMA's operands. One digit is int8. Two are float16, with the middle two of each four columns
// swapped, as they come out of a word of W by masking. And 16 scales with 16 sums over the 32 columns: a
// lane's 8 tokens together.
__host__ __device__ constexpr int block_bytes(int d) { return d == 1 ? 512 : 2048; }
//
// Two digits come with what was taken out: `taken` [block][token], a bit for each column, the tokens in the order of the scales. The scale is
// negative where there is any.
struct Digits {
    uint8_t* digit;
    float *scale, *total;
    uint32_t* taken;
};
Digits carve(void* scratch, int k, int m, int d) {
    const size_t blocks = size_t(divide_up(m, 16)) * (k / 32);
    uint8_t* digit = static_cast<uint8_t*>(scratch);
    float* scale = reinterpret_cast<float*>(digit + blocks * block_bytes(d));
    return {digit, scale, scale + blocks * 16, reinterpret_cast<uint32_t*>(scale + blocks * 32)};
}
size_t digits_bytes(int k, int m, int d) { return size_t(divide_up(m, 16)) * (k / 32) * (block_bytes(d) + 128 + (d == 1 ? 0 : 64)); }

// The bits of the lanes for which `yes` holds
__device__ __forceinline__ uint32_t lanes(bool yes) { return __builtin_amdgcn_ballot_w32(yes); }

// Of a wave's 32 numbers: while the largest is more than 32 times as large as more than half of those that are not 0, it is set to 0 with what is
// close to it, and after that 16 times is enough: the group costs its time already. But no more than 4 may be at or above a 32nd of the
// largest: where the others are nearly nothing, that makes no outliers of many. Returns which ones, a bit each.
__device__ __forceinline__ uint32_t take_large(float& v, float& peak) {
    const int half = __builtin_popcount(lanes(v != 0.f)) / 2;
    uint32_t taken = 0;
    for (;;) {
        const uint32_t small = lanes(v != 0.f && fabsf(v) < peak * (taken ? 1.f / 16 : 1.f / 32));
        if (__builtin_popcount(small) <= half || __builtin_popcount(lanes(fabsf(v) >= peak * (1.f / 32))) > 4 || !(peak <= 3.4e38f)) return taken;
        const bool large = fabsf(v) >= peak * 0.125f;
        taken |= lanes(large);
        if (large) v = 0.f;
        peak = over_lanes(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
    }
}

// A wave a token and 32 columns. D = 2: x = X * scale, X a 24-bit integer and scale a power of two, the
// largest |X| at least 2^22; X = d0 * 4096 + d1, both within -2048 .. 2048.
template <int F, int D>
__global__ void __launch_bounds__(256) digits(const float* __restrict__ x, int k, int m, Digits out) {
    const int lane = threadIdx.x & 31, t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, place = t % 2 * 8 + t % 16 / 2;
    const size_t at = size_t(t / 16) * (k / 32) + j / 32;
    float v = j < k && t < m ? x[size_t(t) * k + j] : 0.f;
    float digit[D], scale, X;
    uint32_t taken = 0;
    if constexpr (D == 1) {
        scale = round_q8<F>(v, digit[0]);
        X = digit[0];
    } else {
        const bool finite = !lanes(!isfinite(v));
        float peak = over_lanes(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
        taken = take_large(v, peak);
        const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
        const int whole = min((1 << 23) - 1, int(rintf(scalbnf(v, e)))), low = ((whole + 2048) & 4095) - 2048;
        scale = finite ? scalbnf(1.f, -e) : NAN;
        digit[0] = float((whole - low) >> 12);
        digit[1] = float(low);
        X = float(whole);
    }
    if (j >= k) return;  // whole waves
    // Up to 29 bits: the float32 sum of the 32 may round, by less than the products' own scaling does.
    const float sum = over_lanes(X, [](float a, float b) { return a + b; });
    uint8_t* block = out.digit + at * block_bytes(D);
    const int row = ((lane >> 4) * 16 + t % 16) * 16;
    if constexpr (D == 1) {
        block[row + (lane & 15)] = uint8_t(int(digit[0]));
    } else {
        const int p = lane & 3, column = (lane & 12) + (p == 1 ? 2 : p == 2 ? 1 : p);
#pragma unroll
        for (int d = 0; d < D; ++d) reinterpret_cast<_Float16*>(block)[d * 512 + row + column] = _Float16(digit[d]);
    }
    if (lane == 0) {
        out.scale[at * 16 + place] = taken ? -scale : scale;
        out.total[at * 16 + place] = scale * sum;
        if (D > 1) out.taken[at * 16 + place] = taken;
    }
}

// ---- Tiles ----

constexpr int T_WAVES = 8, T_ROWS = T_WAVES * 16;

// 64 columns of a row as they come: two Q8_0 blocks, or two sub-blocks and their head.
struct Raw {
    uint32_t q[16];
    float d[2];
};
template <int F>
__device__ __forceinline__ void load(const uint8_t* row, int b, int nb, Raw& raw) {
    if (F == Q8_0) {
        const uint8_t* p = row + size_t(b) * 34;
        const uint8_t* p1 = b + 1 < nb ? p + 34 : p;
        raw.d[0] = __uint_as_float(*reinterpret_cast<const uint16_t*>(p));
        raw.d[1] = __uint_as_float(*reinterpret_cast<const uint16_t*>(p1));
        load16(p + 2, raw.q), load16(p + 18, raw.q + 4);
        load16(p1 + 2, raw.q + 8), load16(p1 + 18, raw.q + 12);
    } else {
        const uint8_t* p = row + size_t(b / 8) * 144;
        load16(p, raw.q + 8);
        load16(p + 16 + b % 8 * 16, raw.q), load16(p + 32 + b % 8 * 16, raw.q + 4);
    }
}
// The matrix instruction for D digits: 16 rows of W by 16 tokens by 16 columns, a lane's 8 outputs.
template <int D>
struct Matrix {
    using Codes = Half16;
    using Sum = Float8;
    static constexpr int WORDS = 2;  // of 16 bytes: a lane's activations
    // Bytes 0 and 2 of w, each 0 .. 255, less `bias`: as mantissa bits of 1024 + byte.
    static __device__ __forceinline__ Half2 halves(uint32_t w, float bias) {
        return __builtin_bit_cast(Half2, (w & 0x00ff00ffu) | 0x64006400u) - Half2(_Float16(1024.f + bias));
    }
    static __device__ __forceinline__ Codes codes(const uint32_t (&w)[4], bool sign) {
        Half2 part[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = sign ? w[i] ^ 0x80808080u : w[i];
            part[2 * i] = halves(v, sign ? 128.f : 0.f);
            part[2 * i + 1] = halves(v >> 8, sign ? 128.f : 0.f);
        }
        return __builtin_bit_cast(Codes, part);
    }
    static __device__ __forceinline__ Sum add(const uint4 (&a)[WORDS], Codes w, Sum c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half16, a), w, c);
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
    static __device__ __forceinline__ Codes codes(const uint32_t (&w)[4], bool) { return __builtin_bit_cast(Codes, w); }
    static __device__ __forceinline__ Sum add(const uint4 (&a)[WORDS], Codes w, Sum c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, __builtin_bit_cast(Int4, a), true, w, c, false);
    }
    static __device__ __forceinline__ Float8 value(const Sum (&c)[1]) { return __builtin_convertvector(c[0], Float8); }
};

// -> both blocks' codes, 16 columns each, and their scales.
template <int F, int D>
__device__ __forceinline__ void decode(Raw& raw, int b, typename Matrix<D>::Codes (&w)[2][2], float (&scale)[2], float (&minus)[2]) {
#pragma unroll
    for (int i = 0; i < (F == Q8_0 ? 16 : 12); ++i) loaded(raw.q[i]);
    if (F == Q8_0) loaded(raw.d[0]), loaded(raw.d[1]);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = F == Q8_0 ? raw.q[8 * s + 4 * h + i] : raw.q[4 * h + i] >> (4 * s) & 0x0f0f0f0fu;
            w[s][h] = Matrix<D>::codes(v, F == Q8_0);
        }
        if (F == Q8_0) {
            scale[s] = half_at(__float_as_uint(raw.d[s]));
            minus[s] = 0.f;
        } else {
            const uint32_t head[4] = {raw.q[8], raw.q[9], raw.q[10], raw.q[11]};
            q4k_scale(head, b % 8 + s, scale[s], minus[s]);
        }
    }
}

struct Eight {
    uint32_t w[8];
};
// Weight c of a row, in float32
template <int F>
__device__ __forceinline__ float weight_at(const uint8_t* row, int c) {
    if constexpr (F == Q8_0) {
        const uint8_t* block = row + size_t(c / 32) * 34;
        return half_at(*reinterpret_cast<const uint16_t*>(block)) * float(int8_t(block[2 + c % 32]));
    } else {
        const uint8_t* block = row + size_t(c / 256) * 144;
        uint32_t head[4];
        load16(block, head);
        float scale, minus;
        q4k_scale(head, c % 256 / 32, scale, minus);
        return fmaf(float(block[16 + c % 256 / 64 * 32 + c % 32] >> c % 64 / 32 * 4 & 15), scale, -minus);
    }
}
// Adds to a lane's sums the products of what was taken out of the blocks first .. last - 1. `steps`: bit i % 32 is set if there may be some in the
// `each` blocks from first + i * each on; each * G <= 16. For a tile's threads.
template <int F, int G>
__device__ __forceinline__ void add_large(const uint8_t* row, bool there, int nb, const Digits& in, const float* x, uint32_t steps, int first, int last, int each, int g0, int m,
                                          Float8 (&sum)[G]) {
    __shared__ uint32_t of[T_WAVES];
    const int lane = threadIdx.x & 31, odd = lane >> 4, groups = divide_up(m, 16);
    const auto join = [](uint32_t v) {
        v |= across<1>(v), v |= across<2>(v), v |= across<4>(v), v |= across<8>(v);
        return v | across<16>(v);
    };
    steps = join(steps);
    if (lane == 0) of[threadIdx.x >> 5] = steps;
    __syncthreads();
#pragma unroll
    for (uint32_t w : of) steps |= w;
    if (!steps) return;
    // The masks of one half of 16 tokens
    const auto masks = [&](int g, int b, int half, Eight& bits) {
        bits = {};
        if (g < groups) bits = *reinterpret_cast<const Eight*>(in.taken + (size_t(g) * nb + b) * 16 + half * 8);
    };
#pragma nounroll
    for (int b0 = first; b0 < last; b0 += each) {
        if (!(steps >> (b0 - first) / each % 32 & 1)) continue;
        // Which blocks have any: the lanes look at them all at once, for each is waited for.
        const int look = lane / (2 * G);
        uint32_t some = 0;
        if (look < min(each, last - b0)) {
            Eight bits;
            masks(g0 + lane / 2 % G, b0 + look, lane % 2, bits);
#pragma unroll
            for (uint32_t v : bits.w) some |= v;
            some = some ? 1u << look : 0;
        }
        for (some = uniform(join(some)); some; some &= some - 1) {
            const int b = b0 + __builtin_ctz(some);
            Eight bits[G];
            uint32_t left = 0;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                masks(g0 + g, b, odd, bits[g]);
#pragma unroll
                for (uint32_t v : bits[g].w) left |= v;
            }
            for (left = uniform(join(left)); left; left &= left - 1) {
                const int c = __builtin_ctz(left);
                const float w = there ? weight_at<F>(row, b * 32 + c) : 0.f;
#pragma unroll
                for (int g = 0; g < G; ++g)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (bits[g].w[e] >> c & 1) sum[g][e] = fmaf(w, x[((size_t(g0 + g) * 16 + 2 * e + odd) * nb + b) * 32 + c], sum[g][e]);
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
// row l, and the outputs of that row for the even and the odd tokens. The activations go through shared
// memory, `CHUNK` blocks of 32 columns at a time. While 64 columns are multiplied, the next are on their way. `values`:
// what x was made of.
template <int F, int D, int G>
__global__ void __launch_bounds__(T_WAVES * 32) tile(const uint8_t* __restrict__ W, int n, int k, Digits x, const float* __restrict__ values, int m, int splits,
                                                     float* __restrict__ y, size_t ldy) {
    using M = Matrix<D>;
    constexpr int BLOCK = block_bytes(D) / 16, CHUNK = D == 1 ? (G == 4 ? 16 : 32) : 16 / G, WORDS = G * CHUNK * BLOCK;
    __shared__ __align__(16) uint4 digit[WORDS];
    __shared__ __align__(16) float4 scales[G * CHUNK * 4], totals[F == Q4_K ? G * CHUNK * 4 : 1];
    const int nb = k / 32, tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5);
    const int steps = divide_up(nb, 32), first = steps * int(blockIdx.z) / splits * 32;
    const int last = min(nb, steps * int(blockIdx.z + 1) / splits * 32);
    const int row = int(blockIdx.x) * T_ROWS + wave * 16 + (lane & 15), g0 = int(blockIdx.y) * G, groups = divide_up(m, 16);
    const uint8_t* bytes = W + size_t(row < n ? row : 0) * (F == Q8_0 ? size_t(nb) * 34 : size_t(nb / 8) * 144);

    Float8 sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) sum[g] = Float8(0.f);
    Raw raw;
    load<F>(bytes, first, nb, raw);
    uint32_t large = 0;  // the steps where this thread saw that activations were taken out
    for (int c0 = first; c0 < last; c0 += CHUNK) {
        __syncthreads();
        {
            uint4 v[WORDS / (T_WAVES * 32)];
#pragma unroll
            for (int i = 0; i < WORDS / (T_WAVES * 32); ++i) {
                const int to = i * T_WAVES * 32 + tid, each = WORDS / G, g = g0 + to / each, at = to % each;
                const bool there = g < groups && c0 + at / BLOCK < last;
                const uint4* from = reinterpret_cast<const uint4*>(x.digit) + (size_t(there ? g : 0) * nb + (there ? c0 : 0)) * BLOCK;
                v[i] = from[there ? at : 0];
            }
#pragma unroll
            for (int i = 0; i < WORDS / (T_WAVES * 32); ++i) {
                loaded(v[i].x), loaded(v[i].y), loaded(v[i].z), loaded(v[i].w);
                digit[i * T_WAVES * 32 + tid] = v[i];
            }
            for (int to = tid; to < G * CHUNK * 4; to += T_WAVES * 32) {
                const int g = g0 + to / (CHUNK * 4), at = to % (CHUNK * 4);
                if (g >= groups || c0 + at / 4 >= last) continue;
                const size_t from = (size_t(g) * nb + c0) * 4 + at;
                if constexpr (D == 1) {
                    scales[to] = reinterpret_cast<const float4*>(x.scale)[from];
                } else {
                    bool seen = false;
                    scales[to] = unsign(reinterpret_cast<const float4*>(x.scale)[from], seen);
                    if (seen) large |= 1u << (c0 - first) / CHUNK % 32;
                }
                if (F == Q4_K) totals[to] = reinterpret_cast<const float4*>(x.total)[from];
            }
        }
        __syncthreads();
        for (int b = c0; b < min(c0 + CHUNK, last); b += 2) {
            typename M::Codes w[2][2];
            float scale[2], minus[2];
            decode<F, D>(raw, b, w, scale, minus);
            if (b + 2 < last) load<F>(bytes, b + 2, nb, raw);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (b + s >= last) break;
                const int at = b - c0 + s;
                typename M::Sum c[G][D];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint4 a[G][D][M::WORDS];
#pragma unroll
                    for (int g = 0; g < G; ++g)
#pragma unroll
                        for (int d = 0; d < D; ++d)
#pragma unroll
                            for (int i = 0; i < M::WORDS; ++i)
                                a[g][d][i] = digit[(g * CHUNK + at) * BLOCK + ((d * 2 + h) * 16 + (lane & 15)) * M::WORDS + i];
#pragma unroll
                    for (int g = 0; g < G; ++g)
#pragma unroll
                        for (int d = 0; d < D; ++d)
#pragma unroll
                            for (uint4& v : a[g][d]) loaded(v.x), loaded(v.y), loaded(v.z), loaded(v.w);
#pragma unroll
                    for (int g = 0; g < G; ++g)
#pragma unroll
                        for (int d = 0; d < D; ++d) c[g][d] = M::add(a[g][d], w[s][h], h ? c[g][d] : typename M::Sum(0));
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const int mine = ((g * CHUNK + at) * 2 + (lane >> 4)) * 2;
                    const float4 e[2] = {scales[mine], scales[mine + 1]};
                    sum[g] = __builtin_elementwise_fma(M::value(c[g]), __builtin_bit_cast(Float8, e) * scale[s], sum[g]);
                    if (F == Q4_K) {
                        const float4 total[2] = {totals[mine], totals[mine + 1]};
                        sum[g] = __builtin_elementwise_fma(__builtin_bit_cast(Float8, total), Float8(-minus[s]), sum[g]);
                    }
                }
            }
        }
    }
    if constexpr (D > 1) add_large<F, G>(bytes, row < n, nb, x, values, large, first, last, CHUNK, g0, m, sum);
    if (row >= n) return;
    float* out = y + (splits > 1 ? size_t(blockIdx.z) * m * n : 0);
    const size_t ld = splits > 1 ? size_t(n) : ldy;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = (g0 + g) * 16 + 2 * e + (lane >> 4);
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

constexpr int TILE_MIN = 2;  // tokens from which tiles are faster
// The columns are split until there are this many tiles. More than fill the GPU do harm: the many waves then
// push each other's lines of W out of the caches before all of a line is used.
int tiles_wanted(int digits) { return digits == 1 ? 32 : 160; }

int tile_groups(int m) { return m <= 16 ? 1 : m <= 32 ? 2 : 4; }
int tile_splits(int n, int k, int m, int digits) {
    const int tiles = divide_up(n, T_ROWS) * divide_up(m, 16 * tile_groups(m)), want = divide_up(tiles_wanted(digits), tiles);
    const int most = divide_up(k, 1024);
    int splits = want < most ? want : most;
    while (most % splits) ++splits;  // equal shares
    return splits;
}

template <int F, int D>
void run_tiles(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t s) {
    const Digits in = carve(scratch, k, m, D);
    const int groups = tile_groups(m), splits = tile_splits(n, k, m, D);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + digits_bytes(k, m, D));
    digits<F, D><<<dim3(divide_up(k, 256), divide_up(m, 16) * 16), 256, 0, s>>>(x, k, m, in);
    const auto launch = [&](auto kernel) {
        kernel<<<dim3(divide_up(n, T_ROWS), divide_up(m, 16 * groups), splits), T_WAVES * 32, 0, s>>>(
            W, n, k, in, x, m, splits, splits > 1 ? part : y, ldy);
    };
    if (groups == 1) launch(tile<F, D, 1>);
    else if (groups == 2) launch(tile<F, D, 2>);
    else launch(tile<F, D, 4>);
    if (splits > 1) add_splits<<<dim3(divide_up(n, 256), m), 256, 0, s>>>(part, splits, n, m, y, ldy);
}

template <int F>
void run(bool q8, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t s) {
    if (m >= TILE_MIN) return q8 ? run_tiles<F, 1>(W, n, k, x, m, y, ldy, scratch, s) : run_tiles<F, 2>(W, n, k, x, m, y, ldy, scratch, s);
    if (q8) {
        rounded_f32<F><<<dim3(divide_up(k, 256), m), 256, 0, s>>>(x, k, static_cast<float*>(scratch));
        x = static_cast<const float*>(scratch);
    }
    rows_f32<F><<<dim3(divide_up(n, F_WAVES * F_ROWS), m), F_THREADS, 0, s>>>(W, n, k, x, y, ldy);
}

int guarded(bool q8, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t s) {
    try {
        if (type != Q8_0 && type != Q4_K) throw std::runtime_error("type 8 (Q8_0) or 12 (Q4_K)");
        if (n < 1 || m < 1 || k < 1 || k % (type == Q8_0 ? 32 : 256)) throw std::runtime_error("k is not a whole number of blocks");
        if (reinterpret_cast<uintptr_t>(W) & 1) throw std::runtime_error("W must be at an even address");
        if (reinterpret_cast<uintptr_t>(scratch) & 15) throw std::runtime_error("scratch must be aligned to 16 bytes");
        (type == Q8_0 ? run<Q8_0> : run<Q4_K>)(q8, W, n, k, x, m, y, ldy, scratch, s);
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
const char* quantized_matmul_rocm_error() { return g_err.c_str(); }

size_t quantized_matmul_rocm_scratch_bytes(int, int n, int k, int m, bool q8) {
    if (m < TILE_MIN) return q8 ? size_t(m) * k * 4 : 16;
    const int d = q8 ? 1 : 2, splits = tile_splits(n, k, m, d);
    return digits_bytes(k, m, d) + (splits > 1 ? size_t(splits) * m * n * 4 : 0);
}

int quantized_matmul_rocm_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                              void* scratch, hipStream_t stream) {
    return guarded(false, type, W, n, k, x, m, y, ldy, scratch, stream);
}
int quantized_matmul_rocm_mul_q8(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy,
                                 void* scratch, hipStream_t stream) {
    return guarded(true, type, W, n, k, x, m, y, ldy, scratch, stream);
}
}
