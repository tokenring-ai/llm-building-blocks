// See integer_matmul_rocm.h, and strips.h for how the weights lie.
//
// - mul for a few tokens: `rows`, float32 multiply-adds. A wave takes a strip of 16 rows.
// - Everything else: `tile`, on the matrix instructions (WMMA), a strip a wave. Codes go from memory straight into the operand
//   of the instruction; the block has the activations of up to 64 tokens in its shared memory (LDS).
//     mul: float16 x float16 -> float32. A weight is the integer code - zero point, which float16 holds; an activation is the
//          sum of two float16 numbers, high + low / 2^11, times a power of two for each token and 64 columns. Activations so
//          large that the others of the 64 would lose digits beside them are left out (it shows where they meet only zeros), and
//          their products are added in float32.
//     mul_q8*, mul_a8: int8 x int8 -> int32.
//     mul_f16: float16 x float16 -> float32, the scale already in the weight.
//   The instruction rounds its float32 sums, up to 16 times. So they begin anew after 64 columns at most.
#include "integer_matmul_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace integer_matmul {
namespace {

constexpr int SEG = 64;  // columns that the tiles take at a time: four steps
constexpr int THREADS = 256, WAVES = THREADS / 32;

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Int4 = int __attribute__((ext_vector_type(4)));
using Int8 = int __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- Waves ----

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

// Over the lanes 0 .. 15 and 16 .. 31 apart
template <class T, class F>
__device__ __forceinline__ T over_half(T x, F op) {
    x = op(x, across<1>(x)), x = op(x, across<2>(x)), x = op(x, across<4>(x));
    return op(x, across<8>(x));
}
template <class T, class F>
__device__ __forceinline__ T over_lanes(T x, F op) {
    x = over_half(x, op);
    return op(x, across<16>(x));
}
struct Add {
    template <class T>
    __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};
struct Larger {
    __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving loads behind this point, and from fusing the operation that made x with the next.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

// Waits for the block's other waves and for what they wrote to the LDS. __syncthreads() would also throw away the first-level
// cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ---- Strips ----

// One matrix, as the kernels take it
struct Matrix {
    const uint8_t *codes, *scales, *offsets;
    const int *column, *sums;  // the order of the columns, or null; the sums of the rows' codes
    int n, k, strips, groups, group;
    int shift;  // group = 1 << shift; -1 if it is no power of two
    int zero_bits, add;
    Number number;
    Offset offset;
    bool is_signed;
    __device__ __forceinline__ int of_column(int c) const { return groups == 1 ? 0 : shift >= 0 ? c >> shift : c / group; }
};

__device__ __forceinline__ float number(const uint8_t* p, Number type, size_t i) {
    if (type == F16) return float(reinterpret_cast<const _Float16*>(p)[i]);
    if (type == BF16) return __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(p)[i]) << 16);
    return reinterpret_cast<const float*>(p)[i];
}

// How `bias` is given for BIASES: as stored, with a `zero` of 0; with the middle of the codes as `zero`; or with the code nearest to a weight of 0, so
// that both terms are 0 where the weight is, and a huge activation leaves nothing behind there.
enum Around { STORED, MIDDLE, NEAREST };

// A weight is scale * (code - zero) + bias.
struct Group {
    float scale, bias;
    int zero;

    // Of a lane's row (lane % 16) of a strip and column c
    template <Around A>
    __device__ __forceinline__ void load(const Matrix& w, int strip, int c) {
        const size_t group = size_t(strip) * w.groups + w.of_column(c);
        const int row = threadIdx.x & 15;
        scale = number(w.scales, w.number, group * 16 + row);
        bias = 0.f, zero = w.add;
        if (w.offset == BIASES) {
            bias = number(w.offsets, w.number, group * 16 + row);
            if (A == STORED) zero = 0;
            if (A == NEAREST) zero = int(fmaxf(0.f, fminf(float(2 * w.add - 1), rintf(-bias / scale))));
            if (A != STORED) bias = fmaf(scale, float(zero), bias);
        } else if (w.offset == ZEROS) {
            const uint8_t* z = w.offsets + group * (2 * w.zero_bits);
            if (w.zero_bits == 8) {
                zero += z[row];
            } else {
                const int bit = row * w.zero_bits;
                const uint32_t two = z[bit >> 3] | uint32_t(z[(bit >> 3) + 1]) << 8;
                zero += two >> (bit & 7) & ((1u << w.zero_bits) - 1);
            }
        } else if (w.offset == NONE) {
            zero = 128;  // the kernels make signed codes unsigned
        }
    }
};

// A lane's row (lane % 16) of a step
template <int BITS>
struct Codes {
    static constexpr int WORDS = BITS == 8 ? 4 : BITS == 6 ? 3 : BITS >= 4 ? 2 : 1;
    static constexpr bool MASK = BITS == 3 || BITS == 5;
    uint32_t w[WORDS], top[MASK ? 4 : 1];

    __device__ __forceinline__ void load(const Matrix& m, int strip, int step) {
        const uint8_t* p = m.codes + (size_t(strip) * (m.k / STEP) + step) * (32 * BITS);
        const int row = threadIdx.x & 15;
#pragma unroll
        for (int i = 0; i < WORDS; ++i) w[i] = reinterpret_cast<const uint32_t*>(p + 64 * i)[row];
        if (MASK)
#pragma unroll
            for (int i = 0; i < 4; ++i) top[i] = (p + 64 * WORDS)[8 * i + row / 2];
    }
    __device__ __forceinline__ void arrived() {
#pragma unroll
        for (uint32_t& v : w) loaded(v);
        if (MASK)
#pragma unroll
            for (uint32_t& v : top) loaded(v);
    }
    // The codes of columns 4 q .. 4 q + 3 as bytes
    __device__ __forceinline__ uint32_t quad(int q) const {
        if (BITS == 8) return w[q % WORDS];
        uint32_t v;
        if (BITS >= 4) v = w[q / 2 % WORDS] >> (q % 2 * 4) & 0x0f0f0f0fu;
        else v = w[0] >> (2 * q) & 0x03030303u;
        if (BITS == 6) v |= (w[WORDS - 1] >> (2 * q) & 0x03030303u) << 4;
        if (MASK) {
            const uint32_t four = top[q % (MASK ? 4 : 1)] >> ((threadIdx.x & 1) * 4);  // a bit for each column
            v |= ((four & 15u) * 0x204081u & 0x01010101u) << (BITS - 1);
        }
        return v;
    }
};

// ---- mul for a few tokens ----

// Grid (blocks of strips, m / M). `share` waves (1, 2, 4 or 8) take a part of the columns each of the same strip. Of every 32
// columns, lanes r and r + 16 have the first and the second 16 of row r. x is in the order of the strips' columns.
template <int BITS, int M>
__global__ void __launch_bounds__(THREADS) rows(Matrix w, const float* __restrict__ x, int m, int share, float* __restrict__ y) {
    constexpr int AHEAD = 4;  // times 32 columns are on their way together
    __shared__ float parts[WAVES][M][16];
    const int lane = threadIdx.x & 31, row = lane & 15, odd = lane >> 4, wave = uniform(threadIdx.x >> 5), part = wave % share;
    const int strip = blockIdx.x * (WAVES / share) + wave / share, token0 = blockIdx.y * M, all = w.k / 32;
    const int first = int(size_t(all) * part / share), last = int(size_t(all) * (part + 1) / share);
    const uint32_t flip = w.is_signed ? 0x80808080u : 0u;
    float sum[M] = {};
    if (strip < w.strips) {
        for (int s0 = first; s0 < last; s0 += AHEAD) {
            Codes<BITS> codes[AHEAD];
            Group group[AHEAD];
            float4 v[AHEAD][M][4];
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) {
                const int s = min(s0 + i, last - 1);
                codes[i].load(w, strip, 2 * s + odd);
                group[i].load<NEAREST>(w, strip, 32 * s);
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    const float4* from = reinterpret_cast<const float4*>(x + size_t(min(token0 + t, m - 1)) * w.k + 32 * s + 16 * odd);
#pragma unroll
                    for (int q = 0; q < 4; ++q) v[i][t][q] = from[q];
                }
            }
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) {
                if (s0 + i >= last) break;
                codes[i].arrived();
                loaded(group[i].scale);
                const float zero = float(group[i].zero);
                float dot[M] = {}, all_x[M] = {};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t four = codes[i].quad(q) ^ flip;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float d = float(four >> 8 * j & 255u) - zero;
#pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const float a = (&v[i][t][q].x)[j];
                            dot[t] = fmaf(d, a, dot[t]);
                            if (w.offset == BIASES) all_x[t] += a;
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    sum[t] = fmaf(group[i].scale, dot[t], sum[t]);
                    if (w.offset == BIASES) sum[t] = fmaf(group[i].bias, all_x[t], sum[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        sum[t] += across<16>(sum[t]);
        if (!odd) parts[wave][t][row] = sum[t];
    }
    if (share > 1) barrier();
    if (part || odd || strip * ROWS + row >= w.n) return;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float s = sum[t];
#pragma unroll
        for (int p = 1; p < WAVES; ++p)
            if (p < share) s += parts[wave + p][t][row];
        if (token0 + t < m) y[size_t(token0 + t) * w.n + strip * ROWS + row] = s;
    }
}

// x in the order of the strips' columns. Grid (k / 256, m)
__global__ void __launch_bounds__(THREADS) gather(const float* __restrict__ x, const int* __restrict__ column, int k, float* __restrict__ out) {
    const int j = blockIdx.x * THREADS + threadIdx.x;
    if (j < k) out[size_t(blockIdx.y) * k + j] = x[size_t(blockIdx.y) * k + column[j]];
}

// ---- Activations for the tiles ----

// How the numbers of an operation are multiplied. For Q8* and A8 they are bytes, else float16.
enum Mode { PAIR, Q8X1, Q8X1_OFFSET, Q8X2, Q8X2_OWN, HALF, A8 };
__host__ __device__ constexpr bool bytes(Mode o) { return o != PAIR && o != HALF; }
__host__ __device__ constexpr bool digits(Mode o) { return bytes(o) && o != A8; }
__host__ __device__ constexpr int parts_of(Mode o) { return o == PAIR || o == Q8X2 || o == Q8X2_OWN ? 2 : 1; }
__host__ __device__ constexpr int part_bytes(Mode o) { return parts_of(o) * SEG * (bytes(o) ? 1 : 2); }  // of a token and segment
// Lines of a number for each of 16 tokens, for a segment. PAIR: the power of two of the activations, their sums over the
// first and the second 32 columns, and which ones were left out, a bit each in two words: see `column_of`. Digits: for both
// 32 columns s1, sum of q1, sum of the second digits, s2.
__host__ __device__ constexpr int lines_each(Mode o) { return o == Q8X1 ? 2 : o == Q8X2_OWN ? 4 : 3; }  // of 32 columns
__host__ __device__ constexpr int lines_of(Mode o) { return o == PAIR ? 5 : digits(o) ? 2 * lines_each(o) : 0; }

// By 16 tokens and segment: the numbers [part][token][column], and the lines, in which the even tokens come first
struct Input {
    uint8_t* part;
    float* line;
    float* token;  // HALF, A8: two numbers of each
};
__host__ __device__ constexpr size_t group_bytes(Mode o) { return 16 * size_t(part_bytes(o)); }
size_t input_groups(int k, int m) { return size_t(divide_up(m, 16)) * divide_up(k, SEG); }
size_t input_bytes(Mode o, int k, int m) { return input_groups(k, m) * (group_bytes(o) + lines_of(o) * 64) + (size_t(m) * 8 + 15) / 16 * 16; }
Input carve(void* scratch, Mode o, int k, int m) {
    uint8_t* p = static_cast<uint8_t*>(scratch);
    float* line = reinterpret_cast<float*>(p + input_groups(k, m) * group_bytes(o));
    return {p, line, line + input_groups(k, m) * lines_of(o) * 16};
}

// Column c (from 0) of k in the strips' order, zero past the end
__device__ __forceinline__ float activation(const float* x, const int* column, int k, int c) { return c < k ? x[column ? column[c] : c] : 0.f; }

// The column of a lane's number i, or of bit `lane` of word i
__device__ __forceinline__ int column_of(int lane, int i) { return lane / 2 * 4 + lane % 2 + 2 * i; }

// The bits of the lanes for which `yes` holds
__device__ __forceinline__ uint32_t lanes(bool yes) { return __builtin_amdgcn_ballot_w32(yes); }

// Of a wave's 64 numbers: while more than half of those that are not 0 are smaller than 2^-20 of the largest, it is set to 0 with what is close to
// it. (Two float16 hold all digits of a number down to 2^-27 of the largest.) But no more than 8 may be at or above a 32nd of the largest: where the
// others are nearly nothing, that makes no outliers of many. `taken`: which ones.
__device__ __forceinline__ void take_large(float (&v)[2], float& peak, uint32_t (&taken)[2]) {
    const auto count = [](bool a, bool b) { return __builtin_popcount(lanes(a)) + __builtin_popcount(lanes(b)); };
    for (;;) {
        const float limit = peak * 0x1p-20f;
        const auto small = [&](float a) { return a != 0.f && fabsf(a) < limit; };
        const int less = count(small(v[0]), small(v[1]));
        if (!less || 2 * less <= count(v[0] != 0.f, v[1] != 0.f) || !(peak <= 3.4e38f)) return;
        if (count(fabsf(v[0]) >= peak * (1.f / 32), fabsf(v[1]) >= peak * (1.f / 32)) > 8) return;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const bool large = fabsf(v[i]) >= peak * 0.125f;
            taken[i] |= lanes(large);
            if (large) v[i] = 0.f;
        }
        peak = over_lanes(fmaxf(fabsf(v[0]), fabsf(v[1])), Larger());
    }
}

// Grid (segments / 8, m). A wave takes a segment of a token, a lane two columns that lie side by side in the operand: codes
// are decoded in the order 0 2 1 3 of each four columns.
template <Mode O>
__global__ void __launch_bounds__(THREADS) prepare_float16(const float* __restrict__ x, const int* __restrict__ column, int k, Input out) {
    const int lane = threadIdx.x & 31, seg = int(blockIdx.x) * WAVES + uniform(threadIdx.x >> 5), t = blockIdx.y, token = t % 16;
    const int segments = divide_up(k, SEG), c = seg * SEG + column_of(lane, 0);
    if (seg >= segments) return;
    x += size_t(t) * k;
    float v[2] = {activation(x, column, k, c), activation(x, column, k, c + 2)};
    const size_t group = size_t(t / 16) * segments + seg;
    int up;
    if (O == PAIR) {
        float peak = over_lanes(fmaxf(fabsf(v[0]), fabsf(v[1])), Larger());
        uint32_t taken[2] = {};
        take_large(v, peak, taken);
        up = min(14 + 127 - int(__float_as_uint(peak) >> 23), 127);  // the largest into [2^14, 2^15), unless it is tiny
        const float sum = over_half(v[0] + v[1], Add());
        float* line = out.line + group * (lines_of(O) * 16) + token % 2 * 8 + token / 2;
        if (lane == 0) line[0] = __int_as_float(up), line[48] = __uint_as_float(taken[0]), line[64] = __uint_as_float(taken[1]);
        if (lane % 16 == 0) line[16 * (1 + lane / 16)] = sum;
    } else {
        up = __float_as_int(out.token[2 * t + 1]);
    }
    Half2 high, low;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float a = __builtin_ldexpf(v[i], up);
        high[i] = _Float16(a), low[i] = _Float16((a - float(high[i])) * 2048.f);
    }
    Half2* to = reinterpret_cast<Half2*>(out.part + group * group_bytes(O) + size_t(token) * SEG * 2);
    to[lane] = high;
    if (O == PAIR) to[lane + 16 * SEG / 2] = low;
}

// The digits. Grid (k / 256, m). A wave takes 32 columns of a token.
template <Mode O>
__global__ void __launch_bounds__(THREADS) prepare_digits(const float* __restrict__ x, const int* __restrict__ column, int k, Input out) {
    const int lane = threadIdx.x & 31, half = int(blockIdx.x) * WAVES + uniform(threadIdx.x >> 5), t = blockIdx.y, token = t % 16;
    const int segments = divide_up(k, SEG);
    if (half >= 2 * segments) return;
    const float v = activation(x + size_t(t) * k, column, k, half * 32 + lane);
    const auto digit = [](float v, float& inverse, float& scale) {
        const float peak = over_lanes(fabsf(v), Larger());
        inverse = peak > 0.f ? 127.f / peak : 0.f, scale = peak / 127.f;
        return fminf(fmaxf(rintf(v * inverse), -127.f), 127.f);
    };
    float inverse, s1, s2 = 0.f, q2 = 0.f;
    const float q1 = digit(v, inverse, s1);
    if (O != Q8X1) {
        const float rest = fmaf(-q1, s1, v);
        float unused;
        q2 = O == Q8X2_OWN ? digit(rest, unused, s2) : fminf(fmaxf(rintf(rest * (256.f * inverse)), -128.f), 127.f);
    }
    const size_t group = size_t(t / 16) * segments + half / 2;
    int8_t* to = reinterpret_cast<int8_t*>(out.part + group * group_bytes(O) + size_t(token) * SEG + half % 2 * 32 + lane);
    to[0] = int8_t(q1);
    if (parts_of(O) == 2) to[16 * SEG] = int8_t(q2);
    // The sums are integers and exact.
    const float sum1 = over_lanes(q1, Add()), sum2 = over_lanes(q2, Add());
    if (lane) return;
    float* line = out.line + (group * 2 + half % 2) * (lines_each(O) * 16) + token % 2 * 8 + token / 2;
    line[0] = s1, line[16] = sum1;
    if (O != Q8X1) line[32] = sum2;
    if (O == Q8X2_OWN) line[48] = s2;
}

// Of each token, HALF: 2^p and -p (as an integer); A8: s and z. Grid m
template <Mode O>
__global__ void __launch_bounds__(THREADS) token_scales(const float* __restrict__ x, int k, Activations8 a, float* __restrict__ out) {
    __shared__ float ends[2][WAVES];
    const int t = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    float low = 0.f, high = 0.f;
    for (int j = threadIdx.x; j < k; j += THREADS) {
        const float v = x[size_t(t) * k + j];
        low = fminf(low, v), high = fmaxf(high, v);
    }
    low = -over_lanes(-low, Larger()), high = over_lanes(high, Larger());
    if (lane == 0) ends[0][wave] = low, ends[1][wave] = high;
    barrier();
    if (threadIdx.x) return;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) low = fminf(low, ends[0][i]), high = fmaxf(high, ends[1][i]);
    if (O == HALF) {
        const float peak = fmaxf(-low, high);
        const int up = peak > 0.f ? 13 + 127 - int(__float_as_uint(peak) >> 23) : 0;
        out[2 * t] = __builtin_ldexpf(1.f, -up), out[2 * t + 1] = __int_as_float(up);
        return;
    }
    float s = a.scale, z = a.act == STATIC_ASYMMETRIC ? float(a.zero) : 0.f;
    if (a.act < STATIC) {
        s = a.act == DYNAMIC ? fmaxf(-low, high) / 127.5f : (high - low) / 255.f;
        if (s == 0.f) s = 0x1p-23f;
        if (a.act == DYNAMIC_ASYMMETRIC) z = rintf(fminf(fmaxf(-128.f - low / s, -128.f), 127.f));
    }
    out[2 * t] = s, out[2 * t + 1] = z;
}

// Grid (k / 256, m)
__global__ void __launch_bounds__(THREADS) prepare_a8(const float* __restrict__ x, int k, Input out) {
    const int j = blockIdx.x * THREADS + threadIdx.x, t = blockIdx.y, segments = divide_up(k, SEG);
    if (j >= segments * SEG) return;
    const float s = out.token[2 * t], z = out.token[2 * t + 1];
    float q = 0.f;
    if (j < k) {
        float quotient = x[size_t(t) * k + j] / s;
        loaded(quotient);
        q = rintf(fminf(fmaxf(quotient + z, -128.f), 127.f));
    }
    reinterpret_cast<int8_t*>(out.part)[(size_t(t / 16) * segments + j / SEG) * group_bytes(A8) + t % 16 * SEG + j % SEG] = int8_t(q);
}

// ---- Tiles ----

constexpr int TILE_ROWS = WAVES * ROWS;

struct Eight {
    uint32_t w[8];
};
struct Four {
    uint32_t w[4];
};

// The operand of a lane's row for 16 columns: float16 numbers in the order 0 2 1 3 of each four columns, or bytes.
// `r` is what is left to add to each byte.
template <Mode O, int BITS>
__device__ __forceinline__ auto operand(const Codes<BITS>& codes, const Group& g, bool is_signed) {
    if constexpr (bytes(O)) {
        Four out;
        const uint32_t zeros = uint32_t(g.zero) * 0x01010101u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t v = codes.quad(q);
            // of 8 bits: code - 128, of fewer: code - zero. No byte borrows from the next.
            out.w[q] = BITS == 8 ? (is_signed ? v : v ^ 0x80808080u) : ((v | 0x80808080u) - zeros) ^ 0x80808080u;
        }
        return out;
    } else {
        Eight out;
        const uint32_t flip = is_signed ? 0x80808080u : 0u;
        const Half2 less = Half2(_Float16(float(1024 + g.zero)));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t v = codes.quad(q) ^ (BITS == 8 ? flip : 0u);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t two = v >> 8 * i & 0x00ff00ffu;
                Half2 w;
                if (O == PAIR) {
                    w = __builtin_bit_cast(Half2, two | 0x64006400u) - less;  // 1024 + code is a float16 with these bits
                } else {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float code = float(two >> 16 * j & 255u);
                        float a = g.zero == 0 ? fmaf(g.scale, code, g.bias) : g.scale * (code - float(g.zero));
                        loaded(a);  // rounded to float32 first
                        w[j] = _Float16(a);
                    }
                }
                out.w[2 * q + i] = __builtin_bit_cast(uint32_t, w);
            }
        }
        return out;
    }
}

// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 accumulate(const Eight& a, const Eight& b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, b), c);
}
__device__ __forceinline__ Int8 accumulate(const Four& a, const Four& b, Int8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, __builtin_bit_cast(Int4, a), true, __builtin_bit_cast(Int4, b), c, false);
}

template <bool FIRST, class A, class B>
using If = typename std::conditional<FIRST, A, B>::type;

// Weight c (in the strips' order) of a lane's row (lane % 16) of a strip, in float32
template <int BITS>
__device__ __forceinline__ float weight_at(const Matrix& w, int strip, int c) {
    Codes<BITS> codes;
    Group g;
    codes.load(w, strip, c / STEP);
    g.template load<STORED>(w, strip, c);
    const uint32_t code = (codes.quad(c % STEP / 4) ^ (w.is_signed ? 0x80808080u : 0u)) >> c % 4 * 8 & 255u;
    return fmaf(g.scale, float(int(code) - g.zero), g.bias);
}

// PAIR: adds to a lane's sums the products of what was left out of the segments first .. last - 1. `steps`: bit i % 32 is set if there may be some
// in segment first + i. x: the activations as they came. For a tile's threads.
template <int BITS, int G>
__device__ __forceinline__ void add_large(const Matrix& w, int strip, const Input& in, const float* x, int m, uint32_t steps, int first, int last,
                                          int g0, Float8 (&sum)[G]) {
    __shared__ uint32_t of[WAVES];
    const int lane = threadIdx.x & 31, odd = lane >> 4, segments = divide_up(w.k, SEG), groups = divide_up(m, 16);
    const auto join = [](uint32_t v) { return over_lanes(v, [](uint32_t a, uint32_t b) { return a | b; }); };
    steps = join(steps);
    if (lane == 0) of[threadIdx.x >> 5] = steps;
    barrier();
#pragma unroll
    for (const uint32_t v : of) steps |= v;
    if (!steps) return;
#pragma nounroll
    for (int s = first; s < last; ++s) {
        if (!(steps >> (s - first) % 32 & 1)) continue;
        Eight bits[G][2];
        uint32_t left[2] = {};
#pragma unroll
        for (int i = 0; i < 2 * G; ++i) {
            struct Aligned {
                uint4 v[2];
            };
            const int g = g0 + i / 2;
            const size_t at = (size_t(min(g, groups - 1)) * segments + s) * lines_of(PAIR) + 3 + i % 2;
            bits[i / 2][i % 2] = __builtin_bit_cast(Eight, *reinterpret_cast<const Aligned*>(in.line + at * 16 + odd * 8));
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                uint32_t& v = bits[i / 2][i % 2].w[e];
                if (g * 16 + 2 * e + odd >= m) v = 0;  // nobody wrote these
                left[i % 2] |= v;
            }
        }
#pragma nounroll
        for (int i = 0; i < 2; ++i)
            for (uint32_t all = uniform(join(left[i])); all; all &= all - 1) {
                const int bit = __builtin_ctz(all), c = s * SEG + column_of(bit, i), from = w.column ? w.column[c] : c;
                const float v = weight_at<BITS>(w, strip, c);
#pragma unroll
                for (int g = 0; g < G; ++g)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (bits[g][i].w[e] >> bit & 1) sum[g][e] = fmaf(v, x[(size_t(g0 + g) * 16 + 2 * e + odd) * w.k + from], sum[g][e]);
            }
    }
}

// 128 rows by 16 G tokens and the columns of split blockIdx.x. A wave takes a strip; lanes r and r + 16 bring its row r, of two
// steps the first and the second, which they exchange, and hold the outputs of that row for the even and the odd tokens. While a
// segment is multiplied, the next is on its way into registers. `values`: what x was made of.
template <Mode O, int BITS, int G>
__global__ void __launch_bounds__(THREADS) tile(Matrix w, Input x, const float* __restrict__ values, int m, int splits, float* __restrict__ y) {
    constexpr int XP = parts_of(O), TOKENS = 16 * G, WIDE = bytes(O) ? SEG : 2 * SEG, LINES = lines_of(O);
    constexpr int STAGED = G * int(group_bytes(O)) / 16, EACH = divide_up(STAGED, THREADS);  // in 16 bytes
    constexpr int FACTS = G * LINES * 4;
    using Row = If<bytes(O), Four, Eight>;
    using Sums = If<bytes(O), Int8, Float8>;
    // The gaps keep the lanes off each other's banks.
    __shared__ __align__(16) uint8_t part[XP][TOKENS][WIDE + 16];
    __shared__ __align__(16) float4 fact[G][LINES ? LINES : 1][2][2];
    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4;
    const int own = blockIdx.z * WAVES + uniform(me >> 5), strip = min(own, w.strips - 1), row = own * ROWS + r;
    const int segments = divide_up(w.k, SEG), steps = w.k / STEP;
    const int first = int(size_t(segments) * blockIdx.x / splits), last = int(size_t(segments) * (blockIdx.x + 1) / splits);
    const int g0 = int(blockIdx.y) * G, groups = min(G, divide_up(m, 16) - g0);
    const bool one = w.groups == 1 || w.group % SEG == 0;  // a scale serves the whole segment

    Codes<BITS> codes[2];
    Group scale[2];
    uint4 next[EACH], next_fact[LINES ? divide_up(FACTS, THREADS) : 1];
    const auto fetch = [&](int s) {
#pragma unroll
        for (int i = 0; i < 2; ++i) codes[i].load(w, strip, min(4 * s + 2 * i + odd, steps - 1));  // past the end x is zero
        if (O != A8) {
            scale[0].template load<O == HALF ? STORED : O == PAIR ? NEAREST : MIDDLE>(w, strip, s * SEG);
            if (one) scale[1] = scale[0];
            else scale[1].template load<O == HALF ? STORED : O == PAIR ? NEAREST : MIDDLE>(w, strip, min(s * SEG + 32, w.k - 1));
        }
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS, g = at / (STAGED / G);
            if (at < STAGED && g < groups)
                next[i] = reinterpret_cast<const uint4*>(x.part + (size_t(g0 + g) * segments + s) * group_bytes(O))[at % (STAGED / G)];
        }
        if (LINES && me < FACTS && me / (LINES * 4 + !LINES) < groups)
            next_fact[0] = reinterpret_cast<const uint4*>(x.line + (size_t(g0 + me / (LINES * 4 + !LINES)) * segments + s) * (LINES * 16))[me % (LINES * 4 + !LINES)];
    };
    const auto line = [&](int g, int i) { return __builtin_bit_cast(Float8, fact[g][i % (LINES ? LINES : 1)][odd]); };

    Float8 sum[G];
    Sums total[G];  // A8, never rounded
#pragma unroll
    for (int g = 0; g < G; ++g) sum[g] = Float8(0.f), total[g] = Sums(0);
    // Tiles that read the same columns would all wait for one memory channel.
    const int count = last - first, start = int(blockIdx.z * 5 + blockIdx.x) % count;
    fetch(first + start);
    uint32_t large = 0;  // PAIR: the segments where this thread saw that activations were left out
    for (int i = 0; i < count; ++i) {
        barrier();
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS, g = at / (STAGED / G), in = at % (STAGED / G);
            loaded(next[i].x), loaded(next[i].y), loaded(next[i].z), loaded(next[i].w);
            if (at < STAGED && g < groups) *reinterpret_cast<uint4*>(&part[in / WIDE][16 * g + in / (WIDE / 16) % 16][in % (WIDE / 16) * 16]) = next[i];
        }
        if (LINES && me < G * LINES * 4) reinterpret_cast<uint4*>(fact)[me] = next_fact[0];
        if (O == PAIR && me < groups * LINES * 4 && me / 4 % (LINES ? LINES : 1) >= 3) {
            const uint32_t taken[4] = {next_fact[0].x, next_fact[0].y, next_fact[0].z, next_fact[0].w};
            const int token = (g0 + me / (LINES * 4 + !LINES)) * 16 + me % 2 * 8 + me / 2 % 2;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (token + 2 * e < m && taken[e]) large |= 1u << (start + i) % count % 32;
        }
        codes[0].arrived(), codes[1].arrived();
        const Group now[2] = {scale[0], scale[1]};
        Row mine[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) mine[i] = operand<O, BITS>(codes[i], now[i], w.is_signed);
        barrier();
        if (i + 1 < count) fetch(first + (start + i + 1) % count);

        Row b[4];  // the operands of the segment's four steps
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int i = 0; i < int(sizeof(Row) / 4); ++i) {
                const uint32_t own = mine[q / 2].w[i], other = across<16>(own);
                b[q].w[i] = q % 2 == odd ? own : other;
            }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g >= groups) break;
            Sums part_sum[XP];
#pragma unroll
            for (Sums& v : part_sum) v = Sums(0);
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // 32 columns each
#pragma unroll
                for (int q = 2 * h; q < 2 * h + 2; ++q)
#pragma unroll
                    for (int p = 0; p < XP; ++p) {
                        struct Aligned {
                            uint4 v[sizeof(Row) / 16];
                        };
                        const Aligned a = *reinterpret_cast<const Aligned*>(&part[p][16 * g + r][q * (WIDE / 4)]);
                        Sums& to = O == A8 ? total[g] : part_sum[p];
                        to = accumulate(__builtin_bit_cast(Row, a), b[q], to);
                    }
                if constexpr (O == PAIR) {
                    if (one && h == 0) continue;
                    const Float8 up = line(g, 0), all_x = one ? line(g, 1) + line(g, 2) : line(g, 1 + h);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float v = __builtin_ldexpf(fmaf(part_sum[1][e], 1.f / 2048.f, part_sum[0][e]), -__float_as_int(up[e]));
                        sum[g][e] = fmaf(v, now[h].scale, sum[g][e]);
                        if (w.offset == BIASES) sum[g][e] = fmaf(all_x[e], now[h].bias, sum[g][e]);
                    }
                } else if constexpr (digits(O)) {
                    constexpr int L = lines_each(O);
                    const float left = BITS == 8 ? 128.f - float(now[h].zero) : 0.f;  // code - zero = byte + left
                    // mul_q8x1_offset: what a weight has beside scale * integer, with the integers its kernels take
                    const float beside = float((BITS == 8 || w.is_signed ? 128 : 0) - now[h].zero);
                    const Float8 s1 = line(g, h * L), sum1 = line(g, h * L + 1), sum2 = O == Q8X1 ? s1 : line(g, h * L + 2), s2 = O == Q8X2_OWN ? line(g, h * L + 3) : s1;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        // These sums are integers below 2^24: exact.
                        const float d1 = fmaf(left, sum1[e], float(part_sum[0][e])), d2 = XP == 1 ? 0.f : fmaf(left, sum2[e], float(part_sum[XP - 1][e]));
                        float v, all_x;
                        if (O == Q8X1) {
                            v = s1[e] * d1, all_x = s1[e] * sum1[e];
                        } else if (O == Q8X1_OFFSET) {
                            v = s1[e] * fmaf(beside * sum2[e], 1.f / 256.f, d1), all_x = s1[e] * fmaf(sum2[e], 1.f / 256.f, sum1[e]);
                        } else if (O == Q8X2) {
                            v = s1[e] * fmaf(d2, 1.f / 256.f, d1), all_x = s1[e] * fmaf(sum2[e], 1.f / 256.f, sum1[e]);
                        } else {
                            v = fmaf(s2[e], d2, s1[e] * d1), all_x = fmaf(s2[e], sum2[e], s1[e] * sum1[e]);
                        }
                        sum[g][e] = fmaf(v, now[h].scale, sum[g][e]);
                        if (w.offset == BIASES) sum[g][e] = fmaf(all_x, now[h].bias, sum[g][e]);
                    }
                }
#pragma unroll
                for (Sums& v : part_sum)
                    if (O != HALF) v = Sums(0);
            }
            if constexpr (O == HALF) sum[g] += part_sum[0];
            // One group after the other: the compiler would start them all and run out of registers.
            if (O != A8) loaded(sum[g]);
        }
    }
    if constexpr (O == PAIR) add_large<BITS, G>(w, strip, x, values, m, large, first, last, g0, sum);
    if (row >= w.n) return;
    y += splits > 1 ? size_t(blockIdx.x) * m * w.n : 0;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = (g0 + g) * 16 + 2 * e + odd;
            if (t >= m) continue;
            float& to = y[size_t(t) * w.n + row];
            if constexpr (O == A8) to = __int_as_float(total[g][e]);  // finish() does the rest
            else if (O == HALF) to = sum[g][e] * x.token[2 * t];
            else to = sum[g][e];
        }
}

// Adds the splits up, and for A8 makes numbers of the integers: scale * s * (sum of codes * p - z * sum of codes).
template <Mode O>
__global__ void __launch_bounds__(THREADS) finish(Matrix w, Input x, const float* part, int splits, int m, float* y) {
    const int r = blockIdx.x * THREADS + threadIdx.x, t = blockIdx.y;
    if (r >= w.n) return;
    const auto of = [&](int i) { return part[(size_t(i) * m + t) * w.n + r]; };
    float& to = y[size_t(t) * w.n + r];
    if (O == A8) {
        int s = 0;
        for (int i = 0; i < splits; ++i) s += __float_as_int(of(i));
        s -= int(x.token[2 * t + 1]) * w.sums[r];
        to = float(s) * (number(w.scales, w.number, r) * x.token[2 * t]);
    } else {
        float s = 0.f;
        for (int i = 0; i < splits; ++i) s += of(i);
        to = s;
    }
}

// ---- Launching ----

constexpr int TILES = 80;  // the columns are split until there are this many of 16 tokens, or a half as many of 32

Mode mode_of(Operation op) {
    switch (op) {
        case MUL: return PAIR;
        case MUL_Q8X1: return Q8X1;
        case MUL_Q8X1_OFFSET: return Q8X1_OFFSET;
        case MUL_Q8X2: return Q8X2;
        case MUL_Q8X2_OWN: return Q8X2_OWN;
        case MUL_F16: return HALF;
        default: return A8;
    }
}
bool by_rows(Operation op, int m) { return op == MUL && m <= 2; }

struct Plan {
    int groups, splits;  // of 16 tokens a block; of the columns
};
Plan plan(Mode o, const Layout& l, int m) {
    Plan p;
    p.groups = m <= 16 ? 1 : m <= 32 || o == Q8X2_OWN ? 2 : 4;
    const int tiles = divide_up(l.n, TILE_ROWS) * divide_up(m, 16 * p.groups);
    p.splits = std::max(1, std::min(divide_up(TILES / p.groups, tiles), l.k / (SEG * 8)));
    return p;
}

struct Call {
    Matrix w;
    int bits;
    const float* x;
    int m;
    float* y;
    void* scratch;
    hipStream_t s;
    Activations8 a;
};

template <int BITS>
void run_rows(const Call& c) {
    const float* x = c.x;
    if (c.w.column) {
        gather<<<dim3(divide_up(c.w.k, THREADS), c.m), THREADS, 0, c.s>>>(x, c.w.column, c.w.k, static_cast<float*>(c.scratch));
        x = static_cast<const float*>(c.scratch);
    }
    int share = 1;
    while (share < WAVES && c.w.strips < share * 1024 && c.w.k >= share * 256) share *= 2;
    const auto launch = [&](auto kernel, int tokens) {
        kernel<<<dim3(divide_up(c.w.strips, WAVES / share), divide_up(c.m, tokens)), THREADS, 0, c.s>>>(c.w, x, c.m, share, c.y);
    };
    if (c.m == 1) launch(rows<BITS, 1>, 1);
    else launch(rows<BITS, 2>, 2);
}

template <Mode O, int BITS>
void run_tiles(const Layout& l, const Call& c) {
    const int n = l.n, k = l.k, m = c.m;
    const Plan p = plan(O, l, m);
    const Input in = carve(c.scratch, O, k, m);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(c.scratch) + input_bytes(O, k, m));
    if constexpr (O == HALF || O == A8) token_scales<O><<<m, THREADS, 0, c.s>>>(c.x, k, c.a, in.token);
    if constexpr (O == A8) prepare_a8<<<dim3(divide_up(divide_up(k, SEG) * SEG, THREADS), m), THREADS, 0, c.s>>>(c.x, k, in);
    else if constexpr (digits(O)) prepare_digits<O><<<dim3(divide_up(divide_up(k, SEG) * SEG, THREADS), m), THREADS, 0, c.s>>>(c.x, c.w.column, k, in);
    else prepare_float16<O><<<dim3(divide_up(k, SEG * WAVES), m), THREADS, 0, c.s>>>(c.x, c.w.column, k, in);
    const bool more = O == A8 || p.splits > 1;
    const auto launch = [&](auto kernel) {
        kernel<<<dim3(p.splits, divide_up(m, 16 * p.groups), divide_up(n, TILE_ROWS)), THREADS, 0, c.s>>>(c.w, in, c.x, m, p.splits, more ? part : c.y);
    };
    if (p.groups == 1) launch(tile<O, BITS, 1>);
    else if (p.groups == 2) launch(tile<O, BITS, 2>);
    else launch(tile<O, BITS, 4>);
    if (more) finish<O><<<dim3(divide_up(n, THREADS), m), THREADS, 0, c.s>>>(c.w, in, part, p.splits, m, c.y);
}

template <int BITS>
void run(Operation op, const Layout& l, const Call& c) {
    if (by_rows(op, c.m)) return run_rows<BITS>(c);
    switch (mode_of(op)) {
        case PAIR: return run_tiles<PAIR, BITS>(l, c);
        case Q8X1: return run_tiles<Q8X1, BITS>(l, c);
        case Q8X1_OFFSET: return run_tiles<Q8X1_OFFSET, BITS>(l, c);
        case Q8X2: return run_tiles<Q8X2, BITS>(l, c);
        case Q8X2_OWN: return run_tiles<Q8X2_OWN, BITS>(l, c);
        case HALF: return run_tiles<HALF, BITS>(l, c);
        case A8:
            if constexpr (BITS == 8) run_tiles<A8, BITS>(l, c);
    }
}

void check(Operation op, const Layout& l, int m) {
    if (!supported(l) || m < 1) throw std::runtime_error("a layout that is not in strips.h");
    if (op == MUL_A8 && (l.format != CT_INT8 || l.zeros || l.group != l.k || l.k > 65536))
        throw std::runtime_error("mul_a8 is for signed 8-bit weights with one scale a row, no zero points and up to 65536 columns");
}

}  // namespace

const char* integer_matmul_rocm_error() { return g_err.c_str(); }

size_t scratch_bytes(Operation op, const Layout& l, int m) {
    try {
        check(op, l, m);
    } catch (const std::exception& e) {
        g_err = e.what();
        return 0;
    }
    if (by_rows(op, m)) return l.order ? size_t(m) * l.k * 4 : 16;
    const Plan p = plan(mode_of(op), l, m);
    return input_bytes(mode_of(op), l.k, m) + (p.splits > 1 || op == MUL_A8 ? size_t(p.splits) * m * l.n * 4 : 0);
}

int multiply(Operation op, const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, hipStream_t stream, Activations8 a) {
    try {
        check(op, l, m);
        if ((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15)
            throw std::runtime_error("packed, x and scratch must be aligned to 16 bytes");
        const Strips s(l);
        Matrix w = {packed + s.codes, packed + s.scales, packed + s.offsets, l.order ? reinterpret_cast<const int*>(packed) : nullptr,
                    reinterpret_cast<const int*>(packed + s.sums), l.n, l.k, s.strips, s.groups, l.group, -1, s.zero_bits, s.add, l.scale_type, s.offset, s.is_signed};
        if (!(l.group & (l.group - 1))) w.shift = __builtin_ctz(unsigned(l.group));
        const Call c = {w, l.bits, x, m, y, scratch, stream, a};
        switch (l.bits) {
            case 2: run<2>(op, l, c); break;
            case 3: run<3>(op, l, c); break;
            case 4: run<4>(op, l, c); break;
            case 5: run<5>(op, l, c); break;
            case 6: run<6>(op, l, c); break;
            default: run<8>(op, l, c);
        }
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace integer_matmul
