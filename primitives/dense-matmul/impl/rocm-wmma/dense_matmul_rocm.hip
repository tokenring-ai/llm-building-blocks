// See dense_matmul_rocm.h.
//
// - Few tokens, or fewer than 16 rows: `rows`, float32 multiply-adds. A wave takes four rows of W by up to eight tokens.
// - More: `tile`, on the matrix instructions (WMMA). A wave takes 16 rows of W, which go from memory straight into the operand
//   of the instruction; the block has the activations of up to 64 tokens in its shared memory (LDS).
//     mul: float16 operands. 64 columns of a row are brought into float16's range by a power of two, and so are 64 activations
//          of a token. An activation is the sum of two float16 numbers, high + low / 2^11, and so is a float32 weight. A float16
//          or bfloat16 weight is one. An activation far below the largest of its 64 loses digits then, which counts if the
//          largest one meets only zeros. Where that concerns most of the 64, and no more than 8 are at or above a 32nd of the largest,
//          `prepare` makes them NaN, and `tile` computes every result that is not finite again, in float32.
//     mul_bf16, mul_bf16x2: bfloat16 operands, the weights as they are.
//
// The instruction rounds its float32 sums, up to 16 times, which adds up where one column is far larger than the others.
// So a new sum begins every 32 columns, and these are added in float32.
#include "dense_matmul_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

enum { F32 = DMR_F32, F16 = DMR_F16, BF16 = DMR_BF16 };
enum Activations { EXACT, ROUND1, ROUND2 };  // mul, mul_bf16, mul_bf16x2

constexpr int SEG = 64;  // columns of a segment, which has a power of two of its own
constexpr int THREADS = 256, WAVES = THREADS / 32;

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Short16 = short __attribute__((__vector_size__(16 * sizeof(short))));
using UShort2 = unsigned short __attribute__((ext_vector_type(2)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr int size_of(int type) { return type == F32 ? 4 : 2; }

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

template <class T, class F>
__device__ __forceinline__ T over_lanes(T x, F op) {
    x = op(x, across<1>(x)), x = op(x, across<2>(x)), x = op(x, across<4>(x)), x = op(x, across<8>(x));
    return op(x, across<16>(x));
}

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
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

// ---- Numbers ----

template <int N>
struct Words {
    uint32_t w[N];
} __attribute__((packed, aligned(2)));  // rows of an odd length begin anywhere

// COLUMNS weights of a row from column c on, as they are in the checkpoint. Those from column k on are zero and not read.
template <int T, int COLUMNS>
struct Raw {
    static constexpr int N = COLUMNS * size_of(T) / 4;
    uint32_t w[N];

    template <bool WHOLE>  // k is a multiple of what the caller takes at a time
    __device__ __forceinline__ void load(const void* W, size_t row, int c, int k) {
        const uint8_t* p = static_cast<const uint8_t*>(W) + (row * k + c) * size_of(T);
        if (WHOLE || c + COLUMNS <= k) {
            const Words<N> v = *reinterpret_cast<const Words<N>*>(p);
#pragma unroll
            for (int i = 0; i < N; ++i) w[i] = v.w[i];
            return;
        }
#pragma unroll
        for (int i = 0; i < N; ++i) w[i] = 0;
#pragma unroll
        for (int i = 0; i < COLUMNS; ++i) {
            if (c + i >= k) continue;
            if (T == F32) w[i % N] = reinterpret_cast<const uint32_t*>(p)[i];
            else w[i / 2] |= uint32_t(reinterpret_cast<const uint16_t*>(p)[i]) << i % 2 * 16;
        }
    }
    __device__ __forceinline__ void arrived() {
#pragma unroll
        for (uint32_t& v : w) loaded(v);
    }
    __device__ __forceinline__ float number(int i) const {
        if (T == F32) return __uint_as_float(w[i % N]);
        if (T == BF16) return __uint_as_float(i % 2 ? w[i / 2] & 0xffff0000u : w[i / 2] << 16);
        const Half2 h = __builtin_bit_cast(Half2, w[i / 2]);
        return i % 2 ? float(h.y) : float(h.x);
    }
};

// v rounded to bfloat16, halves to even, as the upper half of a float32
__device__ __forceinline__ uint32_t bf16_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    return v == v ? (u + 0x7fffu + (u >> 16 & 1u)) & 0xffff0000u : 0x7fc00000u;
}
template <Activations A>
__device__ __forceinline__ float rounded(float v) {
    if (A == EXACT) return v;
    const float high = __uint_as_float(bf16_bits(v));
    return A == ROUND1 ? high : high + __uint_as_float(bf16_bits(v - high));  // 16 bits or a few more: exact
}

// The power of two that brings numbers up to `peak` (its bits, as a float32) below 2^15, and at least to 2^14 unless they
// are smaller than 2^-113.
__device__ __forceinline__ int lift(uint32_t peak) { return min(14 + 127 - int(peak >> 23), 127); }

// v = high + low / 2^11
struct Pair {
    _Float16 high, low;
};
__device__ __forceinline__ Pair split(float v) {
    const _Float16 high = _Float16(v);
    return {high, _Float16((v - float(high)) * 2048.f)};
}

// The square of what split(a) is off by because float16 has no steps finer than 2^-24
__device__ __forceinline__ float loss(float a, Pair p) {
    const float steps = (a - float(p.high)) * 0x1p35f, off = (steps - rintf(steps)) * 0x1p-35f;  // exact
    return off * off;
}

__device__ __forceinline__ uint32_t two(_Float16 a, _Float16 b) { return __builtin_bit_cast(uint32_t, Half2{a, b}); }

// ---- A few tokens ----

constexpr int R_ROWS = 4;  // of a wave

// Grid (blocks of rows, m / M). A lane has 8 of 256 columns at a time. `share` waves (1, 2, 4 or 8) take a part of the columns
// each of the same rows, so that a small matrix fills the GPU too. WHOLE: k is a multiple of 8.
template <int T, Activations A, int M, bool WHOLE>
__global__ void __launch_bounds__(THREADS) rows(dmr_matrix w, const float* __restrict__ x, int m, int share, float* __restrict__ y, size_t ldy) {
    constexpr int COLUMNS = 8;
    __shared__ float parts[WAVES][R_ROWS * M];
    const int n = w.n, k = w.k, lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), part = wave % share;
    const int row0 = (int(blockIdx.x) * (WAVES / share) + wave / share) * R_ROWS, token0 = int(blockIdx.y) * M;
    const int steps = divide_up(k, 32 * COLUMNS), first = steps * part / share, last = steps * (part + 1) / share;
    float sum[R_ROWS][M] = {};
    if (row0 < n) {
        // Rows are often a power of two apart: waves that read the same columns would all wait for one memory channel.
        const int count = last - first, start = (row0 / R_ROWS + part) % max(count, 1);
        for (int i = 0; i < count; ++i) {
            const int c = (first + (start + i) % count) * (32 * COLUMNS) + lane * COLUMNS;
            if (c >= k) continue;
            Raw<T, COLUMNS> raw[R_ROWS];
            float4 v[M][COLUMNS / 4];
#pragma unroll
            for (int r = 0; r < R_ROWS; ++r) raw[r].template load<WHOLE>(w.W, min(row0 + r, n - 1), c, k);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float* from = x + size_t(min(token0 + t, m - 1)) * k + c;
                if (WHOLE || c + COLUMNS <= k) {
                    const Words<COLUMNS> all = *reinterpret_cast<const Words<COLUMNS>*>(from);
#pragma unroll
                    for (int i = 0; i < COLUMNS; ++i) (&v[t][i / 4].x)[i % 4] = __uint_as_float(all.w[i]);
                } else {
#pragma unroll
                    for (int i = 0; i < COLUMNS; ++i) (&v[t][i / 4].x)[i % 4] = c + i < k ? from[i] : 0.f;
                }
            }
#pragma unroll
            for (auto& r : raw) r.arrived();
#pragma unroll
            for (int t = 0; t < M; ++t)
#pragma unroll
                for (int i = 0; i < COLUMNS; ++i) {
                    float a = (&v[t][i / 4].x)[i % 4];
                    loaded(a);
                    a = rounded<A>(a);
#pragma unroll
                    for (int r = 0; r < R_ROWS; ++r) sum[r][t] = fmaf(raw[r].number(i), a, sum[r][t]);
                }
        }
    }
    const auto add = [](float a, float b) { return a + b; };
#pragma unroll
    for (int i = 0; i < R_ROWS * M; ++i) {
        float& s = sum[i / M][i % M];
        s = over_lanes(s, add);
        if (share > 1 && lane == i % 32) parts[wave][i] = s;
    }
    if (share > 1) {
        barrier();
        if (part) return;
        // a lane an output
        for (int i = lane; i < R_ROWS * M; i += 32) {
            float s = 0.f;
#pragma unroll
            for (int p = 0; p < WAVES; ++p)
                if (p < share) s += parts[wave + p][i];
            if (row0 + i / M < n && token0 + i % M < m) y[size_t(token0 + i % M) * ldy + row0 + i / M] = s;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < R_ROWS * M; ++i)
        if (lane == i % 32 && row0 + i / M < n && token0 + i % M < m) y[size_t(token0 + i % M) * ldy + row0 + i / M] = sum[i / M][i % M];
}

// ---- Activations for the tiles ----

// By 16 tokens and segment: numbers of 16 bits [part][token][column]; and for EXACT the power of two that they were multiplied by,
// the even tokens' first.
struct Input {
    uint16_t* part;
    int* up;
};
__host__ __device__ constexpr int parts_of(Activations a) { return a == ROUND1 ? 1 : 2; }
__host__ __device__ constexpr size_t group_numbers(int parts) { return size_t(parts) * 16 * SEG; }
size_t input_bytes(int k, int m, int parts) { return size_t(divide_up(m, 16)) * divide_up(k, SEG) * (group_numbers(parts) * 2 + 64); }
Input carve(void* scratch, int k, int m, int parts) {
    uint16_t* p = static_cast<uint16_t*>(scratch);
    return {p, reinterpret_cast<int*>(p + size_t(divide_up(m, 16)) * divide_up(k, SEG) * group_numbers(parts))};
}

// Grid (segments / 8, m). A wave takes a segment of a token.
template <Activations A>
__global__ void __launch_bounds__(THREADS) prepare(const float* __restrict__ x, int k, Input out) {
    constexpr int PARTS = parts_of(A);
    const int lane = threadIdx.x & 31, seg = int(blockIdx.x) * WAVES + uniform(threadIdx.x >> 5), t = blockIdx.y, token = t % 16;
    const int segments = divide_up(k, SEG), c = seg * SEG + 2 * lane;
    if (seg >= segments) return;
    const float* from = x + size_t(t) * k + c;
    float v[2] = {c < k ? from[0] : 0.f, c + 1 < k ? from[1] : 0.f};
    const size_t group = size_t(t / 16) * segments + seg;
    uint32_t bits[2] = {0, 0};
    int up = 0;
    if (A == EXACT) {
        const uint32_t mine = max(__float_as_uint(fabsf(v[0])), __float_as_uint(fabsf(v[1])));
        up = lift(over_lanes(mine, [](uint32_t a, uint32_t b) { return max(a, b); }));
        const Pair a = split(__builtin_ldexpf(v[0], up)), b = split(__builtin_ldexpf(v[1], up));
        bits[0] = two(a.high, b.high), bits[1] = two(a.low, b.low);
        if (lane == 0) out.up[group * 16 + token % 2 * 8 + token / 2] = up;
    } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t high = bf16_bits(v[i]);
            bits[0] |= i ? high : high >> 16;
            const uint32_t low = bf16_bits(v[i] - __uint_as_float(high));
            bits[1] |= i ? low : low >> 16;
        }
    }
#pragma unroll
    for (int p = 0; p < PARTS; ++p) reinterpret_cast<uint32_t*>(out.part + group * group_numbers(PARTS) + (p * 16 + token) * SEG)[lane] = bits[p];
    if (A == EXACT) {
        // Numbers below 2^-15, but not zero, may lose digits. NaN if more than half of all are smaller than 2^21 times the root of the
        // mean square of what they are off by. But not if more than 8 are at or above a 32nd of the largest: then the others are nearly
        // nothing beside many, as after an activation function, and need no digits of their own.
        const uint32_t least = min(__float_as_uint(fabsf(v[0])) - 1u, __float_as_uint(fabsf(v[1])) - 1u);
        if (__builtin_expect(!__builtin_amdgcn_ballot_w32(least < uint32_t(max(112 - up, 0)) << 23), 1)) return;
        const auto count = [](bool yes) { return __builtin_popcount(__builtin_amdgcn_ballot_w32(yes)); };
        const float a = __builtin_ldexpf(v[0], up), b = __builtin_ldexpf(v[1], up);
        const float near = over_lanes(max(fabsf(a), fabsf(b)), [](float a, float b) { return max(a, b); }) * (1.f / 32);
        if (count(fabsf(a) >= near) + count(fabsf(b) >= near) > 8) return;
        const int some = count(v[0] != 0.f) + count(v[1] != 0.f);
        const float limit = over_lanes(loss(a, split(a)) + loss(b, split(b)), [](float a, float b) { return a + b; }) * 0x1p42f / some;
        if (2 * (count(v[0] != 0.f && a * a <= limit) + count(v[1] != 0.f && b * b <= limit)) > some)
            reinterpret_cast<uint32_t*>(out.part + group * group_numbers(PARTS) + token * SEG)[lane] = 0x7e007e00u;
    }
}

// ---- Tiles ----

constexpr int TILE_ROWS = WAVES * 16;

// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
template <Activations A>
__device__ __forceinline__ Float8 multiply(const uint32_t (&a)[8], const uint32_t (&b)[8], Float8 c) {
    struct Bits {
        uint32_t w[8];
    } x, y;
#pragma unroll
    for (int i = 0; i < 8; ++i) x.w[i] = a[i], y.w[i] = b[i];
    if constexpr (A == EXACT) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half16, x), __builtin_bit_cast(Half16, y), c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(Short16, x), __builtin_bit_cast(Short16, y), c);
}

// The 32 weights of a lane, half a segment of its row, as float16 (mul) or as they are. -> the power of two they were multiplied by
template <int T, Activations A, int PARTS>
__device__ __forceinline__ int operands(const Raw<T, SEG / 2>& raw, uint32_t (&out)[PARTS][16]) {
    if constexpr (A != EXACT) {
#pragma unroll
        for (int i = 0; i < 16; ++i) out[0][i] = raw.w[i];
        return 0;
    } else {
        uint32_t peak = 0;
        const auto larger = [](uint32_t a, uint32_t b) { return max(a, b); };
        if constexpr (T == F32) {
#pragma unroll
            for (uint32_t v : raw.w) peak = max(peak, v & 0x7fffffffu);
            peak = larger(peak, across<16>(peak));
        } else {
            UShort2 most = UShort2(0);
#pragma unroll
            for (uint32_t v : raw.w) most = __builtin_elementwise_max(most, __builtin_bit_cast(UShort2, v & 0x7fff7fffu));
            most = __builtin_elementwise_max(most, __builtin_bit_cast(UShort2, across<16>(__builtin_bit_cast(uint32_t, most))));
            peak = max(uint32_t(most.x), uint32_t(most.y));
        }
        if constexpr (T == F16) {
            // Below 2^15 already or left alone. Up by 2^15 no number is subnormal; every step is exact.
            const int up = max(0, min(15, 14 + 15 - int(peak >> 10)));
            const Half2 factor = Half2(_Float16(__uint_as_float(uint32_t(127 + up) << 23)));
#pragma unroll
            for (int i = 0; i < 16; ++i) out[0][i] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(Half2, raw.w[i]) * factor);
            return up;
        } else {
            const int up = lift(T == BF16 ? peak << 16 : peak);
            const float factor = __uint_as_float(uint32_t(127 + up) << 23);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const Pair a = split(raw.number(2 * i) * factor), b = split(raw.number(2 * i + 1) * factor);
                out[0][i] = two(a.high, b.high);
                if (PARTS == 2) out[PARTS - 1][i] = two(a.low, b.low);
            }
            return up;
        }
    }
}

// The products of a row, half of whose segments a lane has, with four tokens, in float32
template <int T, bool WHOLE>
__device__ float4 again(const dmr_matrix& w, const float* const (&x)[4], int row, int odd, int first, int last) {
    float sum[4] = {};
    for (int s = first; s < last; ++s) {
        const int c = s * SEG + odd * (SEG / 2);
        Raw<T, SEG / 2> raw;
        raw.template load<WHOLE>(w.W, row, c, w.k);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float part = 0.f;
#pragma unroll
            for (int i = 0; i < SEG / 2; ++i) part = fmaf(raw.number(i), WHOLE || c + i < w.k ? x[t][c + i] : 0.f, part);
            sum[t] += part;
        }
    }
#pragma unroll
    for (float& s : sum) s += across<16>(s);
    return {sum[0], sum[1], sum[2], sum[3]};
}

// 128 rows by 16 G tokens and the columns of split blockIdx.x. A wave takes 16 rows; lanes l and l + 16 hold row l, a half of the
// segment each, which they exchange, and the outputs of that row for the even and the odd tokens. While a segment is multiplied,
// the next is on its way into registers. WHOLE: k is a multiple of 64.
template <int T, Activations A, int G, bool WHOLE>
__global__ void __launch_bounds__(THREADS) tile(dmr_matrix w, const float* __restrict__ given, Input x, int m, int splits, float* __restrict__ y, size_t ldy) {
    constexpr int XP = parts_of(A), WP = T == F32 ? 2 : 1, TOKENS = 16 * G;
    constexpr int STAGED = XP * TOKENS * (SEG / 8), EACH = divide_up(STAGED, THREADS);  // in 16 bytes
    // The gaps keep the lanes off each other's banks.
    __shared__ __align__(16) uint16_t part[XP][TOKENS][SEG + 8];
    __shared__ __align__(16) int ups[G][2][8];
    const int n = w.n, k = w.k, segments = divide_up(k, SEG), me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4;
    const int row = int(blockIdx.z) * TILE_ROWS + (me >> 5) * 16 + r, from_row = min(row, n - 1);
    const int first = int(size_t(segments) * blockIdx.x / splits), last = int(size_t(segments) * (blockIdx.x + 1) / splits);
    const int g0 = int(blockIdx.y) * G, groups = min(G, divide_up(m, 16) - g0);

    Raw<T, SEG / 2> raw;
    uint4 next[EACH], next_up;
    const auto fetch = [&](int s) {
        raw.template load<WHOLE>(w.W, from_row, s * SEG + odd * (SEG / 2), k);
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS, g = at / (STAGED / G);
            if (at < STAGED && g < groups)
                next[i] = reinterpret_cast<const uint4*>(x.part + (size_t(g0 + g) * segments + s) * group_numbers(XP))[at % (STAGED / G)];
        }
        if (A == EXACT && me < 4 * groups) next_up = reinterpret_cast<const uint4*>(x.up + (size_t(g0 + me / 4) * segments + s) * 16)[me % 4];
    };
    Float8 sum[G];
#pragma unroll
    for (Float8& s : sum) s = Float8(0.f);
    // Rows are often a power of two apart: tiles that read the same columns would all wait for one memory channel.
    const int count = last - first, start = int(blockIdx.z * 5 + blockIdx.x) % count;
    fetch(first + start);
    for (int i = 0; i < count; ++i) {
        barrier();
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS, g = at / (STAGED / G), in = at % (STAGED / G);
            loaded(next[i].x), loaded(next[i].y), loaded(next[i].z), loaded(next[i].w);
            if (at < STAGED && g < groups) *reinterpret_cast<uint4*>(&part[in / (2 * SEG)][16 * g + in / (SEG / 8) % 16][in % (SEG / 8) * 8]) = next[i];
        }
        if (A == EXACT && me < 4 * groups) reinterpret_cast<uint4*>(ups)[me] = next_up;
        raw.arrived();
        uint32_t mine[WP][16], other[WP][16];
        const int up = operands<T, A, WP>(raw, mine);
        barrier();
        if (i + 1 < count) fetch(first + (start + i + 1) % count);

        // The operands of the segment's four steps
        uint32_t b[SEG / 16][WP][8];
#pragma unroll
        for (int i = 0; i < 16 * WP; ++i) other[i / 16][i % 16] = across<16>(mine[i / 16][i % 16]);
#pragma unroll
        for (int i = 0; i < SEG / 16 * WP * 8; ++i) {
            const int q = i / (WP * 8), p = i / 8 % WP, j = q % 2 * 8 + i % 8;
            b[q][p][i % 8] = q / 2 == odd ? mine[p][j] : other[p][j];
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g >= groups) break;
            Float8 high = Float8(0.f), low = Float8(0.f), fresh = Float8(0.f);
#pragma unroll
            for (int q = 0; q < SEG / 16; ++q) {
                uint32_t a[XP][8];
#pragma unroll
                for (int p = 0; p < XP; ++p) {
                    const uint4* from = reinterpret_cast<const uint4*>(&part[p][16 * g + r][16 * q]);
                    const uint4 u = from[0], v = from[1];
                    a[p][0] = u.x, a[p][1] = u.y, a[p][2] = u.z, a[p][3] = u.w, a[p][4] = v.x, a[p][5] = v.y, a[p][6] = v.z, a[p][7] = v.w;
                    if (A == EXACT && q == 0) loaded(a[p][0]);
                }
                fresh = multiply<A>(a[0], b[q][0], fresh);
                if (q % 2) high += fresh, fresh = Float8(0.f);
                if (XP == 2) low = multiply<A>(a[XP - 1], b[q][0], low);
                // low times low, below 2^-24 of the whole, is left out
                if (WP == 2) low = multiply<A>(a[0], b[q][WP - 1], low);
            }
            if (A == EXACT) {
                const int4 up0 = reinterpret_cast<const int4*>(ups[g][odd])[0], up1 = reinterpret_cast<const int4*>(ups[g][odd])[1];
                const int of[8] = {up0.x, up0.y, up0.z, up0.w, up1.x, up1.y, up1.z, up1.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) sum[g][e] += __builtin_ldexpf(fmaf(low[e], 1.f / 2048.f, high[e]), -up - of[e]);
            } else {
                sum[g] += XP == 2 ? high + low : high;
            }
            // One group after the other: the compiler would start them all and run out of registers.
            if (A == EXACT) loaded(sum[g]);
        }
    }
    float* out = y + (splits > 1 ? size_t(blockIdx.x) * m * n : 0);
    const size_t ld = splits > 1 ? size_t(n) : ldy;
    uint64_t bad = 0;  // by token: digits lost, NaN and infinities, or numbers too large for the tile
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = (g0 + g) * 16 + 2 * e + odd;
            if (row >= n || t >= m) continue;
            out[size_t(t) * ld + row] = sum[g][e];
            if (A == EXACT && !isfinite(sum[g][e])) bad |= 1ull << (16 * g + 2 * e + odd);
        }
    if (A != EXACT || !__builtin_amdgcn_ballot_w32(bad != 0)) return;
    const auto either = [](uint32_t a, uint32_t b) { return a | b; };
    for (uint64_t left = over_lanes(uint32_t(bad), either) | uint64_t(over_lanes(uint32_t(bad >> 32), either)) << 32; left;) {
        int i[4];
        const float* x4[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            i[q] = left ? __builtin_ctzll(left) : i[0];  // the first one again if there are no more
            x4[q] = given + size_t(g0 * 16 + i[q]) * k;
            left &= left - 1;
        }
        const float4 s = again<T, WHOLE>(w, x4, from_row, odd, first, last);
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (bad >> i[q] & 1) out[size_t(g0 * 16 + i[q]) * ld + row] = (&s.x)[q];
    }
}

__global__ void __launch_bounds__(THREADS) add_splits(const float* __restrict__ part, int splits, int n, int m, float* __restrict__ y, size_t ldy) {
    const int r = blockIdx.x * THREADS + threadIdx.x, t = blockIdx.y;
    if (r >= n) return;
    float s = 0.f;
    for (int i = 0; i < splits; ++i) s += part[(size_t(i) * m + t) * n + r];
    y[size_t(t) * ldy + r] = s;
}

// ---- Launching ----

constexpr int TILES = 64;  // the columns are split until there are this many

bool by_rows(const dmr_matrix& w, int m) { return w.n < 16 || m <= 8; }

struct Plan {
    int groups, splits;  // of 16 tokens a block; of the columns
};
Plan plan(const dmr_matrix& w, int m, bool rounded) {
    Plan p;
    p.groups = m <= 16 ? 1 : m <= (w.type == F32 ? 32 : rounded ? 64 : 128) ? 2 : 4;
    const int tiles = divide_up(w.n, TILE_ROWS) * divide_up(m, 16 * p.groups);
    p.splits = std::max(1, std::min(divide_up(TILES, tiles), w.k / (SEG * 8)));
    return p;
}

struct Call {
    dmr_matrix w;
    const float* x;
    int m;
    float* y;
    size_t ldy;
    void* scratch;
    hipStream_t s;
};

template <int T, Activations A, bool WHOLE>
void run_rows(const Call& c) {
    const int share = c.w.k < 1024 ? 1 : c.w.k < 2048 ? 2 : c.w.k < 4096 || c.w.n >= 2048 ? 4 : 8;  // waves for a row
    const auto launch = [&](auto kernel, int tokens) {
        kernel<<<dim3(divide_up(c.w.n, WAVES / share * R_ROWS), divide_up(c.m, tokens)), THREADS, 0, c.s>>>(c.w, c.x, c.m, share, c.y, c.ldy);
    };
    if (c.m == 1) launch(rows<T, A, 1, WHOLE>, 1);
    else if (c.m == 2) launch(rows<T, A, 2, WHOLE>, 2);
    else if (c.m <= 4) launch(rows<T, A, 4, WHOLE>, 4);
    else launch(rows<T, A, 8, WHOLE>, 8);
}

template <int T, Activations A, bool WHOLE>
void run_tiles(const Call& c) {
    const int n = c.w.n, k = c.w.k, m = c.m;
    const Plan p = plan(c.w, m, A != EXACT);
    const Input in = carve(c.scratch, k, m, parts_of(A));
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(c.scratch) + input_bytes(k, m, parts_of(A)));
    prepare<A><<<dim3(divide_up(k, SEG * WAVES), m), THREADS, 0, c.s>>>(c.x, k, in);
    const auto launch = [&](auto kernel) {
        kernel<<<dim3(p.splits, divide_up(m, 16 * p.groups), divide_up(n, TILE_ROWS)), THREADS, 0, c.s>>>(c.w, c.x, in, m, p.splits, p.splits > 1 ? part : c.y, c.ldy);
    };
    if (p.groups == 1) launch(tile<T, A, 1, WHOLE>);
    else if (p.groups == 2) launch(tile<T, A, 2, WHOLE>);
    else launch(tile<T, A, 4, WHOLE>);
    if (p.splits > 1) add_splits<<<dim3(divide_up(n, THREADS), m), THREADS, 0, c.s>>>(part, p.splits, n, m, c.y, c.ldy);
}

template <int T, Activations A>
void run(const Call& c) {
    if (by_rows(c.w, c.m)) return c.w.k % 8 ? run_rows<T, A, false>(c) : run_rows<T, A, true>(c);
    c.w.k % SEG ? run_tiles<T, A, false>(c) : run_tiles<T, A, true>(c);
}

int guarded(Activations a, const Call& c) {
    try {
        const dmr_matrix& w = c.w;
        if (w.type != BF16 && (a != EXACT || (w.type != F32 && w.type != F16))) throw std::runtime_error("type 30 (bfloat16), and for mul 0 (float32) or 1 (float16)");
        if (w.n < 1 || w.k < 1 || c.m < 1) throw std::runtime_error("nothing to multiply");
        if (c.ldy < size_t(w.n)) throw std::runtime_error("ldy is less than n");
        if ((reinterpret_cast<uintptr_t>(c.x) | reinterpret_cast<uintptr_t>(c.scratch)) & 15) throw std::runtime_error("x and scratch must be aligned to 16 bytes");
        if (reinterpret_cast<uintptr_t>(w.W) % size_of(w.type)) throw std::runtime_error("W must be aligned to its numbers");
        (a == ROUND1 ? run<BF16, ROUND1> : a == ROUND2 ? run<BF16, ROUND2> : w.type == F32 ? run<F32, EXACT> : w.type == F16 ? run<F16, EXACT> : run<BF16, EXACT>)(c);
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
const char* dense_matmul_rocm_error() { return g_err.c_str(); }

size_t dense_matmul_rocm_scratch_bytes(const dmr_matrix* w, int m) {
    if (by_rows(*w, m)) return 16;
    const int splits = std::max(plan(*w, m, false).splits, plan(*w, m, true).splits);
    return input_bytes(w->k, m, 2) + (splits > 1 ? size_t(splits) * m * w->n * 4 : 0);
}

int dense_matmul_rocm_mul(const dmr_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream) {
    return guarded(EXACT, {*w, x, m, y, ldy, scratch, stream});
}
int dense_matmul_rocm_mul_bf16(const dmr_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream) {
    return guarded(ROUND1, {*w, x, m, y, ldy, scratch, stream});
}
int dense_matmul_rocm_mul_bf16x2(const dmr_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream) {
    return guarded(ROUND2, {*w, x, m, y, ldy, scratch, stream});
}
}
