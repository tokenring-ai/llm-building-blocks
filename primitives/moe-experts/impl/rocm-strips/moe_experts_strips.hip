// See moe_experts_strips.h, and strips.h for how the weights lie.
//
// - One token: each pick by itself. `rows` multiplies in float32, a wave a strip of gate and the same of up, or two strips of down.
// - More tokens: `group` sorts the picks by expert into slots and lists the tiles, up to 16 or 64 tokens of one expert. `prepare`
//   turns activations into float16. `tile` multiplies strips by a tile's tokens on the matrix instructions (WMMA): codes go from
//   memory straight into the operand of the instruction, activations through the block's shared memory (LDS), the next 64 columns
//   while these are multiplied. A wave has a strip of gate and the same of up, and writes silu(gate x) * (up x).
//     experts: a weight is the integer (or FP8) code - zero point, which float16 holds; an activation is the sum of two float16
//              numbers, high + low / 2^11, times a power of two for each token and 64 columns. Scales come after the products.
//              Activations so large that the others of the 64 would lose digits beside them are left out (it shows where they meet
//              only zeros), and their products are added in float32.
//     experts_f16: the scale is in the weight, the power of two is a whole row's.
//   The instruction rounds its float32 sums, up to 16 times. So they begin anew after 64 columns at most.
// - `combine` adds up each token's experts in the order of its picks.
// The number of tiles is known only on the GPU: the grid is as large as it could have to be, and blocks without a tile return.
#include "moe_experts_strips.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

using namespace moe_strips;

constexpr int SEG = 64;  // columns that the tiles take at a time: four steps
constexpr int THREADS = 256, WAVES = THREADS / 32;
constexpr int N_MAX = 1024;  // experts

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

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
__device__ __forceinline__ float largest(float x) {  // over the wave
    x = fmaxf(x, across<1>(x)), x = fmaxf(x, across<2>(x)), x = fmaxf(x, across<4>(x)), x = fmaxf(x, across<8>(x));
    return fmaxf(x, across<16>(x));
}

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

// How a code becomes a number: an integer of so many bits; 4 bits that stand for one of 16 integers, twice the FP4 number or
// that of IQ4_NL; or an FP8 number.
enum Code { INT2 = 2, INT3, INT4, INT5, INT6, INT8 = 8, FP4, NL4, FP8 };
constexpr int width(Code c) { return c == FP8 ? 8 : c > INT8 ? 4 : int(c); }
constexpr int FP8_POWER = 8;  // the kernels have FP8 numbers as float16 numbers 2^8 times smaller

// One projection of all experts, as the kernels take it
struct Stack {
    const uint8_t* strips;
    Strips at;
    int rows, columns;
    int shift;  // a group has 1 << shift columns; -1 if that is no power of two
    int span;   // columns, at most 64, that are sure to have one scale
    __device__ __forceinline__ const uint8_t* expert(int e) const { return strips + at.bytes * e; }
    __device__ __forceinline__ int of_column(int c) const { return at.groups == 1 ? 0 : shift >= 0 ? c >> shift : c / at.group; }
};

__device__ __forceinline__ float half_at(uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); }

struct __attribute__((packed)) Unaligned {
    uint16_t v;
};

// What a lane's row (lane % 16) of a strip needs from memory for its scale. Loading and decoding are apart, so that other work fits
// between them. `load_large` is for 256 columns.
struct Loaded {
    uint32_t scale, offset, large, large_minimum;

    __device__ __forceinline__ void load_large(const Stack& w, const uint8_t* expert, int strip, int c) {
        large = large_minimum = 0;
        if (w.at.large == OF_EXPERT) large = __float_as_uint(1.f / *reinterpret_cast<const float*>(expert + w.at.larges));
        if (w.at.large != OF_256) return;
        const size_t i = (size_t(strip) * (w.columns >> 8) + (c >> 8)) * 16 + (threadIdx.x & 15);
        large = reinterpret_cast<const uint16_t*>(expert + w.at.larges)[i];
        if (w.at.offset == MINIMA) large_minimum = reinterpret_cast<const uint16_t*>(expert + w.at.large_minima)[i];
    }
    __device__ __forceinline__ static uint32_t number(const uint8_t* p, int bits, int row) {
        if (bits == 32) return reinterpret_cast<const uint32_t*>(p)[row];
        if (bits == 16) return reinterpret_cast<const uint16_t*>(p)[row];
        return reinterpret_cast<const Unaligned*>(p + (row * bits >> 3))->v;
    }
    template <Code C>
    __device__ __forceinline__ void load(const Stack& w, const uint8_t* expert, int strip, int c) {
        const Strips& s = w.at;
        const int row = threadIdx.x & 15, column = w.of_column(c);
        const size_t group = size_t(strip) * s.groups + column;
        offset = 0;
        if (C == FP8) {
            scale = reinterpret_cast<const uint32_t*>(expert + s.scales)[size_t((strip * ROWS + row) >> s.sharing) * s.groups + column];
            return;
        }
        scale = number(expert + s.scales + group * s.scale_bytes, int(s.scale_bytes / 2), row);
        if (s.offset >= ZEROS) offset = number(expert + s.offsets + group * s.offset_bytes, int(s.offset_bytes / 2), row);
    }
    __device__ __forceinline__ void arrived() { loaded(scale), loaded(offset); }
};

__device__ __forceinline__ float number(uint32_t v, Number type) { return type == F16 ? half_at(v) : __uint_as_float(type == BF16 ? v << 16 : v); }

// A weight is scale * (number - zero) + bias. With biases, `zero` is the middle of the codes and `bias` goes with that.
struct Group {
    float scale, bias;
    int zero;

    // RAW: the bias as stored, and a zero of 0
    template <Code C, bool RAW>
    __device__ __forceinline__ void decode(const Stack& w, const Loaded& in) {
        const Strips& s = w.at;
        const int row = threadIdx.x & 15;
        const auto small = [&](uint32_t v, int bits) { return v >> (row * bits & 7) & ((1u << bits) - 1); };
        bias = 0.f, zero = C == FP8 ? 0 : C == FP4 || C == NL4 || s.is_signed ? 128 : s.add;  // the kernels make signed codes unsigned
        if (C == FP8) {
            scale = __uint_as_float(in.scale);
            return;
        }
        if (C == FP4) {
            const uint32_t v = in.scale & 255u;
            if (s.number == E8M0) scale = 0.5f * (v ? __uint_as_float(v << 23) : 0x1p-127f);
            else scale = half_at(v << 7) * float(1 << (FP8_POWER - 1)) * __uint_as_float(in.large);
            return;
        }
        if (s.number <= F32) {
            scale = number(in.scale, s.number);
        } else {
            const uint32_t v = small(in.scale, int(s.scale_bytes / 2));
            scale = half_at(in.large) * float(s.number == I8 ? int(int8_t(v)) : s.number == S6 ? int(v) - 32 : int(v));  // exact
        }
        if (C == NL4 || s.is_signed) return;
        if (s.offset == ZEROS) zero += int(small(in.offset, s.offset_bits));
        if (s.offset < BIASES) return;
        bias = s.offset == BIASES ? number(in.offset, s.number) : -half_at(in.large_minimum) * float(small(in.offset, s.offset_bits));
        zero = RAW ? 0 : int(fmaxf(0.f, fminf(float(2 * s.add - 1), rintf(-bias / scale))));
        if (!RAW) bias = fmaf(scale, float(zero), bias);
    }
};

enum Mode { PAIR, HALF };  // of `experts` and of `experts_f16`

// Four codes of 4 bits, one a byte of w, as the integers they stand for plus 128.
template <Code C>
__device__ __forceinline__ uint32_t look_up(uint32_t w) {
    const uint32_t at = w & 0x07070707u, upper = (w >> 3 & 0x01010101u) * 255u;
    uint32_t a, b;
    if (C == NL4) {  // -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113, from the lowest byte on
        a = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, at), b = __builtin_amdgcn_perm(0xf1d9c5b5u, 0xa6998d81u, at);
    } else {  // 0 1 2 3 | 4 6 8 12, and the same negative
        a = __builtin_amdgcn_perm(0x8c888684u, 0x83828180u, at), b = __builtin_amdgcn_perm(0x74787a7cu, 0x7d7e7f80u, at);
    }
    return (a & ~upper) | (b & upper);
}

// A lane's row (lane % 16) of a step
template <Code C>
struct Codes {
    static constexpr int BITS = width(C), WORDS = BITS == 8 ? 4 : BITS == 6 ? 3 : BITS >= 4 ? 2 : 1;
    static constexpr bool MASK = BITS == 3 || BITS == 5;
    uint32_t w[WORDS], top[MASK ? 4 : 1];

    __device__ __forceinline__ void load(const Stack& m, const uint8_t* expert, int strip, int step) {
        const int row = threadIdx.x & 15;
        const uint8_t* p = expert + m.at.codes + size_t(strip) * (m.columns / STEP) * (32 * BITS);
        if constexpr (C == FP8) {
            const uint4 v = reinterpret_cast<const uint4*>(p + size_t(step / 2) * 512)[2 * row + step % 2];
            w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
            return;
        }
        p += size_t(step) * (32 * BITS);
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
    // Columns 4 q .. 4 q + 3 as bytes: FP8 numbers as they are, or integers 0 .. 255 from which to take the zero
    __device__ __forceinline__ uint32_t quad(int q, bool is_signed) const {
        if (C == FP8) return w[q % WORDS];
        if (C == INT8) return is_signed ? w[q % WORDS] ^ 0x80808080u : w[q % WORDS];
        uint32_t v;
        if (BITS >= 4) v = w[q / 2 % WORDS] >> (q % 2 * 4) & 0x0f0f0f0fu;
        else v = w[0] >> (2 * q) & 0x03030303u;
        if (C == FP4 || C == NL4) return look_up<C>(v);
        if (BITS == 6) v |= (w[WORDS - 1] >> (2 * q) & 0x03030303u) << 4;
        if (MASK) {
            const uint32_t four = top[q % (MASK ? 4 : 1)] >> ((threadIdx.x & 1) * 4);  // a bit for each column
            v |= ((four & 15u) * 0x204081u & 0x01010101u) << (BITS - 1);
        }
        return v;
    }
};

// Bytes 0 and 2 of v, FP8 numbers, as float16 numbers 2^8 times smaller
__device__ __forceinline__ uint32_t fp8_halves(uint32_t v) { return (v & 0x007f007fu) << 7 | (v & 0x00800080u) << 8; }

// 64 columns of two strips: a lane has its row's steps 4 s + 2 i + (lane / 16), and scales for them. The next ones may be on their way
// while these are worked on.
template <Mode O, Code C>
struct Segment {
    Codes<C> codes[2][2];
    Loaded scale[2][2];
    int large = -1;  // the 256 columns whose large scales are here

    __device__ __forceinline__ void fetch(const Stack& a, const uint8_t* const (&expert)[2], const int (&strip)[2], int s) {
        const int odd = threadIdx.x >> 4 & 1, last = a.columns - STEP, block = a.at.large == OF_256 ? s / 4 : 0;
        if (a.at.large && large != block) {
            large = block;
#pragma unroll
            for (int j = 0; j < 2; ++j) scale[j][0].load_large(a, expert[j], strip[j], s * SEG);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) codes[j][i].load(a, expert[j], strip[j], min(4 * s + 2 * i + odd, last / STEP));  // past the end x is zero
            // With 16 columns a scale, a lane loads those of its steps, else one, and has the other from the other half.
            const int c = a.span == STEP ? s * SEG + 16 * odd : s * SEG + 32 * odd;
            scale[j][0].template load<C>(a, expert[j], strip[j], min(c, last));
            if (a.span == STEP) scale[j][1].template load<C>(a, expert[j], strip[j], min(c + 32, last));
        }
    }
    // RAW: as for Group::decode
    template <bool RAW>
    __device__ __forceinline__ void arrived(const Stack& a, int j, Group (&now)[2]) {
        codes[j][0].arrived(), codes[j][1].arrived();
        scale[j][0].arrived();
        Group own;
        own.template decode<C, RAW>(a, scale[j][0]);
        if (a.span == STEP) {
            now[0] = own;
            scale[j][1].arrived();
            scale[j][1].large = scale[j][0].large, scale[j][1].large_minimum = scale[j][0].large_minimum;
            now[1].template decode<C, RAW>(a, scale[j][1]);
        } else {
            const bool odd = threadIdx.x >> 4 & 1;
            const Group other = {across<16>(own.scale), across<16>(own.bias), across<16>(own.zero)};
            now[0] = odd ? other : own, now[1] = odd ? own : other;
        }
    }
};

// The weight of a number less its zero, as a float16
template <Code C>
__device__ __forceinline__ _Float16 rounded(float w, const Group& g) {
    float a = C == FP8 ? g.scale * (w * float(1 << FP8_POWER)) : fmaf(g.scale, w, g.bias);
    loaded(a);  // to float32 first
    return _Float16(a);
}

// ---- What comes after a product ----

struct Ending {
    float limit;  // of the clamped squared ReLU; 0: nothing
    __device__ __forceinline__ float operator()(float v) const {
        if (limit == 0.f) return v;
        v = limit * tanhf(fmaxf(v, 0.f) / limit);
        return v * v;
    }
};
__device__ __forceinline__ float gated(float gate, float up) { return gate / (1.f + expf(-gate)) * up; }

// ---- Grouping ----

struct Tile {
    int expert, slot, count;  // tokens slot .. slot + count - 1
};
struct Plan {
    int* counts;    // [2]: tiles, slots
    int* slot_of;   // [picks]: a pick's slot, or -1
    int* token_of;  // [picks]: a slot's token
    Tile* tiles;
};

// One block. The slots of an expert's picks are handed out in any order: no result depends on it.
__global__ void __launch_bounds__(N_MAX) group(const int* __restrict__ idx, int picks, int k, int n, int tokens, Plan out) {
    __shared__ int count[N_MAX], next[N_MAX], waves[N_MAX / 32][2];
    const int me = threadIdx.x, lane = me & 31, wave = me >> 5;
    count[me] = 0;
    __syncthreads();
    for (int p = me; p < picks; p += N_MAX) {
        const int e = idx[p];
        if (e >= 0 && e < n) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    const int c = count[me];  // a thread an expert: sums of what the experts before it have
    int slot = 0, tile = 0;
    for (int e = me - lane; e < me; ++e) slot += count[e], tile += divide_up(count[e], tokens);
    if (lane == 31) waves[wave][0] = slot + c, waves[wave][1] = tile + divide_up(c, tokens);
    __syncthreads();
    for (int w = 0; w < wave; ++w) slot += waves[w][0], tile += waves[w][1];
    if (me == N_MAX - 1) out.counts[0] = tile + divide_up(c, tokens), out.counts[1] = slot + c;
    next[me] = slot;
    for (int i = 0; i < c; i += tokens) out.tiles[tile + i / tokens] = {me, slot + i, min(tokens, c - i)};
    __syncthreads();
    for (int p = me; p < picks; p += N_MAX) {
        const int e = idx[p];
        const bool there = e >= 0 && e < n;
        const int s = there ? atomicAdd(&next[e], 1) : -1;
        out.slot_of[p] = s;
        if (there) out.token_of[s] = p / k;
    }
}

// ---- Activations for the tiles ----

// By rows and 64 columns: the float16 numbers, PAIR's high ones before the low ones, and behind them PAIR's seven facts: the
// power of two, the sums of each 16 columns, and which numbers were left out, a bit each: see `column_of`. In units of 16 bytes
struct Input {
    uint4* part;
    float* power;  // HALF: what a row's numbers are to be multiplied by
};
__host__ __device__ constexpr int units(Mode o) { return o == PAIR ? 18 : 8; }
size_t input_bytes(Mode o, size_t rows, int columns) { return rows * (size_t(divide_up(columns, SEG)) * units(o) * 16 + (o == HALF ? 4 : 0)) + 15; }

// The column of a lane's number i, or of bit `lane` of word i
__device__ __forceinline__ int column_of(int lane, int i) { return lane / 2 * 4 + lane % 2 + 2 * i; }

// The huge ones of a wave's 64 numbers: while more than half of those that are not 0 are smaller than 2^-20 of the largest, it is set
// to 0 with what is close to it. (Two float16 hold all digits of a number down to 2^-27 of the largest.) But not if there are many like it, for where
// most numbers are almost nothing, that makes no outliers of the others: for x no more than 8 may be at or above a 32nd of the largest. DOWN: see
// take_together. `taken`: which ones.
template <bool DOWN>
struct Huge {
    float (&v)[2];
    float& peak;
    uint32_t (&taken)[2];
    static __device__ __forceinline__ int count(bool a, bool b) { return __builtin_popcount(__builtin_amdgcn_ballot_w32(a)) + __builtin_popcount(__builtin_amdgcn_ballot_w32(b)); }
    __device__ __forceinline__ bool more() const {
        const float limit = peak * 0x1p-20f;
        const auto small = [&](float a) { return a != 0.f && fabsf(a) < limit; };
        const int less = count(small(v[0]), small(v[1]));
        if (!less || !(peak <= 3.4e38f)) return false;
        return less > count(v[0] != 0.f, v[1] != 0.f) - less && (DOWN || count(fabsf(v[0]) >= peak * (1.f / 32), fabsf(v[1]) >= peak * (1.f / 32)) <= 8);
    }
    __device__ __forceinline__ void take() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const bool large = fabsf(v[i]) >= peak * 0.125f;
            taken[i] |= __builtin_amdgcn_ballot_w32(large);
            if (large) v[i] = 0.f;
        }
        peak = largest(fmaxf(fabsf(v[0]), fabsf(v[1])));
    }
};
// Before down a number is taken out only if no more than 4 of the 8 times 32 columns of four waves have one at or above a 32nd of it: in a pick whose
// gates are nearly all below zero 32 columns have one or two ordinary numbers beside almost nothing, but so have their neighbours. The block's waves go
// on together, as long as one of them took something out.
__device__ __forceinline__ void take_together(Huge<true> huge) {
    __shared__ float tops[WAVES];
    __shared__ uint32_t beside[WAVES][4], on[WAVES];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), four = wave & ~3;
    bool want = huge.more(), went = want;
    for (;;) {
        if (lane == 0) tops[wave] = want ? huge.peak : INFINITY, on[wave] = went;
        barrier();
        uint32_t any = 0;
#pragma unroll
        for (int i = 0; i < WAVES; ++i) any |= on[i];
        if (!any) {
            barrier();  // the next columns' tops come into the same place
            return;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float least = tops[four + i] * (1.f / 32);
            const uint32_t such = __builtin_amdgcn_ballot_w32(fabsf(huge.v[0]) >= least || fabsf(huge.v[1]) >= least);  // lanes 0 .. 15 have the first 32
            if (lane == 0) beside[four + i][wave & 3] = ((such & 0xffff) != 0) + (such >> 16 != 0);
        }
        barrier();
        uint32_t groups = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) groups += beside[wave][i];
        went = want && groups <= 4;
        if (went) huge.take(), want = huge.more();
    }
}

// Grid (rows of x). Rows from `*rows` on are left out. A wave takes 64 columns, a lane two that lie side by side in the operand:
// codes are decoded in the order 0 2 1 3 of each four columns. DOWN: x is what goes into down.
template <Mode O, bool DOWN>
__global__ void __launch_bounds__(THREADS) prepare(const float* __restrict__ x, int columns, const int* rows, Input out) {
    __shared__ float peaks[WAVES];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), row = blockIdx.x, segments = divide_up(columns, SEG);
    if (rows && row >= *rows) return;
    x += size_t(row) * columns;
    int up = 0;
    if (O == HALF) {
        float peak = 0.f;
        for (int j = threadIdx.x; j < columns; j += THREADS) peak = fmaxf(peak, fabsf(x[j]));
        peak = largest(peak);
        if (lane == 0) peaks[wave] = peak;
        barrier();
#pragma unroll
        for (const float& p : peaks) peak = fmaxf(peak, p);
        up = peak > 0.f ? 13 - ilogbf(peak) : 0;
        if (threadIdx.x == 0) out.power[row] = __builtin_ldexpf(1.f, -up);
    }
    // take_together needs all waves each time
    constexpr bool TOGETHER = O == PAIR && DOWN;
    for (int seg = wave; seg < (TOGETHER ? divide_up(segments, WAVES) * WAVES : segments); seg += WAVES) {
        const int c = seg * SEG + column_of(lane, 0);
        float v[2] = {c < columns ? x[c] : 0.f, c + 2 < columns ? x[c + 2] : 0.f};
        uint4* to = out.part + (size_t(row) * segments + seg) * units(O);
        if (O == PAIR) {
            float peak = largest(fmaxf(fabsf(v[0]), fabsf(v[1])));
            uint32_t taken[2] = {};
            Huge<TOGETHER> huge{v, peak, taken};
            if constexpr (TOGETHER) {
                take_together(huge);
                if (seg >= segments) return;
            } else {
                while (huge.more()) huge.take();
            }
            up = min(14 + 127 - int(__float_as_uint(peak) >> 23), 127);  // the largest into [2^14, 2^15), unless it is tiny
            float sum = v[0] + v[1];
            sum += across<1>(sum), sum += across<2>(sum), sum += across<4>(sum);
            float* facts = reinterpret_cast<float*>(to + 16);
            if (lane == 0) facts[0] = __int_as_float(up), facts[5] = __uint_as_float(taken[0]), facts[6] = __uint_as_float(taken[1]);
            if (lane % 8 == 0) facts[1 + lane / 8] = sum;
        }
        Half2 high, low;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float a = __builtin_ldexpf(v[i], up);
            high[i] = _Float16(a), low[i] = _Float16((a - float(high[i])) * 2048.f);
        }
        reinterpret_cast<Half2*>(to)[lane] = high;
        if (O == PAIR) reinterpret_cast<Half2*>(to)[lane + SEG / 2] = low;
    }
}

// ---- Few tokens ----

// Grid (strips of gate and up or half of down's, picks). GATED: a strip of a and the same of b by the activations of the pick's
// token; out [pick][rows] = silu(a x) * (b x). Else two strips of a, by row `pick / k` or row `pick` of x. The waves share the
// columns, 64 at a time.
template <Code C, Mode O, bool GATED>
__global__ void __launch_bounds__(THREADS) rows(Stack a, Stack b, const int* __restrict__ idx, int n, int k, bool by_token,
                                                const float* __restrict__ x, Input half, Ending ending, float* __restrict__ out) {
    __shared__ float sums[WAVES][2][16];
    const int lane = threadIdx.x & 31, row = lane & 15, odd = lane >> 4, wave = uniform(threadIdx.x >> 5), own = blockIdx.x;
    const int pick = blockIdx.y, e = idx[pick], strips = a.rows / ROWS, segments = divide_up(a.columns, SEG), from = by_token ? pick / k : pick;
    if (e < 0 || e >= n) return;
    const uint8_t* expert[2] = {a.expert(e), GATED ? b.expert(e) : a.expert(e)};
    const int strip[2] = {GATED ? own : 2 * own, GATED ? own : min(2 * own + 1, strips - 1)};
    x += size_t(from) * a.columns;
    const uint4* part = half.part + size_t(from) * segments * units(HALF);
    float sum[2] = {};
    for (int s = wave; s < segments; s += WAVES) {
        Segment<O, C> now;
        now.fetch(a, expert, strip, s);
        float in[2][16], all_x[2] = {};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = s * SEG + 32 * i + 16 * odd;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float* to = in[i] + 4 * q;
                if (O == PAIR) {
                    const float4 v = c < a.columns ? reinterpret_cast<const float4*>(x + c)[q] : make_float4(0.f, 0.f, 0.f, 0.f);
                    to[0] = v.x, to[1] = v.y, to[2] = v.z, to[3] = v.w;
                } else {
                    const Half2* v = reinterpret_cast<const Half2*>(part + c / 8) + 2 * q;
                    const Half2 low = v[0], high = v[1];
                    to[0] = low[0], to[2] = low[1], to[1] = high[0], to[3] = high[1];
                }
            }
            if (O == PAIR && a.at.offset >= BIASES)
#pragma unroll
                for (const float v : in[i]) all_x[i] += v;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            Group group[2];
            now.template arrived<O == HALF>(a, j, group);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const Group& g = group[i];
                const float zero = float(g.zero);
                float dot = 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t four = now.codes[j][i].quad(q, a.at.is_signed);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t byte = four >> 8 * c & 255u;
                        float w = C == FP8 ? half_at(fp8_halves(byte)) : float(byte) - zero;
                        if (O == HALF) w = float(rounded<C>(w, g));
                        dot = fmaf(w, in[i][4 * q + c], dot);
                    }
                }
                if (O == HALF) {
                    sum[j] += dot;
                } else {
                    sum[j] = fmaf(g.scale, C == FP8 ? dot * float(1 << FP8_POWER) : dot, sum[j]);
                    if (a.at.offset >= BIASES) sum[j] = fmaf(g.bias, all_x[i], sum[j]);
                }
            }
        }
    }
    sum[0] += across<16>(sum[0]), sum[1] += across<16>(sum[1]);
    if (!odd) sums[wave][0][row] = sum[0], sums[wave][1][row] = sum[1];
    barrier();
    if (threadIdx.x >= 32) return;
    float v[2] = {};
#pragma unroll
    for (int w = 0; w < WAVES; ++w) v[0] += sums[w][0][row], v[1] += sums[w][1][row];
    if (O == HALF) v[0] *= half.power[from], v[1] *= half.power[from];
    if (GATED) {
        if (!odd) out[size_t(pick) * a.rows + own * ROWS + row] = gated(v[0], v[1]);
    } else {  // lanes 0 to 15 write the first strip, the others the second
        const int r = (2 * own + odd) * ROWS + row;
        if (r < a.rows) out[size_t(pick) * a.rows + r] = ending(v[odd]);
    }
}

// ---- Tiles ----

struct Eight {
    uint32_t w[8];
};

// The operand of a lane's row for 16 columns, in the order 0 2 1 3 of each four. HALF: the weights in float16. PAIR: the numbers
// less their zero
template <Mode O, Code C>
__device__ __forceinline__ Eight operand(const Codes<C>& codes, const Group& g, bool is_signed) {
    Eight out;
    const Half2 less = Half2(_Float16(float(1024 + g.zero)));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t v = codes.quad(q, is_signed);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t two = v >> 8 * i & 0x00ff00ffu;
            Half2 w;
            if (C == FP8) w = __builtin_bit_cast(Half2, fp8_halves(two));
            else w = __builtin_bit_cast(Half2, two | 0x64006400u) - less;  // 1024 + byte is a float16 with these bits
            if (O == HALF) {
#pragma unroll
                for (int j = 0; j < 2; ++j) w[j] = rounded<C>(float(w[j]), g);
            }
            out.w[2 * q + i] = __builtin_bit_cast(uint32_t, w);
        }
    }
    return out;
}

// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 accumulate(const Eight& a, const Eight& b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, b), c);
}

// Weight c of a lane's row (lane % 16) of a strip, in float32
template <Code C>
__device__ __forceinline__ float weight_at(const Stack& w, const uint8_t* expert, int strip, int c) {
    Codes<C> codes;
    Loaded from;
    Group g;
    codes.load(w, expert, strip, c / STEP);
    from.load_large(w, expert, strip, c);
    from.template load<C>(w, expert, strip, c);
    g.template decode<C, true>(w, from);
    const uint32_t byte = codes.quad(c % STEP / 4, w.at.is_signed) >> c % 4 * 8 & 255u;
    if (C == FP8) return g.scale * (half_at(fp8_halves(byte)) * float(1 << FP8_POWER));
    return fmaf(g.scale, float(int(byte) - g.zero), g.bias);
}

// Adds to a lane's sums the products of what was left out of x. `steps`: bit s % 32 is set if there may be some in segment s. row_of [16 G]: the
// tokens' rows of x and `values`. For a tile's threads.
template <Code C, int G>
__device__ __forceinline__ void add_large(const Stack& a, const uint8_t* const (&expert)[2], const int (&strip)[2], const Input& x, const float* values, const int* row_of,
                                          int count, uint32_t steps, Float8 (&sum)[2][G]) {
    __shared__ uint32_t of[WAVES];
    const int lane = threadIdx.x & 31, odd = lane >> 4, segments = divide_up(a.columns, SEG);
    const auto join = [](uint32_t v) {
        v |= across<1>(v), v |= across<2>(v), v |= across<4>(v), v |= across<8>(v);
        return v | across<16>(v);
    };
    steps = join(steps);
    if (lane == 0) of[threadIdx.x >> 5] = steps;
    barrier();
#pragma unroll
    for (const uint32_t w : of) steps |= w;
    if (!steps) return;
#pragma nounroll
    for (int s = 0; s < segments; ++s) {
        if (!(steps >> s % 32 & 1)) continue;
        uint32_t bits[G][8][2], left[2] = {};
#pragma unroll
        for (int i = 0; i < G * 8; ++i) {
            const int t = i / 8 * 16 + i % 8 * 2 + odd;
            uint2 v = {};
            if (t < count) v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(x.part + (size_t(row_of[t]) * segments + s) * units(PAIR) + 17) + 1);
            left[0] |= bits[i / 8][i % 8][0] = v.x, left[1] |= bits[i / 8][i % 8][1] = v.y;
        }
#pragma nounroll
        for (int i = 0; i < 2; ++i)
            for (uint32_t all = uniform(join(left[i])); all; all &= all - 1) {
                const int bit = __builtin_ctz(all), c = s * SEG + column_of(bit, i);
                const float w[2] = {weight_at<C>(a, expert[0], strip[0], c), weight_at<C>(a, expert[1], strip[1], c)};
#pragma unroll
                for (int e = 0; e < G * 8; ++e) {
                    if (!(bits[e / 8][e % 8][i] >> bit & 1)) continue;
                    const float v = values[size_t(row_of[e / 8 * 16 + e % 8 * 2 + odd]) * a.columns + c];
                    sum[0][e / 8][e % 8] = fmaf(w[0], v, sum[0][e / 8][e % 8]), sum[1][e / 8][e % 8] = fmaf(w[1], v, sum[1][e / 8][e % 8]);
                }
            }
    }
}

// Grid (strips / 8 of gate and up or / 16 of down, tiles), for tiles of up to 16 G tokens. A wave has two strips: GATED, one of a
// and the same of b, else two of a. Lanes r and r + 16 bring their rows r, of two steps the first and the second, which they
// exchange, and hold the outputs of those rows for the even and the odd tokens. While a segment is multiplied, the next is on
// its way into registers. x and what it was made of, `values`, are by tokens, or by slots; out [slot][rows].
template <Code C, Mode O, bool GATED, int G>
__global__ void __launch_bounds__(THREADS) tile(Stack a, Stack b, Plan plan, bool by_token, Input x, const float* __restrict__ values, Ending ending,
                                                   float* __restrict__ out) {
    constexpr int XP = O == PAIR ? 2 : 1, TOKENS = 16 * G, WIDE = 2 * SEG, UNITS = units(O), EACH = divide_up(TOKENS * UNITS, THREADS);
    if (int(blockIdx.y) >= plan.counts[0]) return;
    // The gaps keep the lanes off each other's banks.
    __shared__ __align__(16) uint8_t part[XP][TOKENS][WIDE + 16];
    __shared__ __align__(16) float fact[O == PAIR ? G : 1][5][2][8];
    __shared__ int row_of[TOKENS];
    const Tile mine = plan.tiles[blockIdx.y];
    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4, own = int(blockIdx.x) * WAVES + uniform(me >> 5);
    const int strips = a.rows / ROWS, segments = divide_up(a.columns, SEG);
    const int count = uniform(mine.count), groups = divide_up(count, 16), e = uniform(mine.expert);
    const uint8_t* expert[2] = {a.expert(e), GATED ? b.expert(e) : a.expert(e)};
    const int strip[2] = {min(GATED ? own : 2 * own, strips - 1), min(GATED ? own : 2 * own + 1, strips - 1)};
    const bool biased = C != FP8 && a.at.offset >= BIASES;
    if (me < TOKENS) row_of[me] = me < count ? (by_token ? plan.token_of[mine.slot + me] : mine.slot + me) : 0;
    barrier();
    const uint4* from[EACH];
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int at = me + i * THREADS, t = at / UNITS;
        from[i] = t < count && t < TOKENS ? x.part + size_t(row_of[t % TOKENS]) * segments * UNITS + at % UNITS : nullptr;
    }

    Segment<O, C> ahead;
    uint4 next[EACH];
    const auto fetch = [&](int s) {
        ahead.fetch(a, expert, strip, s);
#pragma unroll
        for (int i = 0; i < EACH; ++i) next[i] = from[i] ? from[i][size_t(s) * UNITS] : make_uint4(0, 0, 0, 0);
    };

    Float8 sum[2][G];
#pragma unroll
    for (int i = 0; i < 2 * G; ++i) sum[i / G][i % G] = Float8(0.f);
    // Tiles that read the same columns would all wait for one memory channel. The start is the same for all tiles of an expert, so
    // that a token's sums do not depend on its tile.
    const int start = int(blockIdx.x * 5 + e * 3) % segments;
    fetch(start);
    uint32_t large = 0;  // the segments where this thread saw that activations were left out
    for (int n = 0; n < segments; ++n) {
        barrier();
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS, t = at / UNITS, unit = at % UNITS;
            loaded(next[i].x), loaded(next[i].y), loaded(next[i].z), loaded(next[i].w);
            if (t >= groups * 16) continue;
            if (O == HALF || unit < 16) {
                *reinterpret_cast<uint4*>(&part[unit / 8 % XP][t % TOKENS][unit % 8 * 16]) = next[i];
            } else {
                float(*to)[2][8] = fact[t / 16 % (O == PAIR ? G : 1)];
                const int where = t % 16 / 2;
                if (unit == 16) {
                    to[0][t % 2][where] = __uint_as_float(next[i].x), to[1][t % 2][where] = __uint_as_float(next[i].y);
                    to[2][t % 2][where] = __uint_as_float(next[i].z), to[3][t % 2][where] = __uint_as_float(next[i].w);
                } else {
                    to[4][t % 2][where] = __uint_as_float(next[i].x);
                    if (next[i].y | next[i].z) large |= 1u << (start + n) % segments % 32;
                }
            }
        }
        Eight operands[2][2];
        Group now[2][2];  // of the lane's two steps
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            ahead.template arrived<O == HALF>(a, j, now[j]);
#pragma unroll
            for (int i = 0; i < 2; ++i) operands[j][i] = operand<O>(ahead.codes[j][i], now[j][i], a.at.is_signed);
        }
        barrier();
        if (n + 1 < segments) fetch((start + n + 1) % segments);

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            Eight w[4];  // of the segment's four steps
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t own = operands[j][q / 2].w[i], other = across<16>(own);
                    w[q].w[i] = q % 2 == odd ? own : other;
                }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g >= groups) break;
                Float8 products[XP];
#pragma unroll
                for (Float8& v : products) v = Float8(0.f);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
#pragma unroll
                    for (int p = 0; p < XP; ++p) {
                        struct Aligned {
                            uint4 v[2];
                        };
                        const Aligned in = *reinterpret_cast<const Aligned*>(&part[p][16 * g + r][q * (WIDE / 4)]);
                        products[p] = accumulate(__builtin_bit_cast(Eight, in), w[q], products[p]);
                    }
                    if constexpr (O == HALF) {
                        if (q % 2 == 0) continue;
                        sum[j][g] += products[0];
                    } else {
                        const auto line = [&](int i) {
                            const float4* v = reinterpret_cast<const float4*>(fact[g][i][odd]);
                            const float4 two[2] = {v[0], v[1]};
                            return __builtin_bit_cast(Float8, two);
                        };
                        if ((q + 1) * STEP % a.span) continue;
                        float s = now[j][q / 2].scale, bias = now[j][q / 2].bias;
                        if (a.span == STEP) {  // each half of the wave has the scales of its steps
                            const float other = across<16>(s), other_bias = across<16>(bias);
                            s = q % 2 == odd ? s : other, bias = q % 2 == odd ? bias : other_bias;
                        }
                        const Float8 up = line(0);
                        Float8 all_x;
                        if (biased) {
                            all_x = line(1 + q);
                            if (q % 2 && a.span > STEP) all_x += line(q);
                            if (q == 3 && a.span == SEG) all_x += line(1) + line(2);
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float v = __builtin_ldexpf(fmaf(products[1][i], 1.f / 2048.f, products[0][i]), (C == FP8 ? FP8_POWER : 0) - __float_as_int(up[i]));
                            sum[j][g][i] = fmaf(v, s, sum[j][g][i]);
                            if (biased) sum[j][g][i] = fmaf(all_x[i], bias, sum[j][g][i]);
                        }
                    }
#pragma unroll
                    for (Float8& v : products) v = Float8(0.f);
                }
                // One group after the other: the compiler would start them all and run out of registers.
                loaded(sum[j][g]);
            }
        }
    }
    if constexpr (O == PAIR) add_large<C, G>(a, expert, strip, x, values, row_of, count, large, sum);
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = g * 16 + 2 * i + odd;
            if (t >= count) continue;
            const float power = O == HALF ? x.power[row_of[t]] : 1.f;
            float* to = out + size_t(mine.slot + t) * a.rows;
            const float v[2] = {sum[0][g][i] * power, sum[1][g][i] * power};
            if (GATED) {
                if (own < strips) to[own * ROWS + r] = gated(v[0], v[1]);
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    if (2 * own + j < strips) to[(2 * own + j) * ROWS + r] = ending(v[j]);
            }
        }
}

// y[t] = the sum over the token's picks of weight * d. `slot_of` null: pick p is slot p. Grid (h / 256, m).
__global__ void __launch_bounds__(THREADS) combine(const float* __restrict__ d, const int* __restrict__ slot_of, const int* __restrict__ idx,
                                                   const float* __restrict__ weight, int n, int k, int h, float* __restrict__ y) {
    const int c = blockIdx.x * THREADS + threadIdx.x, t = blockIdx.y;
    if (c >= h) return;
    float s = 0.f;
    for (int p = t * k; p < t * k + k; ++p)
        if (idx[p] >= 0 && idx[p] < n) s = fmaf(weight[p], d[size_t(slot_of ? slot_of[p] : p) * h + c], s);
    y[size_t(t) * h + c] = s;
}

// ---- Launching ----

struct Room {  // of the scratch memory, in bytes, each at a multiple of 16
    int picks, tokens, tiles;  // of a tile
    bool alone;                // each pick by itself: few experts have two
    size_t list, x, f, f_input, d, end;

    Room(int n, int k, int h, int ffn, int m, Mode o) : picks(m * k), alone(m == 1 || 3 * m * k <= n) {
        const int used = std::min(picks, n);  // experts, at most
        tokens = picks <= used * 16 ? 16 : 64;
        tiles = picks / tokens + used;
        size_t at = 0;
        const auto take = [&](size_t bytes) { const size_t from = at; return at += (bytes + 15) & ~size_t(15), from; };
        const size_t p = picks;
        list = take(alone ? 0 : (4 + 2 * p) * sizeof(int) + tiles * sizeof(Tile));
        x = take(alone && o == PAIR ? 0 : input_bytes(o, m, h));
        f = take(p * ffn * 4), f_input = take(alone && o == PAIR ? 0 : input_bytes(o, p, ffn));
        d = take(p * h * 4);
        end = at;
    }
};

struct Call {
    Stack gate, up, down;
    int n, k, h, ffn, m;
    const int* idx;
    const float *weight, *x;
    float limit;
    float* y;
    uint8_t* scratch;
    hipStream_t s;
};

Input input(Mode o, uint8_t* at, int rows, int columns) {
    uint4* p = reinterpret_cast<uint4*>(at);
    return {p, reinterpret_cast<float*>(p + size_t(rows) * divide_up(columns, SEG) * units(o))};
}

template <Code C, Mode O, int G>
void run_tiles(const Call& c, const Room& room) {
    int* const ints = reinterpret_cast<int*>(c.scratch + room.list);
    const Plan plan = {ints, ints + 4, ints + 4 + room.picks, reinterpret_cast<Tile*>(ints + 4 + 2 * room.picks)};
    const Input x = input(O, c.scratch + room.x, c.m, c.h), fs = input(O, c.scratch + room.f_input, room.picks, c.ffn);
    float *const f = reinterpret_cast<float*>(c.scratch + room.f), *const d = reinterpret_cast<float*>(c.scratch + room.d);
    const auto grid = [&](int strips) { return dim3(divide_up(strips, WAVES), room.tiles); };
    group<<<1, N_MAX, 0, c.s>>>(c.idx, room.picks, c.k, c.n, room.tokens, plan);
    prepare<O, false><<<c.m, THREADS, 0, c.s>>>(c.x, c.h, nullptr, x);
    if (c.limit == 0.f) tile<C, O, true, G><<<grid(c.ffn / ROWS), THREADS, 0, c.s>>>(c.gate, c.up, plan, true, x, c.x, {}, f);
    else tile<C, O, false, G><<<grid(divide_up(c.ffn / ROWS, 2)), THREADS, 0, c.s>>>(c.up, c.up, plan, true, x, c.x, {c.limit}, f);
    prepare<O, true><<<room.picks, THREADS, 0, c.s>>>(f, c.ffn, plan.counts + 1, fs);
    tile<C, O, false, G><<<grid(divide_up(c.h / ROWS, 2)), THREADS, 0, c.s>>>(c.down, c.down, plan, false, fs, f, {}, d);
    combine<<<dim3(divide_up(c.h, THREADS), c.m), THREADS, 0, c.s>>>(d, plan.slot_of, c.idx, c.weight, c.n, c.k, c.h, c.y);
}

template <Code C, Mode O>
void run_rows(const Call& c, const Room& room) {
    const Input x = input(O, c.scratch + room.x, c.m, c.h), fs = input(O, c.scratch + room.f_input, room.picks, c.ffn);
    float *const f = reinterpret_cast<float*>(c.scratch + room.f), *const d = reinterpret_cast<float*>(c.scratch + room.d);
    const auto grid = [&](int blocks) { return dim3(blocks, room.picks); };
    if (O == HALF) prepare<O, false><<<c.m, THREADS, 0, c.s>>>(c.x, c.h, nullptr, x);
    if (c.limit == 0.f) rows<C, O, true><<<grid(c.ffn / ROWS), THREADS, 0, c.s>>>(c.gate, c.up, c.idx, c.n, c.k, true, c.x, x, {}, f);
    else rows<C, O, false><<<grid(divide_up(c.ffn / ROWS, 2)), THREADS, 0, c.s>>>(c.up, c.up, c.idx, c.n, c.k, true, c.x, x, {c.limit}, f);
    if (O == HALF) prepare<O, true><<<room.picks, THREADS, 0, c.s>>>(f, c.ffn, nullptr, fs);
    rows<C, O, false><<<grid(divide_up(c.h / ROWS, 2)), THREADS, 0, c.s>>>(c.down, c.down, c.idx, c.n, c.k, false, f, fs, {}, d);
    combine<<<dim3(divide_up(c.h, THREADS), c.m), THREADS, 0, c.s>>>(d, nullptr, c.idx, c.weight, c.n, c.k, c.h, c.y);
}

template <Code C>
void run(const Call& c, const Room& room, bool f16) {
    if (room.alone) return f16 ? run_rows<C, HALF>(c, room) : run_rows<C, PAIR>(c, room);
    const bool narrow = room.tokens == 16;
    if (f16) narrow ? run_tiles<C, HALF, 1>(c, room) : run_tiles<C, HALF, 4>(c, room);
    else narrow ? run_tiles<C, PAIR, 1>(c, room) : run_tiles<C, PAIR, 4>(c, room);
}

Stack stack(const uint8_t* strips, const Weights& how, int rows, int columns) {
    Stack w = {strips, Strips(Layout(how, rows, columns)), rows, columns, -1, SEG};
    const int group = w.at.group;
    if (!(group & (group - 1))) w.shift = __builtin_ctz(unsigned(group));
    if (w.at.groups > 1 && group % SEG) w.span = group % 32 ? 16 : 32;
    return w;
}

}  // namespace

const char* moe_experts_strips_error() { return g_err.c_str(); }

size_t moe_experts_strips_scratch_bytes(int n, int k, int h, int ffn, int m, bool f16) { return Room(n, k, h, ffn, m, f16 ? HALF : PAIR).end; }

int moe_experts_strips(const Weights& how, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                       const float* weight, int k, const float* x, int m, float limit, bool f16, float* y, void* scratch, hipStream_t stream) {
    try {
        if (!supported(Layout(how, ffn, h)) || !supported(Layout(how, h, ffn))) throw std::runtime_error("weights that are not in strips.h");
        if (m < 1 || k < 1 || n < 1 || n > N_MAX) throw std::runtime_error("n has to be 1 .. 1024");
        if (!(limit >= 0.f)) throw std::runtime_error("the limit of the activation is negative");
        if ((reinterpret_cast<uintptr_t>(scratch) | reinterpret_cast<uintptr_t>(x)) & 15) throw std::runtime_error("x and scratch must be aligned to 16 bytes");
        if ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(down)) & 63)
            throw std::runtime_error("gate, up and down must be aligned to 64 bytes");
        const Call c = {stack(gate, how, ffn, h), stack(up, how, ffn, h), stack(down, how, h, ffn), n, k, h, ffn, m, idx, weight, x, limit, y, static_cast<uint8_t*>(scratch), stream};
        const Room room(n, k, h, ffn, m, f16 ? HALF : PAIR);
        const auto go = is_fp8(how.type)                              ? run<FP8>
                        : how.type == NVFP4 || how.type == MXFP4      ? run<FP4>
                        : how.type == IQ4_NL                          ? run<NL4>
                        : c.up.at.bits == 2                           ? run<INT2>
                        : c.up.at.bits == 3                           ? run<INT3>
                        : c.up.at.bits == 4                           ? run<INT4>
                        : c.up.at.bits == 5                           ? run<INT5>
                        : c.up.at.bits == 6                           ? run<INT6>
                                                                      : run<INT8>;
        go(c, room, f16);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
