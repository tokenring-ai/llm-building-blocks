// Batches with Q8_0, Q4_K and NVFP4 weights, in three launches for the whole step:
//
//   1  `digits` or `halves`: the activations times the norm's scale, taken apart into numbers that the tensor cores multiply without
//      rounding, once for all three matrices; and the sums of their squares, for the norm
//   2  `int_tile` or `half_tile`: 64 rows of one of the matrices by up to 64 tokens, and a share of the columns
//   3  `end` (attention_input_cuda.cu): adds the shares, and does the rest
//
// Q8_0 and Q4_K: the codes are 8-bit integers, an activation is a 24-bit integer in three digits of 8 bits. The products of 32
// columns add up exactly in int32. NVFP4: the weights are float16 without rounding, an activation is the sum of two float16. A
// floating-point tensor core truncates when it adds, which drifts over thousands of columns: so every 128 columns begin a new sum.
#include "blocks.cuh"

#include <algorithm>

namespace attention_input_cuda_impl {
namespace {

constexpr int PIECE = 256;  // columns of a sum of squares, and of a block of the first launch
constexpr int SEG = 128;    // NVFP4: columns of a sum on the tensor cores
constexpr int ROWS = 64;    // of a tile

// The activations for the tiles, by 8 tokens and by 32 columns (integers) or SEG columns (halves): the fragments in the order that
// the lanes of a warp take them, and 16 floats: [8] scales, and for integers [8] sums over the 32 columns.
// The few activations of a group of columns beside which the others would lose digits, all of them if the difference is large enough (it
// shows where a huge activation meets only zeros): they are taken out, `v` is 0 then, and the tiles add their products in float32.
struct Large {
    float* value;    // [group][8 tokens][columns]; only what was taken out is written
    uint32_t* mask;  // [group][8 tokens][columns / 32], which ones
};
// A scale below 0: some of the group's numbers were taken out.
struct Input {
    uint8_t* fragment;
    float* scale;
    Large large;
    float* squares;  // [m][h / PIECE]
};
__host__ __device__ constexpr bool integers(int type) { return type != AI_NVFP4; }
__host__ __device__ constexpr int fragment_bytes(int type) { return integers(type) ? 3 * 256 : 16 * 256; }
__host__ __device__ constexpr int columns(int type) { return integers(type) ? 32 : SEG; }  // of a group
__host__ __device__ constexpr int group_bytes(int type) { return fragment_bytes(type) + 64 + 8 * (columns(type) * 4 + columns(type) / 8); }
size_t groups(int type, int h, int m) { return size_t(up(m, 8)) * up(h, columns(type)); }
Input carve(uint8_t* p, int type, int h, int m) {
    const size_t n = groups(type, h, m);
    float *scale = reinterpret_cast<float*>(p + n * fragment_bytes(type)), *value = scale + n * 16;
    return {p, scale, {value, reinterpret_cast<uint32_t*>(value + n * 8 * columns(type))}, reinterpret_cast<float*>(p + n * group_bytes(type))};
}
size_t input_bytes(int type, int h, int m) { return (groups(type, h, m) * group_bytes(type) + size_t(m) * up(h, PIECE) * 4 + 255) & ~size_t(255); }

__device__ __forceinline__ float warp_max(float v) {
    UNROLL for (int o = 16; o; o /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Over each SEG = 128 threads of a block of 256.
template <class Op>
__device__ __forceinline__ float segment_reduce(float v, Op op) {
    __shared__ float part[8];
    UNROLL for (int o = 16; o; o /= 2) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    const float* s = part + (threadIdx.x >> 7) * 4;
    v = op(op(s[0], s[1]), op(s[2], s[3]));
    __syncthreads();
    return v;
}
__device__ __forceinline__ float segment_max(float v) { return segment_reduce(v, [](float a, float b) { return fmaxf(a, b); }); }
__device__ __forceinline__ float segment_sum(float v) { return segment_reduce(v, [](float a, float b) { return a + b; }); }

// The steps, one bit each, that any of a tile's 128 threads has.
__device__ __forceinline__ uint32_t any_step(uint32_t steps) {
    __shared__ uint32_t part[4];
    if (!__syncthreads_or(steps)) return 0;
    UNROLL for (int o = 16; o; o /= 2) steps |= __shfl_xor_sync(0xffffffffu, steps, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = steps;
    __syncthreads();
    return part[0] | part[1] | part[2] | part[3];
}
// A warp has 32 columns. While the largest number is more than 32 times as large as more than half of those that are not 0, it is taken out
// with what is close to it, and after that 16 times is enough: the group costs its time already. Returns whether there was any.
//
// Only if no more than 4 of the 32 reach a 32nd of the largest: beside numbers that are nearly nothing the ordinary ones are no outliers.
__device__ __forceinline__ bool take_large(float& v, float& peak, size_t place, bool there, const Large& out) {
    uint32_t taken = 0;
    const int half = __popc(__ballot_sync(0xffffffffu, v != 0.f)) / 2;
    for (;;) {
        const uint32_t small = __ballot_sync(0xffffffffu, v != 0.f && fabsf(v) < peak * (taken ? 0x1p-4f : 0x1p-5f));
        if (__popc(small) <= half || __popc(__ballot_sync(0xffffffffu, fabsf(v) >= peak * 0x1p-5f)) > 4 || !(peak <= 3.4e38f)) {
            if (there && (threadIdx.x & 31) == 0) out.mask[place] = taken;
            return taken != 0;
        }
        const bool large = fabsf(v) >= peak * 0.125f;
        taken |= __ballot_sync(0xffffffffu, large);
        if (large) {
            if (there) out.value[place * 32 + (threadIdx.x & 31)] = v;
            v = 0.f;
        }
        peak = warp_max(fabsf(v));
    }
}
// The same for a segment of 128 columns, 8 of them and 2^20. Two float16 have all digits of a number down to 2^-27 of the largest, and few below.
__device__ __forceinline__ bool take_large_of_segment(float& v, float& top, size_t place, bool there, const Large& out) {
    const auto small = [&] { return v != 0.f && top <= 3.4e38f && fabsf(v) < top * 0x1p-20f; };
    const int lane = threadIdx.x & 31, word = threadIdx.x % 128 / 32;
    uint32_t taken = 0;
    bool mine = false;
    if (__syncthreads_or(small())) {
        const float half = segment_sum(v != 0.f ? 0.5f : 0.f);
        for (bool again = true; __syncthreads_or(again);) {
            again = segment_sum(small() ? 1.f : 0.f) > half;
            again &= segment_sum(fabsf(v) >= top * 0x1p-5f ? 1.f : 0.f) <= 8.f;
            const bool large = again && fabsf(v) >= top * 0.125f;
            taken |= __ballot_sync(0xffffffffu, large);
            if (large) {
                if (there) out.value[place * 128 + threadIdx.x % 128] = v;
                v = 0.f;
            }
            mine |= again;
            top = segment_max(fabsf(v));
        }
    }
    if (there && lane == 0) out.mask[place * 4 + word] = taken;
    return mine;
}

// The square sum of the block's 256 activations, a thread each.
__device__ __forceinline__ void put_square(float v, float* to) {
    __shared__ float part[8];
    v *= v;
    UNROLL for (int o = 16; o; o /= 2) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        UNROLL for (int i = 1; i < 8; ++i) v += part[i];
        *to = v;
    }
}

// Grid (h / 256, tokens rounded up to 8). A warp has a token and 32 columns: x = X * scale, X a 24-bit integer and scale a power of
// two, the largest |X| at least 2^22; X = d0 * 65536 + d1 * 256 + d2, d0 signed, the others not.
__global__ void __launch_bounds__(256) digits(const float* __restrict__ x, const float* __restrict__ norm, int h, int m, Input out) {
    PDL_WAIT();
    const int lane = threadIdx.x & 31, t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    const float raw = j < h && t < m ? x[size_t(t) * h + j] : 0.f;
    const size_t at = size_t(t / 8) * (h / 32) + j / 32;
    float v = j < h ? raw * norm[j] : 0.f, peak = warp_max(fabsf(v));
    const bool finite = !__any_sync(0xffffffffu, !isfinite(v)), large = take_large(v, peak, at * 8 + t % 8, j < h, out.large);
    const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0), X = min((1 << 23) - 1, int(rintf(scalbnf(v, e))));
    const float scale = finite ? scalbnf(1.f, -e) : NAN;
    if (j < h) {  // whole warps
        int sum = X;
        UNROLL for (int o = 16; o; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const int word = lane / 4, byte = ((t % 8 * 4 + word % 4) * 2 + word / 4) * 4 + lane % 4;
        UNROLL for (int d = 0; d < 3; ++d) out.fragment[(at * 3 + d) * 256 + byte] = uint8_t(X >> (8 * (2 - d)));
        if (lane == 0) {
            out.scale[at * 16 + t % 8] = large ? -scale : scale;
            out.scale[at * 16 + 8 + t % 8] = scale * float(sum);
        }
    }
    if (t < m) put_square(raw, out.squares + size_t(t) * up(h, PIECE) + blockIdx.x);
}

// The same grid, a thread a column: x = (a + b / 2^11) * scale, a and b float16 and scale a power of two for SEG columns, with
// their largest a at least 2^14.
__global__ void __launch_bounds__(256) halves(const float* __restrict__ x, const float* __restrict__ norm, int h, int m, Input out) {
    PDL_WAIT();
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, c = j % SEG;
    const float raw = j < h && t < m ? x[size_t(t) * h + j] : 0.f;
    const size_t at = size_t(t / 8) * up(h, SEG) + j / SEG;
    const bool there = j / SEG < up(h, SEG);  // whole warps
    float v = j < h ? raw * norm[j] : 0.f, top = segment_max(fabsf(v));
    const bool large = take_large_of_segment(v, top, at * 8 + t % 8, there, out.large);
    // in two steps, for neither power of two need be a float32
    const int e = top > 0.f && top <= 3.4e38f ? 14 - ilogbf(top) : 0;
    const float a = scalbnf(v, e), first = fabsf(a) < 0x1p-14f ? 0.f : __half2float(__float2half_rn(a));
    if (there) {
        const int token = t % 8, u = c % 16, lane = token * 4 + u % 8 / 2;  // a lane has a quarter of each half of 16 columns
        uint16_t* to = reinterpret_cast<uint16_t*>(out.fragment + (at * 16 + c / 16 * 2) * 256 + lane * 16 + u / 8 * 4) + u % 2;
        to[0] = __half_as_ushort(__float2half_rn(first));
        to[4] = __half_as_ushort(__float2half_rn((a - first) * 2048.f));
        if (c == 0) out.scale[at * 16 + token] = scalbnf(large ? -1.f : 1.f, -e);
    }
    if (t < m) put_square(raw, out.squares + size_t(t) * up(h, PIECE) + blockIdx.x);
}

// ---- Tiles of integers ----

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
#endif
}

constexpr int STEP = 4;                // blocks of 32 columns decoded at a time
constexpr int PITCH = STEP * 32 + 16;  // bytes of a decoded row; 16 more spread a load over the banks

// Sums start here: 1.5 * 2^23 as float32 bits. A sum below 2^22 then is the float 1.5 * 2^23 + sum,
// which saves the conversion.
constexpr uint32_t BIAS_BITS = 0x4b400000u;
constexpr float BIAS = 12582912.f;

// The digits' sums of one output put together and scaled. The scale is a power of two, so the biases of all three come off in the
// first step without rounding (it leaves a multiple of 2^16 * scale below 2^36 * scale).
struct Scale {
    float s, s8, s16, bias;
    __device__ __forceinline__ explicit Scale(float scale) : s(scale), s8(256.f * scale), s16(65536.f * scale), bias(BIAS * 65793.f * scale) {}
    __device__ __forceinline__ float operator()(const uint32_t (&c)[3][4], int e) const {
        return fmaf(__uint_as_float(c[2][e]), s, fmaf(__uint_as_float(c[1][e]), s8, fmaf(__uint_as_float(c[0][e]), s16, -bias)));
    }
};

struct IntStage {
    uint8_t code[ROWS][PITCH];
    float scale[STEP][ROWS], minus[STEP][ROWS];
};

// The 64 columns a thread decodes in a step: as loaded, then into shared memory.
struct IntRaw {
    RawQ8 q8[2];
    uint4 head, q4[2];
    const uint8_t* at;
    int blocks;  // 32-column blocks that exist
};
template <int TYPE>
__device__ __forceinline__ void load(IntRaw& raw, const uint8_t* row, int b, int nb) {
    raw.blocks = row ? min(2, nb - b) : 0;
    if constexpr (TYPE == AI_Q8_0) {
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
template <int TYPE>
__device__ __forceinline__ void decode(const IntRaw& raw, int b, int r, IntStage& s) {
    const int i = b % STEP;
    uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
    if constexpr (TYPE == AI_Q8_0) {
        UNROLL for (int g = 0; g < 2; ++g) {
            uint32_t q[8] = {};
            float d = 0.f;
            if (g < raw.blocks) d = unpack_q8(raw.q8[g], raw.at + 34 * g, q);
            to[2 * g] = make_uint4(q[0], q[1], q[2], q[3]);
            to[2 * g + 1] = make_uint4(q[4], q[5], q[6], q[7]);
            s.scale[i + g][r] = d;
        }
    } else {
        const auto low = [](uint4 v, int sh) {
            return make_uint4(v.x >> sh & 0x0f0f0f0fu, v.y >> sh & 0x0f0f0f0fu, v.z >> sh & 0x0f0f0f0fu, v.w >> sh & 0x0f0f0f0fu);
        };
        to[0] = low(raw.q4[0], 0), to[1] = low(raw.q4[1], 0);
        to[2] = low(raw.q4[0], 4), to[3] = low(raw.q4[1], 4);
        UNROLL for (int g = 0; g < 2; ++g) {
            float d = 0.f, m = 0.f;
            if (raw.blocks > 0) q4k_scale(raw.head, b % 8 + g, d, m);
            s.scale[i + g][r] = d;
            s.minus[i + g][r] = m;
        }
    }
}

// Grid (tiles of all three matrices, tokens / (16 G), splits). 64 rows by 16 * G tokens and the columns of split blockIdx.z, on
// 2 x 2 warps of 32 rows by 8 G tokens. While a step is multiplied, the bytes of the next are on their way.
template <int TYPE, int G>
__global__ void __launch_bounds__(128) int_tile(const Layer l, Input x, int m, int splits, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ __align__(16) IntStage stage[2];
    int which, r0;
    stack_at(l, ROWS, blockIdx.x, which, r0);
    const int n = l.rows[which], nb = l.h / 32, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int steps = up(nb, 8), first = steps * int(blockIdx.z) / splits * 8, last = min(nb, steps * int(blockIdx.z + 1) / splits * 8);
    const int t0 = blockIdx.y * 16 * G;

    const int my_row = threadIdx.x / 2, my_half = threadIdx.x % 2 * 2;
    const uint8_t* row = r0 + my_row < n ? l.W[which] + size_t(r0 + my_row) * row_bytes(TYPE, l.h) : nullptr;
    const int rows = (warp >> 1) * 32 + (lane >> 2), g0 = t0 / 8 + (warp & 1) * G, all = up(m, 8);

    float sum[2][G][4];
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int g = 0; g < G; ++g)
            UNROLL for (int c = 0; c < 4; ++c) sum[i][g][c] = 0.f;

    IntRaw raw;
    load<TYPE>(raw, row, first + my_half, nb);
    decode<TYPE>(raw, first + my_half, my_row, stage[0]);
    int now = 0;
    uint32_t large = 0;  // the steps where numbers of this lane's tokens were taken out
    for (int b0 = first; b0 < last; b0 += STEP, now ^= 1) {
        const bool more = b0 + STEP < last;
        if (more) load<TYPE>(raw, row, b0 + STEP + my_half, nb);
        __syncthreads();
        const IntStage& s = stage[now];
        UNROLL for (int i = 0; i < STEP; ++i) {
            if (b0 + i >= nb) break;
            uint2 b[G][3];
            float2 scale[G], total[G];
            UNROLL for (int g = 0; g < G; ++g) {
                const bool there = g0 + g < all;
                const size_t at = size_t(min(g0 + g, all - 1)) * nb + b0 + i;
                UNROLL for (int d = 0; d < 3; ++d)
                    b[g][d] = there ? reinterpret_cast<const uint2*>(x.fragment + (at * 3 + d) * 256)[lane] : make_uint2(0, 0);
                scale[g] = reinterpret_cast<const float2*>(x.scale + at * 16)[lane & 3];
                if (scale[g].x < 0.f || scale[g].y < 0.f) large |= 1u << (b0 - first) / STEP % 32;
                scale[g] = {fabsf(scale[g].x), fabsf(scale[g].y)};
                if (TYPE == AI_Q4_K) total[g] = reinterpret_cast<const float2*>(x.scale + at * 16 + 8)[lane & 3];
            }
            UNROLL for (int h = 0; h < 2; ++h) {
                const int r = rows + 16 * h;
                const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                const uint32_t a[4] = {c0[0], c1[0], c0[4], c1[4]};
                const float w[2] = {s.scale[i][r], s.scale[i][r + 8]};
                const float less[2] = {TYPE == AI_Q4_K ? s.minus[i][r] : 0.f, TYPE == AI_Q4_K ? s.minus[i][r + 8] : 0.f};
                UNROLL for (int g = 0; g < G; ++g) {
                    const Scale even(scale[g].x), odd(scale[g].y);
                    uint32_t c[3][4];
                    UNROLL for (int d = 0; d < 3; ++d) c[d][0] = c[d][1] = c[d][2] = c[d][3] = BIAS_BITS;
                    mma<true>(c[0], a, b[g][0]);
                    mma<false>(c[1], a, b[g][1]);
                    mma<false>(c[2], a, b[g][2]);
                    UNROLL for (int e = 0; e < 4; ++e) {
                        const float v = (e & 1 ? odd : even)(c, e);
                        sum[h][g][e] = fmaf(v, w[e >> 1], sum[h][g][e]);
                        if (TYPE == AI_Q4_K) sum[h][g][e] = fmaf(e & 1 ? total[g].y : total[g].x, -less[e >> 1], sum[h][g][e]);
                    }
                }
            }
        }
        if (more) decode<TYPE>(raw, b0 + STEP + my_half, my_row, stage[now ^ 1]);
    }
    // What was taken out: the step's weights once more, and a product at a time.
    if (const uint32_t steps = any_step(large)) {
        const int count = up(last - first, STEP);
        _Pragma("unroll 1") for (int step = 0; step < count; ++step) {
            if (!(steps >> step % 32 & 1)) continue;
            const int b0 = first + step * STEP;
            __syncthreads();
            load<TYPE>(raw, row, b0 + my_half, nb);
            decode<TYPE>(raw, b0 + my_half, my_row, stage[0]);
            __syncthreads();
            const IntStage& s = stage[0];
            _Pragma("unroll 1") for (int i = 0; i < min(STEP, nb - b0); ++i) {
                uint32_t mask[2 * G], left = 0;
                size_t place[2 * G];
                UNROLL for (int e = 0; e < 2 * G; ++e) {
                    const int g = min(g0 + e / 2, all - 1);
                    place[e] = (size_t(g) * nb + b0 + i) * 8 + (lane & 3) * 2 + e % 2;
                    mask[e] = x.large.mask[place[e]];
                }
                UNROLL for (int e = 0; e < 2 * G; ++e) left |= mask[e];
                for (; left; left &= left - 1) {
                    const int c = __ffs(left) - 1;
                    float v[2 * G], code[4];
                    UNROLL for (int e = 0; e < 2 * G; ++e) v[e] = mask[e] >> c & 1 ? x.large.value[place[e] * 32 + c] : 0.f;
                    UNROLL for (int o = 0; o < 4; ++o) {
                        const int r = rows + 8 * o;
                        const uint8_t q = s.code[r][i * 32 + c];
                        code[o] = TYPE == AI_Q8_0 ? float(int8_t(q)) * s.scale[i][r] : fmaf(float(q), s.scale[i][r], -s.minus[i][r]);
                    }
                    UNROLL for (int e = 0; e < 2 * G; ++e)
                        UNROLL for (int o = 0; o < 4; ++o) sum[o / 2][e / 2][o % 2 * 2 + e % 2] = fmaf(code[o], v[e], sum[o / 2][e / 2][o % 2 * 2 + e % 2]);
                }
            }
        }
    }
    float* out = y + size_t(blockIdx.z) * m * l.all + l.base[which] + r0;
    UNROLL for (int h = 0; h < 2; ++h)
        UNROLL for (int g = 0; g < G; ++g)
            UNROLL for (int e = 0; e < 4; ++e) {
                const int r = rows + 16 * h + (e >> 1) * 8, t = (g0 + g) * 8 + (lane & 3) * 2 + (e & 1);
                if (r0 + r < n && t < m) out[size_t(t) * l.all + r] = sum[h][g][e];
            }
}

// ---- Tiles of float16 ----

// c += a (16 rows, 16 columns) . b (8 columns); the fragments as in the PTX manual for mma.m16n8k16.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#endif
}

struct alignas(16) HalfStage {
    uint8_t code[ROWS][8 * 32 + 16];  // 16 more spread a load over the banks
};

// The 64 columns a thread decodes in a segment: as loaded, then into shared memory.
struct HalfRaw {
    uint4 q[2];
    uint32_t scale;
};
__device__ __forceinline__ void load(HalfRaw& raw, const Layer& l, int which, int r, int j) {
    const int valid = r < l.rows[which] ? l.h - j : 0;
    const uint8_t* p = l.W[which] + (size_t(r) * l.h + j) / 2;
    raw.q[0] = load_codes(p, valid / 2);
    raw.q[1] = load_codes(p + 16, valid / 2 - 16);
    const uint8_t* s = l.scale[which] + (size_t(r) * l.h + j) / 16;
    raw.scale = 0;
    if (l.h % 64 == 0) {
        if (valid > 0) raw.scale = *reinterpret_cast<const uint32_t*>(s);
    } else {
        UNROLL for (int i = 0; i < 4; ++i)
            if (16 * i < valid) raw.scale |= uint32_t(s[i]) << (8 * i);
    }
}
__device__ __forceinline__ void decode(const HalfRaw& raw, int r, int half, HalfStage& s) {
    uint4* to = reinterpret_cast<uint4*>(s.code[r] + half * 128);
    UNROLL for (int i = 0; i < 8; ++i) {  // 8 numbers
        const uint4 q = raw.q[i / 4];
        const uint32_t v = i % 4 == 0 ? q.x : i % 4 == 1 ? q.y : i % 4 == 2 ? q.z : q.w;
        const __half2 by = __float2half2_rn(e4m3(raw.scale >> (i / 2 * 8) & 255));
        uint32_t w[4];
        UNROLL for (int b = 0; b < 4; ++b) {
            const __half2 both = __hmul2(e2m1x2(v >> (8 * b) & 255), by);  // exact
            w[b] = *reinterpret_cast<const uint32_t*>(&both);
        }
        to[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// The same grid. 128 threads, each decoding 64 columns of a row. The four warps are ACROSS side by side, each with H times 16 rows
// and G times 8 tokens. Every warp reads its activations itself, and that is most of the memory traffic: for many tokens ACROSS
// is 4, so that a tile reads each only once.
template <int ACROSS, int H, int G>
__global__ void __launch_bounds__(128) half_tile(const Layer l, Input x, int m, int splits, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ HalfStage stage[2];
    constexpr int P = SEG / 16;
    static_assert(16 * H * (4 / ACROSS) == ROWS, "the warps cover the tile's rows");
    int which, r0;
    stack_at(l, ROWS, blockIdx.x, which, r0);
    const int n = l.rows[which], segments = up(l.h, SEG), lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int first = int(size_t(segments) * blockIdx.z / splits), last = int(size_t(segments) * (blockIdx.z + 1) / splits);
    const int rows = warp / ACROSS * 16 * H + (lane >> 2), my_row = threadIdx.x / 2, my_half = threadIdx.x % 2;
    const int g0 = blockIdx.y * ACROSS * G + warp % ACROSS * G, all = up(m, 8);

    float sum[H][G][4];
    UNROLL for (int h = 0; h < H; ++h)
        UNROLL for (int g = 0; g < G; ++g)
            UNROLL for (int e = 0; e < 4; ++e) sum[h][g][e] = 0.f;

    HalfRaw raw;
    load(raw, l, which, r0 + my_row, first * SEG + my_half * 64);
    decode(raw, my_row, my_half, stage[0]);
    int now = 0;
    uint32_t large = 0;  // the steps where numbers of this lane's tokens were taken out
    for (int seg = first; seg < last; ++seg, now ^= 1) {
        const bool more = seg + 1 < last;
        if (more) load(raw, l, which, r0 + my_row, (seg + 1) * SEG + my_half * 64);
        // all of the segment's activations before the barrier, so that they are waited for once
        uint2 b[P][G][2];
        float2 by[G];
        UNROLL for (int g = 0; g < G; ++g) {
            const bool there = g0 + g < all;
            const size_t at = size_t(min(g0 + g, all - 1)) * segments + seg;
            UNROLL for (int i = 0; i < P; ++i) {
                const uint4 v = there ? *reinterpret_cast<const uint4*>(x.fragment + (at * P + i) * 512 + lane * 16) : make_uint4(0, 0, 0, 0);
                b[i][g][0] = make_uint2(v.x, v.y), b[i][g][1] = make_uint2(v.z, v.w);
            }
            by[g] = reinterpret_cast<const float2*>(x.scale + at * 16)[lane & 3];
            if (by[g].x < 0.f || by[g].y < 0.f) large |= 1u << (seg - first) % 32;
            by[g] = {fabsf(by[g].x), fabsf(by[g].y)};
        }
        __syncthreads();
        const HalfStage& s = stage[now];
        float c[H][G][2][4];
        UNROLL for (int h = 0; h < H; ++h)
            UNROLL for (int g = 0; g < G; ++g)
                UNROLL for (int p = 0; p < 2; ++p)
                    UNROLL for (int e = 0; e < 4; ++e) c[h][g][p][e] = 0.f;
        UNROLL for (int i = 0; i < P; ++i) {
            if (seg * SEG + i * 16 >= l.h) break;
            UNROLL for (int h = 0; h < H; ++h) {
                const int r = rows + 16 * h;
                const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                const uint32_t a[4] = {c0[0], c1[0], c0[4], c1[4]};
                UNROLL for (int g = 0; g < G; ++g)
                    UNROLL for (int p = 0; p < 2; ++p) mma(c[h][g][p], a, b[i][g][p]);
            }
        }
        UNROLL for (int g = 0; g < G; ++g)
            UNROLL for (int h = 0; h < H; ++h)
                UNROLL for (int e = 0; e < 4; ++e)
                    sum[h][g][e] = fmaf(fmaf(c[h][g][1][e], 1.f / 2048.f, c[h][g][0][e]), e & 1 ? by[g].y : by[g].x, sum[h][g][e]);
        if (more) decode(raw, my_row, my_half, stage[now ^ 1]);
    }
    // What was taken out: the segment's weights once more, and a product at a time.
    if (const uint32_t steps = any_step(large)) {
        _Pragma("unroll 1") for (int seg = first; seg < last; ++seg) {
            if (!(steps >> (seg - first) % 32 & 1)) continue;
            __syncthreads();
            load(raw, l, which, r0 + my_row, seg * SEG + my_half * 64);
            decode(raw, my_row, my_half, stage[0]);
            __syncthreads();
            const HalfStage& s = stage[0];
            _Pragma("unroll 1") for (int word = 0; word < SEG / 32; ++word) {
                uint32_t mask[2 * G], left = 0;
                size_t place[2 * G];
                UNROLL for (int e = 0; e < 2 * G; ++e) {
                    const int g = min(g0 + e / 2, all - 1);
                    place[e] = (size_t(g) * segments + seg) * 8 + (lane & 3) * 2 + e % 2;
                    mask[e] = x.large.mask[place[e] * (SEG / 32) + word];
                }
                UNROLL for (int e = 0; e < 2 * G; ++e) left |= mask[e];
                for (; left; left &= left - 1) {
                    const int bit = __ffs(left) - 1, c = word * 32 + bit;
                    float v[2 * G], code[2 * H];
                    UNROLL for (int e = 0; e < 2 * G; ++e) v[e] = mask[e] >> bit & 1 ? x.large.value[place[e] * SEG + c] : 0.f;
                    UNROLL for (int o = 0; o < 2 * H; ++o) code[o] = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(s.code[rows + 8 * o])[c]));
                    UNROLL for (int e = 0; e < 2 * G; ++e)
                        UNROLL for (int o = 0; o < 2 * H; ++o) sum[o / 2][e / 2][o % 2 * 2 + e % 2] = fmaf(code[o], v[e], sum[o / 2][e / 2][o % 2 * 2 + e % 2]);
                }
            }
        }
    }
    float* out = y + size_t(blockIdx.z) * m * l.all + l.base[which] + r0;
    UNROLL for (int h = 0; h < H; ++h)
        UNROLL for (int e = 0; e < 4; ++e) {
            const int r = rows + 16 * h + (e >> 1) * 8;
            if (r0 + r >= n) continue;
            UNROLL for (int g = 0; g < G; ++g) {
                const int t = (g0 + g) * 8 + (lane & 3) * 2 + (e & 1);
                if (t < m) out[size_t(t) * l.all + r] = sum[h][g][e] * l.last[which];
            }
        }
}

// ---- Launches ----

int tile_tokens(int m) { return m <= 16 ? 16 : m <= 32 ? 32 : 64; }

// Into how many parts the columns are split: until a processor has 6 tiles.
int splits_of(const Layer& l, int type, int m) {
    const int tiles = stack_tiles(l, ROWS) * up(m, tile_tokens(m)), want = up(processors() * 6, tiles), most = up(l.h, 256);
    int splits = std::min(want, most);
    if (integers(type))
        while (most % splits) ++splits;  // equal shares
    return splits;
}

}  // namespace

size_t tiles_bytes(const Layer& l, int type, int m) {
    size_t most = 16;
    const auto with = [&](int tokens) { most = std::max(most, size_t(splits_of(l, type, tokens)) * tokens * l.all * 4); };
    with(m), with(std::min(m, 16)), with(std::min(m, 32));  // a smaller batch may be split into more parts
    for (int tokens = 64; tokens < m; tokens += 64) with(tokens);
    return input_bytes(type, l.h, m) + most;
}

void tiles(const Call& c) {
    const Layer& l = c.l;
    const int m = c.m, tokens = tile_tokens(m), splits = splits_of(l, c.type, m);
    const Input in = carve(c.room, c.type, l.h, m);
    float* sums = reinterpret_cast<float*>(c.room + input_bytes(c.type, l.h, m));
    launch(integers(c.type) ? digits : halves, dim3(up(l.h, PIECE), up(m, 8) * 8), 256, 0, c.s, c.x, l.norm, l.h, m, in);
    const auto pick = [&](auto* small, auto* middle, auto* large) { return tokens == 16 ? small : tokens == 32 ? middle : large; };
    const auto kernel = c.type == AI_Q8_0   ? pick(int_tile<AI_Q8_0, 1>, int_tile<AI_Q8_0, 2>, int_tile<AI_Q8_0, 4>)
                        : c.type == AI_Q4_K ? pick(int_tile<AI_Q4_K, 1>, int_tile<AI_Q4_K, 2>, int_tile<AI_Q4_K, 4>)
                                            : pick(half_tile<2, 2, 1>, half_tile<4, 4, 1>, half_tile<4, 4, 2>);
    launch(kernel, dim3(stack_tiles(l, ROWS), up(m, tokens), splits), 128, 0, c.s, l, in, m, splits, sums);
    finish(c, sums, splits, 1, in.squares, up(l.h, PIECE));
}

}  // namespace attention_input_cuda_impl
