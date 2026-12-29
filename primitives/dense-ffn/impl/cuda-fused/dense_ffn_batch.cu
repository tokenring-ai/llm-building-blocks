// Many tokens: the products on the tensor cores, in five launches where separate steps take twelve.
//
//   split_x   x * norm weight -> numbers the tensor cores can multiply. Also, for every 256 columns, the sum of x^2 and the sum for the token gate
//   tiles     gate and up side by side in one launch, as partial sums
//   middle    adds the partial sums, divides by the norm, applies the activation, and splits its result the same way
//   tiles     down
//   finish    adds the partial sums, times the token gate, plus the residual
//
// Dividing by the norm only after the products saves waiting for a whole row's sum before any of it can be split.
//
// The numbers a float32 is split into, without loss (`Splitter`):
//   Q8_0, Q4_K   three 8-bit digits, a power of two as scale for 32 columns; products in int32
//   NVFP4        two float16, a power of two for 128 columns; the weights times their FP8 scales are float16 exactly
//   bfloat16     three bfloat16 (one for ffn_bf16)
// A floating-point tensor core truncates when it adds to its accumulator, and over thousands of columns that drifts. So each sum
// over 128 columns starts at zero, and they are added in float32.
#include "dense_ffn_common.cuh"

#include <algorithm>

namespace dense_ffn_cuda_impl {
namespace {

constexpr int SEG = 128;  // columns of a segment, NVFP4

// ---- Splitting ----

// Q8_0, Q4_K: by 8 tokens and 32 columns three digits of 256 bytes, in the order the lanes of a warp take them for mma.m16n8k32; and [8]
// scales followed by [8] sums over the 32 columns. NVFP4: by 8 tokens and segment the fragments for mma.m16n8k16, 16 bytes for each lane and
// product; and 8 scales of 16 words. Bfloat16: [part][tokens][k].
// The few activations of a group of columns beside which the others would lose digits, all of them if the difference is large enough (it
// shows where a huge activation meets only zeros): they are taken out, `v` is 0 then, and the tiles add their products in float32.
struct Large {
    float* value;    // [group][8 tokens][columns]; only what was taken out is written
    uint32_t* mask;  // [group][8 tokens][columns / 32], which ones
};
// A scale below 0: some of the group's numbers were taken out.
struct Pieces {
    uint8_t* number;
    float* scale;
    Large large;
};

// Groups of 8 tokens and of 32 columns, or of a segment.
template <int F>
size_t groups_of(int k, int m) { return F == BF16 ? 0 : size_t(up(m, 8)) * (F == NVFP4 ? up(k, SEG) : k / 32); }
template <int F>
size_t number_bytes(int k, int m, int parts) { return F == BF16 ? size_t(parts) * m * k * 2 : groups_of<F>(k, m) * (F == NVFP4 ? 4096 : 768); }
template <int F>
size_t pieces_bytes(int k, int m, int parts) {
    const size_t large = 8 * (F == NVFP4 ? 4 : 1) * (32 * 4 + 4);
    return (number_bytes<F>(k, m, parts) + groups_of<F>(k, m) * (64 + large) + 255) & ~size_t(255);
}
template <int F>
Pieces carve(uint8_t* p, int k, int m, int parts) {
    const size_t n = groups_of<F>(k, m);
    float* scale = reinterpret_cast<float*>(p + number_bytes<F>(k, m, parts));
    float* value = scale + n * 16;
    return {p, scale, {value, reinterpret_cast<uint32_t*>(value + n * 8 * (F == NVFP4 ? SEG : 32))}};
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
// In how many of the block's 8 groups of 32 a number reaches a 32nd of the warp's peak.
__device__ __forceinline__ int groups_near(float v, float peak) {
    __shared__ float peaks[8];
    __shared__ int part[8][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) peaks[warp] = peak;
    __syncthreads();
    UNROLL for (int w = 0; w < 8; ++w) {
        const int n = __any_sync(0xffffffffu, fabsf(v) >= peaks[w] * 0x1p-5f);
        if (lane == w) part[w][warp] = n;
    }
    __syncthreads();
    int sum = 0;
    UNROLL for (int w = 0; w < 8; ++w) sum += part[warp][w];
    __syncthreads();
    return sum;
}
// A warp has 32 columns. While the largest number is more than TIMES times as large as more than half of those that are not 0, it is taken out
// with what is close to it, and after that 16 times is enough: the group costs its time already. Returns whether there was any.
//
// Only if no more than 4 of the 32 reach a 32nd of the largest: beside numbers that are nearly nothing the ordinary ones are no outliers. Before
// down (TIMES > 32) a token can have so few gates above zero that a group has one to four ordinary numbers and nothing else. So there it is
// instead: only if no more than 4 of the block's 8 groups have a number that reaches a 32nd of it.
template <int TIMES>
__device__ __forceinline__ bool take_large(float& v, float& peak, size_t place, bool there, const Large& out) {
    uint32_t taken = 0;
    const int half = __popc(__ballot_sync(0xffffffffu, v != 0.f)) / 2;
    for (;;) {
        const uint32_t small = __ballot_sync(0xffffffffu, v != 0.f && fabsf(v) < peak * (taken ? 0x1p-4f : 1.f / TIMES));
        bool go = __popc(small) > half && peak <= 3.4e38f;
        if constexpr (TIMES > 32) {
            if (!__syncthreads_or(go)) break;
            go &= groups_near(v, peak) <= 4;
            if (!__syncthreads_or(go)) break;
        } else {
            if (!go || __popc(__ballot_sync(0xffffffffu, fabsf(v) >= peak * 0x1p-5f)) > 4) break;
        }
        const bool large = go && fabsf(v) >= peak * 0.125f;
        taken |= __ballot_sync(0xffffffffu, large);
        if (large) {
            if (there) out.value[place * 32 + (threadIdx.x & 31)] = v;
            v = 0.f;
        }
        peak = warp_max(fabsf(v));
    }
    if (there && (threadIdx.x & 31) == 0) out.mask[place] = taken;
    return taken != 0;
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

// A block's 256 threads have the columns j of token t. PARTS: of bfloat16. TIMES: of integers, see take_large.
template <int F, int PARTS, int TIMES>
__device__ __forceinline__ void split(float v, int j, int t, int k, int m, const Pieces& out) {
    const int lane = threadIdx.x & 31;
    if constexpr (F == BF16) {
        if (j >= k || t >= m) return;
        UNROLL for (int p = 0; p < PARTS; ++p) {
            const __nv_bfloat16 b = __float2bfloat16_rn(v);
            ((__nv_bfloat16*)out.number)[(size_t(p) * m + t) * k + j] = b;
            v -= __bfloat162float(b);
        }
    } else if constexpr (F == NVFP4) {
        // v = (a + b / 2^11) * scale, a and b float16, with the largest a of the segment at least 2^14
        const size_t at = size_t(t / 8) * up(k, SEG) + j / SEG;
        const bool there = j / SEG < up(k, SEG);  // whole warps
        float top = segment_max(fabsf(v));
        const bool large = take_large_of_segment(v, top, at * 8 + t % 8, there, out.large);
        // in two steps, for neither power of two need be a float32
        const int e = top > 0.f && top <= 3.4e38f ? 14 - ilogbf(top) : 0;
        const float whole = scalbnf(v, e);
        const float a = fabsf(whole) < 0x1p-14f ? 0.f : __half2float(__float2half_rn(whole)), b = (whole - a) * 2048.f;
        if (!there) return;
        const int c = j % SEG, u = c % 16;
        uint8_t* to = out.number + (at * 16 + c / 16 * 2) * 256 + (t % 8 * 4 + u % 8 / 2) * 16 + u / 8 * 4;
        ((uint16_t*)to)[u % 2] = __half_as_ushort(__float2half_rn(a));
        ((uint16_t*)(to + 8))[u % 2] = __half_as_ushort(__float2half_rn(b));
        if (c == 0) out.scale[at * 16 + t % 8] = scalbnf(large ? -1.f : 1.f, -e);
    } else {
        // v = X * scale, X a 24-bit integer, the largest |X| at least 2^22; X = d0 * 65536 + d1 * 256 + d2, d0 signed, the others not
        const size_t at = size_t(t / 8) * (k / 32) + j / 32;
        const bool finite = !__any_sync(0xffffffffu, !isfinite(v));
        float peak = warp_max(fabsf(v));
        const bool large = take_large<TIMES>(v, peak, at * 8 + t % 8, j < k, out.large);
        const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
        const int X = min((1 << 23) - 1, int(rintf(scalbnf(v, e))));
        const float scale = finite ? scalbnf(1.f, -e) : NAN;
        if (j >= k) return;  // whole warps
        int sum = X;
        UNROLL for (int o = 16; o; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const int word = lane / 4, byte = ((t % 8 * 4 + word % 4) * 2 + word / 4) * 4 + lane % 4;
        UNROLL for (int d = 0; d < 3; ++d) out.number[(at * 3 + d) * 256 + byte] = uint8_t(X >> (8 * (2 - d)));
        if (lane == 0) {
            out.scale[at * 16 + t % 8] = large ? -scale : scale;
            out.scale[at * 16 + 8 + t % 8] = scale * float(sum);
        }
    }
}

// Sums over a row, one for every 256 columns: [m][up(h, 256)]
struct RowSums {
    float *squares, *gate;  // or null
};

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[8];
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.f;
    UNROLL for (int i = 0; i < 8; ++i) v += part[i];
    __syncthreads();
    return v;
}
// The same number for all lanes of a warp.
__device__ __forceinline__ float row_sum(const float* sums, int t, int blocks) {
    float v = 0.f;
    for (int i = threadIdx.x & 31; i < blocks; i += 32) v += sums[size_t(t) * blocks + i];
    return warp_sum(v);
}

// Grid (h / 256, tokens rounded up to 8): a thread a column.
template <int F, int PARTS>
__global__ void __launch_bounds__(256) split_x(const float* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ token_gate, int h, int m,
                                               Pieces out, RowSums sums) {
    PDL_WAIT();
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    float v = j < h && t < m ? x[size_t(t) * h + j] : 0.f;
    const float square = v * v;
    if (weight && j < h) v *= weight[j];
    split<F, PARTS, 32>(v, j, t, h, m, out);
    if (t >= m) return;
    const size_t at = size_t(t) * gridDim.x + blockIdx.x;
    if (weight) {
        const float s = block_sum(square);
        if (threadIdx.x == 0) sums.squares[at] = s;
    }
    if (token_gate) {
        const float s = block_sum(j < h ? v * token_gate[j] : 0.f);
        if (threadIdx.x == 0) sums.gate[at] = s;
    }
}

// An output of a product: the sum over the splits, and over the bfloat16 parts from the smallest up. sums [splits][parts][m][n]
template <int PARTS>
__device__ __forceinline__ float add_up(const float* sums, int splits, int m, int n, int t, int j) {
    float all = 0.f;
    UNROLL for (int p = PARTS - 1; p >= 0; --p) {
        float v = 0.f;
        for (int s = 0; s < splits; ++s) v += sums[((size_t(s) * PARTS + p) * m + t) * n + j];
        all += v;
    }
    return all;
}

struct Middle {
    int h, ffn, m, splits;
    float eps, gate_global, up_global;
    Activation act;
};

// Grid (ffn / 256, tokens rounded up to 8). gu: the products, first those with gate.
template <int F, int PARTS, bool ROUNDED>
__global__ void __launch_bounds__(256) middle(Middle p, const float* __restrict__ gu, RowSums sums, Pieces out, float* __restrict__ gate_value) {
    PDL_WAIT();
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, blocks = up(p.h, 256);
    float a = 0.f;
    if (t < p.m) {
        const float by = sums.squares ? 1.f / sqrtf(row_sum(sums.squares, t, blocks) / float(p.h) + p.eps) : 1.f;
        if (sums.gate && blockIdx.x == 0 && threadIdx.x < 32) {
            const float c = sigmoid(row_sum(sums.gate, t, blocks) * by);
            if (threadIdx.x == 0) gate_value[t] = c;
        }
        if (j < p.ffn) {
            float g = add_up<PARTS>(gu, p.splits, p.m, p.ffn, t, j) * by;
            float u = add_up<PARTS>(gu + size_t(p.splits) * PARTS * p.m * p.ffn, p.splits, p.m, p.ffn, t, j) * by;
            if constexpr (F == NVFP4) g /= p.gate_global, u /= p.up_global;
            if constexpr (ROUNDED) g = to_bf16(g), u = to_bf16(u);
            a = activate(p.act, g, u);
        }
    }
    // Products of a gate and a value differ by much more than hidden states do; with 32 numbers would be taken out all the time.
    split<F, PARTS, 128>(a, j, t, p.ffn, p.m, out);
}

template <int PARTS, bool ROUNDED>
__global__ void __launch_bounds__(256) finish(const float* __restrict__ sums, int splits, int m, int h, float global, const float* __restrict__ gate_value,
                                              const float* residual, float* y) {
    PDL_WAIT();
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j >= h) return;
    float d = add_up<PARTS>(sums, splits, m, h, t, j) / global;
    if constexpr (ROUNDED) d = to_bf16(d);
    const float c = gate_value ? gate_value[t] : 1.f;
    const size_t at = size_t(t) * h + j;
    y[at] = residual ? fmaf(c, d, residual[at]) : c * d;
}

// ---- Tiles of quantized weights ----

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
// The same for 16 columns of float16.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}

constexpr int T_ROWS = 64, T_STEP = 4;   // rows of a tile; blocks of 32 columns decoded at a time
constexpr int PITCH = T_STEP * 32 + 16;  // bytes of a decoded row; 16 more spread a load over the banks

// Sums start here: 1.5 * 2^23 as float32 bits. A sum below 2^22 then is the float 1.5 * 2^23 + sum,
// which saves the conversion.
constexpr uint32_t BIAS_BITS = 0x4b400000u;
constexpr float BIAS = 12582912.f;

// The three digits' sums of one output put together and scaled. The scale is a power of two, so the biases of all three come off in the first
// step without rounding (it leaves a multiple of 2^16 * scale below 2^36 * scale).
struct Scale {
    float s, s8, s16, bias;
    __device__ __forceinline__ explicit Scale(float scale) : s(scale), s8(256.f * scale), s16(65536.f * scale), bias(BIAS * 65793.f * scale) {}
    __device__ __forceinline__ float operator()(const uint32_t (&c)[3][4], int e) const {
        return fmaf(__uint_as_float(c[2][e]), s, fmaf(__uint_as_float(c[1][e]), s8, fmaf(__uint_as_float(c[0][e]), s16, -bias)));
    }
};

struct Stage {
    uint8_t code[T_ROWS][PITCH];
    float scale[T_STEP][T_ROWS], minus[T_STEP][T_ROWS];
};

// The 64 columns a thread decodes in a step: as loaded, then into shared memory.
template <int F>
struct Raw {
    RawQ8 q8[2];
    uint4 head, q4[2];
    const uint8_t* at;
    int blocks;  // 32-column blocks that exist
};
template <int F>
__device__ __forceinline__ void load(Raw<F>& raw, const uint8_t* row, int b, int nb) {
    raw.blocks = row ? min(2, nb - b) : 0;
    if constexpr (F == Q8_0) {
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
template <int F>
__device__ __forceinline__ void decode(const Raw<F>& raw, int b, int r, Stage& s) {
    const int i = b % T_STEP;
    uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
    if constexpr (F == Q8_0) {
        UNROLL for (int h = 0; h < 2; ++h) {
            uint32_t q[8] = {};
            float d = 0.f;
            if (h < raw.blocks) d = unpack_q8(raw.q8[h], raw.at + 34 * h, q);
            to[2 * h] = make_uint4(q[0], q[1], q[2], q[3]);
            to[2 * h + 1] = make_uint4(q[4], q[5], q[6], q[7]);
            s.scale[i + h][r] = d;
        }
    } else {
        const auto low = [](uint4 v, int sh) {
            return make_uint4(v.x >> sh & 0x0f0f0f0fu, v.y >> sh & 0x0f0f0f0fu, v.z >> sh & 0x0f0f0f0fu, v.w >> sh & 0x0f0f0f0fu);
        };
        to[0] = low(raw.q4[0], 0), to[1] = low(raw.q4[1], 0);
        to[2] = low(raw.q4[0], 4), to[3] = low(raw.q4[1], 4);
        UNROLL for (int h = 0; h < 2; ++h) {
            float d = 0.f, m = 0.f;
            if (raw.blocks > 0) q4k_scale(raw.head, b % 8 + h, d, m);
            s.scale[i + h][r] = d;
            s.minus[i + h][r] = m;
        }
    }
}

// The matrices of a launch, each [n][k]; the tiles of the second come after those of the first.
struct Weights {
    const uint8_t *W[2], *scale8[2];
    int n, k;
};

// 64 rows by 16 * G tokens and the columns of split blockIdx.z, on 2 x 2 warps of 32 rows by 8 G
// tokens. While a step is multiplied, the bytes of the next are on their way.
template <int F, int G>
__global__ void __launch_bounds__(128) tile_codes(Weights w, Pieces x, int m, int splits, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ __align__(16) Stage stage[2];
    const int n = w.n, k = w.k, nb = k / 32, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, down = up(n, T_ROWS), which = blockIdx.x / down;
    const int steps = up(nb, 8), first = steps * int(blockIdx.z) / splits * 8, last = min(nb, steps * int(blockIdx.z + 1) / splits * 8);
    const int r0 = blockIdx.x % down * T_ROWS, t0 = blockIdx.y * 16 * G;

    const int my_row = threadIdx.x / 2, my_half = threadIdx.x % 2 * 2;
    const uint8_t* row = r0 + my_row < n ? w.W[which] + size_t(r0 + my_row) * row_bytes<F>(k) : nullptr;
    const int rows = (warp >> 1) * 32 + (lane >> 2), g0 = t0 / 8 + (warp & 1) * G, groups = up(m, 8);

    float sum[2][G][4];
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int g = 0; g < G; ++g)
            UNROLL for (int c = 0; c < 4; ++c) sum[i][g][c] = 0.f;

    Raw<F> raw;
    load<F>(raw, row, first + my_half, nb);
    decode<F>(raw, first + my_half, my_row, stage[0]);
    int now = 0;
    uint32_t large = 0;  // the steps where numbers of this lane's tokens were taken out
    for (int b0 = first; b0 < last; b0 += T_STEP, now ^= 1) {
        const bool more = b0 + T_STEP < last;
        if (more) load<F>(raw, row, b0 + T_STEP + my_half, nb);
        __syncthreads();
        const Stage& s = stage[now];
        UNROLL for (int i = 0; i < T_STEP; ++i) {
            if (b0 + i >= nb) break;
            uint2 b[G][3];
            float2 scale[G], total[G];
            UNROLL for (int g = 0; g < G; ++g) {
                const bool there = g0 + g < groups;
                const size_t at = size_t(min(g0 + g, groups - 1)) * nb + b0 + i;
                UNROLL for (int d = 0; d < 3; ++d) b[g][d] = there ? reinterpret_cast<const uint2*>(x.number + (at * 3 + d) * 256)[lane] : make_uint2(0, 0);
                scale[g] = reinterpret_cast<const float2*>(x.scale + at * 16)[lane & 3];
                if (scale[g].x < 0.f || scale[g].y < 0.f) large |= 1u << (b0 - first) / T_STEP % 32;
                scale[g] = {fabsf(scale[g].x), fabsf(scale[g].y)};
                if constexpr (F == Q4_K) total[g] = reinterpret_cast<const float2*>(x.scale + at * 16 + 8)[lane & 3];
            }
            UNROLL for (int h = 0; h < 2; ++h) {
                const int r = rows + 16 * h;
                const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                const uint32_t a[4] = {c0[0], c1[0], c0[4], c1[4]};
                const float by[2] = {s.scale[i][r], s.scale[i][r + 8]};
                const float less[2] = {F == Q4_K ? s.minus[i][r] : 0.f, F == Q4_K ? s.minus[i][r + 8] : 0.f};
                UNROLL for (int g = 0; g < G; ++g) {
                    const Scale even(scale[g].x), odd(scale[g].y);
                    uint32_t c[3][4];
                    UNROLL for (int d = 0; d < 3; ++d) {
                        c[d][0] = c[d][1] = c[d][2] = c[d][3] = BIAS_BITS;
                        if (d == 0) mma<true>(c[d], a, b[g][d]);
                        else mma<false>(c[d], a, b[g][d]);
                    }
                    UNROLL for (int e = 0; e < 4; ++e) {
                        const float v = (e & 1 ? odd : even)(c, e);
                        sum[h][g][e] = fmaf(v, by[e >> 1], sum[h][g][e]);
                        if constexpr (F == Q4_K) {
                            sum[h][g][e] = fmaf(e & 1 ? total[g].y : total[g].x, -less[e >> 1], sum[h][g][e]);
                        }
                    }
                }
            }
        }
        if (more) decode<F>(raw, b0 + T_STEP + my_half, my_row, stage[now ^ 1]);
    }
    // What was taken out: the step's weights once more, and a product at a time.
    if (const uint32_t steps = any_step(large)) {
        const int count = up(last - first, T_STEP);
        _Pragma("unroll 1") for (int step = 0; step < count; ++step) {
            if (!(steps >> step % 32 & 1)) continue;
            const int b0 = first + step * T_STEP;
            __syncthreads();
            load<F>(raw, row, b0 + my_half, nb);
            decode<F>(raw, b0 + my_half, my_row, stage[0]);
            __syncthreads();
            const Stage& s = stage[0];
            _Pragma("unroll 1") for (int i = 0; i < min(T_STEP, nb - b0); ++i) {
                uint32_t mask[2 * G], left = 0;
                size_t place[2 * G];
                UNROLL for (int e = 0; e < 2 * G; ++e) {
                    const int g = min(g0 + e / 2, groups - 1);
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
                        code[o] = F == Q8_0 ? float(int8_t(q)) * s.scale[i][r] : fmaf(float(q), s.scale[i][r], -s.minus[i][r]);
                    }
                    UNROLL for (int e = 0; e < 2 * G; ++e)
                        UNROLL for (int o = 0; o < 4; ++o) sum[o / 2][e / 2][o % 2 * 2 + e % 2] = fmaf(code[o], v[e], sum[o / 2][e / 2][o % 2 * 2 + e % 2]);
                }
            }
        }
    }
    float* out = y + (size_t(which) * splits + blockIdx.z) * m * n;
    UNROLL for (int h = 0; h < 2; ++h)
        UNROLL for (int g = 0; g < G; ++g)
            UNROLL for (int e = 0; e < 4; ++e) {
                const int r = r0 + rows + 16 * h + (e >> 1) * 8, t = (g0 + g) * 8 + (lane & 3) * 2 + (e & 1);
                if (r < n && t < m) out[size_t(t) * n + r] = sum[h][g][e];
            }
}

// ---- Tiles of NVFP4, as float16 ----

struct alignas(16) HalfStage {
    uint8_t code[T_ROWS][SEG * 2 + 16];  // 16 more spread a load over the banks
};

// The 64 columns a thread decodes in a segment: as loaded, then into shared memory. Whole pieces of 16 columns.
struct RawFp4 {
    uint2 q[4];
    uint32_t scale8;
};
__device__ __forceinline__ void load(RawFp4& raw, const Weights& w, int which, int r, int j) {
    const size_t at = size_t(r) * w.k + j;
    raw.scale8 = 0;
    if (r < w.n && w.k % 64 == 0) {
        const uint4* p = (const uint4*)(w.W[which] + at / 2);
        const uint4 a = p[0], b = p[1];
        raw.q[0] = {a.x, a.y}, raw.q[1] = {a.z, a.w}, raw.q[2] = {b.x, b.y}, raw.q[3] = {b.z, b.w};
        raw.scale8 = *(const uint32_t*)(w.scale8[which] + at / 16);
        return;
    }
    UNROLL for (int i = 0; i < 4; ++i) {
        const bool there = r < w.n && j + 16 * i < w.k;
        raw.q[i] = there ? ((const uint2*)(w.W[which] + at / 2))[i] : make_uint2(0, 0);
        if (there) raw.scale8 |= uint32_t(w.scale8[which][at / 16 + i]) << (8 * i);
    }
}
__device__ __forceinline__ uint32_t bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ void decode(const RawFp4& raw, int r, int half, HalfStage& s) {
    uint4* to = reinterpret_cast<uint4*>(s.code[r] + half * 128);
    UNROLL for (int i = 0; i < 8; ++i) {  // 8 numbers
        const uint32_t v = i % 2 ? raw.q[i / 2].y : raw.q[i / 2].x;
        const __half2 by = __float2half2_rn(e4m3(raw.scale8 >> (i / 2 * 8) & 255));
        uint32_t h[4];
        UNROLL for (int b = 0; b < 4; ++b) h[b] = bits(__hmul2(e2m1x2(v >> (8 * b) & 255), by));  // exact
        to[i] = make_uint4(h[0], h[1], h[2], h[3]);
    }
}

// The columns of split blockIdx.z. A tile's four warps are ACROSS side by side, each with H times 16 rows and G times 8 tokens. Every warp reads its
// activations itself, and that is most of the memory traffic: for many tokens ACROSS is 4, so that a tile reads each only once.
// While a segment is multiplied, the codes of the next are on their way.
template <int ACROSS, int H, int G>
__global__ void __launch_bounds__(128) tile_half(Weights w, Pieces x, int m, int splits, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ HalfStage stage[2];
    constexpr int P = SEG / 16;  // products in a segment
    static_assert(16 * H * (4 / ACROSS) == T_ROWS, "the warps cover the tile's rows");
    const int n = w.n, k = w.k, segments = up(k, SEG), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, down = up(n, T_ROWS), which = blockIdx.x / down;
    const int first = int(size_t(segments) * blockIdx.z / splits);
    const int last = int(size_t(segments) * (blockIdx.z + 1) / splits);
    const int r0 = blockIdx.x % down * T_ROWS, rows = warp / ACROSS * 16 * H + (lane >> 2);
    const int my_row = threadIdx.x / 2, my_half = threadIdx.x % 2;
    const int g0 = blockIdx.y * ACROSS * G + warp % ACROSS * G, groups = up(m, 8);

    float sum[H][G][4];
    UNROLL for (int h = 0; h < H; ++h)
        UNROLL for (int g = 0; g < G; ++g)
            UNROLL for (int e = 0; e < 4; ++e) sum[h][g][e] = 0.f;

    RawFp4 raw;
    load(raw, w, which, r0 + my_row, first * SEG + my_half * 64);
    decode(raw, my_row, my_half, stage[0]);
    int now = 0;
    uint32_t large = 0;  // the steps where numbers of this lane's tokens were taken out
    for (int seg = first; seg < last; ++seg, now ^= 1) {
        const bool more = seg + 1 < last;
        if (more) load(raw, w, which, r0 + my_row, (seg + 1) * SEG + my_half * 64);
        // all of the segment's activations before the barrier, so that they are waited for once
        uint2 b[P][G][2];
        float2 by[G];
        UNROLL for (int g = 0; g < G; ++g) {
            const bool there = g0 + g < groups;
            const size_t at = size_t(min(g0 + g, groups - 1)) * segments + seg;
            UNROLL for (int i = 0; i < P; ++i) {
                const uint4 v = there ? *reinterpret_cast<const uint4*>(x.number + (at * P + i) * 512 + lane * 16) : make_uint4(0, 0, 0, 0);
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
            if (seg * SEG + i * 16 >= k) break;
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
                UNROLL for (int e = 0; e < 4; ++e) {
                    const float v = fmaf(c[h][g][1][e], 1.f / 2048.f, c[h][g][0][e]);
                    sum[h][g][e] = fmaf(v, e & 1 ? by[g].y : by[g].x, sum[h][g][e]);
                }
        if (more) decode(raw, my_row, my_half, stage[now ^ 1]);
    }
    // What was taken out: the segment's weights once more, and a product at a time.
    if (const uint32_t steps = any_step(large)) {
        _Pragma("unroll 1") for (int seg = first; seg < last; ++seg) {
            if (!(steps >> (seg - first) % 32 & 1)) continue;
            __syncthreads();
            load(raw, w, which, r0 + my_row, seg * SEG + my_half * 64);
            decode(raw, my_row, my_half, stage[0]);
            __syncthreads();
            const HalfStage& s = stage[0];
            _Pragma("unroll 1") for (int word = 0; word < SEG / 32; ++word) {
                uint32_t mask[2 * G], left = 0;
                size_t place[2 * G];
                UNROLL for (int e = 0; e < 2 * G; ++e) {
                    const int g = min(g0 + e / 2, groups - 1);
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
    float* out = y + (size_t(which) * splits + blockIdx.z) * m * n;
    UNROLL for (int h = 0; h < H; ++h)
        UNROLL for (int e = 0; e < 4; ++e) {
            const int r = r0 + rows + 16 * h + (e >> 1) * 8;
            if (r >= n) continue;
            UNROLL for (int g = 0; g < G; ++g) {
                const int t = (g0 + g) * 8 + (lane & 3) * 2 + (e & 1);
                if (t < m) out[size_t(t) * n + r] = sum[h][g][e];
            }
        }
}

// ---- Launching ----

int tile_tokens(int m) { return m <= 16 ? 16 : m <= 32 ? 32 : 64; }

// The columns are split until a processor has 6 tiles.
int tile_splits(int type, int m, int matrices, int n, int k) {
    if (type == BF16) return most_splits_bf16(m, matrices, n, k);
    const int tiles = matrices * up(n, T_ROWS) * up(m, tile_tokens(m));
    const int want = up(attribute(cudaDevAttrMultiProcessorCount) * 6, tiles), most = up(k, 256);
    int splits = std::min(want, most);
    if (type != NVFP4)
        while (most % splits) ++splits;  // equal shares
    return splits;
}

// The products of one launch -> sums [matrix][split][part][m][n]. Returns the splits.
template <int F>
int multiply(const dff_matrix* const* w, int matrices, int n, int k, const Pieces& x, int m, int parts, float* sums, uint8_t* work, cudaStream_t s) {
    const dff_matrix &a = *w[0], &b = *w[matrices - 1];
    if constexpr (F == BF16) {
        const uint16_t* W[2] = {(const uint16_t*)a.W, (const uint16_t*)b.W};
        return tiles_bf16((const uint16_t*)x.number, parts * m, W, matrices, n, k, sums, work, s);
    } else {
        const Weights in = {{(const uint8_t*)a.W, (const uint8_t*)b.W}, {a.scale8, b.scale8}, n, k};
        const int tokens = tile_tokens(m), splits = tile_splits(F, m, matrices, n, k);
        void (*kernel)(Weights, Pieces, int, int, float*);
        if constexpr (F == NVFP4) {
            kernel = tokens == 16 ? tile_half<2, 2, 1> : tokens == 32 ? tile_half<4, 4, 1> : tile_half<4, 4, 2>;
        } else {
            kernel = tokens == 16 ? tile_codes<F, 1> : tokens == 32 ? tile_codes<F, 2> : tile_codes<F, 4>;
        }
        launch(kernel, dim3(matrices * up(n, T_ROWS), up(m, tokens), splits), 128, 0, s, in, x, m, splits, sums);
        return splits;
    }
}

struct Layout {
    size_t x, a, sums, squares, gate, gate_value, work, all;
};
size_t aligned(size_t v) { return (v + 255) & ~size_t(255); }
size_t pieces(int type, int k, int m, int parts) {
    return type == BF16 ? pieces_bytes<BF16>(k, m, parts) : type == NVFP4 ? pieces_bytes<NVFP4>(k, m, parts) : pieces_bytes<Q8_0>(k, m, parts);
}
Layout layout(const dff_block& b, int m, bool rounded) {
    const int parts = b.type != BF16 || rounded ? 1 : 3;
    Layout l;
    size_t at = 0;
    const auto take = [&](size_t& field, size_t bytes) { field = at, at += aligned(bytes); };
    take(l.x, pieces(b.type, b.h, m, parts));
    take(l.a, pieces(b.type, b.ffn, m, parts));
    const size_t wide = size_t(2) * tile_splits(b.type, parts * m, 2, b.ffn, b.h) * b.ffn, tall = size_t(tile_splits(b.type, parts * m, 1, b.h, b.ffn)) * b.h;
    take(l.sums, std::max(wide, tall) * parts * m * 4);  // of gate and up, then of down
    take(l.squares, b.norm_weight ? size_t(m) * up(b.h, 256) * 4 : 0);
    take(l.gate, b.token_gate ? size_t(m) * up(b.h, 256) * 4 : 0);
    take(l.gate_value, b.token_gate ? size_t(m) * 4 : 0);
    take(l.work, b.type == BF16 ? tiles_bf16_work_bytes() : 0);
    l.all = at;
    return l;
}

template <int F, int PARTS, bool ROUNDED>
void run(const Call& c) {
    const dff_block& b = c.b;
    const int m = c.m, m8 = up(m, 8) * 8;
    const Layout l = layout(b, m, ROUNDED);
    const auto floats = [&](size_t at) { return reinterpret_cast<float*>(c.scratch + at); };
    const Pieces x = carve<F>(c.scratch + l.x, b.h, m, PARTS), a = carve<F>(c.scratch + l.a, b.ffn, m, PARTS);
    const RowSums sums = {b.norm_weight ? floats(l.squares) : nullptr, b.token_gate ? floats(l.gate) : nullptr};
    float *products = floats(l.sums), *gate_value = b.token_gate ? floats(l.gate_value) : nullptr;
    uint8_t* work = c.scratch + l.work;

    launch(split_x<F, PARTS>, dim3(up(b.h, 256), m8), 256, 0, c.s, c.x, b.norm_weight, b.token_gate, b.h, m, x, sums);
    const dff_matrix *both[2] = {&b.gate, &b.up}, *down[1] = {&b.down};
    int splits = multiply<F>(both, 2, b.ffn, b.h, x, m, PARTS, products, work, c.s);
    const Middle p = {b.h, b.ffn, m, splits, b.eps, b.gate.global_scale, b.up.global_scale, {b.act, b.limit}};
    launch(middle<F, PARTS, ROUNDED>, dim3(up(b.ffn, 256), m8), 256, 0, c.s, p, products, sums, a, gate_value);
    splits = multiply<F>(down, 1, b.h, b.ffn, a, m, PARTS, products, work, c.s);
    launch(finish<PARTS, ROUNDED>, dim3(up(b.h, 256), m), 256, 0, c.s, products, splits, m, b.h, F == NVFP4 ? b.down.global_scale : 1.f, gate_value, c.residual, c.y);
}

}  // namespace

size_t batch_scratch_bytes(const dff_block& b, int m, bool rounded) { return layout(b, m, rounded).all; }

void batch(const Call& c) {
    if (c.rounded) return run<BF16, 1, true>(c);
    switch (c.b.type) {
        case BF16: return run<BF16, 3, false>(c);
        case Q8_0: return run<Q8_0, 1, false>(c);
        case Q4_K: return run<Q4_K, 1, false>(c);
        default: return run<NVFP4, 1, false>(c);
    }
}

}  // namespace dense_ffn_cuda_impl
