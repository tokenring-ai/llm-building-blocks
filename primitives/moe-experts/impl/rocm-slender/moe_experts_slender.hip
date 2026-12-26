// The experts of a prompt in float16 on the matrix instructions. Interface: moe_experts_slender.h.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine) at 8beb8f65497b: hip_moe_prefill_kq_wmma_kernel and what it uses of
// src/kernels/hip/moe_prefill_kq_hip.hip. impl.json says what was changed and what is from this repository. The block layouts and the
// unpacking of the scales of Q4_K and Q5_K follow ggml (MIT, notice in LICENSE).
//
// - `group` sorts the picks by expert into slots and lists the tiles: up to 64 tokens of one expert.
// - `scale` rounds rows of activations to float16, each row times a power of two.
// - `tile` multiplies 128 rows of weights by the tokens of a tile, 32 columns at a time: weights and activations go through shared
//   memory as float16, the next 32 columns while the last are multiplied. Its blocks stay until there is no work left, and each
//   takes the next piece when it is done with one, because tiles differ in their tokens.
// - `combine` adds up each token's experts in the order of its picks.
#include "moe_experts_slender.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string g_err;

enum { Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14 };
constexpr int N_MAX = 1024;                               // experts
constexpr int TOKENS = 64, ROWS = 128, THREADS = 128;     // of a tile and a piece of work: tokens, rows of weights (or 64 of gate and of up)

using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }
__device__ __forceinline__ int uniform(int v) { return __builtin_amdgcn_readfirstlane(v); }  // the same for all lanes, which the compiler cannot know

// ---- Grouping ----

struct Tile {
    int expert, slot, count;  // tokens slot .. slot + count - 1
};
struct Plan {
    int* counts;    // [4]: tiles, slots, pieces of work handed out of the first and of the second product
    int* slot_of;   // [picks]: a pick's slot, or -1
    int* token_of;  // [picks]: a slot's token
    Tile* tiles;
};

// One block. The slots of an expert's picks are handed out in any order: no result depends on it.
__global__ void __launch_bounds__(N_MAX) group(const int* __restrict__ idx, int picks, int k, int n, Plan out) {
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
    for (int e = me - lane; e < me; ++e) slot += count[e], tile += divide_up(count[e], TOKENS);
    if (lane == 31) waves[wave][0] = slot + c, waves[wave][1] = tile + divide_up(c, TOKENS);
    __syncthreads();
    for (int w = 0; w < wave; ++w) slot += waves[w][0], tile += waves[w][1];
    if (me == N_MAX - 1) {
        out.counts[0] = tile + divide_up(c, TOKENS);
        out.counts[1] = slot + c;
        out.counts[2] = out.counts[3] = 0;
    }
    next[me] = slot;
    for (int i = 0; i < c; i += TOKENS) out.tiles[tile + i / TOKENS] = {me, slot + i, min(TOKENS, c - i)};
    __syncthreads();
    for (int p = me; p < picks; p += N_MAX) {
        const int e = idx[p];
        const bool there = e >= 0 && e < n;
        const int s = there ? atomicAdd(&next[e], 1) : -1;
        out.slot_of[p] = s;
        if (there) out.token_of[s] = p / k;
    }
}

// ---- Activations ----

// A block a row: x = X * power, X float16 with its largest magnitude in [2^13, 2^14). Rows from `*rows` on are left out.
__global__ void __launch_bounds__(256) scale(const float4* __restrict__ x0, int cols, const int* rows, Half8* __restrict__ out0, float* __restrict__ power) {
    __shared__ float most[8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5);
    if (rows && row >= *rows) return;
    const float4* x = x0 + size_t(row) * (cols / 4);
    float peak = 0.f;
    for (int i = tid; i < cols / 4; i += 256) {
        const float4 v = x[i];
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_down(peak, o));
    if (lane == 0) most[wave] = peak;
    __syncthreads();
    peak = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) peak = fmaxf(peak, most[w]);
    const int e = peak > 0.f && isfinite(peak) ? ilogbf(peak) - 13 : 0;
    if (tid == 0) power[row] = scalbnf(1.f, e);
    _Float16* out = reinterpret_cast<_Float16*>(out0) + size_t(row) * cols;
    for (int i = tid; i < cols / 4; i += 256) {
        const float4 v = x[i];
        const _Float16 h[4] = {_Float16(scalbnf(v.x, -e)), _Float16(scalbnf(v.y, -e)), _Float16(scalbnf(v.z, -e)), _Float16(scalbnf(v.w, -e))};
        reinterpret_cast<uint2*>(out)[i] = __builtin_bit_cast(uint2, h);
    }
}

// ---- Blocks ----

template <int N>
struct Words {  // at an even address
    uint32_t w[N];
} __attribute__((packed, aligned(2)));
template <int N>
__device__ __forceinline__ void words(const uint8_t* p, uint32_t* to) {
#pragma unroll
    for (int i = 0; i < N; i += 4) {
        const Words<4> v = *reinterpret_cast<const Words<4>*>(p + 4 * i);
#pragma unroll
        for (int j = 0; j < 4; ++j) to[i + j] = v.w[j];
    }
}
__device__ __forceinline__ uint32_t word(const uint8_t* p) { return reinterpret_cast<const Words<1>*>(p)->w[0]; }
__device__ __forceinline__ float half_at(uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); }

template <int F>
__host__ __device__ constexpr size_t row_bytes(int cols) {
    return F == Q8_0 ? size_t(cols) / 32 * 34 : size_t(cols) / 256 * (F == Q4_K ? 144 : F == Q5_K ? 176 : 210);
}

// 64 columns of a row as they come, of Q6_K 128: what the codes of several times 32 columns share is read once.
template <int F>
struct Raw {
    uint32_t head[F == Q8_0 ? 2 : F == Q6_K ? 3 : 4];  // the two blocks' scales; eight scales of 16 columns and the block's; or what a block begins with
    uint32_t q[F == Q4_K || F == Q5_K ? 8 : 16], high[F == Q5_K || F == Q6_K ? 8 : 1];
};
template <int F>
__device__ __forceinline__ void load(const uint8_t* row, int pair, int cols, Raw<F>& to) {
    if constexpr (F == Q8_0) {
        const uint8_t *a = row + size_t(pair) * 68, *b = pair * 64 + 32 < cols ? a + 34 : a;
        to.head[0] = *reinterpret_cast<const uint16_t*>(a), to.head[1] = *reinterpret_cast<const uint16_t*>(b);
        words<8>(a + 2, to.q), words<8>(b + 2, to.q + 8);
    } else if constexpr (F == Q6_K) {
        if (pair % 2) return;  // is there
        const uint8_t* block = row + size_t(pair / 4) * 210;
        const int half = pair / 2 % 2;
        words<16>(block + 64 * half, to.q), words<8>(block + 128 + 32 * half, to.high);
        to.head[0] = word(block + 192 + 8 * half), to.head[1] = word(block + 196 + 8 * half), to.head[2] = *reinterpret_cast<const uint16_t*>(block + 208);
    } else {
        const uint8_t* block = row + size_t(pair / 4) * (F == Q4_K ? 144 : 176);
        words<4>(block, to.head);
        if constexpr (F == Q5_K) words<8>(block + 16, to.high);
        words<8>(block + (F == Q4_K ? 16 : 48) + 32 * (pair % 4), to.q);
    }
}
__device__ __forceinline__ uint32_t two(float a, float b) {
    const _Float16 h[2] = {_Float16(a), _Float16(b)};
    return __builtin_bit_cast(uint32_t, h);
}
// The first (s = 0) or the second 32 of those columns, in float16.
template <int F>
__device__ __forceinline__ void decode(const Raw<F>& from, int pair, int s, uint32_t (&w)[16]) {
    if constexpr (F == Q8_0) {
        const float scale = half_at(from.head[s]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = from.q[8 * s + i];
            w[2 * i] = two(scale * float(int8_t(v)), scale * float(int8_t(v >> 8)));
            w[2 * i + 1] = two(scale * float(int8_t(v >> 16)), scale * float(int8_t(v >> 24)));
        }
    } else if constexpr (F == Q6_K) {
        const int at = pair % 2 * 4;
        const float d = half_at(from.head[2]);
        const uint32_t scales = from.head[pair % 2] >> (16 * s);
        const float scale[2] = {d * float(int8_t(scales)), d * float(int8_t(scales >> 8))};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = (from.q[8 * s + i] >> at & 0x0f0f0f0fu) | (from.high[i] >> (at + 2 * s) & 0x03030303u) << 4;
            const float f = scale[i / 4];
            w[2 * i] = two(f * float(int(v & 255) - 32), f * float(int(v >> 8 & 255) - 32));
            w[2 * i + 1] = two(f * float(int(v >> 16 & 255) - 32), f * float(int(v >> 24) - 32));
        }
    } else {
        const int part = pair % 4 * 2 + s, sh = part % 4 * 8;
        const uint32_t a = from.head[1] >> sh, b = from.head[2] >> sh, c = from.head[3] >> sh;
        const uint32_t of = part < 4 ? a & 63 : (c & 15) | (a >> 2 & 48), least = part < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
        const float f = half_at(from.head[0]) * float(of), minus = -(half_at(from.head[0] >> 16) * float(least));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t v = from.q[i] >> (4 * s) & 0x0f0f0f0fu;
            if constexpr (F == Q5_K) v |= (from.high[i] >> part & 0x01010101u) << 4;
            w[2 * i] = two(fmaf(f, float(v & 255), minus), fmaf(f, float(v >> 8 & 255), minus));
            w[2 * i + 1] = two(fmaf(f, float(v >> 16 & 255), minus), fmaf(f, float(v >> 24), minus));
        }
    }
}

// ---- Tiles ----

__device__ __forceinline__ Half16 operand(const uint32_t* p) {
    struct Two {
        uint4 a, b;
    } v = {reinterpret_cast<const uint4*>(p)[0], reinterpret_cast<const uint4*>(p)[1]};
    return __builtin_bit_cast(Half16, v);
}

// Rows of `a` (and `b`, in the first product: gate and up) of [n][rows][cols] by the tokens of all tiles.
// First product: x by tokens, times power; out [slot][rows] = silu(gate x) * (up x). Second: x by slots; out [slot][rows], not times power.
// The first two of the four waves take tokens 0 to 31. Lanes l and l + 16 hold row l of the operands, and even and odd tokens' sums.
template <int F, bool GATED>
__global__ void __launch_bounds__(THREADS) tile(const uint8_t* a, const uint8_t* b, int rows, int cols, Plan plan, const _Float16* __restrict__ x,
                                                const float* __restrict__ power, float* __restrict__ out) {
    constexpr int STRIDE = 20;  // 16 words are used: with 4 more the 16 rows of an operand lie in different banks
    __shared__ __align__(16) uint32_t A[2][TOKENS][STRIDE], W[2][ROWS][STRIDE];
    __shared__ int row_of[TOKENS], piece;
    __shared__ float scales[TOKENS];
    constexpr int TAKE = GATED ? ROWS / 2 : ROWS;
    const int tid = threadIdx.x, wave = uniform(tid >> 5), r = tid & 15, odd = tid >> 4 & 1, nb = cols / 32, pieces = divide_up(rows, TAKE);
    const int first = wave / 2 * 32, wn = wave % 2;  // the wave's tokens and rows
    const int token = tid / 2, side = tid % 2;       // the activations this thread brings: 16 columns of a token
    for (;;) {
        if (tid == 0) piece = atomicAdd(plan.counts + (GATED ? 2 : 3), 1);
        __syncthreads();
        const int mine = uniform(piece);
        if (mine >= plan.counts[0] * pieces) return;
        const Tile t = plan.tiles[mine / pieces];
        const int count = uniform(t.count), row0 = mine % pieces * TAKE, row = row0 + tid % TAKE;
        if (tid < count) {
            const int from = GATED ? plan.token_of[t.slot + tid] : t.slot + tid;
            row_of[tid] = from;
            if (GATED) scales[tid] = power[from];
        }
        const uint8_t* weights = (GATED && tid >= TAKE ? b : a) + (size_t(t.expert) * rows + (row < rows ? row : 0)) * row_bytes<F>(cols);
        __syncthreads();
        const bool there = token < count;
        const uint4* acts = reinterpret_cast<const uint4*>(x + size_t(there ? row_of[token] : 0) * cols) + 2 * side;

        Raw<F> raw;
        load<F>(weights, 0, cols, raw);
        uint4 v0 = acts[0], v1 = acts[1];
        const auto stage = [&](int buffer, int c) {  // columns 32 c to 32 c + 31, and what comes after them is on its way
            uint32_t w[16];
            decode<F>(raw, c / 2, c % 2, w);
            uint4* to = reinterpret_cast<uint4*>(W[buffer][tid]);
#pragma unroll
            for (int i = 0; i < 4; ++i) to[i] = make_uint4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
            uint4* at = reinterpret_cast<uint4*>(A[buffer][token]) + 2 * side;
            at[0] = there ? v0 : make_uint4(0, 0, 0, 0), at[1] = there ? v1 : make_uint4(0, 0, 0, 0);
            if (c + 1 >= nb) return;
            v0 = acts[4 * (c + 1)], v1 = acts[4 * (c + 1) + 1];
            if (c % 2) load<F>(weights, (c + 1) / 2, cols, raw);
        };
        stage(0, 0);
        __syncthreads();

        Float8 sum[2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i / 4][i % 4] = Float8(0.f);
        for (int c = 0; c < nb; ++c) {
            const int buffer = c & 1;
            if (c + 1 < nb) stage(buffer ^ 1, c + 1);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                if (first + 16 * g >= count) break;
const Half16 act[2] = {operand(A[buffer][first + 16 * g + r]), operand(A[buffer][first + 16 * g + r] + 8)};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* w = W[buffer][(GATED ? i / 2 * 64 + wn * 32 + i % 2 * 16 : wn * 64 + i * 16) + r];
                    Float8 part = Float8(0.f);
#pragma unroll
                    for (int h = 0; h < 2; ++h) part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(act[h], operand(w + 8 * h), part);
                    sum[g][i] += part;
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int i = 0; i < (GATED ? 2 : 4); ++i) {
                const int to = row0 + wn * TAKE / 2 + i * 16 + r;
                if (to >= rows) break;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int at = first + 16 * g + 2 * j + odd;
                    if (at >= count) break;
                    float v = sum[g][i][j];
                    if (GATED) {
                        const float gate = v * scales[at];
                        v = gate / (1.f + expf(-gate)) * (sum[g][i + 2][j] * scales[at]);
                    }
                    out[size_t(t.slot + at) * rows + to] = v;
                }
            }
        __syncthreads();
    }
}

// Grid (h / 256, m)
__global__ void __launch_bounds__(256) combine(const float* __restrict__ d, const float* __restrict__ power, const int* __restrict__ slot_of,
                                               const float* __restrict__ weight, int k, int h, float* __restrict__ y) {
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (c >= h) return;
    float s = 0.f;
    for (int j = t * k; j < t * k + k; ++j) {
        const int slot = slot_of[j];
        if (slot >= 0) s = fmaf(weight[j], d[size_t(slot) * h + c] * power[slot], s);
    }
    y[size_t(t) * h + c] = s;
}

// ---- Launching ----

struct Layout {  // of the scratch memory, in bytes, each at a multiple of 16
    int picks, tiles;
    size_t list, x, x_power, f, f16, f_power, d, end;
    Layout(int n, int k, int h, int ffn, int m) : picks(m * k), tiles(m * k / TOKENS + std::min(m * k, n)) {
        size_t at = 0;
        const auto take = [&](size_t bytes) { return at += (bytes + 15) & ~size_t(15), at - ((bytes + 15) & ~size_t(15)); };
        const size_t p = picks;
        list = take((4 + 2 * p) * sizeof(int) + tiles * sizeof(Tile));
        x = take(size_t(m) * h * 2), x_power = take(size_t(m) * 4);
        f = take(p * ffn * 4), f16 = take(p * ffn * 2), f_power = take(p * 4);
        d = take(p * h * 4);
        end = at;
    }
};

template <int F>
void run(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx, const float* weight, int k,
         const float* x, int m, float* y, void* scratch, int blocks, hipStream_t s) {
    const Layout l(n, k, h, ffn, m);
    uint8_t* const at = static_cast<uint8_t*>(scratch);
    const auto floats = [&](size_t offset) { return reinterpret_cast<float*>(at + offset); };
    int* const ints = reinterpret_cast<int*>(at + l.list);
    const Plan plan = {ints, ints + 4, ints + 4 + l.picks, reinterpret_cast<Tile*>(ints + 4 + 2 * l.picks)};
    const auto grid = [&](int rows, int take) { return unsigned(std::min<int64_t>(blocks, int64_t(l.tiles) * divide_up(rows, take))); };
    group<<<1, N_MAX, 0, s>>>(idx, l.picks, k, n, plan);
    scale<<<m, 256, 0, s>>>(reinterpret_cast<const float4*>(x), h, nullptr, reinterpret_cast<Half8*>(at + l.x), floats(l.x_power));
    tile<F, true><<<grid(ffn, ROWS / 2), THREADS, 0, s>>>(gate, up, ffn, h, plan, reinterpret_cast<_Float16*>(at + l.x), floats(l.x_power), floats(l.f));
    scale<<<l.picks, 256, 0, s>>>(reinterpret_cast<const float4*>(at + l.f), ffn, plan.counts + 1, reinterpret_cast<Half8*>(at + l.f16), floats(l.f_power));
    tile<F, false><<<grid(h, ROWS), THREADS, 0, s>>>(down, nullptr, h, ffn, plan, reinterpret_cast<_Float16*>(at + l.f16), nullptr, floats(l.d));
    combine<<<dim3(divide_up(h, 256), m), 256, 0, s>>>(floats(l.d), floats(l.f_power), plan.slot_of, weight, k, h, y);
}

}  // namespace

const char* moe_experts_slender_error() { return g_err.c_str(); }

size_t moe_experts_slender_scratch_bytes(int n, int k, int h, int ffn, int m) { return Layout(n, k, h, ffn, m).end; }

int moe_experts_slender_experts_f16(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                                    const float* weight, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream) {
    try {
        const int block = type == Q8_0 ? 32 : 256;
        if (type != Q8_0 && (type < Q4_K || type > Q6_K)) throw std::runtime_error("type 8 (Q8_0), 12 (Q4_K), 13 (Q5_K) or 14 (Q6_K)");
        if (m < 1 || k < 1 || n < 1 || n > N_MAX) throw std::runtime_error("n has to be 1 .. 1024");
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw std::runtime_error("h or ffn is not a whole number of blocks");
        if ((reinterpret_cast<uintptr_t>(scratch) | reinterpret_cast<uintptr_t>(x)) & 15) throw std::runtime_error("x and scratch must be aligned to 16 bytes");
        int device = 0, units = 0;
        if (hipGetDevice(&device) != hipSuccess || hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || units < 1)
            throw std::runtime_error("cannot ask the device for its compute units");
        const auto go = type == Q8_0 ? run<Q8_0> : type == Q4_K ? run<Q4_K> : type == Q5_K ? run<Q5_K> : run<Q6_K>;
        go(gate, up, down, n, h, ffn, idx, weight, k, x, m, y, scratch, 4 * units, stream);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
