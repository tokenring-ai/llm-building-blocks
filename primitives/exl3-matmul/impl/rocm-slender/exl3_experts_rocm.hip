// EXL3 experts: silu(gate x) * (up x) through down, the weights decoded in registers.
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine, src/kernels/cuda/exl3_kernels.cu and exl3_prefill_fused.cuh, the parts for HIP, at
// 8beb8f65497b3e66a1e33a1fd04ebd2249c69ae8).
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
// The codebook, the reading of the states and the order in a tile are ExLlamaV3's: Copyright (c) 2025 Turboderp (MIT). `make_plan`, `combine` and the
// shuffles are from this repository's moe-experts/rocm-grouped: Copyright (c) 2026 Mark Dierolf (MIT). See LICENSE.
//
// A lane reads what is its own of a tile with one load: a wave takes 4 tiles that are side by side, 8 lanes each, or 8 tiles with 4 lanes each if
// a tile has an odd number of words for 8. The bits before its own come from the lane before, by a shuffle in registers.
// - Few picks: each by itself. float16 dot products; the activations are the same for a whole wave.
// - More: the picks sorted by expert, up to 16 rows (`rows16`) or 64 (`rows64`) against the same decoded weights on the matrix instructions (WMMA), whose
//   operands the weights reach through shared memory. The block that ends gate and up also gates and rotates what down reads.
#include "exl3_experts_rocm.h"

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace {

thread_local std::string error_text;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ bool in_pool(int e, int pool) { return e >= 0 && e < pool; }
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O>
__device__ __forceinline__ float across(float x) {
    const unsigned u = __builtin_bit_cast(unsigned, x);
    unsigned r;
    if constexpr (O == 1) r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    else if constexpr (O == 2) r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    else if constexpr (O == 4) r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    else if constexpr (O == 8) r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    else r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    return __builtin_bit_cast(float, r);
}

// ---- weights

template <int B>
constexpr int LANES = B % 2 ? 4 : 8;  // of a tile
template <int B>
constexpr int TILES = 32 / LANES<B>;  // side by side, for a wave
template <int B>
struct Pack {
    static constexpr int COUNT = 4 * B / LANES<B>;
    uint32_t w[COUNT];
};
// A lane's own words of the tiles that start at `tiles`
template <int B>
__device__ __forceinline__ Pack<B> load_pack(const uint32_t* tiles) {
    return reinterpret_cast<const Pack<B>*>(tiles)[threadIdx.x & 31];
}

// Two weights as two float16. The bytes of the state times 0x83DCD12D are added to 0x6400, which makes it the bits of the float16 1024 + sum.
__device__ __forceinline__ uint32_t codebook(uint32_t s0, uint32_t s1) {
    const uint32_t a = __builtin_amdgcn_udot4((s0 & 0xffffu) * 0x83DCD12Du, 0x01010101u, 0x6400u, false);
    const uint32_t b = __builtin_amdgcn_udot4((s1 & 0xffffu) * 0x83DCD12Du, 0x01010101u, 0x6400u, false);
    const uint32_t v = __builtin_amdgcn_perm(b, a, 0x05040100u);
    const Half2 scale = __builtin_bit_cast(Half2, 0x1EEE1EEEu), offset = __builtin_bit_cast(Half2, 0xC931C931u);
    return __builtin_bit_cast(uint32_t, __builtin_elementwise_fma(__builtin_bit_cast(Half2, v), scale, offset));
}

// Lower half: the 16 bits that end at bit END (first bits are high bits) of w, which follows `before`
template <int END, int B>
__device__ __forceinline__ uint32_t state(const Pack<B>& u, uint32_t before) {
    constexpr int i = (END - 1) / 32, shift = 31 - (END - 1) % 32;
    if constexpr (shift <= 16) return u.w[i] >> shift;
    else return __builtin_amdgcn_alignbit(i ? u.w[i - (i > 0)] : before, u.w[i], shift);
}

// The STEP-th 8 weights of a lane: left[0] of inputs i, i + 1 and left[1] of i + 8, i + 9, with i = STEP % 4 * 2; right the same, 8 outputs further.
struct Weights {
    uint32_t left[2], right[2];
};
template <int B, int STEP>
__device__ __forceinline__ Weights decode(const Pack<B>& u, uint32_t before) {
    constexpr int at = STEP * 4 * B;
    const auto s = [&](auto j) { return state<at + (decltype(j)::value + 1) * B / 2, B>(u, before); };
    Weights w;
    w.left[0] = codebook(s(std::integral_constant<int, 0>()), s(std::integral_constant<int, 1>()));
    w.left[1] = codebook(s(std::integral_constant<int, 2>()), s(std::integral_constant<int, 3>()));
    w.right[0] = codebook(s(std::integral_constant<int, 4>()), s(std::integral_constant<int, 5>()));
    w.right[1] = codebook(s(std::integral_constant<int, 6>()), s(std::integral_constant<int, 7>()));
    return w;
}
template <int B, class Use, int... STEP>
__device__ __forceinline__ void each_step(const Pack<B>& u, uint32_t before, Use&& use, std::integer_sequence<int, STEP...>) {
    (use(std::integral_constant<int, STEP>(), decode<B, STEP>(u, before)), ...);
}
// use(STEP, weights) for all weights of a lane: they are of tile lane / LANES and output lane % LANES, or for the last 4 of 8 steps 2 (lane % LANES) + 1.
template <int B, class Use>
__device__ __forceinline__ void each_step(const Pack<B>& u, Use&& use) {
    const uint32_t last = u.w[Pack<B>::COUNT - 1];
    // the last word of the lane before, in the ring of a tile's lanes
    const uint32_t before = LANES<B> == 8 ? __builtin_amdgcn_permlane16(last, last, 0x65432107u, 0xEDCBA98Fu, false, false)
                                          : __builtin_amdgcn_mov_dpp(last, 0x93, 0xf, 0xf, true);
    each_step<B>(u, before, use, std::make_integer_sequence<int, 32 / LANES<B>>());
}
// The output, of the TILES<B> * 16 of a wave, that a step's left[] belong to; right[]'s is 8 further.
template <int B>
__device__ __forceinline__ int column_of(int lane, int step) {
    return LANES<B> == 8 ? lane / 8 * 16 + lane % 8 : lane / 4 * 16 + lane % 4 * 2 + step / 4;
}

// ---- rotations

__device__ __forceinline__ float2 floats(uint32_t two) {
    const Half2 v = __builtin_bit_cast(Half2, two);
    return make_float2(float(v[0]), float(v[1]));
}
__device__ __forceinline__ uint32_t halves(float a, float b) {
    // The numbers are rounded to float32 before. The compiler would make one instruction of a product and this, which rounds once.
    asm("" : "+v"(a), "+v"(b));
    return __builtin_bit_cast(uint32_t, Half2{_Float16(a), _Float16(b)});
}

// Four numbers of a row of 128 for each lane, 4 lane .. 4 lane + 3.
__device__ __forceinline__ float4 four_halves(const uint16_t* p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const float2 a = floats(v.x), b = floats(v.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 as_halves(float4 v) { return make_uint2(halves(v.x, v.y), halves(v.z, v.w)); }
__device__ __forceinline__ float4 times(float4 a, float4 b) {
#pragma clang fp contract(off)
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__device__ __forceinline__ float4 plus(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

template <int FAR>
__device__ __forceinline__ void between_lanes(float4& v, int lane) {
#pragma clang fp contract(off)
    const float4 o = make_float4(across<FAR>(v.x), across<FAR>(v.y), across<FAR>(v.z), across<FAR>(v.w));
    if (lane & FAR) v = make_float4(-v.x, -v.y, -v.z, -v.w);
    v = make_float4(v.x + o.x, v.y + o.y, v.z + o.z, v.w + o.w);
}
// v H for such a row, by a wave: distances 1 and 2 within the lane, 4 to 64 between lanes. Nothing is fused.
__device__ __forceinline__ float4 rotate(float4 v, int lane) {
#pragma clang fp contract(off)
    const float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    v = make_float4(a + c, b + d, a - c, b - d);
    between_lanes<1>(v, lane), between_lanes<2>(v, lane), between_lanes<4>(v, lane), between_lanes<8>(v, lane), between_lanes<16>(v, lane);
    const float s = 0x1.6a09e6p-4f;  // 0x3DB504F3
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

// A rotated row of 128 as float16, times 2^up: the matrix instruction takes subnormal numbers for 0, and
// the dot product loses digits with them; so none is left that matters. -> 2^-up.
__device__ __forceinline__ uint2 scaled_halves(float4 v, float& unit) {
    const uint2 z = as_halves(v);
    const float2 a = floats(z.x), b = floats(z.y);
    float peak = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    peak = fmaxf(peak, across<1>(peak)), peak = fmaxf(peak, across<2>(peak)), peak = fmaxf(peak, across<4>(peak));
    peak = fmaxf(peak, across<8>(peak)), peak = fmaxf(peak, across<16>(peak));
    const int up = min(max(14 - (int(__float_as_uint(peak) >> 23 & 255) - 127), 0), 28);
    unit = __builtin_ldexpf(1.f, -up);
    const float s = __builtin_ldexpf(1.f, up);
    return make_uint2(halves(a.x * s, a.y * s), halves(b.x * s, b.y * s));
}

__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float4 gated(float4 g, float4 u) {
    return make_float4(silu(g.x) * u.x, silu(g.y) * u.y, silu(g.z) * u.z, silu(g.w) * u.w);
}

struct Side {
    const uint32_t* trellis;
    const uint16_t *suh, *svh;
    // Tile (tile_k, tile_n) of a matrix of n / 16 tiles in a row
    __device__ const uint32_t* tile(int e, int k, int n, int tile_k, int tile_n, int rate2) const {
        return trellis + (size_t(e) * (k / 16) * (n / 16) + size_t(tile_k) * (n / 16) + tile_n) * (4 * rate2);
    }
};
Side side_of(const Exl3Matrices& m) { return {reinterpret_cast<const uint32_t*>(m.trellis), m.suh, m.svh}; }

// ---- few picks

// A wave's share of 128 outputs times `tiles` tiles, of which it takes every SLICES-th from `slice` on. z: float16, 16 of a tile. sum: [2 or 4], outputs
// column_of(lane, 0) and 8 further, then those of the steps from 4 on.
template <int B, int SLICES>
__device__ __forceinline__ void dot_tiles(const uint32_t* first, size_t row_words, int tiles, int slice, const uint16_t* z, const float* units, float (&sum)[4]) {
    if (slice >= tiles) return;
    const uint32_t* p = first + slice * row_words;
    Pack<B> next = load_pack<B>(p);
#pragma unroll 1
    for (int tile = slice; tile < tiles; tile += SLICES) {
        const Pack<B> now = next;
        if (tile + SLICES < tiles) next = load_pack<B>(p += SLICES * row_words);
        uint32_t x[8];  // the same for the whole wave
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = reinterpret_cast<const uint32_t*>(z + tile * 16)[i];
        const float unit = units[tile / 8];
        float part[4] = {};  // the dot product's own sum is less exact than float32 addition: it gets no more than a tile
        each_step<B>(now, [&](auto STEP, const Weights& w) {
            constexpr int step = decltype(STEP)::value, to = step / 4 * 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const Half2 v = __builtin_bit_cast(Half2, x[step % 4 + 4 * i]);
                part[to] = __builtin_amdgcn_fdot2(v, __builtin_bit_cast(Half2, w.left[i]), part[to], false);
                part[to + 1] = __builtin_amdgcn_fdot2(v, __builtin_bit_cast(Half2, w.right[i]), part[to + 1], false);
            }
        });
#pragma unroll
        for (int i = 0; i < (LANES<B> == 4 ? 4 : 2); ++i) sum[i] = fmaf(part[i], unit, sum[i]);
    }
}

// Adds up the slices of WAVES waves -> the 4 products of each lane of wave 0.
template <int B, int WAVES>
__device__ __forceinline__ float4 gather(float (*slices)[128], int wave, int lane, const float (&sum)[4]) {
    constexpr int WIDE = 128 / (TILES<B> * 16), SLICES = WAVES / WIDE;  // waves for 128 outputs
    __syncthreads();
    float* to = slices[wave / WIDE] + wave % WIDE * 64;
#pragma unroll
    for (int i = 0; i < (LANES<B> == 4 ? 2 : 1); ++i) {
        const int at = column_of<B>(lane, 4 * i);
        to[at] = sum[2 * i], to[at + 8] = sum[2 * i + 1];
    }
    __syncthreads();
    float4 v = reinterpret_cast<const float4*>(slices[0])[lane];
#pragma unroll
    for (int i = 1; i < SLICES; ++i) v = plus(v, reinterpret_cast<const float4*>(slices[i])[lane]);
    return v;
}

// gate x and up x for every pick. grid (ffn / 128, picks, sides), 256 threads
template <int B>
__global__ void __launch_bounds__(256) gate_up_one(const int* idx, int picks, int pool, const float* x, Side gate, Side up, int h, int ffn, int first_side, float* out) {
    constexpr int HELD = 16, WAVES = 8, WIDE = 128 / (TILES<B> * 16);
    __shared__ __align__(16) union {
        uint16_t z[HELD * 128];
        float slices[8][128];
    } s;
    __shared__ float units[HELD];
    const int row = blockIdx.y, e = idx[row], wave = uniform(threadIdx.x >> 5), lane = threadIdx.x & 31, which = first_side + blockIdx.z;
    if (!in_pool(e, pool)) return;
    const Side& side = which ? up : gate;
    const uint32_t* tiles = side.tile(e, h, ffn, 0, blockIdx.x * 8 + wave % WIDE * 4, B);
    const size_t row_words = size_t(ffn / 16) * 4 * B;
    const uint16_t* suh = side.suh + size_t(e) * h;
    const float* v = x + size_t(row / picks) * h;
    float sum[4] = {};
    for (int from = 0; from < h / 128; from += HELD) {
        const int held = min(HELD, h / 128 - from);
        __syncthreads();
        for (int b = wave; b < held; b += WAVES) {
            const int at = (from + b) * 128 + lane * 4;
            float unit;
            reinterpret_cast<uint2*>(s.z)[b * 32 + lane] = scaled_halves(rotate(times(*reinterpret_cast<const float4*>(v + at), four_halves(suh + at)), lane), unit);
            if (!lane) units[b] = unit;
        }
        __syncthreads();
        dot_tiles<B, WAVES / WIDE>(tiles + from * 8 * row_words, row_words, held * 8, wave / WIDE, s.z, units, sum);
    }
    const float4 r = gather<B, WAVES>(s.slices, wave, lane, sum);
    if (wave) return;
    const size_t at = blockIdx.x * 128 + lane * 4;
    *reinterpret_cast<float4*>(out + (size_t(which) * gridDim.y + row) * ffn + at) = times(rotate(r, lane), four_halves(side.svh + size_t(e) * ffn + at));
}

// silu(gate) * up through down for every pick. grid (h / 128, picks), 128 threads
template <int B>
__global__ void __launch_bounds__(128) down_one(const int* idx, int pool, const float* products, Side down, int h, int ffn, float* out) {
    constexpr int HELD = 8, WAVES = 4, WIDE = 128 / (TILES<B> * 16);
    __shared__ __align__(16) union {
        uint16_t z[HELD * 128];
        float slices[4][128];
    } s;
    __shared__ float units[HELD];
    const int row = blockIdx.y, e = idx[row], wave = uniform(threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (!in_pool(e, pool)) return;
    const uint32_t* tiles = down.tile(e, ffn, h, 0, blockIdx.x * 8 + wave % WIDE * 4, B);
    const size_t row_words = size_t(h / 16) * 4 * B;
    const float *gate = products + size_t(row) * ffn, *up = gate + size_t(gridDim.y) * ffn;
    float sum[4] = {};
    for (int from = 0; from < ffn / 128; from += HELD) {
        const int held = min(HELD, ffn / 128 - from);
        __syncthreads();
        for (int b = wave; b < held; b += WAVES) {
            const int at = (from + b) * 128 + lane * 4;
            const float4 f = gated(*reinterpret_cast<const float4*>(gate + at), *reinterpret_cast<const float4*>(up + at));
            float unit;
            reinterpret_cast<uint2*>(s.z)[b * 32 + lane] = scaled_halves(rotate(times(f, four_halves(down.suh + size_t(e) * ffn + at)), lane), unit);
            if (!lane) units[b] = unit;
        }
        __syncthreads();
        dot_tiles<B, WAVES / WIDE>(tiles + from * 8 * row_words, row_words, held * 8, wave / WIDE, s.z, units, sum);
    }
    const float4 r = gather<B, WAVES>(s.slices, wave, lane, sum);
    if (wave) return;
    const size_t at = blockIdx.x * 128 + lane * 4;
    *reinterpret_cast<float4*>(out + size_t(row) * h + at) = times(rotate(r, lane), four_halves(down.svh + size_t(e) * h + at));
}

// ---- more picks

constexpr int MAX_EXPERTS = 1024;

struct Item {  // up to `size` picks of an expert: rows first .. first + count - 1
    int expert, first, count;
};

// One block. The rows of an expert's picks are handed out in any order: no result depends on it.
__global__ void __launch_bounds__(MAX_EXPERTS) make_plan(const int* __restrict__ idx, int picks, int pool, int size, int* __restrict__ sorted, Item* __restrict__ items,
                                                         int* __restrict__ total) {
    __shared__ int count[MAX_EXPERTS], next[MAX_EXPERTS], waves[MAX_EXPERTS / 32][2];
    const int me = threadIdx.x, lane = me & 31, wave = me >> 5;
    const auto items_of = [&](int c) { return (c + size - 1) / size; };
    count[me] = 0;
    __syncthreads();
    for (int p = me; p < picks; p += MAX_EXPERTS)
        if (in_pool(idx[p], pool)) atomicAdd(&count[idx[p]], 1);
    __syncthreads();
    // an exclusive sum over the experts, a thread each
    const int c = count[me];
    int rows = 0, tiles = 0;
    for (int e = me - lane; e < me; ++e) rows += count[e], tiles += items_of(count[e]);
    if (lane == 31) waves[wave][0] = rows + c, waves[wave][1] = tiles + items_of(c);
    __syncthreads();
    for (int w = 0; w < wave; ++w) rows += waves[w][0], tiles += waves[w][1];
    next[me] = rows;
    for (int i = 0; i < items_of(c); ++i) items[tiles + i] = {me, rows + i * size, min(size, c - i * size)};
    if (me == MAX_EXPERTS - 1) total[0] = tiles + items_of(c), total[1] = rows + c;
    __syncthreads();
    for (int p = me; p < picks; p += MAX_EXPERTS)
        if (in_pool(idx[p], pool)) sorted[atomicAdd(&next[idx[p]], 1)] = p;
}

// The rotated inputs of gate and of up for every row of the plan, as float16: z[side][row][h] times units[side][h / 128][row]. A wave takes 128 inputs of a row.
__global__ void __launch_bounds__(256) rotate_inputs(const int* sorted, const int* idx, int picks, const int* total, const float* x, const uint16_t* suh_gate,
                                                     const uint16_t* suh_up, int sides, int h, int rows, uint16_t* z, float* units) {
    const int lane = threadIdx.x & 31, blocks_k = h / 128;
    const size_t chunk = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    const int row = int(chunk / blocks_k), at = int(chunk % blocks_k) * 128 + lane * 4;
    if (row >= total[1]) return;
    const int pick = sorted[row], e = idx[pick];
    const float4 v = *reinterpret_cast<const float4*>(x + size_t(pick / picks) * h + at);
#pragma unroll 1
    for (int side = 0; side < sides; ++side) {
        float unit;
        *reinterpret_cast<uint2*>(z + (size_t(side) * rows + row) * h + at) =
            scaled_halves(rotate(times(v, four_halves((side ? suh_up : suh_gate) + size_t(e) * h + at)), lane), unit);
        if (!lane) units[size_t(side * blocks_k + at / 128) * rows + row] = unit;
    }
}

// 16 inputs of 16 rows as an operand of the matrix instruction: lanes l and l + 16 hold row l.
__device__ __forceinline__ Half16 load_rows(const uint16_t* z, int row, int count, int k) {
    if (row >= count) return Half16(_Float16(0));
    return *reinterpret_cast<const Half16*>(z + size_t(row) * k);
}

// The units of 128 inputs of 16 rows, those of them that a lane's sums are for
__device__ __forceinline__ Float8 load_units(const float* units, int count, int lane) {
    Float8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = 2 * i + (lane >> 4) < count ? units[2 * i + (lane >> 4)] : 0.f;
    return r;
}

// What follows gate and up, or down, for one row and 128 outputs
struct End {
    Side side[2];
    const uint16_t* suh_next;
    const int* sorted;
    void* out;
    float* units;
    int rows;
    // v: the products. SIDES 1: out[pick][n]. SIDES 2: out[row][n] * units[n / 128][row] = silu(gate) * up, rotated for `down`, float16
    template <int SIDES>
    __device__ __forceinline__ void write(float4 (&v)[SIDES], int e, int row, int n, int at, int lane) const {
#pragma unroll
        for (int i = 0; i < SIDES; ++i) v[i] = times(rotate(v[i], lane), four_halves(side[i].svh + size_t(e) * n + at));
        if constexpr (SIDES == 2) {
            float unit;
            *reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + size_t(row) * n + at) =
                scaled_halves(rotate(times(gated(v[0], v[1]), four_halves(suh_next + size_t(e) * n + at)), lane), unit);
            if (!lane) units[size_t(at / 128) * rows + row] = unit;
        } else {
            *reinterpret_cast<float4*>(static_cast<float*>(out) + size_t(sorted[row]) * n + at) = v[0];
        }
    }
};

template <class F>
__host__ __device__ __forceinline__ bool with_rate(int rate2, F&& f) {
    switch (rate2) {
#define CASE(B) case B: f(std::integral_constant<int, B>()); return true;
        CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(10) CASE(12) CASE(14) CASE(16)
#undef CASE
    }
    return false;
}
// f(rate as a constant): B, or if that is 0 `rate2`
template <int B, class F>
__device__ __forceinline__ void rate_of(int rate2, F&& f) {
    if constexpr (B != 0) f(std::integral_constant<int, B>());
    else with_rate(rate2, f);
}

// Puts a wave's sums for 16 rows and 64 outputs where they belong.
__device__ __forceinline__ void put(float (*to)[128], const Float8 (&sum)[4], int column, int lane, bool add) {
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float& f = to[2 * i + (lane >> 4)][column + q * 16 + (lane & 15)];
            f = add ? f + sum[q][i] : sum[q][i];
        }
}

// Up to 16 rows of an expert; grid (n / 128, items), 8 waves. Each multiplies the tiles that it decodes, a slice of the inputs, on its own.
template <int B, int SIDES>
__global__ void __launch_bounds__(256) rows16(const Item* items, const int* total, const uint16_t* z_of_rows, const float* units_of_rows, bool two_sides, End end, int rate_a, int rate_b, int k, int n) {
    constexpr int PAD = 2;
    __shared__ __align__(16) union {
        uint32_t w[8][4][16][8 + PAD / 2];  // [wave][tile][output][inputs]
        float sums[16][128];
    } s;
    if (int(blockIdx.y) >= total[0]) return;
    const Item item = items[blockIdx.y];
    const int wave = uniform(threadIdx.x >> 5), lane = threadIdx.x & 31, l = lane & 15;
    float4 mine[2][SIDES];
#pragma unroll 1
    for (int i = 0; i < SIDES; ++i) {
        const int rate = i ? rate_b : rate_a;
        rate_of<B>(rate, [&](auto RATE) {
            constexpr int R = decltype(RATE)::value, WIDE = 128 / (TILES<R> * 16), SLICES = 8 / WIDE, PARTS = TILES<R> / 4;
            const size_t row_words = size_t(n / 16) * 4 * R;
            const uint32_t* p = end.side[i].tile(item.expert, k, n, wave / WIDE, blockIdx.x * 8 + wave % WIDE * 4, R);
            const size_t side = i && two_sides;
            const uint16_t* z = z_of_rows + (side * end.rows + item.first) * k;
            const float* units = units_of_rows + side * end.rows * (k / 128) + item.first;
            Float8 sum[PARTS][4];
#pragma unroll
            for (int j = 0; j < PARTS * 4; ++j) sum[j / 4][j % 4] = Float8(0.f);
            __syncthreads();
            Pack<R> next = load_pack<R>(p), after = next;
            if (wave / WIDE + SLICES < k / 16) after = load_pack<R>(p += SLICES * row_words);
#pragma unroll 1
            for (int c = 0; c < k / 128; ++c) {
                Float8 part_sum[PARTS][4];
#pragma unroll
                for (int j = 0; j < PARTS * 4; ++j) part_sum[j / 4][j % 4] = Float8(0.f);
                const Float8 unit = load_units(units + size_t(c) * end.rows, item.count, lane);
#pragma unroll
                for (int j = 0; j < WIDE; ++j) {
                    const int tile = c * 8 + wave / WIDE + j * SLICES;
                    const Pack<R> now = next;
                    const Half16 a = load_rows(z + tile * 16, l, item.count, k);
                    next = after;
                    if (tile + 2 * SLICES < k / 16) after = load_pack<R>(p += SLICES * row_words);
#pragma unroll
                    for (int part = 0; part < PARTS; ++part) {
                        // of 8 tiles the first 4, then the others
                        if (PARTS == 1 || lane / 16 == part)
                            each_step<R>(now, [&](auto STEP, const Weights& w) {
                                constexpr int step = decltype(STEP)::value;
                                const int column = column_of<R>(lane, step) % 64;
                                uint32_t(*to)[8 + PAD / 2] = s.w[wave][column / 16];
                                to[column % 16][step % 4] = w.left[0], to[column % 16][step % 4 + 4] = w.left[1];
                                to[column % 16 + 8][step % 4] = w.right[0], to[column % 16 + 8][step % 4 + 4] = w.right[1];
                            });
                        __builtin_amdgcn_wave_barrier();
#pragma unroll
                        for (int q = 0; q < 4; ++q)
                            part_sum[part][q] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, *reinterpret_cast<const Half16*>(s.w[wave][q][l]), part_sum[part][q]);
                        __builtin_amdgcn_wave_barrier();
                    }
                }
#pragma unroll
                for (int j = 0; j < PARTS * 4; ++j) sum[j / 4][j % 4] = __builtin_elementwise_fma(part_sum[j / 4][j % 4], unit, sum[j / 4][j % 4]);
            }
            __syncthreads();
#pragma unroll 1
            for (int slice = 0; slice < SLICES; ++slice) {  // one after the other, so that the sum is always the same
                if (slice == wave / WIDE)
#pragma unroll
                    for (int part = 0; part < PARTS; ++part) put(s.sums, sum[part], (wave % WIDE + part) * 64, lane, slice);
                __syncthreads();
            }
        });
#pragma unroll
        for (int r = 0; r < 2; ++r) mine[r][i] = reinterpret_cast<const float4*>(s.sums[wave + 8 * r])[lane];
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
        if (wave + 8 * r < item.count) end.write<SIDES>(mine[r], item.expert, item.first + wave + 8 * r, n, blockIdx.x * 128 + lane * 4, lane);
}

// Up to 64 rows of an expert; grid (n / 128, items), 8 waves. All decode 128 x 128 weights, then each multiplies 64 columns of them by 16 rows.
template <int B, int SIDES>
__global__ void __launch_bounds__(256) rows64(const Item* items, const int* total, const uint16_t* z_of_rows, const float* units_of_rows, bool two_sides, End end, int rate_a, int rate_b, int k, int n) {
    __shared__ __align__(16) union {
        uint32_t w[8][128][9];  // [tile of the inputs][output][inputs, and one more: the lanes then read from different banks]
        float sums[SIDES][16][128];
    } s;
    if (int(blockIdx.y) >= total[0]) return;
    const Item item = items[blockIdx.y];
    const int wave = uniform(threadIdx.x >> 5), lane = threadIdx.x & 31, l = lane & 15, half = wave & 1, group = wave >> 1;
    const bool busy = group * 16 < item.count;
    Float8 sum[SIDES][4];
#pragma unroll
    for (int j = 0; j < SIDES * 4; ++j) sum[j / 4][j % 4] = Float8(0.f);
#pragma unroll 1
    for (int c = 0; c < k / 128; ++c) {
#pragma unroll
        for (int i = 0; i < SIDES; ++i) {
            rate_of<B>(i ? rate_b : rate_a, [&](auto RATE) {
                constexpr int R = decltype(RATE)::value, WIDE = 128 / (TILES<R> * 16), SLICES = 8 / WIDE;
                Pack<R> u[WIDE];
#pragma unroll
                for (int j = 0; j < WIDE; ++j) u[j] = load_pack<R>(end.side[i].tile(item.expert, k, n, c * 8 + wave / WIDE + j * SLICES, blockIdx.x * 8 + wave % WIDE * 4, R));
#pragma unroll
                for (int j = 0; j < WIDE; ++j)
                    each_step<R>(u[j], [&](auto STEP, const Weights& w) {
                        constexpr int step = decltype(STEP)::value;
                        uint32_t(*to)[9] = s.w[wave / WIDE + j * SLICES] + wave % WIDE * 64 + column_of<R>(lane, step);
                        to[0][step % 4] = w.left[0], to[0][step % 4 + 4] = w.left[1];
                        to[8][step % 4] = w.right[0], to[8][step % 4 + 4] = w.right[1];
                    });
            });
            __syncthreads();
            if (busy) {
                const size_t side = i && two_sides;
                const uint16_t* z = z_of_rows + (side * end.rows + item.first) * k + c * 128;
                const Float8 unit = load_units(units_of_rows + (side * (k / 128) + c) * end.rows + item.first + group * 16, item.count - group * 16, lane);
                Float8 part_sum[4] = {Float8(0.f), Float8(0.f), Float8(0.f), Float8(0.f)};
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const Half16 a = load_rows(z + t * 16, group * 16 + l, item.count, k);
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                        part_sum[q] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, *reinterpret_cast<const Half16*>(s.w[t][half * 64 + q * 16 + l]), part_sum[q]);
                    __builtin_amdgcn_sched_barrier(0);  // the loads one after the other: together they need too many registers
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) sum[i][q] = __builtin_elementwise_fma(part_sum[q], unit, sum[i][q]);
            }
            __syncthreads();
        }
    }
#pragma unroll 1
    for (int g = 0; g * 16 < item.count; ++g) {
        if (g == group)
#pragma unroll
            for (int i = 0; i < SIDES; ++i) put(s.sums[i], sum[i], half * 64, lane, false);
        __syncthreads();
#pragma unroll
        for (int r = wave; r < 16; r += 8) {
            float4 v[SIDES];
#pragma unroll
            for (int i = 0; i < SIDES; ++i) v[i] = reinterpret_cast<const float4*>(s.sums[i][r])[lane];
            if (g * 16 + r < item.count) end.write<SIDES>(v, item.expert, item.first + g * 16 + r, n, blockIdx.x * 128 + lane * 4, lane);
        }
        __syncthreads();
    }
}

// y[t] = the sum over the token's picks of weight * out, in their order. grid (h / 256, m), 256 threads
__global__ void __launch_bounds__(256) combine(const float* __restrict__ out, const int* __restrict__ idx, const float* __restrict__ weight, int pool, int picks, int h,
                                               float* __restrict__ y) {
    const int j = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (j >= h) return;
    float sum = 0.f;
    for (int p = t * picks; p < (t + 1) * picks; ++p)
        if (in_pool(idx[p], pool)) sum = fmaf(weight[p], out[size_t(p) * h + j], sum);
    y[size_t(t) * h + j] = sum;
}

// ---- launches

constexpr int FEW = 8;  // up to so many picks for each expert, items have 16 rows
bool pick_by_pick(const Exl3Experts& e, int m, size_t rows) { return m == 1 || (m <= 4 && rows <= size_t(e.pool)); }  // few experts are taken twice

struct Pieces {  // of the scratch memory, each at a multiple of 16
    uintptr_t at;
    template <class T>
    T* take(size_t count) {
        T* p = reinterpret_cast<T*>(at);
        at += (count * sizeof(T) + 15) & ~size_t(15);
        return p;
    }
};
struct Scratch {
    float *products, *out, *z_units, *f_units;
    int *sorted, *total;
    Item* items;
    uint16_t *z, *f;
    Scratch(Pieces& s, const Exl3Experts& e, int m, size_t rows) {
        out = s.take<float>(rows * e.h);
        if (pick_by_pick(e, m, rows)) {
            products = s.take<float>(rows * e.ffn * 2);
            return;
        }
        sorted = s.take<int>(rows);
        total = s.take<int>(2);
        items = s.take<Item>(rows);
        z = s.take<uint16_t>(rows * e.h * (e.shared_suh ? 1 : 2));
        f = s.take<uint16_t>(rows * e.ffn);
        z_units = s.take<float>(rows * (e.h / 128) * (e.shared_suh ? 1 : 2));
        f_units = s.take<float>(rows * (e.ffn / 128));
    }
};

void launched() {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

}  // namespace

const char* exl3_experts_rocm_error() { return error_text.c_str(); }

size_t exl3_experts_rocm_scratch_bytes(const Exl3Experts& e, int m, int picks) {
    Pieces s{0};
    Scratch(s, e, m, size_t(m) * picks);
    return s.at;
}

int exl3_experts_rocm_f16(const Exl3Experts& e, const int* idx, const float* weight, int m, int picks, const float* x, float* y, void* scratch, hipStream_t stream) {
    try {
        if (e.h < 128 || e.ffn < 128 || e.h % 128 || e.ffn % 128) throw std::runtime_error("h and ffn are multiples of 128");
        if (e.pool < 1 || e.pool > MAX_EXPERTS || m < 1 || picks < 1 || m > (1 << 20) / picks) throw std::runtime_error("the pool has 1 to 1024 experts, m * picks is 1 to 2^20");
        if (size_t(m) * picks * (max(e.h, e.ffn) / 128) >= 1 << 26) throw std::runtime_error("too many picks for one call");  // 2^31 threads to rotate
        if (reinterpret_cast<uintptr_t>(scratch) % 16) throw std::runtime_error("scratch must be aligned to 16 bytes");
        for (const Exl3Matrices* a : {&e.gate, &e.up, &e.down})
            if (!with_rate(a->rate2, [](auto) {})) throw std::runtime_error("the rate is 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7 or 8 bits");
        const int rows = m * picks, sides = e.shared_suh ? 1 : 2;
        Pieces pieces{reinterpret_cast<uintptr_t>(scratch)};
        const Scratch s(pieces, e, m, rows);
        const Side gate = side_of(e.gate), up = side_of(e.up), down = side_of(e.down);
        if (pick_by_pick(e, m, rows)) {
            const auto first = [&](int rate2, int side, int count) {
                with_rate(rate2, [&](auto B) {
                    gate_up_one<decltype(B)::value><<<dim3(e.ffn / 128, rows, count), 256, 0, stream>>>(idx, picks, e.pool, x, gate, up, e.h, e.ffn, side, s.products);
                });
                launched();
            };
            if (e.gate.rate2 == e.up.rate2) first(e.gate.rate2, 0, 2);
            else first(e.gate.rate2, 0, 1), first(e.up.rate2, 1, 1);
            with_rate(e.down.rate2,
                      [&](auto B) { down_one<decltype(B)::value><<<dim3(e.h / 128, rows), 128, 0, stream>>>(idx, e.pool, s.products, down, e.h, e.ffn, s.out); });
        } else {
            const bool few = rows <= FEW * e.pool;
            const int size = few ? 16 : 64, items = min(rows, rows / size + min(rows, e.pool));
            make_plan<<<1, MAX_EXPERTS, 0, stream>>>(idx, rows, e.pool, size, s.sorted, s.items, s.total);
            launched();
            rotate_inputs<<<dim3((size_t(rows) * (e.h / 128) + 7) / 8), 256, 0, stream>>>(s.sorted, idx, picks, s.total, x, e.gate.suh, e.up.suh, sides, e.h, rows, s.z, s.z_units);
            launched();
            const End to_f = {{gate, up}, e.down.suh, s.sorted, s.f, s.f_units, rows}, to_out = {{down, down}, nullptr, s.sorted, s.out, nullptr, rows};
            const auto middle = [&](auto B) {
                constexpr int R = decltype(B)::value;
                (few ? rows16<R, 2> : rows64<R, 2>)<<<dim3(e.ffn / 128, items), 256, 0, stream>>>(s.items, s.total, s.z, s.z_units, sides == 2, to_f, e.gate.rate2, e.up.rate2, e.h, e.ffn);
            };
            if (e.gate.rate2 == e.up.rate2) with_rate(e.gate.rate2, middle);
            else middle(std::integral_constant<int, 0>());
            launched();
            with_rate(e.down.rate2, [&](auto B) {
                constexpr int R = decltype(B)::value;
                (few ? rows16<R, 1> : rows64<R, 1>)<<<dim3(e.h / 128, items), 256, 0, stream>>>(s.items, s.total, s.f, s.f_units, false, to_out, R, R, e.ffn, e.h);
            });
        }
        launched();
        combine<<<dim3((e.h + 255) / 256, m), 256, 0, stream>>>(s.out, idx, weight, e.pool, picks, e.h, y);
        launched();
        return 0;
    } catch (const std::exception& err) {
        error_text = err.what();
        return 1;
    }
}
