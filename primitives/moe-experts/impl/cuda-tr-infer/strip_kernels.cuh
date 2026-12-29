// Kernels over the strips of strips.h: products of an expert's matrix with the inputs of its picks. strips_few.cu and
// strips_tiles.cu launch them.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "picks.cuh"
#include "strips.h"

#define DEVICE __device__ __forceinline__
#define UNROLL _Pragma("unroll")

namespace moe_strips {

using moe_tr::in_pool;

// How a weight is coded: an integer of so many bits, or
enum Code { FP8 = 9, FP4 = 10 };
constexpr int code_of(const Weights& w) { return is_integer(w.type) ? w.bits : w.type == MXFP4 ? FP4 : FP8; }

// One projection of all experts, as the kernels take it.
struct Stack {
    const uint8_t* data;
    size_t expert, codes;  // bytes of an expert, and where its codes begin
    int rows, columns, groups, group;
    int shift;  // group = 1 << shift; -1 if it is no power of two
    size_t offsets;
    int sharing, zero_bits, add;
    Number number;
    Offset offset;
    bool is_signed;
    __host__ static Stack of(const Layout& l, const uint8_t* data) {
        const Strips s(l);
        int shift = -1;
        for (int i = 5; i < 31; ++i)
            if (s.group == 1 << i) shift = i;
        return {data, s.bytes, s.codes, l.rows, l.columns, s.groups, s.group, shift, s.offsets, s.sharing, s.zero_bits, s.add, s.number, s.offset, s.is_signed};
    }
    DEVICE int group_of(int c) const { return groups == 1 ? 0 : shift >= 0 ? c >> shift : c / group; }
};

// ---- Scales and codes

DEVICE float number(const uint8_t* p, Number type, size_t i) {
    if (type == F16) return __half2float(__ldg(reinterpret_cast<const __half*>(p) + i));
    if (type == BF16) return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p) + i));
    return __ldg(reinterpret_cast<const float*>(p) + i);
}

// Scale and zero point (or, for BIASES, bias) of an expert's row r at column c.
template <int CODE>
DEVICE void scale_offset(const Stack& w, const uint8_t* expert, int r, int c, float& scale, float& offset) {
    offset = 0.f;
    if constexpr (CODE == FP8) {
        scale = __ldg(reinterpret_cast<const float*>(expert) + size_t(r >> w.sharing) * w.groups + w.group_of(c));
    } else {
        const size_t group = size_t(r >> 4) * w.groups + w.group_of(c);
        const int row = r & 15;
        if constexpr (CODE == FP4) {
            const uint32_t power = __ldg(expert + group * 16 + row);
            scale = __uint_as_float(power ? power << 23 : 0x00400000u);  // 2^-127 is subnormal
        } else {
            scale = number(expert, w.number, group * 16 + row);
            offset = float(w.add);
            if (w.offset == BIASES) {
                offset = number(expert + w.offsets, w.number, group * 16 + row);
            } else if (w.offset == ZEROS) {
                const uint8_t* z = expert + w.offsets + group * (2 * w.zero_bits);
                uint32_t v;
                if (w.zero_bits == 8) {
                    v = __ldg(z + row);
                } else if (w.zero_bits == 4) {
                    v = __ldg(z + (row >> 1)) >> ((row & 1) * 4) & 15;
                } else {
                    const int bit = row * w.zero_bits;
                    v = ((uint32_t(__ldg(z + (bit >> 3))) | uint32_t(__ldg(z + (bit >> 3) + 1)) << 8) >> (bit & 7)) & ((1u << w.zero_bits) - 1);
                }
                offset = float(int(v) + w.add);
            }
        }
    }
}

// The fifth (or third) bits of a row's 16 columns.
DEVICE uint32_t top_bits(const uint8_t* mask, int row) {
    const int shift = (row & 1) * 4, at = row >> 1;
    const uint32_t a = __ldg(mask + at) >> shift & 15, b = __ldg(mask + 8 + at) >> shift & 15;
    const uint32_t c = __ldg(mask + 16 + at) >> shift & 15, d = __ldg(mask + 24 + at) >> shift & 15;
    return a | b << 4 | c << 8 | d << 12;
}

// The packed codes of row r in the 16 columns from c: the row's words of the step, and for 3 and 5 bits the high ones in
// the order of the columns.
template <int CODE>
DEVICE uint4 codes_16(const Stack& w, const uint8_t* expert, int r, int c) {
    const uint8_t* codes = expert + w.codes;
    const int row = r & 15;
    if constexpr (CODE == FP8) {
        const uint8_t* steps = codes + (size_t(r >> 4) * (w.columns >> 5) + (c >> 5)) * 512;
        return __ldg(reinterpret_cast<const uint4*>(steps + row * 32 + (c & 16)));
    } else {
        constexpr int BITS = CODE == FP4 ? 4 : CODE;
        const uint8_t* step = codes + (size_t(r >> 4) * (w.columns >> 4) + (c >> 4)) * (32 * BITS);
        const auto word = [&](int line) { return __ldg(reinterpret_cast<const uint32_t*>(step + 64 * line) + row); };
        if constexpr (BITS == 2) {
            return make_uint4(word(0), 0, 0, 0);
        } else if constexpr (BITS == 3) {
            return make_uint4(word(0), top_bits(step + 64, row), 0, 0);
        } else if constexpr (BITS == 4) {
            return make_uint4(word(0), word(1), 0, 0);
        } else if constexpr (BITS == 5) {
            return make_uint4(word(0), word(1), top_bits(step + 128, row), 0);
        } else if constexpr (BITS == 6) {
            return make_uint4(word(0), word(1), word(2), 0);
        } else {
            return make_uint4(word(0), word(1), word(2), word(3));
        }
    }
}

// Two FP8 numbers as float16, which holds them exactly.
DEVICE __half2 fp8x2(uint32_t v) { return __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(v & 0xffffu), __NV_E4M3)); }

// The 16 numbers the codes stand for, without their scale and offset.
template <int CODE>
DEVICE void decode_16(uint4 v, bool is_signed, float* q) {
    if constexpr (CODE == FP8) {
        const uint32_t a[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int i = 0; i < 8; ++i) {
            const float2 f = __half22float2(fp8x2(a[i / 2] >> (16 * (i % 2))));
            q[2 * i] = f.x, q[2 * i + 1] = f.y;
        }
    } else if constexpr (CODE == FP4) {
        // The bits of an E2M1 number in the place of E4M3's give a 64th of it.
        const uint32_t a[2] = {v.x, v.y};
        UNROLL for (int i = 0; i < 4; ++i) {
            const uint32_t four = i % 2 ? a[i / 2] >> 4 : a[i / 2];
            const uint32_t bytes = (four & 0x07070707u) << 2 | (four & 0x08080808u) << 4;
            const float2 f = __half22float2(fp8x2(bytes)), g = __half22float2(fp8x2(bytes >> 16));
            q[4 * i] = f.x * 64.f, q[4 * i + 1] = f.y * 64.f, q[4 * i + 2] = g.x * 64.f, q[4 * i + 3] = g.y * 64.f;
        }
    } else if constexpr (CODE == 8) {
        const uint32_t a[4] = {v.x, v.y, v.z, v.w};
        if (is_signed) {
            UNROLL for (int i = 0; i < 16; ++i) q[i] = float(int8_t(a[i / 4] >> (8 * (i % 4)) & 255));
        } else {
            UNROLL for (int i = 0; i < 16; ++i) q[i] = float(a[i / 4] >> (8 * (i % 4)) & 255);
        }
    } else {  // column i is in byte i % 4 of a word, and there in field i / 4
        const uint32_t a[2] = {v.x, v.y};
        UNROLL for (int i = 0; i < 16; ++i) {
            const int byte = 8 * (i % 4), field = 2 * (i / 4);
            if constexpr (CODE <= 3) {
                q[i] = float((v.x >> (byte + field) & 3) | (CODE == 3 ? (v.y >> i & 1) << 2 : 0));
            } else {
                const uint32_t top = CODE == 5 ? (v.z >> i & 1) << 4 : CODE == 6 ? (v.z >> (byte + field) & 3) << 4 : 0;
                q[i] = float((a[i / 8] >> (byte + 4 * (i / 4 % 2)) & 15) | top);
            }
        }
    }
}

// ---- Which picks a block works on

using moe_tr::Item;
using moe_tr::ITEM;

// Of a batch: its picks sorted by expert and cut into items of one expert. Without `items`, every pick is an item.
struct Plan {
    const Item* items;
    const int* picks;
    const int* total;  // items there are; the grids are launched for as many as there could be
    const int* idx;    // the picks' experts
    int n;
    DEVICE bool item(int i, Item& to) const {
        if (!items) {
            to = Item{idx[i], i, 1};
            return in_pool(to.expert, n);
        }
        if (i >= *total) return false;
        to = items[i];
        return true;
    }
    DEVICE int pick(int i) const { return items ? picks[i] : i; }
};

// Gate and up for the same tokens (blockIdx.z), or down alone. Row p / per of x is the input of pick p.
struct Work {
    Stack w[2];
    float* y[2];
    int per;
};

// ---- A few picks: a block a strip and an item, W warps over its columns

DEVICE float dot_4(const float* w, float4 x) { return w[0] * x.x + w[1] * x.y + w[2] * x.z + w[3] * x.w; }

// The product in float32 for items of `least` < count <= `most` picks, most <= MM. A lane reads 16 columns at a time, for
// one pick of 4 bits 32; U loads in flight.
template <int CODE, int MM, int W, int U>
__global__ void __launch_bounds__(W * 32) few_picks(const Work work, const float* __restrict__ x, const Plan plan, int most) {
    constexpr bool WHOLE = (CODE == 4 || CODE == FP4) && MM == 1;
    constexpr int HALVES = WHOLE ? 2 : 1;
    __shared__ float part[W][MM][16];
    WAIT_FOR_PREVIOUS();
    const Stack& w = work.w[blockIdx.z];
    Item item;
    if (!plan.item(blockIdx.y, item) || item.count > most) return;
    const uint8_t* expert = w.data + size_t(item.expert) * w.expert;
    const float* from[MM];
    UNROLL for (int t = 0; t < MM; ++t) from[t] = x + size_t(plan.pick(item.first + min(t, item.count - 1)) / work.per) * w.columns;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = WHOLE ? lane & 15 : lane >> 1, sub = WHOLE ? lane >> 4 : lane & 1;
    const int r = blockIdx.x * 16 + row, rounds = (w.columns / 32 + HALVES - 1) / HALVES;
    const auto column = [&](int i) { return WHOLE ? i * 64 + sub * 32 : i * 32 + sub * 16; };
    float total[MM];
    UNROLL for (int t = 0; t < MM; ++t) total[t] = 0.f;
    for (int i0 = warp; i0 < rounds; i0 += W * U) {
        uint4 raw[U][HALVES];
        float scale[U][HALVES], offset[U][HALVES];
        UNROLL for (int u = 0; u < U; ++u) {
            const int c = column(i0 + u * W);
            if (c >= w.columns) continue;
            UNROLL for (int j = 0; j < HALVES; ++j) {
                raw[u][j] = codes_16<CODE>(w, expert, r, c + 16 * j);
                scale_offset<CODE>(w, expert, r, c + 16 * j, scale[u][j], offset[u][j]);
            }
        }
        UNROLL for (int u = 0; u < U; ++u) {
            const int c = column(i0 + u * W);
            if (c >= w.columns) continue;
            UNROLL for (int j = 0; j < HALVES; ++j) {
                float v[16], by = scale[u][j];
                decode_16<CODE>(raw[u][j], w.is_signed, v);
                if constexpr (CODE <= 8) {
                    if (w.offset == BIASES) {
                        UNROLL for (int i = 0; i < 16; ++i) v[i] = fmaf(by, v[i], offset[u][j]);
                        by = 1.f;
                    } else if (w.offset != NONE) {
                        UNROLL for (int i = 0; i < 16; ++i) v[i] -= offset[u][j];
                    }
                }
                UNROLL for (int t = 0; t < MM; ++t) {
                    if (t >= item.count) break;
                    const auto* a = reinterpret_cast<const float4*>(from[t] + c + 16 * j);
                    total[t] += ((dot_4(v, a[0]) + dot_4(v + 4, a[1])) + (dot_4(v + 8, a[2]) + dot_4(v + 12, a[3]))) * by;
                }
            }
        }
    }
    UNROLL for (int t = 0; t < MM; ++t) {
        total[t] += __shfl_xor_sync(0xffffffffu, total[t], WHOLE ? 16 : 1);
        if (sub == 0) part[warp][t][row] = total[t];
    }
    __syncthreads();
    float* y = work.y[blockIdx.z];
    for (int i = threadIdx.x; i < MM * 16; i += W * 32) {
        const int t = i >> 4;
        if (t >= item.count) continue;
        float v = part[0][t][i & 15];
        UNROLL for (int j = 1; j < W; ++j) v += part[j][t][i & 15];
        y[size_t(plan.pick(item.first + t)) * w.rows + blockIdx.x * 16 + (i & 15)] = v;
    }
}

// ---- Items of up to 64 picks on the tensor cores: a tile of 64 picks by 128 rows, eight warps, 32 columns a stage

constexpr int TILE_ROWS = 128, THREADS = 256;
constexpr int PITCH = 40;  // numbers a row of 32 in shared memory: loads of eight rows then meet no bank twice

DEVICE void load_4(uint32_t* r, const void* shared) {
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE void product_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVICE void product_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// float16 rows, each scaled by a power of two so that its largest value is in [2^13, 2^14); `back` holds the powers.
static __global__ void __launch_bounds__(256) round_f16(const float* __restrict__ x, int k, __half* __restrict__ out, float* __restrict__ back) {
    WAIT_FOR_PREVIOUS();
    __shared__ float peaks[8];
    const int t = blockIdx.x;
    const float* row = x + size_t(t) * k;
    float peak = 0.f;
    for (int c = threadIdx.x * 4; c < k; c += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(row + c);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    UNROLL for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    if ((threadIdx.x & 31) == 0) peaks[threadIdx.x >> 5] = peak;
    __syncthreads();
    peak = peaks[0];
    UNROLL for (int i = 1; i < 8; ++i) peak = fmaxf(peak, peaks[i]);
    int e = 0;
    if (peak > 0.f && peak <= 3.0e38f) {
        frexpf(peak, &e);
        e -= 14;
    }
    const float by = ldexpf(1.f, -e);
    for (int c = threadIdx.x * 4; c < k; c += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(row + c);
        auto* to = reinterpret_cast<__half2*>(out + size_t(t) * k + c);
        to[0] = __floats2half2_rn(v.x * by, v.y * by);
        to[1] = __floats2half2_rn(v.z * by, v.w * by);
    }
    if (threadIdx.x == 0) back[t] = ldexpf(1.f, e);
}

// 16 weights rounded to float32 and then to float16, two a word. Where float16 holds the scale and the offset, one operation
// in float16 does it.
template <int CODE>
DEVICE void weights_f16(const Stack& w, uint4 v, float scale, float offset, uint32_t* out) {
    float q[16];
    decode_16<CODE>(v, w.is_signed, q);
    const bool fast = CODE <= 8 && w.number != F32 && fabsf(scale) >= 0x1p-14f && fabsf(scale) * float(1 << (CODE & 15)) < 32768.f && fabsf(offset) <= 32768.f &&
                      (offset == 0.f || fabsf(offset) >= 0x1p-14f);
    const __half2 s = __float2half2_rn(scale), o = __float2half2_rn(offset);
    UNROLL for (int i = 0; i < 8; ++i) {
        const float a = q[2 * i], b = q[2 * i + 1];
        __half2 h;
        if constexpr (CODE > 8) {
            h = __floats2half2_rn(a * scale, b * scale);
        } else if (w.offset == BIASES) {
            h = fast ? __hfma2(s, __floats2half2_rn(a, b), o) : __floats2half2_rn(fmaf(scale, a, offset), fmaf(scale, b, offset));
        } else {
            h = fast ? __hmul2(__hsub2(__floats2half2_rn(a, b), o), s) : __floats2half2_rn((a - offset) * scale, (b - offset) * scale);
        }
        out[i] = *reinterpret_cast<const uint32_t*>(&h);
    }
}

// Two stages in turn: the next one's inputs and codes are loaded while this one is multiplied. Warp w has the item's picks
// from 32 (w % 2) on and the tile's rows from 32 (w / 2) on.
template <int CODE>
__global__ void __launch_bounds__(THREADS) tile_f16(const Work work, const __half* __restrict__ x, const float* __restrict__ back, const Plan plan) {
    __shared__ __align__(16) __half xs[2][ITEM][PITCH];
    __shared__ __align__(16) __half ws[2][TILE_ROWS][PITCH];
    __shared__ int picks[ITEM];
    WAIT_FOR_PREVIOUS();
    const Stack& w = work.w[blockIdx.z];
    Item item;
    if (!plan.item(blockIdx.y, item)) return;
    const uint8_t* expert = w.data + size_t(item.expert) * w.expert;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp & 1, wn = warp >> 1, m = item.count;
    const int r0 = blockIdx.x * TILE_ROWS, r = r0 + (tid >> 1), half = (tid & 1) * 16, steps = w.columns / 32;
    if (tid < m) picks[tid] = plan.pick(item.first + tid);
    __syncthreads();
    float sum[2][4][4];
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int j = 0; j < 4; ++j)
            UNROLL for (int q = 0; q < 4; ++q) sum[i][j][q] = 0.f;
    const __half* row = tid < m * 4 ? x + size_t(picks[tid >> 2] / work.per) * w.columns + (tid & 3) * 8 : nullptr;
    uint4 a = make_uint4(0, 0, 0, 0), codes = a;
    float scale = 0.f, offset = 0.f;
    const auto fetch = [&](int step) {
        if (row) a = __ldg(reinterpret_cast<const uint4*>(row + step * 32));
        if (r < w.rows) {
            codes = codes_16<CODE>(w, expert, r, step * 32 + half);
            scale_offset<CODE>(w, expert, r, step * 32 + half, scale, offset);
        }
    };
    const auto store = [&](int stage) {
        *reinterpret_cast<uint4*>(&xs[stage][tid >> 2][(tid & 3) * 8]) = a;
        uint32_t v[8];
        weights_f16<CODE>(w, codes, scale, offset, v);
        auto* to = reinterpret_cast<uint4*>(&ws[stage][tid >> 1][half]);
        to[0] = make_uint4(v[0], v[1], v[2], v[3]);
        to[1] = make_uint4(v[4], v[5], v[6], v[7]);
    };
    fetch(0);
    store(0);
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const int stage = step & 1;
        if (step + 1 < steps) fetch(step + 1);
        UNROLL for (int kc = 0; kc < 32; kc += 16) {
            uint32_t fa[2][4];
            UNROLL for (int i = 0; i < 2; ++i) load_4(fa[i], &xs[stage][(wm * 2 + i) * 16 + (lane & 15)][kc + (lane >> 4) * 8]);
            UNROLL for (int j = 0; j < 4; j += 2) {
                uint32_t fb[4];
                load_4(fb, &ws[stage][(wn * 4 + j) * 8 + (lane & 7) + (lane >> 4) * 8][kc + (lane >> 3 & 1) * 8]);
                UNROLL for (int i = 0; i < 2; ++i) {
                    if ((wm * 2 + i) * 16 >= m) continue;  // most items have few picks
                    product_f16(sum[i][j], fa[i], fb[0], fb[1]);
                    product_f16(sum[i][j + 1], fa[i], fb[2], fb[3]);
                }
            }
        }
        if (step + 1 < steps) store(stage ^ 1);
        __syncthreads();
    }
    float* y = work.y[blockIdx.z];
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int h = 0; h < 2; ++h) {
            const int t = (wm * 2 + i) * 16 + (lane >> 2) + h * 8;
            if (t >= m) continue;
            const int pick = picks[t];
            const float by = back[pick / work.per];
            float* to = y + size_t(pick) * w.rows + r0 + wn * 32 + (lane & 3) * 2;
            UNROLL for (int j = 0; j < 4; ++j) {
                if (r0 + (wn * 4 + j) * 8 >= w.rows) continue;
                to[j * 8] = sum[i][j][h * 2] * by;
                to[j * 8 + 1] = sum[i][j][h * 2 + 1] * by;
            }
        }
}

// Three bfloat16 numbers that add up to v.
DEVICE void split_3(float v, __nv_bfloat16& high, __nv_bfloat16& middle, __nv_bfloat16& low) {
    high = __float2bfloat16_rn(v);
    const float rest = v - __bfloat162float(high);
    middle = __float2bfloat16_rn(rest);
    low = __float2bfloat16_rn(rest - __bfloat162float(middle));
}

template <bool BIASED>
struct alignas(16) ExactStage {
    __nv_bfloat16 x[3][ITEM][PITCH], q[TILE_ROWS][PITCH];
    float scale[TILE_ROWS], offset[BIASED ? TILE_ROWS : 1], x_sum[BIASED ? ITEM : 1];
};

// The product to float32's precision, for items of more than `least` picks: the inputs as three bfloat16 numbers each, the
// codes' numbers less the zero point as one, which holds them exactly. A bias times the sum of the inputs is added in float32,
// and the codes are less the one that stands for 0 then.
// Every stage of 32 columns has its own sums, for the tensor cores' additions cut digits off; they are multiplied by the scale
// and added to the total in float32. The tile is laid out as in tile_f16.
template <int CODE>
__global__ void __launch_bounds__(THREADS) tile_f32(const Work work, const float* __restrict__ x, const Plan plan, int least) {
    extern __shared__ __align__(16) unsigned char shared[];
    constexpr bool INTEGER = CODE <= 8;
    using Stage = ExactStage<INTEGER>;
    auto* stages = reinterpret_cast<Stage*>(shared);
    __shared__ int picks[ITEM];
    WAIT_FOR_PREVIOUS();
    const Stack& w = work.w[blockIdx.z];
    Item item;
    if (!plan.item(blockIdx.y, item) || item.count <= least) return;
    const uint8_t* expert = w.data + size_t(item.expert) * w.expert;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp & 1, wn = warp >> 1, m = item.count;
    const int r0 = blockIdx.x * TILE_ROWS, r = r0 + (tid >> 1), half = (tid & 1) * 16, steps = w.columns / 32;
    if (tid < m) picks[tid] = plan.pick(item.first + tid);
    __syncthreads();
    const bool biases = INTEGER && w.offset == BIASES;
    float total[2][4][4];
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int j = 0; j < 4; ++j)
            UNROLL for (int q = 0; q < 4; ++q) total[i][j][q] = 0.f;
    const float* row = tid < m * 4 ? x + size_t(picks[tid >> 2] / work.per) * w.columns + (tid & 3) * 8 : nullptr;
    float4 a[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
    uint4 codes = make_uint4(0, 0, 0, 0);
    float scale = 0.f, offset = 0.f;
    const auto fetch = [&](int step) {
        if (row) {
            const auto* from = reinterpret_cast<const float4*>(row + step * 32);
            a[0] = __ldg(from), a[1] = __ldg(from + 1);
        }
        if (r < w.rows) {
            codes = codes_16<CODE>(w, expert, r, step * 32 + half);
            scale_offset<CODE>(w, expert, r, step * 32 + half, scale, offset);
        }
    };
    const auto store = [&](Stage& to) {
        const float v[8] = {a[0].x, a[0].y, a[0].z, a[0].w, a[1].x, a[1].y, a[1].z, a[1].w};
        UNROLL for (int c = 0; c < 8; ++c) {
            const int at = (tid & 3) * 8 + c;
            split_3(v[c], to.x[2][tid >> 2][at], to.x[1][tid >> 2][at], to.x[0][tid >> 2][at]);
        }
        if (biases) {
            float sum = 0.f;
            UNROLL for (int c = 0; c < 8; ++c) sum += v[c];
            UNROLL for (int d = 2; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
            if ((tid & 3) == 0) to.x_sum[tid >> 2] = sum;
        }
        float q[16];
        decode_16<CODE>(codes, w.is_signed, q);
        // With biases the code nearest to weight 0 is taken off (without one, any code will do): the others are smaller then, and so is
        // the offset. And a weight that is 0 is so in both terms, which under a huge input would not cancel to float32's precision.
        const float less = biases ? fmaxf(0.f, fminf(float((1 << CODE % 32) - 1), rintf(__fdividef(-offset, scale)))) : offset;
        UNROLL for (int c = 0; c < 16; ++c) to.q[tid >> 1][half + c] = __float2bfloat16_rn(INTEGER ? q[c] - less : q[c]);
        if ((tid & 1) == 0) {
            to.scale[tid >> 1] = scale;
            if (biases) to.offset[tid >> 1] = fmaf(scale, less, offset);
        }
    };
    fetch(0);
    store(stages[0]);
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const auto& from = stages[step & 1];
        if (step + 1 < steps) fetch(step + 1);
        float sum[2][4][4];
        UNROLL for (int i = 0; i < 2; ++i)
            UNROLL for (int j = 0; j < 4; ++j)
                UNROLL for (int q = 0; q < 4; ++q) sum[i][j][q] = 0.f;
        UNROLL for (int p = 0; p < 6; ++p) {  // the smallest parts first
            const int kc = (p & 1) * 16;
            uint32_t fa[2][4];
            UNROLL for (int i = 0; i < 2; ++i) load_4(fa[i], &from.x[p / 2][(wm * 2 + i) * 16 + (lane & 15)][kc + (lane >> 4) * 8]);
            UNROLL for (int j = 0; j < 4; j += 2) {
                uint32_t fb[4];
                load_4(fb, &from.q[(wn * 4 + j) * 8 + (lane & 7) + (lane >> 4) * 8][kc + (lane >> 3 & 1) * 8]);
                UNROLL for (int i = 0; i < 2; ++i) {
                    if ((wm * 2 + i) * 16 >= m) continue;
                    product_bf16(sum[i][j], fa[i], fb[0], fb[1]);
                    product_bf16(sum[i][j + 1], fa[i], fb[2], fb[3]);
                }
            }
        }
        UNROLL for (int j = 0; j < 4; ++j)
            UNROLL for (int e = 0; e < 2; ++e) {
                const int at = (wn * 4 + j) * 8 + (lane & 3) * 2 + e;
                const float by = from.scale[at], beside = biases ? from.offset[at] : 0.f;
                UNROLL for (int i = 0; i < 2; ++i)
                    UNROLL for (int h = 0; h < 2; ++h) {
                        float& to = total[i][j][h * 2 + e];
                        if (biases) to += fmaf(from.x_sum[(wm * 2 + i) * 16 + (lane >> 2) + h * 8], beside, sum[i][j][h * 2 + e] * by);
                        else to = fmaf(sum[i][j][h * 2 + e], by, to);
                    }
            }
        if (step + 1 < steps) store(stages[(step & 1) ^ 1]);
        __syncthreads();
    }
    float* y = work.y[blockIdx.z];
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int h = 0; h < 2; ++h) {
            const int t = (wm * 2 + i) * 16 + (lane >> 2) + h * 8;
            if (t >= m) continue;
            float* to = y + size_t(picks[t]) * w.rows + r0 + wn * 32 + (lane & 3) * 2;
            UNROLL for (int j = 0; j < 4; ++j) {
                if (r0 + (wn * 4 + j) * 8 >= w.rows) continue;
                to[j * 8] = total[i][j][h * 2];
                to[j * 8 + 1] = total[i][j][h * 2 + 1];
            }
        }
}

}  // namespace moe_strips
