// Products of an expert's strips with the activations of a few picks, in float32.
#pragma once
#include "strip_tiles.cuh"

namespace strip_tiles {

// ---- Scales and codes, with ordinary loads

DEVICE float half_of(const uint8_t* p, size_t i) { return __half2float(__ldg(reinterpret_cast<const __half*>(p) + i)); }
// Entry `row` of numbers of `bits` bits.
DEVICE int packed_number(const uint8_t* p, int bits, int row) {
    const int bit = row * bits, last = (bit + bits - 1) >> 3;
    const uint32_t low = __ldg(p + (bit >> 3)), high = __ldg(p + last);  // the same byte twice does no harm
    return (low | high << 8) >> (bit & 7) & ((1 << bits) - 1);
}

// weight = scale * (code - less) + offset, for an expert's row r at column c; a code of 8 bits is what `flip` makes of it. The two
// parts of a scale make a product that float32 holds exactly.
template <int CODE, bool GGUF>
DEVICE void scale_offset(const Stack& w, const uint8_t* expert, int r, int c, float& scale, float& offset, float& less) {
    const int row = r & 15;
    const size_t strip = r >> 4, group = strip * w.groups + (GGUF ? c >> (CODE == SIXTEENS ? 4 : 5) : w.group_of(c));
    offset = 0.f, less = CODE < 8 || CODE == SIXTEENS ? float(w.less) : 0.f;
    if (GGUF && w.scale != Scale::HALF) {
        const size_t large = (strip * (w.columns >> 8) + (c >> 8)) * 16 + row;
        scale = half_of(expert + w.large_scales, large);
        if (w.scale == Scale::SIX) {
            scale *= float(packed_number(expert + group * 12, 6, row));
            offset = -(half_of(expert + w.large_offsets, large) * float(packed_number(expert + w.offsets + group * 12, 6, row)));
        } else {
            scale *= float(int8_t(__ldg(expert + group * 16 + row)));
        }
        return;
    }
    const auto number = [&](const uint8_t* p) {
        if (GGUF || w.scale == Scale::HALF) return half_of(p, group * 16 + row);
        if (w.scale == Scale::BFLOAT) return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p) + group * 16 + row));
        return __ldg(reinterpret_cast<const float*>(p) + group * 16 + row);
    };
    scale = number(expert);
    if (w.offset == Offset::NUMBERS) {
        offset = number(expert + w.offsets);
        if (CODE == 8) less = -128.f;
    } else if (!GGUF && w.offset == Offset::ZEROS) {
        less = float(packed_number(expert + w.offsets + group * (2 * w.zero_bits), w.zero_bits, row) + w.zero_add);
    }
}

// The third or fifth bits of a row's 16 columns.
DEVICE uint32_t top_bits(const uint8_t* mask, int row) {
    const int shift = (row & 1) * 4, at = row >> 1;
    const uint32_t a = __ldg(mask + at) >> shift & 15, b = __ldg(mask + 8 + at) >> shift & 15;
    const uint32_t c = __ldg(mask + 16 + at) >> shift & 15, d = __ldg(mask + 24 + at) >> shift & 15;
    return a | b << 4 | c << 8 | d << 12;
}

// The packed codes of row r in the 16 columns from c: the row's words of the step, and for 3 and 5 bits the high ones in the order
// of the columns.
template <int CODE>
DEVICE uint4 codes_16(const Stack& w, const uint8_t* expert, int r, int c) {
    constexpr int B = BITS<CODE>;
    const int row = r & 15;
    const uint8_t* step = expert + w.codes + (size_t(r >> 4) * (w.columns >> 4) + (c >> 4)) * (32 * B);
    const auto word = [&](int line) { return __ldg(reinterpret_cast<const uint32_t*>(step + 64 * line) + row); };
    if constexpr (B == 8) {
        return make_uint4(word(0) ^ w.flip, word(1) ^ w.flip, word(2) ^ w.flip, word(3) ^ w.flip);
    } else if constexpr (B <= 3) {
        return make_uint4(word(0), 0, B == 3 ? top_bits(step + 64, row) : 0, 0);
    } else {
        return make_uint4(word(0), word(1), B == 5 ? top_bits(step + 128, row) : B == 6 ? word(2) : 0, 0);
    }
}

// The 16 numbers the codes stand for.
template <int CODE>
DEVICE void decode_16(uint4 v, float* q) {
    if constexpr (CODE == 8) {
        const uint32_t a[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int i = 0; i < 16; ++i) q[i] = float(int8_t(a[i / 4] >> (8 * (i % 4)) & 255));
    } else if constexpr (CODE == TABLE) {
        const uint32_t a[2] = {v.x, v.y};
        UNROLL for (int i = 0; i < 4; ++i) {
            const uint32_t values = values_4(a[i / 2] >> (4 * (i % 2)) & 0x0f0f0f0fu);
            UNROLL for (int j = 0; j < 4; ++j) q[4 * i + j] = float(int8_t(values >> (8 * j) & 255));
        }
    } else {  // column i is in byte i % 4 of a word, and there in field i / 4
        const uint32_t a[2] = {v.x, v.y};
        UNROLL for (int i = 0; i < 16; ++i) {
            const int byte = 8 * (i % 4), field = 2 * (i / 4);
            if constexpr (CODE <= 3) {
                q[i] = float((v.x >> (byte + field) & 3) | (CODE == 3 ? (v.z >> i & 1) << 2 : 0));
            } else {
                const uint32_t top = CODE == 5 ? (v.z >> i & 1) << 4 : BITS<CODE> == 6 ? (v.z >> (byte + field) & 3) << 4 : 0;
                q[i] = float((a[i / 8] >> (byte + 4 * (i / 4 % 2)) & 15) | top);
            }
        }
    }
}

// ---- Products

DEVICE float gated(float g, float u) { return g / (1.f + expf(-g)) * u; }
DEVICE float dot_4(const float* w, float4 x) { return w[0] * x.x + w[1] * x.y + w[2] * x.z + w[3] * x.w; }

// y[pick] = w x, or with PAIR silu(w x) * (second x), for the strip blockIdx.x and the pick blockIdx.y, whose input is row pick / per of x.
// W warps a matrix. A lane reads 16 columns at a time, of codes of up to 4 bits 32; U loads in flight.
// ADDS: ZEROS if something is taken off the codes, OFFSETS if there is an offset too.
template <int CODE, bool GGUF, Adds ADDS, bool PAIR, int W, int U>
__global__ void __launch_bounds__((PAIR ? 2 : 1) * W * 32) one_pick(const Stack w, const uint8_t* __restrict__ second, const float* __restrict__ x, int per,
                                                                   const int* __restrict__ idx, int n, float* __restrict__ y) {
    constexpr int M = PAIR ? 2 : 1, HALVES = BITS<CODE> <= 4 ? 2 : 1;
    __shared__ float part[M * W][16];
    WAIT_FOR_PREVIOUS();
    const int pick = blockIdx.y, expert_number = idx[pick];
    if (!in_pool(expert_number, n)) return;
    const int warp = (threadIdx.x >> 5) % W, lane = threadIdx.x & 31, row = HALVES == 2 ? lane & 15 : lane >> 1, sub = HALVES == 2 ? lane >> 4 : lane & 1;
    const uint8_t* expert = (PAIR && threadIdx.x >= W * 32 ? second : w.data) + size_t(expert_number) * w.expert;
    const float* from = x + size_t(pick / per) * w.columns;
    const int r = blockIdx.x * 16 + row, rounds = (w.columns / 32 + HALVES - 1) / HALVES;
    const auto column = [&](int i) { return (i * 32 + sub * 16) * HALVES; };
    float total = 0.f;
    for (int i0 = warp; i0 < rounds; i0 += W * U) {
        uint4 raw[U][HALVES];
        float scale[U][HALVES], offset[U][HALVES], less[U][HALVES];
        UNROLL for (int u = 0; u < U; ++u) {
            const int c = column(i0 + u * W);
            if (c >= w.columns) continue;
            UNROLL for (int j = 0; j < HALVES; ++j) {
                raw[u][j] = codes_16<CODE>(w, expert, r, c + 16 * j);
                scale_offset<CODE, GGUF>(w, expert, r, c + 16 * j, scale[u][j], offset[u][j], less[u][j]);
            }
        }
        UNROLL for (int u = 0; u < U; ++u) {
            const int c = column(i0 + u * W);
            if (c >= w.columns) continue;
            UNROLL for (int j = 0; j < HALVES; ++j) {
                float v[16], by = scale[u][j];
                decode_16<CODE>(raw[u][j], v);
                if constexpr (ADDS != Adds::NOTHING) {
                    UNROLL for (int i = 0; i < 16; ++i) v[i] -= less[u][j];
                }
                if constexpr (ADDS == Adds::OFFSETS) {
                    UNROLL for (int i = 0; i < 16; ++i) v[i] = fmaf(by, v[i], offset[u][j]);
                    by = 1.f;
                }
                const auto* a = reinterpret_cast<const float4*>(from + c + 16 * j);
                total += ((dot_4(v, a[0]) + dot_4(v + 4, a[1])) + (dot_4(v + 8, a[2]) + dot_4(v + 12, a[3]))) * by;
            }
        }
    }
    total += __shfl_xor_sync(0xffffffffu, total, HALVES == 2 ? 16 : 1);
    if (sub == 0) part[threadIdx.x >> 5][row] = total;
    __syncthreads();
    if (threadIdx.x >= 16) return;
    float v[M];
    UNROLL for (int a = 0; a < M; ++a) {
        v[a] = part[a * W][threadIdx.x];
        UNROLL for (int j = 1; j < W; ++j) v[a] += part[a * W + j][threadIdx.x];
    }
    y[size_t(pick) * w.rows + blockIdx.x * 16 + threadIdx.x] = PAIR ? gated(v[0], v[M - 1]) : v[0];
}

}  // namespace strip_tiles
