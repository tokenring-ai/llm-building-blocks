// See gguf_matmul.h. mul and mul_q8: straight from the bytes of the file, 256 columns of a row at a time. One token goes
// row by row with sdot. Several share the decoded rows; with smmla, two rows are multiplied by two tokens at once.
//
// The block layouts, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include <cstring>
#include <type_traits>

#include "arm_cpu.h"
#include "gguf_blocks.h"
#include "gguf_matmul.h"
#include "iq_tables.h"

namespace gguf_neon {
namespace {

using arm_cpu::left;
using arm_cpu::right;

constexpr int ROWS = 8;     // decoded at once, if there are several tokens
constexpr int TOKENS = 32;  // at once: their 256 columns stay in the L1 cache beside the rows
constexpr float BASE = 254;  // a digit is worth 1 / 254 of the one before: what a rounding leaves is never above 127

alignas(64) constexpr Eights<256> GRID2_XXS(GRID_IQ2_XXS);
alignas(64) constexpr Eights<512> GRID2_XS(GRID_IQ2_XS);
alignas(64) constexpr Eights<1024> GRID2_S(GRID_IQ2_S);
alignas(64) constexpr Eights<2048> GRID1(IQ1_CODES, true);
alignas(64) constexpr Fours<256> GRID3_XXS(GRID_IQ3_XXS, true);
alignas(64) constexpr Fours<512> GRID3_S(GRID_IQ3_S, false);
alignas(64) constexpr Signs<128> SIGNS7;
alignas(64) constexpr Signs<256> SIGNS8;

#define DOTPROD_LAMBDA __attribute__((always_inline, target("+dotprod")))

constexpr int least(int a, int b) { return a < b ? a : b; }

template <Type T>
constexpr bool SUPER = block_columns(T) == 256;
template <Type T>  // the formats that have an offset
constexpr bool OFFSET = T == Q4_1 || T == Q5_1 || T == Q2_K || T == Q4_K || T == Q5_K;
template <Type T>  // columns that share a scale: 16 or 32
constexpr bool BY16 = T == Q2_K || T == Q3_K || T == Q6_K || T == IQ2_XS || T == IQ2_S || T == IQ1_M;
template <Type T>
constexpr int UNITS = BY16<T> ? 16 : 8;  // scales in 256 columns
template <Type T>  // what the decoder leaves on the codes, for the products to take off
constexpr int ZERO = T == Q6_K ? 32 : T == Q3_K ? 4 : 0;
template <Type T>
constexpr int DIGITS = T == Q8_0 || T == IQ4_NL || T == IQ4_XS ? 4 : 3;  // of an activation in mul
template <Type T>  // the formats in which one column of 32 can have a weight of zero and the others not, see take_large
constexpr bool APART = T < IQ2_XXS;

template <class T>
INLINE T read(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
INLINE float half(uint16_t bits) { return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits))), 0); }
INLINE float half(const uint8_t* p) { return half(read<uint16_t>(p)); }
INLINE int8x16_t s8(uint8x16_t v) { return vreinterpretq_s8_u8(v); }

// The scales of 256 columns of a row: weight = d * scale * code + e * offset. The formats of 32 columns have d and e in
// `ds` and `es`.
struct Scales {
    int32_t scale[16], offset[16];
    float d, e;
    float ds[8], es[8];
};
struct Row : Scales {
    int8x16_t q[16];
    INLINE void put(int i, int8x16_t v) { q[i] = v; }
};
INLINE void widen(uint8x16_t v, int32_t* to) {
    const uint16x8_t a = vmovl_u8(vget_low_u8(v)), b = vmovl_high_u8(v);
    const uint32x4x4_t all = {{vmovl_u16(vget_low_u16(a)), vmovl_high_u16(a), vmovl_u16(vget_low_u16(b)), vmovl_high_u16(b)}};
    std::memcpy(to, &all, 64);
}
INLINE void widen(int8x16_t v, int32_t* to) {
    const int16x8_t a = vmovl_s8(vget_low_s8(v)), b = vmovl_high_s8(v);
    const int32x4x4_t all = {{vmovl_s16(vget_low_s16(a)), vmovl_high_s16(a), vmovl_s16(vget_low_s16(b)), vmovl_high_s16(b)}};
    std::memcpy(to, &all, 64);
}

// ---- Decoding: first the scales, then to.put(i, codes) for each 16 columns in their order

// Sixteen magnitudes from two or four entries of a table, with their signs.
INLINE int8x16_t negate(uint8x16_t v, uint64_t const* a, uint64_t const* b) {
    const uint8x16_t m = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(a), vld1_u64(b)));
    return s8(vsubq_u8(veorq_u8(v, m), m));
}
INLINE uint8x16_t eights(const uint64_t* a, const uint64_t* b) { return vreinterpretq_u8_u64(vcombine_u64(vld1_u64(a), vld1_u64(b))); }
INLINE uint8x16_t fours(const uint32_t* a, const uint32_t* b, const uint32_t* c, const uint32_t* d) {
    return vreinterpretq_u8_u32(vld1q_lane_u32(d, vld1q_lane_u32(c, vld1q_lane_u32(b, vld1q_dup_u32(a), 1), 2), 3));
}
// Sixteen codes of IQ1: two entries of its table, plus 1 or minus 1 for each eight. `h`: the index's three high bits, then the sign.
INLINE int8x16_t ternary(const uint8_t* low, uint32_t h0, uint32_t h1) {
    const uint8x16_t v = eights(GRID1.at + (low[0] | (h0 & 7) << 8), GRID1.at + (low[1] | (h1 & 7) << 8));
    return s8(vaddq_u8(v, vcombine_u8(vdup_n_u8(h0 & 8 ? 255 : 1), vdup_n_u8(h1 & 8 ? 255 : 1))));
}

template <Type T, class To>
DOTPROD INLINE void decode_super(const uint8_t* w, Scales& r, To& to) {
    const uint8x16_t m4 = vdupq_n_u8(15);
    if constexpr (T == Q4_K || T == Q5_K) {
        const uint32_t a = read<uint32_t>(w + 4), b = read<uint32_t>(w + 8), c = read<uint32_t>(w + 12);
        const uint64_t scale = (a & 0x3f3f3f3f) | uint64_t((c & 0x0f0f0f0f) | (a >> 2 & 0x30303030)) << 32;
        const uint64_t least = (b & 0x3f3f3f3f) | uint64_t((c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030)) << 32;
        widen(vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(scale), vcreate_u64(least))), r.scale);
        std::memcpy(r.offset, r.scale + 8, 32);
        r.d = half(w), r.e = -half(w + 2);
        const uint8_t* codes = w + (T == Q4_K ? 16 : 48);
        UNROLL for (int c = 0; c < 4; ++c) {
            int8x16_t high[2];
            UNROLL for (int i = 0; i < 2; ++i) {
                const uint8x16_t v = vld1q_u8(codes + 32 * c + 16 * i);
                if constexpr (T == Q5_K) {
                    const uint8x16_t h = vld1q_u8(w + 16 + 16 * i), m5 = vdupq_n_u8(31), g = right(h, 2 * c + 1);
                    to.put(4 * c + i, s8(vandq_u8(vsliq_n_u8(v, right(h, 2 * c), 4), m5)));
                    high[i] = s8(vandq_u8(vsriq_n_u8(left(g, 4), v, 4), m5));
                } else {
                    to.put(4 * c + i, s8(vandq_u8(v, m4)));
                    high[i] = s8(vshrq_n_u8(v, 4));
                }
            }
            to.put(4 * c + 2, high[0]), to.put(4 * c + 3, high[1]);
        }
    } else if constexpr (T == Q6_K) {
        widen(vld1q_s8(reinterpret_cast<const int8_t*>(w + 192)), r.scale);
        r.d = half(w + 208);
        const auto put = [&](int i, uint8x16_t v) DOTPROD_LAMBDA { to.put(i, s8(vandq_u8(v, vdupq_n_u8(63)))); };
        UNROLL for (int a = 0; a < 2; ++a) {
            uint8x16_t v[4], h[2], g[2];
            UNROLL for (int i = 0; i < 4; ++i) v[i] = vld1q_u8(w + 64 * a + 16 * i);
            UNROLL for (int i = 0; i < 2; ++i) h[i] = vld1q_u8(w + 128 + 32 * a + 16 * i), g[i] = vshrq_n_u8(h[i], 2);
            UNROLL for (int i = 0; i < 2; ++i) put(8 * a + i, vsliq_n_u8(v[i], h[i], 4));
            UNROLL for (int i = 0; i < 2; ++i) put(8 * a + 2 + i, vsliq_n_u8(v[2 + i], g[i], 4));
            UNROLL for (int i = 0; i < 2; ++i) put(8 * a + 4 + i, vsriq_n_u8(h[i], v[i], 4));
            UNROLL for (int i = 0; i < 2; ++i) put(8 * a + 6 + i, vsriq_n_u8(g[i], v[2 + i], 4));
        }
    } else if constexpr (T == Q3_K) {
        const uint8x8_t v = vld1_u8(w + 96);
        const uint32_t t = read<uint32_t>(w + 104);
        const uint32_t tops[4] = {t & 0x03030303, t >> 2 & 0x03030303, t >> 4 & 0x03030303, t >> 6 & 0x03030303};
        const uint8x16_t low = vcombine_u8(vand_u8(v, vdup_n_u8(15)), vshr_n_u8(v, 4));
        widen(vsubq_s8(s8(vorrq_u8(low, vshlq_n_u8(vreinterpretq_u8_u32(vld1q_u32(tops)), 4))), vdupq_n_s8(32)), r.scale);
        r.d = half(w + 108);
        UNROLL for (int c = 0; c < 8; ++c)
            UNROLL for (int i = 0; i < 2; ++i) {
                const uint8x16_t low = right(vld1q_u8(w + 32 + 32 * (c / 4) + 16 * i), c % 4 * 2);
                to.put(2 * c + i, s8(vandq_u8(vsliq_n_u8(low, right(vld1q_u8(w + 16 * i), c), 2), vdupq_n_u8(7))));
            }
    } else if constexpr (T == Q2_K) {
        const uint8x16_t v = vld1q_u8(w);
        widen(vandq_u8(v, m4), r.scale), widen(vshrq_n_u8(v, 4), r.offset);
        r.d = half(w + 80), r.e = -half(w + 82);
        UNROLL for (int c = 0; c < 8; ++c)
            UNROLL for (int i = 0; i < 2; ++i) to.put(2 * c + i, s8(vandq_u8(right(vld1q_u8(w + 16 + 32 * (c / 4) + 16 * i), c % 4 * 2), vdupq_n_u8(3))));
    } else if constexpr (T == IQ2_XXS || T == IQ3_XXS) {
        r.d = half(w) * (T == IQ2_XXS ? 0.125f : 0.25f);
        UNROLL for (int i = 0; i < 8; ++i) {
            const uint8_t* at = w + 2 + 8 * i;
            const uint32_t s = read<uint32_t>(T == IQ2_XXS ? at + 4 : w + 66 + 4 * i);
            r.scale[i] = int32_t(2 * (s >> 28) + 1);
            UNROLL for (int h = 0; h < 2; ++h) {
                uint8x16_t v;
                if constexpr (T == IQ2_XXS) v = eights(GRID2_XXS.at + at[2 * h], GRID2_XXS.at + at[2 * h + 1]);
                else v = fours(GRID3_XXS.at + at[4 * h], GRID3_XXS.at + at[4 * h + 1], GRID3_XXS.at + at[4 * h + 2], GRID3_XXS.at + at[4 * h + 3]);
                to.put(2 * i + h, negate(v, SIGNS7.at + (s >> 14 * h & 127), SIGNS7.at + (s >> (14 * h + 7) & 127)));
            }
        }
    } else if constexpr (T == IQ2_XS) {
        r.d = half(w) * 0.125f;
        UNROLL for (int i = 0; i < 16; ++i) {
            const uint32_t u = read<uint32_t>(w + 2 + 4 * i);
            r.scale[i] = int32_t(2 * (w[66 + i / 2] >> 4 * (i % 2) & 15) + 1);
            to.put(i, negate(eights(GRID2_XS.at + (u & 511), GRID2_XS.at + (u >> 16 & 511)), SIGNS7.at + (u >> 9 & 127), SIGNS7.at + (u >> 25)));
        }
    } else if constexpr (T == IQ2_S) {
        r.d = half(w) * 0.125f;
        UNROLL for (int i = 0; i < 16; ++i) {
            const uint32_t high = uint32_t(w[66 + i / 2]) >> 4 * (i % 2);
            const uint8_t *low = w + 2 + 2 * i, *s = w + 34 + 2 * i;
            r.scale[i] = int32_t(2 * (w[74 + i / 2] >> 4 * (i % 2) & 15) + 1);
            to.put(i, negate(eights(GRID2_S.at + (low[0] | (high & 3) << 8), GRID2_S.at + (low[1] | (high >> 2 & 3) << 8)), SIGNS8.at + s[0], SIGNS8.at + s[1]));
        }
    } else if constexpr (T == IQ3_S) {
        r.d = half(w);
        UNROLL for (int i = 0; i < 8; ++i) r.scale[i] = int32_t(2 * (w[106 + i / 2] >> 4 * (i % 2) & 15) + 1);
        UNROLL for (int i = 0; i < 16; ++i) {
            const uint32_t high = uint32_t(w[66 + i / 2]) >> 4 * (i % 2);
            const uint8_t *low = w + 2 + 4 * i, *s = w + 74 + 2 * i;
            const auto at = [&](int h) { return GRID3_S.at + (low[h] | (high >> h & 1) << 8); };
            to.put(i, negate(fours(at(0), at(1), at(2), at(3)), SIGNS8.at + s[0], SIGNS8.at + s[1]));
        }
    } else if constexpr (T == IQ4_XS) {
        r.d = half(w);
        const int8x16_t values = vld1q_s8(IQ4_VALUES);
        const uint32_t high = read<uint16_t>(w + 2);
        UNROLL for (int i = 0; i < 8; ++i) {
            const uint8x16_t v = vld1q_u8(w + 8 + 16 * i);
            r.scale[i] = int32_t(int((w[4 + i / 2] >> 4 * (i % 2) & 15) | (high >> 2 * i & 3) << 4) - 32);
            to.put(2 * i, vqtbl1q_s8(values, vandq_u8(v, m4))), to.put(2 * i + 1, vqtbl1q_s8(values, vshrq_n_u8(v, 4)));
        }
    } else if constexpr (T == IQ1_S) {
        r.d = half(w) * 0.125f;
        UNROLL for (int i = 0; i < 8; ++i) {
            const uint32_t h = read<uint16_t>(w + 34 + 2 * i), minus = h >> 12 & 8;
            r.scale[i] = int32_t(2 * (h >> 12 & 7) + 1);
            UNROLL for (int l = 0; l < 2; ++l) to.put(2 * i + l, ternary(w + 2 + 4 * i + 2 * l, (h >> 6 * l & 7) | minus, (h >> (6 * l + 3) & 7) | minus));
        }
    } else {
        static_assert(T == IQ1_M);
        r.d = half(uint16_t(w[49] >> 4 | (w[51] & 0xf0) | (w[53] & 0xf0) << 4 | (w[55] & 0xf0) << 8)) * 0.125f;
        UNROLL for (int i = 0; i < 16; ++i) {
            const uint32_t h = w[32 + i];
            r.scale[i] = int32_t(2 * (read<uint16_t>(w + 48 + 2 * (i / 4)) >> 3 * (i % 4) & 7) + 1);
            to.put(i, ternary(w + 2 * i, h & 15, h >> 4));
        }
    }
}

// Eight blocks of 32 columns.
template <Type T, class To>
DOTPROD INLINE void decode_blocks(const uint8_t* w, Scales& r, To& to) {
    constexpr int B = block_bytes(T), CODES = T == Q8_0 ? 2 : B - 16;
    uint16_t d[8], e[8] = {};
    UNROLL for (int c = 0; c < 8; ++c) {
        d[c] = read<uint16_t>(w + c * B);
        if constexpr (OFFSET<T>) e[c] = read<uint16_t>(w + c * B + 2);
    }
    const auto floats = [](const uint16_t* from, float* to) {
        const float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(from));
        vst1q_f32(to, vcvt_f32_f16(vget_low_f16(v))), vst1q_f32(to + 4, vcvt_high_f32_f16(v));
    };
    floats(d, r.ds);
    if constexpr (OFFSET<T>) floats(e, r.es);
    UNROLL for (int c = 0; c < 8; ++c, w += B) {
        if constexpr (T == Q8_0) {
            const int8x16x2_t v = vld1q_s8_x2(reinterpret_cast<const int8_t*>(w + CODES));
            to.put(2 * c, v.val[0]), to.put(2 * c + 1, v.val[1]);
        } else {
            const uint8x16_t v = vld1q_u8(w + CODES);
            uint8x16_t low = vandq_u8(v, vdupq_n_u8(15)), high = vshrq_n_u8(v, 4);
            if constexpr (T == Q5_0 || T == Q5_1) {  // the fifth bits, one for each column
                const uint8x16_t each = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201)), ten = vdupq_n_u8(16);
                const auto fifth = [&](const uint8_t* p) { return vandq_u8(vtstq_u8(vcombine_u8(vdup_n_u8(p[0]), vdup_n_u8(p[1])), each), ten); };
                low = vorrq_u8(low, fifth(w + CODES - 4)), high = vorrq_u8(high, fifth(w + CODES - 2));
            }
            if constexpr (T == IQ4_NL) {
                const int8x16_t values = vld1q_s8(IQ4_VALUES);
                to.put(2 * c, vqtbl1q_s8(values, low)), to.put(2 * c + 1, vqtbl1q_s8(values, high));
            } else {
                const int8x16_t zero = vdupq_n_s8(T == Q4_0 ? 8 : T == Q5_0 ? 16 : 0);
                to.put(2 * c, vsubq_s8(s8(low), zero)), to.put(2 * c + 1, vsubq_s8(s8(high), zero));
            }
        }
    }
}

// Number p of the 256 columns of a row of k. The last may be filled up with zeros.
template <Type T, class To>
DOTPROD INLINE void decode(const uint8_t* row, int p, int k, Scales& r, To& to) {
    constexpr size_t BYTES = block_bytes(T) * (256 / block_columns(T));
    const uint8_t* w = row + p * BYTES;
    if constexpr (SUPER<T>) {
        decode_super<T>(w, r, to);
    } else {
        uint8_t rest[BYTES];
        if (k - 256 * p < 256) {
            const size_t bytes = row_bytes(T, k % 256);
            std::memcpy(rest, w, bytes), std::memset(rest + bytes, 0, BYTES - bytes);
            w = rest;
        }
        decode_blocks<T>(w, r, to);
    }
}

// ---- Activations: 256 columns of a token as D rows of 8-bit digits

// ONE: a single scale for all 256, as the formats of 256 columns have it in mul_q8. Their offsets take sums as integers.
template <int D>
struct Token {
    int8_t q[D][256];
    float scale[8];        // of each 32 columns
    int32_t sum[16];       // of the digits, by 16 columns; for ONE
    float total[16];       // of the values, by 16 columns (for BY16) or 32; else
};

INLINE int8x16_t narrow(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) {
    return vqmovn_high_s16(vqmovn_s16(vqmovn_high_s32(vqmovn_s32(a), b)), vqmovn_high_s32(vqmovn_s32(c), d));
}
INLINE float32x4_t largest(const float* x, int n) {
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (int j = 0; j < n; j += 16) {
        a = vmaxq_f32(a, vabsq_f32(vld1q_f32(x + j))), b = vmaxq_f32(b, vabsq_f32(vld1q_f32(x + j + 4)));
        c = vmaxq_f32(c, vabsq_f32(vld1q_f32(x + j + 8))), d = vmaxq_f32(d, vabsq_f32(vld1q_f32(x + j + 12)));
    }
    return vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d));
}

// Q8_K's rounding: the scale is from the first of the largest, with its sign; halves to even.
void round256(const float* x, Token<1>& t) {
    const float peak = vmaxvq_f32(largest(x, 256));
    if (peak == 0) {
        std::memset(&t, 0, sizeof t);
        return;
    }
    int at = 0;
    const float32x4_t p = vdupq_n_f32(peak);
    while (!vmaxvq_u32(vceqq_f32(vabsq_f32(vld1q_f32(x + at)), p))) at += 4;
    while (x[at] != peak && x[at] != -peak) ++at;
    const float inverse = -127.f / x[at];
    t.scale[0] = 1.f / inverse;
    for (int i = 0; i < 16; ++i) {
        const float* v = x + 16 * i;
        const auto code = [&](int j) { return vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j), inverse)); };
        const int8x16_t q = narrow(code(0), code(4), code(8), code(12));
        vst1q_s8(t.q[0] + 16 * i, q);
        t.sum[i] = vaddlvq_s8(q);
    }
}

// Q8_0's: a float16 scale for each 32 columns, halves away from zero.
void round32(const float* x, int columns, Token<1>& t) {
    if (columns < 256) std::memset(&t, 0, sizeof t);
    for (int b = 0; b < columns / 32; ++b, x += 32) {
        const float d = vmaxvq_f32(largest(x, 32)) / 127.f, inverse = d != 0 ? 1.f / d : 0.f;
        t.scale[b] = vgetq_lane_f32(vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(d))), 0);
        int sum = 0;
        for (int i = 0; i < 32; i += 16) {
            const auto code = [&](int j) { return vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + j), inverse)); };
            const int8x16_t q = narrow(code(0), code(4), code(8), code(12));
            vst1q_s8(t.q[0] + 32 * b + i, q);
            sum += vaddlvq_s8(q);
        }
        t.total[b] = t.scale[b] * float(sum);
    }
}

// The few activations of 32 beside which the others would lose digits: 0 in `v` then, and add_large multiplies them. While at most
// four of those that are not 0, and less than half, reach `small` times the largest, it is taken out with what is close to it. (More
// than four are no outliers but values spread wide, as those between a feed-forward layer's matrices, and each costs a column.)
// Returns which ones, one bit each, and the largest of the others in `peak`.
INLINE uint32_t take_large(float32x4_t (&v)[8], float& peak, float small) {
    uint32_t taken = 0;
    while (peak < __builtin_inff()) {
        uint32x4_t high = vdupq_n_u32(0), zeros = high;  // minus their numbers
        UNROLL for (int i = 0; i < 8; ++i) high = vaddq_u32(high, vcageq_f32(v[i], vdupq_n_f32(peak * small)));
        const int count = -int32_t(vaddvq_u32(high));
        if (__builtin_expect(count > 4, 1)) break;
        UNROLL for (int i = 0; i < 8; ++i) zeros = vaddq_u32(zeros, vceqzq_f32(v[i]));
        if (2 * count >= 32 + int32_t(vaddvq_u32(zeros))) break;
        const float close = peak * 0.125f;
        float32x4_t most = vdupq_n_f32(0);
        for (int i = 0; i < 8; ++i) {
            const uint32x4_t bits = {1, 2, 4, 8}, these = vcgeq_f32(vabsq_f32(v[i]), vdupq_n_f32(close));
            taken |= vaddvq_u32(vandq_u32(these, bits)) << 4 * i;
            v[i] = vbslq_f32(these, vdupq_n_f32(0), v[i]);
            most = vmaxq_f32(most, vabsq_f32(v[i]));
        }
        peak = vmaxvq_f32(most);
    }
    return taken;
}

// x = scale * (q[0] + q[1] / BASE + q[2] / BASE^2 ...), a scale for each 32 columns. Each digit rounds what the ones before left.
// APART: taken[b] tells which of the 32 are not in the digits. An activation is off by at most 2^-24 of the largest, so several
// that reach a 32nd of it have 19 bits left for where the largest meets a zero; with four digits 2^-31, and 20 for a 2048th.
template <int D, bool TOTAL16, bool APART>
void digits(const float* x, int columns, Token<D>& t, uint32_t* taken) {
    if (columns < 256) std::memset(&t, 0, sizeof t);
    for (int b = 0; b < columns / 32; ++b, x += 32) {
        float peak = vmaxvq_f32(largest(x, 32));
        float32x4_t rest[8];
        UNROLL for (int i = 0; i < 8; ++i) rest[i] = vld1q_f32(x + 4 * i);
        if constexpr (APART) taken[b] = take_large(rest, peak, D == 3 ? 0x1p-5f : 0x1p-11f);
        float scale = peak / 127.f, inverse = peak > 0 ? 127.f / peak : 0.f;
        t.scale[b] = scale;
        float total[2] = {}, worth = 1;
        for (int d = 0; d < D; ++d) {
            UNROLL for (int h = 0; h < 2; ++h) {
                int32x4_t c[4];
                UNROLL for (int i = 0; i < 4; ++i) {
                    float32x4_t& v = rest[4 * h + i];
                    c[i] = vcvtnq_s32_f32(vmulq_n_f32(v, inverse));
                    v = vfmsq_n_f32(v, vcvtq_f32_s32(c[i]), scale);
                }
                const int8x16_t q = narrow(c[0], c[1], c[2], c[3]);
                vst1q_s8(t.q[d] + 32 * b + 16 * h, q);
                total[h] += float(vaddlvq_s8(q)) * worth;
            }
            scale /= BASE, inverse *= BASE, worth /= BASE;
        }
        if (TOTAL16) t.total[2 * b] = t.scale[b] * total[0], t.total[2 * b + 1] = t.scale[b] * total[1];
        else t.total[b] = t.scale[b] * (total[0] + total[1]);
    }
}

// Integers below 2^22 as floats, exactly: they become the low bits of 1.5 * 2^23. (Arm's Neoverse cores convert four integers
// only every other cycle, but add eight in one.)
INLINE float32x4_t small_float(int32x4_t v) {
    const float32x4_t base = vdupq_n_f32(12582912);
    return vsubq_f32(vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(base), v)), base);
}
// Whether the sums of 32 columns, times their scales where they have two, stay below that.
template <Type T>
constexpr bool SMALL = !BY16<T> || T == Q2_K || T == Q3_K || T == IQ1_M;

// The sums of D digits as one number, relative to the first digit.
template <Type T, int D>
INLINE float32x4_t join(const int32x4_t (&v)[D]) {
    const auto number = [](int32x4_t i) { return SMALL<T> ? small_float(i) : vcvtq_f32_s32(i); };
    float32x4_t f = number(v[D - 1]);
    UNROLL for (int d = D - 2; d >= 0; --d) f = vfmaq_n_f32(number(v[d]), f, 1 / BASE);
    return f;
}

// a * d + b * e, all in one rounding or nearly. The two products of 256 columns can cancel to a hundredth of their size, so what
// the first one's rounding cuts off is added again.
INLINE float32x4_t difference(int32x4_t a, float32x4_t d, int32x4_t b, float32x4_t e) {
    const float32x4_t v = vcvtq_f32_s32(a), p = vmulq_f32(v, d), cut = vfmaq_f32(vnegq_f32(p), v, d);
    return vaddq_f32(vfmaq_f32(p, vcvtq_f32_s32(b), e), cut);
}

// ---- One row by one token

// The product of 256 columns, which takes the row's codes 16 columns at a time, in their order.
template <Type T, int D, bool ONE>
struct Product {
    const Scales& r;
    const Token<D>& t;
    int32x4_t v[D], sum = vdupq_n_s32(0), unit[4];
    float32x4_t part[4];

    INLINE Product(const Scales& r, const Token<D>& t) : r(r), t(t) {}
    DOTPROD INLINE void put(int i, int8x16_t q) {
        if (ZERO<T> && !ONE) q = vsubq_s8(q, vdupq_n_s8(ZERO<T>));  // if ONE, it comes off the sums
        UNROLL for (int d = 0; d < D; ++d) {
            const int8x16_t x = vld1q_s8(t.q[d] + 16 * i);
            const int32x4_t p = vdotq_s32(i % 2 && !BY16<T> ? v[d] : vdupq_n_s32(0), q, x);
            if constexpr (!BY16<T> || ONE) v[d] = p;
            else v[d] = i % 2 ? vmlaq_n_s32(v[d], p, r.scale[i]) : vmulq_n_s32(p, r.scale[i]);
        }
        if constexpr (ONE) {  // four sums with a scale each, and four multiplications in one
            if (!BY16<T> && i % 2 == 0) return;
            const int u = BY16<T> ? i : i / 2;
            unit[u % 4] = v[0];
            if (u % 4 == 3) sum = vmlaq_s32(sum, vpaddq_s32(vpaddq_s32(unit[0], unit[1]), vpaddq_s32(unit[2], unit[3])), vld1q_s32(r.scale + u - 3));
        }
        if (ONE || i % 2 == 0) return;
        const int c = i / 2;
        const float w = !SUPER<T> ? r.ds[c] : BY16<T> ? r.d : r.d * float(r.scale[c]);
        const float32x4_t f = join<T, D>(v);
        part[c % 4] = c < 4 ? vmulq_n_f32(f, w * t.scale[c]) : vfmaq_n_f32(part[c % 4], f, w * t.scale[c]);
    }
    INLINE float32x4_t added_to(float32x4_t y) {
        if constexpr (ONE) {
            if constexpr (ZERO<T> != 0) {
                int32x4_t o = vdupq_n_s32(0);
                UNROLL for (int c = 0; c < 16; c += 4) o = vmlaq_s32(o, vld1q_s32(r.scale + c), vld1q_s32(t.sum + c));
                sum = vmlaq_n_s32(sum, o, -ZERO<T>);
            }
            if constexpr (OFFSET<T>) {
                int32x4_t o = vdupq_n_s32(0);
                UNROLL for (int c = 0; c < UNITS<T>; c += 4)
                    o = vmlaq_s32(o, vld1q_s32(r.offset + c), BY16<T> ? vld1q_s32(t.sum + c) : vpaddq_s32(vld1q_s32(t.sum + 2 * c), vld1q_s32(t.sum + 2 * c + 4)));
                return vfmaq_n_f32(y, difference(sum, vdupq_n_f32(r.d), o, vdupq_n_f32(r.e)), t.scale[0]);
            }
            return vfmaq_n_f32(y, vcvtq_f32_s32(sum), r.d * t.scale[0]);
        } else {
            if constexpr (OFFSET<T>) {
                UNROLL for (int c = 0; c < UNITS<T>; c += 4) {
                    const float32x4_t o = SUPER<T> ? vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(r.offset + c)), r.e) : vld1q_f32(r.es + c);
                    part[c / 4] = vfmaq_f32(part[c / 4], o, vld1q_f32(t.total + c));
                }
            }
            return vaddq_f32(y, vaddq_f32(vaddq_f32(part[0], part[1]), vaddq_f32(part[2], part[3])));
        }
    }
};

// ---- Two rows by two tokens. Eight columns of the one lie beside the same eight of the other, as smmla takes them, and
// four numbers belong to row 0 and token 0, 0 and 1, 1 and 0, 1 and 1.

struct TwoRows {
    int8_t q[512];
    int32x4_t scale[16], offset[16];  // ONE, or `scale` for BY16
    float32x4_t w[8], o[16];          // else: d * scale of each 32 columns, and e * offset
    float32x4_t d, e;                 // ONE
};
template <int D>
struct TwoTokens {
    int8_t q[D][512];
    float32x4_t scale[8], total[16];
    int32x4_t sum[16];
};

INLINE void zip(const int8x16_t* a, const int8x16_t* b, int zero, int8_t* to) {
    UNROLL for (int i = 0; i < 16; ++i) {
        const int8x16_t z = vdupq_n_s8(int8_t(zero));
        const int64x2_t u = vreinterpretq_s64_s8(zero ? vsubq_s8(a[i], z) : a[i]), v = vreinterpretq_s64_s8(zero ? vsubq_s8(b[i], z) : b[i]);
        vst1q_s8(to + 32 * i, vreinterpretq_s8_s64(vzip1q_s64(u, v))), vst1q_s8(to + 32 * i + 16, vreinterpretq_s8_s64(vzip2q_s64(u, v)));
    }
}
template <class V, class T>
INLINE V by_row(T a, T b) {
    const T v[4] = {a, a, b, b};
    V r;
    std::memcpy(&r, v, sizeof r);
    return r;
}
template <class V, class T>
INLINE V by_token(T a, T b) {
    const T v[4] = {a, b, a, b};
    V r;
    std::memcpy(&r, v, sizeof r);
    return r;
}

template <Type T, bool ONE>
void pair_rows(const Row& a, const Row& b, TwoRows& to) {
    zip(a.q, b.q, ZERO<T>, to.q);
    if constexpr (SUPER<T>) {
        if (ONE || BY16<T>)
            for (int c = 0; c < UNITS<T>; ++c) to.scale[c] = by_row<int32x4_t, int32_t>(a.scale[c], b.scale[c]);
        if (ONE && OFFSET<T>)
            for (int c = 0; c < UNITS<T>; ++c) to.offset[c] = by_row<int32x4_t, int32_t>(a.offset[c], b.offset[c]);
        to.d = by_row<float32x4_t>(a.d, b.d);
        if (OFFSET<T>) to.e = by_row<float32x4_t>(a.e, b.e);
        if (!ONE) {
            for (int c = 0; c < 8; ++c) to.w[c] = BY16<T> ? to.d : by_row<float32x4_t>(a.d * float(a.scale[c]), b.d * float(b.scale[c]));
            if (OFFSET<T>)
                for (int c = 0; c < UNITS<T>; ++c) to.o[c] = by_row<float32x4_t>(a.e * float(a.offset[c]), b.e * float(b.offset[c]));
        }
    } else {
        for (int c = 0; c < 8; ++c) {
            to.w[c] = by_row<float32x4_t>(a.ds[c], b.ds[c]);
            if (OFFSET<T>) to.o[c] = by_row<float32x4_t>(a.es[c], b.es[c]);
        }
    }
}

template <Type T, int D, bool ONE>
void pair_tokens(const Token<D>& a, const Token<D>& b, TwoTokens<D>& to) {
    for (int d = 0; d < D; ++d) {
        int8x16_t u[16], v[16];
        std::memcpy(u, a.q[d], 256), std::memcpy(v, b.q[d], 256);
        zip(u, v, 0, to.q[d]);
    }
    if (ONE) {
        to.scale[0] = by_token<float32x4_t>(a.scale[0], b.scale[0]);
        if (OFFSET<T>)
            for (int c = 0; c < UNITS<T>; ++c)
                to.sum[c] = BY16<T> ? by_token<int32x4_t>(a.sum[c], b.sum[c]) : by_token<int32x4_t>(a.sum[2 * c] + a.sum[2 * c + 1], b.sum[2 * c] + b.sum[2 * c + 1]);
    } else {
        for (int c = 0; c < 8; ++c) to.scale[c] = by_token<float32x4_t>(a.scale[c], b.scale[c]);
        if (OFFSET<T>)
            for (int c = 0; c < UNITS<T>; ++c) to.total[c] = by_token<float32x4_t>(a.total[c], b.total[c]);
    }
}

// R pairs of rows by C pairs of tokens. Each register of codes is multiplied by the digits of all C, and the other way round:
// one of each by one of each would be two loads for a product, and a core loads no more than it multiplies.
template <Type T, int D, bool ONE, int R, int C>
I8MM INLINE void product4(const TwoRows* r, const TwoTokens<D>* t, float32x4_t (*y)[ROWS / 2]) {
    int32x4_t v[D][C][R], sum[C][R];
    float32x4_t part[C][R];
    UNROLL for (int x = 0; x < C; ++x)
        UNROLL for (int i = 0; i < R; ++i) sum[x][i] = vdupq_n_s32(0), part[x][i] = vdupq_n_f32(0);
    for (int c = 0; c < 8; ++c) {
        UNROLL for (int d = 0; d < D; ++d) {
            UNROLL for (int e = 0; e < 2; ++e) {
                int32x4_t p[C][R];
                UNROLL for (int x = 0; x < C; ++x)
                    UNROLL for (int i = 0; i < R; ++i) p[x][i] = e == 0 || BY16<T> ? vdupq_n_s32(0) : v[d][x][i];
                UNROLL for (int h = 0; h < 2; ++h) {
                    const int at = 64 * c + 32 * e + 16 * h;
                    int8x16_t a[C];
                    UNROLL for (int x = 0; x < C; ++x) a[x] = vld1q_s8(t[x].q[d] + at);
                    UNROLL for (int i = 0; i < R; ++i) {
                        const int8x16_t q = vld1q_s8(r[i].q + at);
                        UNROLL for (int x = 0; x < C; ++x) p[x][i] = vmmlaq_s32(p[x][i], q, a[x]);
                    }
                }
                UNROLL for (int x = 0; x < C; ++x)
                    UNROLL for (int i = 0; i < R; ++i) {
                        if constexpr (!BY16<T>) {
                            v[d][x][i] = p[x][i];
                            if (ONE && e == 1) sum[x][i] = vmlaq_s32(sum[x][i], p[x][i], r[i].scale[c]);
                        } else if constexpr (ONE) {
                            sum[x][i] = vmlaq_s32(sum[x][i], p[x][i], r[i].scale[2 * c + e]);
                        } else {
                            v[d][x][i] = e == 0 ? vmulq_s32(p[x][i], r[i].scale[2 * c]) : vmlaq_s32(v[d][x][i], p[x][i], r[i].scale[2 * c + 1]);
                        }
                    }
            }
        }
        if constexpr (!ONE)
            UNROLL for (int x = 0; x < C; ++x)
                UNROLL for (int i = 0; i < R; ++i) {
                    int32x4_t digits[D];
                    UNROLL for (int d = 0; d < D; ++d) digits[d] = v[d][x][i];
                    const float32x4_t f = join<T, D>(digits), by = vmulq_f32(r[i].w[c], t[x].scale[c]);
                    if constexpr (OFFSET<T>) {  // the products and their offsets can nearly cancel: that comes before the sum
                        constexpr int PER = UNITS<T> / 8;
                        float32x4_t own = vmulq_f32(f, by);
                        UNROLL for (int h = 0; h < PER; ++h) own = vfmaq_f32(own, r[i].o[PER * c + h], t[x].total[PER * c + h]);
                        part[x][i] = vaddq_f32(part[x][i], own);
                    } else {
                        part[x][i] = vfmaq_f32(part[x][i], f, by);
                    }
                }
    }
    UNROLL for (int x = 0; x < C; ++x)
        UNROLL for (int i = 0; i < R; ++i) {
            if constexpr (ONE) {
                if constexpr (OFFSET<T>) {
                    int32x4_t o = vdupq_n_s32(0);
                    UNROLL for (int c = 0; c < UNITS<T>; ++c) o = vmlaq_s32(o, r[i].offset[c], t[x].sum[c]);
                    y[x][i] = vfmaq_f32(y[x][i], difference(sum[x][i], r[i].d, o, r[i].e), t[x].scale[0]);
                } else {
                    y[x][i] = vfmaq_f32(y[x][i], vcvtq_f32_s32(sum[x][i]), vmulq_f32(r[i].d, t[x].scale[0]));
                }
            } else {
                y[x][i] = vaddq_f32(y[x][i], part[x][i]);
            }
        }
}

// ---- Activations that are not in the digits

struct Large {
    int column;
    uint32_t tokens;  // one bit each
};
struct Larges {
    const Large* at;
    int count;
    const float* x;  // of the tokens, [k] each
};

// Adds to `at` the columns of 32 that any of m tokens has left out: bit j of taken[8 t] is column j's.
int list_large(const uint32_t* taken, int m, int first, Large* at) {
    uint32_t any = 0;
    int count = 0;
    for (int t = 0; t < m; ++t) any |= taken[8 * t];
    for (; any; any &= any - 1) {
        const int j = __builtin_ctz(any);
        at[count] = {first + j, 0};
        for (int t = 0; t < m; ++t) at[count].tokens |= (taken[8 * t] >> j & 1) << t;
        ++count;
    }
    return count;
}

// The weight in column c of a row's bytes, rounded once.
template <Type T>
INLINE float weight(const uint8_t* row, int c) {
    const uint8_t* w = row + c / block_columns(T) * block_bytes(T);
    c %= block_columns(T);
    if constexpr (T == Q8_0) {
        return half(w) * float(int8_t(w[2 + c]));
    } else if constexpr (!SUPER<T>) {
        return __builtin_fmaf(half(w), float(code<T>(w, c) - (T == Q4_0 ? 8 : T == Q5_0 ? 16 : 0)), OFFSET<T> ? half(w + 2) : 0.f);
    } else {
        constexpr int AT = T == Q2_K ? 80 : T == Q3_K ? 108 : T == Q6_K ? 208 : 0;
        const int u = c / (256 / UNITS<T>);
        const float whole = float(scale<T>(w, u) * (code<T>(w, c) - ZERO<T>));
        if constexpr (OFFSET<T>) return __builtin_fmaf(half(w + AT), whole, -half(w + AT + 2) * float(minimum<T>(w, u)));
        return half(w + AT) * whole;
    }
}

// Adds their products with one row to the row's outputs, in float32.
template <Type T>
INLINE void add_large(const uint8_t* row, int k, const Larges& large, float* y, size_t ldy) {
    if constexpr (APART<T>)
        for (int i = 0; i < large.count; ++i) {
            const Large& l = large.at[i];
            const float w = weight<T>(row, l.column);
            for (uint32_t left = l.tokens; left; left &= left - 1) {
                const size_t t = size_t(__builtin_ctz(left));
                y[t * ldy] = __builtin_fmaf(w, large.x[t * k + l.column], y[t * ldy]);
            }
        }
}

// ---- Whole matrices

template <Type T, int D, bool ONE>
DOTPROD void one_token(const uint8_t* W, int n, int k, const Token<D>* x, const Larges& large, float* y) {
    for (int r = 0; r < n; ++r) {
        float32x4_t sum = vdupq_n_f32(0);
        for (int p = 0; p < (k + 255) / 256; ++p) {
            Scales scales;
            Product<T, D, ONE> product(scales, x[p]);
            decode<T>(W + r * row_bytes(T, k), p, k, scales, product);
            sum = product.added_to(sum);
        }
        y[r] = vaddvq_f32(sum);
        add_large<T>(W + r * row_bytes(T, k), k, large, y + r, 0);
    }
}

template <Type T, int D, bool ONE>
DOTPROD void several_tokens(const uint8_t* W, int n, int k, const Token<D>* x, int m, const Larges& large, float* y, size_t ldy) {
    for (int r0 = 0; r0 < n; r0 += ROWS) {
        const int count = least(ROWS, n - r0);
        float32x4_t sum[TOKENS][ROWS];
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < count; ++r) sum[t][r] = vdupq_n_f32(0);
        Row row[ROWS];
        for (int p = 0; p < (k + 255) / 256; ++p) {
            for (int r = 0; r < count; ++r) decode<T>(W + (r0 + r) * row_bytes(T, k), p, k, row[r], row[r]);
            for (int t = 0; t < m; ++t)
                for (int r = 0; r < count; ++r) {
                    Product<T, D, ONE> product(row[r], x[size_t(p) * m + t]);
                    UNROLL for (int i = 0; i < 16; ++i) product.put(i, row[r].q[i]);
                    sum[t][r] = product.added_to(sum[t][r]);
                }
        }
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < count; ++r) y[t * ldy + r0 + r] = vaddvq_f32(sum[t][r]);
        for (int r = 0; r < count; ++r) add_large<T>(W + (r0 + r) * row_bytes(T, k), k, large, y + r0 + r, ldy);
    }
}

// m is the number of pairs; if `odd`, the last pair has one token twice, and so has the last pair of rows if n is odd.
template <Type T, int D, bool ONE>
I8MM void token_pairs(const uint8_t* W, int n, int k, const TwoTokens<D>* x, int m, bool odd, const Larges& large, float* y, size_t ldy) {
    for (int r0 = 0; r0 < n; r0 += ROWS) {
        const int count = least(ROWS, n - r0), pairs = (count + 1) / 2;
        float32x4_t sum[TOKENS / 2][ROWS / 2];
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < pairs; ++r) sum[t][r] = vdupq_n_f32(0);
        Row row[2];
        TwoRows two[ROWS / 2];
        for (int p = 0; p < (k + 255) / 256; ++p) {
            for (int r = 0; r < count; ++r) {
                decode<T>(W + (r0 + r) * row_bytes(T, k), p, k, row[r % 2], row[r % 2]);
                if (r % 2 || r == count - 1) pair_rows<T, ONE>(row[0], row[r % 2], two[r / 2]);
            }
            const TwoTokens<D>* a = x + size_t(p) * m;
            for (int t = 0; t < m; t += 2)
                if (pairs == 4 && D == 1 && t + 1 < m) product4<T, D, ONE, 4, 2>(two, a + t, sum + t);
                else
                    for (int i = t; i < least(t + 2, m); ++i)
                        if (pairs == 4) product4<T, D, ONE, 4, 1>(two, a + i, sum + i);
                        else
                            for (int r = 0; r < pairs; ++r) product4<T, D, ONE, 1, 1>(two + r, a + i, reinterpret_cast<float32x4_t(*)[ROWS / 2]>(&sum[i][r]));
        }
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < count; ++r) {
                float v[4];
                vst1q_f32(v, sum[t][r / 2]);
                y[2 * t * ldy + r0 + r] = v[r % 2 * 2];
                if (t < m - 1 || !odd) y[(2 * t + 1) * ldy + r0 + r] = v[r % 2 * 2 + 1];
            }
        for (int r = 0; r < count; ++r) add_large<T>(W + (r0 + r) * row_bytes(T, k), k, large, y + r0 + r, ldy);
    }
}

size_t digits_bytes(int k, int m) {
    const size_t parts = (size_t(k) + 255) / 256, pairs = (size_t(least(m, TOKENS)) + 1) / 2;
    return parts * pairs * sizeof(TwoTokens<4>);
}

// round(x, columns, digits, taken) of up to 256 columns, see `digits`.
template <Type T, int D, bool ONE, class Round>
void all(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm, Round round) {
    const int parts = (k + 255) / 256;
    auto* listed = reinterpret_cast<Large*>(static_cast<char*>(scratch) + digits_bytes(k, m));
    for (int t0 = 0; t0 < m; t0 += TOKENS, x += size_t(TOKENS) * k, y += TOKENS * ldy) {
        const int count = least(TOKENS, m - t0);
        uint32_t taken[TOKENS][8] = {};
        Larges large{listed, 0, x};
        const auto list = [&](int p) {
            if constexpr (APART<T> && !ONE)
                for (int b = 0; b < least(8, k / 32 - 8 * p); ++b) large.count += list_large(taken[0] + b, count, 256 * p + 32 * b, listed + large.count);
        };
        if (count == 1 || !i8mm) {
            auto* a = static_cast<Token<D>*>(scratch);
            for (int p = 0; p < parts; ++p) {
                for (int t = 0; t < count; ++t) round(x + size_t(t) * k + 256 * p, least(256, k - 256 * p), a[size_t(p) * count + t], taken[t]);
                list(p);
            }
            if (count == 1) one_token<T, D, ONE>(W, n, k, a, large, y);
            else several_tokens<T, D, ONE>(W, n, k, a, count, large, y, ldy);
            continue;
        }
        const int pairs = (count + 1) / 2;
        auto* a = static_cast<TwoTokens<D>*>(scratch);
        for (int p = 0; p < parts; ++p) {
            for (int t = 0; t < pairs; ++t) {
                Token<D> two[2];
                const int second = 2 * t + 1 < count;
                for (int i = 0; i <= second; ++i) round(x + size_t(2 * t + i) * k + 256 * p, least(256, k - 256 * p), two[i], taken[2 * t + i]);
                pair_tokens<T, D, ONE>(two[0], two[second], a[size_t(p) * pairs + t]);
            }
            list(p);
        }
        token_pairs<T, D, ONE>(W, n, k, a, pairs, count % 2, large, y, ldy);
    }
}

template <class F>
void with_type(Type type, F f) {
#define CASE(T) \
    case T: return f(std::integral_constant<Type, T>());
    switch (type) {
        CASE(Q4_0) CASE(Q4_1) CASE(Q5_0) CASE(Q5_1) CASE(Q8_0) CASE(Q2_K) CASE(Q3_K) CASE(Q4_K) CASE(Q5_K) CASE(Q6_K)
        CASE(IQ2_XXS) CASE(IQ2_XS) CASE(IQ3_XXS) CASE(IQ1_S) CASE(IQ4_NL) CASE(IQ3_S) CASE(IQ2_S) CASE(IQ4_XS) CASE(IQ1_M)
    }
#undef CASE
}

}  // namespace

bool available() { return arm_cpu::dotprod(); }
bool i8mm_available() { return arm_cpu::dotprod() && arm_cpu::i8mm(); }

size_t scratch_bytes(int k, int m) {
    return digits_bytes(k, m) + size_t(k) * sizeof(Large);
}

void mul(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    with_type(type, [&](auto t) {
        constexpr Type T = t();
        all<T, DIGITS<T>, false>(W, n, k, x, m, y, ldy, scratch, i8mm, digits<DIGITS<T>, BY16<T>, APART<T>>);
    });
}

void mul_q8(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    with_type(type, [&](auto t) {
        constexpr Type T = t();
        all<T, 1, SUPER<T>>(W, n, k, x, m, y, ldy, scratch, i8mm, [](const float* from, int columns, Token<1>& to, uint32_t*) {
            if constexpr (SUPER<T>) round256(from, to);
            else round32(from, columns, to);
        });
    });
}

}  // namespace gguf_neon
