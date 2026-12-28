// See gguf_matmul.h. mul_q8x1 and mul_q8x2: strips of 16 rows, 16 columns a step, so that one token's sums need no adding
// across a register, and several tokens share the unpacked codes.
#include <cstring>
#include <type_traits>

#include "arm_cpu.h"
#include "gguf_matmul.h"
#include "iq_tables.h"

#define DOTPROD_LAMBDA __attribute__((always_inline, target("+dotprod")))

namespace gguf_neon {
namespace {

using arm_cpu::left;
using arm_cpu::right;

constexpr int ROWS = 16, STEP = 16, BLOCK = 32;  // rows of a strip, columns of a step, columns that share an activation scale
constexpr int LINES = 32;                        // of digits at once: the unpacked 32 columns and theirs stay in the L1 cache

constexpr int least(int a, int b) { return a < b ? a : b; }
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// How a format lies in a strip. A step is four quarters of 64 bytes, 4 columns of 16 rows each: row r, column c of the quarter
// is byte 4 r + c. Codes of 2 and 3 bits have all four quarters in 64 bytes, of 4 and 5 bits two, of 6 bits two and the high
// 2 bits of all four in 64 more. Third and fifth bits follow in 32 bytes: that of byte b of quarter Q is bit 2 Q + b / 32 of
// byte b % 32.
template <Type T>
struct Format {
    static constexpr int BITS = T == Q8_0 ? 8 : T == Q6_K ? 6 : T == Q5_0 || T == Q5_1 || T == Q5_K ? 5 : T == Q3_K ? 3 : T == Q2_K ? 2 : 4;
    static constexpr int STEP_BYTES = 32 * BITS;
    static constexpr bool SUPER = block_columns(T) == 256;            // small integer scales, and a float16 for 256 columns
    static constexpr bool BY16 = T == Q2_K || T == Q3_K || T == Q6_K;  // columns that share a scale: 16 or 32
    static constexpr bool TABLE = T == IQ4_NL || T == IQ4_XS;
    static constexpr bool MINIMUM = T == Q2_K || T == Q4_K || T == Q5_K, BIAS = T == Q4_1 || T == Q5_1;
    static constexpr int ZERO = T == Q4_0 ? 8 : T == Q5_0 ? 16 : T == Q6_K ? 32 : T == Q3_K ? 4 : 0;
    // Bytes of the scales of 32 columns of a strip. Two float16 (scale, bias), or a byte a scale and a minimum.
    static constexpr int SCALE_BYTES = SUPER ? ROWS * (BY16 ? 2 : 1) * (MINIMUM ? 2 : 1) : ROWS * (BIAS ? 4 : 2);
};
template <Type T>
constexpr size_t strip_bytes(int k) {
    using F = Format<T>;
    return size_t(k) / STEP * F::STEP_BYTES + aligned(size_t(k) / BLOCK * F::SCALE_BYTES + (F::SUPER ? size_t(k) / 256 * 2 * ROWS * (F::MINIMUM ? 2 : 1) : 0));
}

template <class F>
bool with_type(Type type, F f) {
#define CASE(T) \
    case T: f(std::integral_constant<Type, T>()); return true;
    switch (type) {
        CASE(Q4_0) CASE(Q4_1) CASE(Q5_0) CASE(Q5_1) CASE(Q8_0) CASE(Q2_K) CASE(Q3_K) CASE(Q4_K) CASE(Q5_K) CASE(Q6_K) CASE(IQ4_NL) CASE(IQ4_XS)
        default: return false;
    }
#undef CASE
}

// ---- Packing (plain code: it runs once)

// Code, scale and minimum of column c of a block, from the bytes of the file; `scale` and `minimum` are of c's 16 or 32 columns.
template <Type T>
int code(const uint8_t* w, int c) {
    const int j = c % 32, a = c / 128, p = c / 32 % 4;
    if (T == Q8_0) return w[2 + c];
    if (T == Q4_K || T == Q5_K) {
        const int byte = w[(T == Q4_K ? 16 : 48) + 32 * (c / 64) + j], q = c / 32 % 2 ? byte >> 4 : byte & 15;
        return T == Q5_K ? q | (w[16 + j] >> c / 32 & 1) << 4 : q;
    }
    if (T == Q6_K) return (w[64 * a + 32 * (p % 2) + j] >> 4 * (p / 2) & 15) | (w[128 + 32 * a + j] >> 2 * p & 3) << 4;
    if (T == Q3_K) return (w[32 + 32 * a + j] >> 2 * p & 3) | (w[j] >> (4 * a + p) & 1) << 2;
    if (T == Q2_K) return w[16 + 32 * a + j] >> 2 * p & 3;
    if (T == IQ4_XS) w += 8 + 16 * (c / 32), c = j;
    else w += block_bytes(T) - 16;
    const int q = c < 16 ? w[c] & 15 : w[c - 16] >> 4;
    return T == Q5_0 || T == Q5_1 ? q | (w[c / 8 - 4] >> c % 8 & 1) << 4 : q;
}
template <Type T>
int scale(const uint8_t* w, int u) {
    if (T == Q4_K || T == Q5_K) return u < 4 ? w[4 + u] & 63 : (w[8 + u] & 15) | (w[u] >> 6) << 4;
    if (T == Q6_K) return int8_t(w[192 + u]);
    if (T == Q3_K) return ((u < 8 ? w[96 + u] & 15 : w[88 + u] >> 4) | (w[104 + u % 4] >> 2 * (u / 4) & 3) << 4) - 32;
    if (T == Q2_K) return w[u] & 15;
    return ((w[4 + u / 2] >> 4 * (u % 2) & 15) | (w[2 + u / 4] >> 2 * (u % 4) & 3) << 4) - 32;  // IQ4_XS
}
template <Type T>
int minimum(const uint8_t* w, int u) {
    if (T == Q2_K) return w[u] >> 4;
    return u < 4 ? w[8 + u] & 63 : (w[8 + u] >> 4) | (w[4 + u] >> 6) << 4;
}

template <int BITS>
void put_code(uint8_t* step, int row, int column, int q) {
    const int quarter = column / 4, lane = 4 * row + column % 4;
    if (BITS == 8) step[64 * quarter + lane] = uint8_t(q);
    else if (BITS >= 4) step[64 * (quarter / 2) + lane] |= uint8_t((q & 15) << 4 * (quarter % 2));
    else step[lane] |= uint8_t((q & 3) << 2 * quarter);
    if (BITS == 6) step[128 + lane] |= uint8_t(q >> 4 << 2 * quarter);
    if (BITS == 5 || BITS == 3) step[(BITS == 5 ? 128 : 64) + lane % 32] |= uint8_t(q >> (BITS - 1) << (2 * quarter + lane / 32));
}

template <Type T>
void pack_strips(const uint8_t* W, int n, int k, uint8_t* packed) {
    using F = Format<T>;
    std::memset(packed, 0, packed_bytes(T, n, k));  // rows past the last have scales of zero
    constexpr int COLUMNS = block_columns(T), B = int(block_bytes(T));
    for (int r = 0; r < n; ++r) {
        uint8_t* codes = packed + r / ROWS * strip_bytes<T>(k);
        uint8_t* scales = codes + size_t(k) / STEP * F::STEP_BYTES;
        uint8_t* whole = scales + size_t(k) / BLOCK * F::SCALE_BYTES;
        const int row = r % ROWS;
        for (int first = 0; first < k; first += COLUMNS) {
            const uint8_t* w = W + r * row_bytes(T, k) + size_t(first / COLUMNS) * B;
            for (int c = 0; c < COLUMNS; ++c) put_code<F::BITS>(codes + size_t((first + c) / STEP) * F::STEP_BYTES, row, c % STEP, code<T>(w, c));
            uint8_t* s = scales + size_t(first / BLOCK) * F::SCALE_BYTES;
            if constexpr (!F::SUPER) {
                std::memcpy(s + 2 * row, w, 2);
                if (F::BIAS) std::memcpy(s + 2 * ROWS + 2 * row, w + 2, 2);
            } else {
                constexpr int PER = F::BY16 ? 2 : 1;
                for (int u = 0; u < 8 * PER; ++u) {
                    uint8_t* to = s + size_t(u / PER) * F::SCALE_BYTES + u % PER * ROWS + row;
                    to[0] = uint8_t(scale<T>(w, u));
                    if (F::MINIMUM) to[PER * ROWS] = uint8_t(minimum<T>(w, u));
                }
                constexpr int D = T == Q2_K ? 80 : T == Q3_K ? 108 : T == Q6_K ? 208 : 0;
                uint8_t* d = whole + size_t(first / 256) * 2 * ROWS * (F::MINIMUM ? 2 : 1);
                std::memcpy(d + 2 * row, w + D, 2);
                if (F::MINIMUM) std::memcpy(d + 2 * ROWS + 2 * row, w + D + 2, 2);
            }
        }
    }
}

// ---- Sixteen numbers of a strip

struct Floats {
    float32x4_t v[4];
};
struct Ints {
    int32x4_t v[4];
};
INLINE Floats halves(const uint8_t* p) {
    const float16x8_t a = vreinterpretq_f16_u8(vld1q_u8(p)), b = vreinterpretq_f16_u8(vld1q_u8(p + 16));
    return {{vcvt_f32_f16(vget_low_f16(a)), vcvt_high_f32_f16(a), vcvt_f32_f16(vget_low_f16(b)), vcvt_high_f32_f16(b)}};
}
INLINE Ints bytes(const uint8_t* p) {
    const int8x16_t v = vreinterpretq_s8_u8(vld1q_u8(p));
    const int16x8_t a = vmovl_s8(vget_low_s8(v)), b = vmovl_high_s8(v);
    return {{vmovl_s16(vget_low_s16(a)), vmovl_high_s16(a), vmovl_s16(vget_low_s16(b)), vmovl_high_s16(b)}};
}

// ---- Unpacking

// Rows 4 g .. 4 g + 3 of quarter Q as they are multiplied: table looked up, but no zero taken off.
template <Type T, int Q>
INLINE int8x16_t unpack(const uint8_t* p, int g, int8x16_t values) {
    constexpr int BITS = Format<T>::BITS;
    if constexpr (BITS == 8) {
        return vreinterpretq_s8_u8(vld1q_u8(p + 64 * Q + 16 * g));
    } else {
        uint8x16_t v = vld1q_u8(p + (BITS >= 4 ? 64 * (Q / 2) : 0) + 16 * g);
        if constexpr (BITS == 4) {
            v = Q % 2 ? vshrq_n_u8(v, 4) : vandq_u8(v, vdupq_n_u8(15));
        } else if constexpr (BITS == 2) {
            v = right(v, 2 * Q);
            if (Q < 3) v = vandq_u8(v, vdupq_n_u8(3));
        } else {  // the high bits are shifted in beside the low ones, and what else comes with either is cut off
            const uint8x16_t h = vld1q_u8(p + (BITS == 6 ? 128 + 16 * g : 32 * BITS - 32 + 16 * (g % 2)));
            const uint8x16_t to0 = right(h, BITS == 6 ? 2 * Q : 2 * Q + g / 2);
            if constexpr (BITS == 3) v = vsliq_n_u8(right(v, 2 * Q), to0, 2);
            else if constexpr (Q % 2 == 0) v = vsliq_n_u8(v, to0, 4);
            else if constexpr (BITS == 6) v = vsriq_n_u8(Q == 1 ? vshlq_n_u8(h, 2) : vshrq_n_u8(h, 2), v, 4);
            else v = vsriq_n_u8(vshlq_n_u8(to0, 4), v, 4);
            v = vandq_u8(v, vdupq_n_u8((1 << BITS) - 1));
        }
        if constexpr (Format<T>::TABLE) return vqtbl1q_s8(values, v);
        return vreinterpretq_s8_u8(v);
    }
}

// ---- Activations: 32 columns as one or two 8-bit digits

struct Digit {
    int32_t sum[4];     // of the first 16 columns' digits, the second's, all; with two digits, 256 times the first ones' plus the second ones'
    float scale[4];     // of the last digit; the same times the sums
};

INLINE int8x16_t narrow(const int32x4_t* c) {
    return vqmovn_high_s16(vqmovn_s16(vqmovn_high_s32(vqmovn_s32(c[0]), c[1])), vqmovn_high_s32(vqmovn_s32(c[2]), c[3]));
}

template <int DIGITS>
INLINE void round_block(const float* x, int8_t* q, Digit& to) {
    float32x4_t v[8], most = vdupq_n_f32(0);
    UNROLL for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(x + 4 * i), most = vmaxq_f32(most, vabsq_f32(v[i]));
    const float peak = vmaxvq_f32(most), scale = peak / 127.f, inverse = peak > 0 ? 127.f / peak : 0.f;
    int32x4_t c[8];
    UNROLL for (int i = 0; i < 8; ++i) c[i] = vcvtnq_s32_f32(vmulq_n_f32(v[i], inverse));  // halves to even
    UNROLL for (int h = 0; h < 2; ++h) {
        const int8x16_t a = narrow(c + 4 * h);
        vst1q_s8(q + 16 * h, a);
        to.sum[h] = vaddlvq_s8(a);
    }
    to.scale[0] = scale;
    if constexpr (DIGITS == 2) {
        UNROLL for (int i = 0; i < 8; ++i) c[i] = vcvtnq_s32_f32(vmulq_n_f32(vfmsq_n_f32(v[i], vcvtq_f32_s32(c[i]), scale), 256 * inverse));
        UNROLL for (int h = 0; h < 2; ++h) {
            const int8x16_t a = narrow(c + 4 * h);
            vst1q_s8(q + 32 + 16 * h, a);
            to.sum[h] = 256 * to.sum[h] + vaddlvq_s8(a);
        }
        to.scale[0] = scale * (1 / 256.f);
    }
    to.sum[2] = to.sum[0] + to.sum[1], to.sum[3] = 0;
    UNROLL for (int h = 0; h < 3; ++h) to.scale[1 + h] = to.scale[0] * float(to.sum[h]);
}

// ---- Sums of products, scaled and added

// Integers below 2^22 as floats, exactly: they become the low bits of 1.5 * 2^23. (Arm's Neoverse cores convert four integers
// only every other cycle, but add eight in one.) `less`: 1.5 * 2^23 and what else to subtract.
INLINE float32x4_t small_float(int32x4_t v, float32x4_t less = vdupq_n_f32(12582912)) {
    return vsubq_f32(vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(vdupq_n_f32(12582912)), v)), less);
}

// Scales of 32 columns of a strip: weight = scale * (code - ZERO) + offset, or scale * part[h] * (code - ZERO) + offsets[h] in
// the first and the second 16 columns.
template <Type T>
struct Scales {
    using F = Format<T>;
    static constexpr int PER = F::BY16 ? 2 : 1;
    Floats whole, wholes;  // of the 256 columns
    Floats scale, offset[2];
    Ints part[2];
    INLINE void load256(const uint8_t* p) {
        whole = halves(p);
        if constexpr (F::MINIMUM) wholes = halves(p + 2 * ROWS);
    }
    INLINE void load(const uint8_t* p) {
        if constexpr (!F::SUPER) {
            scale = halves(p);
            if constexpr (F::BIAS) offset[0] = halves(p + 2 * ROWS);
        } else {
            UNROLL for (int h = 0; h < PER; ++h) {
                part[h] = bytes(p + ROWS * h);
                if constexpr (F::MINIMUM) {  // exact, a number of 11 bits by one of 6
                    const Ints least = bytes(p + ROWS * (PER + h));
                    UNROLL for (int g = 0; g < 4; ++g) offset[h].v[g] = vnegq_f32(vmulq_f32(wholes.v[g], small_float(least.v[g])));
                }
            }
            UNROLL for (int g = 0; g < 4; ++g) scale.v[g] = PER == 1 ? vmulq_f32(whole.v[g], small_float(part[0].v[g])) : whole.v[g];
        }
    }
};

// What a token's 32 columns bring to every sum.
template <Type T, int DIGITS>
struct Token {
    static constexpr int PER = Scales<T>::PER, ZERO = Format<T>::ZERO;
    static constexpr bool SMALL = PER == 1 && DIGITS == 1;  // 32 * 127 * 128 at most
    float32x4_t scale, less;
    int32x4_t zero[2];  // times the sums

    INLINE Token(const Digit& x) : scale(vld1q_f32(x.scale)) {
        if constexpr (ZERO != 0) {
            const int32x4_t v = vmulq_s32(vld1q_s32(x.sum), vdupq_n_s32(ZERO));
            if constexpr (PER == 2) zero[0] = vdupq_laneq_s32(v, 0), zero[1] = vdupq_laneq_s32(v, 1);
            else zero[0] = vdupq_laneq_s32(v, 2);
        }
        if constexpr (SMALL) less = vreinterpretq_f32_s32(ZERO ? vaddq_s32(vreinterpretq_s32_f32(vdupq_n_f32(12582912)), zero[0]) : vreinterpretq_s32_f32(vdupq_n_f32(12582912)));
    }

    // Adds the products of rows 4 g .. 4 g + 3 to `to`. dot[h][digit]: those of the first and the second 16 columns if they
    // have scales apart, else dot[0] of all 32. The zero comes off the integers, so nothing is lost where a large activation
    // meets a code near it.
    INLINE void add(const Scales<T>& s, int g, const int32x4_t (&dot)[2][DIGITS], float32x4_t& to) const {
        float32x4_t f;
        if constexpr (SMALL) {
            f = small_float(dot[0][0], less);
        } else {
            int32x4_t v[PER];
            UNROLL for (int h = 0; h < PER; ++h) {
                v[h] = DIGITS == 2 ? vaddq_s32(vshlq_n_s32(dot[h][0], 8), dot[h][DIGITS - 1]) : dot[h][0];
                if constexpr (ZERO != 0) v[h] = vsubq_s32(v[h], zero[h]);
            }
            if constexpr (PER == 1) {
                f = vcvtq_f32_s32(v[0]);
            } else if constexpr (DIGITS == 1) {  // for Q2_K and Q3_K at most half of 32 * 127 * 32 * 128
                const int32x4_t all = vmlaq_s32(vmulq_s32(v[0], s.part[0].v[g]), v[1], s.part[1].v[g]);
                f = T == Q6_K ? vcvtq_f32_s32(all) : small_float(all);
            } else {  // too large for 32 bits
                f = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(v[0]), small_float(s.part[0].v[g])), vcvtq_f32_s32(v[1]), small_float(s.part[1].v[g]));
            }
        }
        const float32x4_t by = vmulq_laneq_f32(s.scale.v[g], scale, 0);
        if constexpr (Format<T>::BIAS || Format<T>::MINIMUM) {  // the two can nearly cancel: that comes before the sum
            float32x4_t own = vmulq_f32(f, by);
            if constexpr (PER == 1) own = vfmaq_laneq_f32(own, s.offset[0].v[g], scale, 3);
            else own = vfmaq_laneq_f32(vfmaq_laneq_f32(own, s.offset[0].v[g], scale, 1), s.offset[1].v[g], scale, 2);
            to = vaddq_f32(to, own);
        } else {
            to = vfmaq_f32(to, f, by);
        }
    }
};

INLINE void store(float* y, int rows, const float32x4_t* v) {
    if (rows >= ROWS) {
        UNROLL for (int g = 0; g < 4; ++g) vst1q_f32(y + 4 * g, v[g]);
        return;
    }
    float all[ROWS];
    UNROLL for (int g = 0; g < 4; ++g) vst1q_f32(all + 4 * g, v[g]);
    std::memcpy(y, all, size_t(rows) * 4);
}

// Where the parts of a strip are.
template <Type T>
struct Strip {
    const uint8_t *codes, *scales, *whole;
    Strip(const uint8_t* packed, int strip, int k)
        : codes(packed + strip * strip_bytes<T>(k)), scales(codes + size_t(k) / STEP * Format<T>::STEP_BYTES),
          whole(scales + size_t(k) / BLOCK * Format<T>::SCALE_BYTES) {}
    INLINE void load(int block, Scales<T>& s) const {
        using F = Format<T>;
        if (F::SUPER && block % 8 == 0) s.load256(whole + size_t(block / 8) * 2 * ROWS * (F::MINIMUM ? 2 : 1));
        s.load(scales + size_t(block) * F::SCALE_BYTES);
    }
};

// ---- One token: the codes go from the strip into sdot without a stop in memory

template <Type T, int DIGITS>
DOTPROD void one_token(const uint8_t* packed, int n, int k, const int8_t* q, const Digit* x, float* y) {
    using F = Format<T>;
    const int8x16_t values = vld1q_s8(IQ4_VALUES);
    for (int strip = 0; strip * ROWS < n; ++strip) {
        const Strip<T> w(packed, strip, k);
        Scales<T> s = {};
        float32x4_t sum[4];
        UNROLL for (int g = 0; g < 4; ++g) sum[g] = vdupq_n_f32(0);
        for (int b = 0; b < k / BLOCK; ++b) {
            w.load(b, s);
            int8x16_t a[DIGITS][2];
            const Token<T, DIGITS> token(x[b]);
            UNROLL for (int d = 0; d < DIGITS; ++d)
                UNROLL for (int e = 0; e < 2; ++e) a[d][e] = vld1q_s8(q + BLOCK * (size_t(b) * DIGITS + d) + STEP * e);
            UNROLL for (int g = 0; g < 4; ++g) {
                int32x4_t dot[2][DIGITS];
                UNROLL for (int e = 0; e < 2; ++e) {
                    const uint8_t* p = w.codes + (size_t(b) * 2 + e) * F::STEP_BYTES;
                    const int8x16_t c[4] = {unpack<T, 0>(p, g, values), unpack<T, 1>(p, g, values), unpack<T, 2>(p, g, values), unpack<T, 3>(p, g, values)};
                    const int h = F::BY16 ? e : 0;
                    UNROLL for (int d = 0; d < DIGITS; ++d) {
                        int32x4_t v = vdotq_laneq_s32(e == 0 || F::BY16 ? vdupq_n_s32(0) : dot[0][d], c[0], a[d][e], 0);
                        v = vdotq_laneq_s32(v, c[1], a[d][e], 1);
                        v = vdotq_laneq_s32(v, c[2], a[d][e], 2);
                        dot[h][d] = vdotq_laneq_s32(v, c[3], a[d][e], 3);
                    }
                }
                token.add(s, g, dot, sum[g]);
            }
        }
        store(y + strip * ROWS, n - strip * ROWS, sum);
    }
}

// ---- Several lines of digits. PAIRS: with smmla, whose codes are eight columns of two rows, and digits eight columns of
// two lines, side by side.

template <Type T, bool PAIRS>
INLINE void unpack_block(const uint8_t* p, int8x16_t values, int8_t* to) {
    UNROLL for (int e = 0; e < 2; ++e, p += Format<T>::STEP_BYTES) {
        UNROLL for (int g = 0; g < 4; ++g) {
            const int8x16_t a = unpack<T, 0>(p, g, values), b = unpack<T, 1>(p, g, values);
            const int8x16_t c = unpack<T, 2>(p, g, values), d = unpack<T, 3>(p, g, values);
            int8_t* at = to + 256 * e;
            if constexpr (PAIRS) {  // [two rows][the 16 columns]
                const auto s32 = [](int8x16_t v) { return vreinterpretq_s32_s8(v); };
                const auto put = [](int8_t* q, int32x4_t v) { vst1q_s8(q, vreinterpretq_s8_s32(v)); };
                put(at + 64 * g, vzip1q_s32(s32(a), s32(b))), put(at + 64 * g + 16, vzip1q_s32(s32(c), s32(d)));
                put(at + 64 * g + 32, vzip2q_s32(s32(a), s32(b))), put(at + 64 * g + 48, vzip2q_s32(s32(c), s32(d)));
            } else {  // [quarter][four rows]
                vst1q_s8(at + 16 * g, a), vst1q_s8(at + 64 + 16 * g, b), vst1q_s8(at + 128 + 16 * g, c), vst1q_s8(at + 192 + 16 * g, d);
            }
        }
    }
}

template <Type T, int DIGITS, int N>
struct Tokens;
template <Type T, int DIGITS>
struct Tokens<T, DIGITS, 1> {
    Token<T, DIGITS> a[1];
    INLINE Tokens(const Digit* x, int) : a{x[0]} {}
    INLINE const Token<T, DIGITS>& operator[](int i) const { return a[i]; }
};
template <Type T, int DIGITS>
struct Tokens<T, DIGITS, 2> {
    Token<T, DIGITS> a[2];
    INLINE Tokens(const Digit* x, int n) : a{x[0], x[n > 1]} {}
    INLINE const Token<T, DIGITS>& operator[](int i) const { return a[i]; }
};
template <Type T, int DIGITS>
struct Tokens<T, DIGITS, 4> {
    Token<T, DIGITS> a[4];
    INLINE Tokens(const Digit* x, int n) : a{x[0], x[1], x[2], x[2 + (n > 3)]} {}
    INLINE const Token<T, DIGITS>& operator[](int i) const { return a[i]; }
};

// The products of 32 columns with LINES lines, which are LINES / DIGITS tokens, scaled and added to the first `tokens` of them.
template <Type T, int DIGITS, int LINES>
DOTPROD INLINE void tile_sdot(const Scales<T>& s, const int8_t* w, const int8_t* q, const Digit* x, float32x4_t (*sum)[4]) {
    constexpr bool BY16 = Format<T>::BY16;
    const Tokens<T, DIGITS, LINES / DIGITS> token(x, LINES);
    UNROLL for (int g = 0; g < 4; ++g) {
        int32x4_t v[LINES / DIGITS][2][DIGITS];
        UNROLL for (int e = 0; e < 2; ++e) {
            const int8_t* c = w + 256 * e + 16 * g;
            const int8x16_t c0 = vld1q_s8(c), c1 = vld1q_s8(c + 64), c2 = vld1q_s8(c + 128), c3 = vld1q_s8(c + 192);
            UNROLL for (int l = 0; l < LINES; ++l) {
                const int8x16_t a = vld1q_s8(q + BLOCK * l + STEP * e);
                int32x4_t& to = v[l / DIGITS][BY16 ? e : 0][l % DIGITS];
                int32x4_t p = vdotq_laneq_s32(e == 0 || BY16 ? vdupq_n_s32(0) : to, c0, a, 0);
                p = vdotq_laneq_s32(p, c1, a, 1);
                p = vdotq_laneq_s32(p, c2, a, 2);
                to = vdotq_laneq_s32(p, c3, a, 3);
            }
        }
        UNROLL for (int t = 0; t < LINES / DIGITS; ++t) token[t].add(s, g, v[t], sum[t][g]);
    }
}
template <Type T, int DIGITS, int LINES>
I8MM INLINE void tile_smmla(const Scales<T>& s, const int8_t* w, const int8_t* q, const Digit* x, float32x4_t (*sum)[4], int tokens) {
    constexpr bool BY16 = Format<T>::BY16;
    const Tokens<T, DIGITS, LINES / DIGITS> token(x, tokens);
    UNROLL for (int g = 0; g < 4; ++g) {
        int32x4_t p[LINES / 2][2], v[LINES / DIGITS][2][DIGITS];
        UNROLL for (int e = 0; e < 2; ++e) {
            if (e == 0 || BY16) UNROLL for (int l = 0; l < LINES / 2; ++l) p[l][0] = p[l][1] = vdupq_n_s32(0);
            UNROLL for (int h = 0; h < 2; ++h) {
                const int8_t* c = w + 256 * e + 64 * g + 16 * h;
                const int8x16_t a = vld1q_s8(c), b = vld1q_s8(c + 32);
                UNROLL for (int l = 0; l < LINES / 2; ++l) {
                    const int8x16_t x = vld1q_s8(q + 64 * l + 32 * e + 16 * h);
                    p[l][0] = vmmlaq_s32(p[l][0], a, x), p[l][1] = vmmlaq_s32(p[l][1], b, x);
                }
            }
            if (e == 1 || BY16)
                UNROLL for (int l = 0; l < LINES / 2; ++l) {
                    v[2 * l / DIGITS][BY16 ? e : 0][0] = vuzp1q_s32(p[l][0], p[l][1]);
                    v[(2 * l + 1) / DIGITS][BY16 ? e : 0][DIGITS - 1] = vuzp2q_s32(p[l][0], p[l][1]);
                }
        }
        UNROLL for (int t = 0; t < LINES / DIGITS; ++t)
            if (t < tokens) token[t].add(s, g, v[t], sum[t][g]);
    }
}

// q [blocks][lines][32] and x [blocks][m]. With PAIRS an odd number of tokens of one digit is filled up by a line of anything.
template <Type T, int DIGITS>
DOTPROD void several_sdot(const uint8_t* packed, int n, int k, const int8_t* q, const Digit* x, int m, float* y, size_t ldy) {
    const int8x16_t values = vld1q_s8(IQ4_VALUES);
    const int lines = m * DIGITS;
    for (int strip = 0; strip * ROWS < n; ++strip) {
        const Strip<T> w(packed, strip, k);
        Scales<T> s = {};
        float32x4_t sum[LINES][4];
        std::memset(sum, 0, m * sizeof sum[0]);
        for (int b = 0; b < k / BLOCK; ++b) {
            alignas(64) int8_t c[512];
            unpack_block<T, false>(w.codes + size_t(b) * 2 * Format<T>::STEP_BYTES, values, c);
            w.load(b, s);
            const int8_t* a = q + size_t(b) * lines * BLOCK;
            const Digit* d = x + size_t(b) * m;
            int l = 0;
            for (; l + 4 <= lines; l += 4) tile_sdot<T, DIGITS, 4>(s, c, a + l * BLOCK, d + l / DIGITS, sum + l / DIGITS);
            for (; l < lines; l += DIGITS) tile_sdot<T, DIGITS, DIGITS>(s, c, a + l * BLOCK, d + l / DIGITS, sum + l / DIGITS);
        }
        for (int t = 0; t < m; ++t) store(y + t * ldy + strip * ROWS, n - strip * ROWS, sum[t]);
    }
}
template <Type T, int DIGITS>
I8MM void several_smmla(const uint8_t* packed, int n, int k, const int8_t* q, const Digit* x, int m, float* y, size_t ldy) {
    const int8x16_t values = vld1q_s8(IQ4_VALUES);
    const int lines = (m * DIGITS + 1) / 2 * 2;
    for (int strip = 0; strip * ROWS < n; ++strip) {
        const Strip<T> w(packed, strip, k);
        Scales<T> s = {};
        float32x4_t sum[LINES][4];
        std::memset(sum, 0, m * sizeof sum[0]);
        for (int b = 0; b < k / BLOCK; ++b) {
            alignas(64) int8_t c[512];
            unpack_block<T, true>(w.codes + size_t(b) * 2 * Format<T>::STEP_BYTES, values, c);
            w.load(b, s);
            const int8_t* a = q + size_t(b) * lines * BLOCK;
            const Digit* d = x + size_t(b) * m;
            int l = 0;
            for (; l + 4 <= lines; l += 4) tile_smmla<T, DIGITS, 4>(s, c, a + l * BLOCK, d + l / DIGITS, sum + l / DIGITS, m - l / DIGITS);
            if (l < lines) tile_smmla<T, DIGITS, 2>(s, c, a + l * BLOCK, d + l / DIGITS, sum + l / DIGITS, m - l / DIGITS);
        }
        for (int t = 0; t < m; ++t) store(y + t * ldy + strip * ROWS, n - strip * ROWS, sum[t]);
    }
}

// Two lines [32] to eight columns of the one beside those of the other.
INLINE void pair_lines(int8_t* q) {
    const int64x2x2_t a = vld1q_s64_x2(reinterpret_cast<int64_t*>(q)), b = vld1q_s64_x2(reinterpret_cast<int64_t*>(q + 32));
    const auto put = [&](int i, int64x2_t v) { vst1q_s8(q + 16 * i, vreinterpretq_s8_s64(v)); };
    put(0, vzip1q_s64(a.val[0], b.val[0])), put(1, vzip2q_s64(a.val[0], b.val[0]));
    put(2, vzip1q_s64(a.val[1], b.val[1])), put(3, vzip2q_s64(a.val[1], b.val[1]));
}

template <int DIGITS>
void all(Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    const int blocks = k / BLOCK, tokens = LINES / DIGITS;
    auto* q = static_cast<int8_t*>(scratch);
    for (int t0 = 0; t0 < m; t0 += tokens, x += size_t(tokens) * k, y += tokens * ldy) {
        const int count = least(tokens, m - t0);
        const bool one = count == 1, pairs = i8mm && !one;
        const int lines = pairs ? (count * DIGITS + 1) / 2 * 2 : count * DIGITS;
        auto* d = reinterpret_cast<Digit*>(q + size_t(k) * lines);
        for (int b = 0; b < blocks; ++b) {
            int8_t* to = q + size_t(b) * lines * BLOCK;
            for (int t = 0; t < count; ++t) round_block<DIGITS>(x + size_t(t) * k + b * BLOCK, to + t * DIGITS * BLOCK, d[size_t(b) * count + t]);
            if (pairs)
                for (int l = 0; l < lines; l += 2) pair_lines(to + l * BLOCK);
        }
        with_type(type, [&](auto t) {
            constexpr Type T = t();
            if (one) one_token<T, DIGITS>(packed, n, k, q, d, y);
            else (pairs ? several_smmla<T, DIGITS> : several_sdot<T, DIGITS>)(packed, n, k, q, d, count, y, ldy);
        });
    }
}

}  // namespace

bool has_strips(Type type) {
    return with_type(type, [](auto) {});
}
size_t packed_bytes(Type type, int n, int k) {
    size_t bytes = 0;
    with_type(type, [&](auto t) { bytes = size_t(n + ROWS - 1) / ROWS * strip_bytes<t()>(k); });
    return bytes;
}
void pack(Type type, const uint8_t* W, int n, int k, uint8_t* packed) {
    with_type(type, [&](auto t) { pack_strips<t()>(W, n, k, packed); });
}
size_t strips_scratch_bytes(int k, int m) {
    const size_t lines = size_t(least(2 * m + 1, LINES));
    return lines * k + lines * (k / BLOCK) * sizeof(Digit);
}
void mul_q8x1(Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    all<1>(type, packed, n, k, x, m, y, ldy, scratch, i8mm);
}
void mul_q8x2(Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    all<2>(type, packed, n, k, x, m, y, ldy, scratch, i8mm);
}

}  // namespace gguf_neon
