// See products.h. The activations are lines of 8-bit integers, four for a token. A block of up to 128 columns is summed exactly as
// integers, the zero points are taken off exactly, and only then come the scales.
#include "products.h"

#include <cstring>
#include <type_traits>

#include "arm_cpu.h"

namespace moe_strips {
namespace {

using arm_cpu::right;

constexpr int TILE = 8;  // lines in a product

constexpr int least(int a, int b) { return a < b ? a : b; }

// Integers below 2^22 as floats, exactly: they become the low bits of 1.5 * 2^23. (Arm's Neoverse cores convert four integers
// only every other cycle, but add eight in one.)
INLINE float32x4_t small_float(int32x4_t v, float32x4_t less = vdupq_n_f32(12582912)) {
    return vsubq_f32(vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(vdupq_n_f32(12582912)), v)), less);
}

// ---- Codes. How they are stored: as so many bits, or as signed ones of 8, or as places in a table of 16 numbers.
enum Kind { BITS_2 = 2, BITS_3, BITS_4, BITS_5, BITS_6, BITS_8 = 8, SIGNED_8, TABLE };
constexpr int bits_of(int kind) { return kind == TABLE ? 4 : kind == SIGNED_8 ? 8 : kind; }

// Rows 4 g .. 4 g + 3, columns 4 Q .. 4 Q + 3 of a step; unsigned codes of 8 bits less 128.
template <int KIND, int Q>
INLINE int8x16_t unpack(const uint8_t* p, int g, int8x16_t table) {
    constexpr int BITS = bits_of(KIND);
    if constexpr (BITS == 8) {
        const uint8x16_t v = vld1q_u8(p + 64 * Q + 16 * g);
        return vreinterpretq_s8_u8(KIND == BITS_8 ? veorq_u8(v, vdupq_n_u8(128)) : v);
    } else {
        uint8x16_t v = vld1q_u8(p + (BITS >= 4 ? 64 * (Q / 2) : 0) + 16 * g);
        if constexpr (BITS >= 4) {
            v = Q % 2 ? vshrq_n_u8(v, 4) : vandq_u8(v, vdupq_n_u8(15));
        } else {
            v = right(v, 2 * Q);
            if (Q < 3) v = vandq_u8(v, vdupq_n_u8(3));
        }
        if constexpr (KIND == TABLE) return vqtbl1q_s8(table, v);
        if constexpr (BITS == 6) {
            const uint8x16_t h = right(vld1q_u8(p + 128 + 16 * g), 2 * Q);
            v = vsliq_n_u8(v, h, 4), v = vandq_u8(v, vdupq_n_u8(63));
        } else if constexpr (BITS % 2) {  // the highest bit of 16 codes lies in two bytes
            uint16_t mask;
            std::memcpy(&mask, p + 32 * BITS - 32 + 8 * Q + 2 * g, 2);
            const uint8x16_t both = vreinterpretq_u8_u16(vdupq_n_u16(mask));
            const uint8x16_t bytes = vcombine_u8(vdup_laneq_u8(both, 0), vdup_laneq_u8(both, 1));
            const uint8x16_t bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
            v = vorrq_u8(v, vandq_u8(vtstq_u8(bytes, bit), vdupq_n_u8(1 << (BITS - 1))));
        }
        return vreinterpretq_s8_u8(v);
    }
}

// The codes of `steps` steps, 256 bytes each. For smmla (PAIRS) eight columns of two rows are together, [g][two rows][columns];
// else as in a strip of 8 bits.
template <int KIND, bool PAIRS>
void unpack_block(const uint8_t* p, int8x16_t table, int steps, int8_t* to) {
    for (int e = 0; e < steps; ++e, p += 32 * bits_of(KIND), to += 256) {
        UNROLL for (int g = 0; g < 4; ++g) {
            const int8x16_t a = unpack<KIND, 0>(p, g, table), b = unpack<KIND, 1>(p, g, table), c = unpack<KIND, 2>(p, g, table), d = unpack<KIND, 3>(p, g, table);
            if constexpr (PAIRS) {
                const auto s32 = [](int8x16_t v) { return vreinterpretq_s32_s8(v); };
                const auto put = [&](int i, int32x4_t v) { vst1q_s8(to + 64 * g + 16 * i, vreinterpretq_s8_s32(v)); };
                put(0, vzip1q_s32(s32(a), s32(b))), put(1, vzip1q_s32(s32(c), s32(d)));
                put(2, vzip2q_s32(s32(a), s32(b))), put(3, vzip2q_s32(s32(c), s32(d)));
            } else {
                vst1q_s8(to + 16 * g, a), vst1q_s8(to + 64 + 16 * g, b), vst1q_s8(to + 128 + 16 * g, c), vst1q_s8(to + 192 + 16 * g, d);
            }
        }
    }
}
using Unpack = void (*)(const uint8_t*, int8x16_t, int, int8_t*);
template <bool PAIRS>
Unpack unpack_of(int kind) {
    switch (kind) {
        case 2: return unpack_block<2, PAIRS>;
        case 3: return unpack_block<3, PAIRS>;
        case 4: return unpack_block<4, PAIRS>;
        case 5: return unpack_block<5, PAIRS>;
        case 6: return unpack_block<6, PAIRS>;
        case 8: return unpack_block<8, PAIRS>;
        case SIGNED_8: return unpack_block<SIGNED_8, PAIRS>;
        default: return unpack_block<TABLE, PAIRS>;
    }
}

// ---- Sums of products: rows 4 g .. 4 g + 3 of a block by L lines

// One line after the other, `apart` bytes; the codes come straight from the strip.
template <int KIND, int L>
DOTPROD INLINE void sums_of_strip(const uint8_t* p, int8x16_t table, int g, const int8_t* q, int apart, int steps, int32x4_t* v) {
    UNROLL for (int l = 0; l < L; ++l) v[l] = vdupq_n_s32(0);
    for (int e = 0; e < steps; ++e, p += 32 * bits_of(KIND), q += STEP) {
        const int8x16_t c0 = unpack<KIND, 0>(p, g, table), c1 = unpack<KIND, 1>(p, g, table), c2 = unpack<KIND, 2>(p, g, table), c3 = unpack<KIND, 3>(p, g, table);
        UNROLL for (int l = 0; l < L; ++l) {
            const int8x16_t a = vld1q_s8(q + l * apart);
            v[l] = vdotq_laneq_s32(v[l], c0, a, 0);
            v[l] = vdotq_laneq_s32(v[l], c1, a, 1);
            v[l] = vdotq_laneq_s32(v[l], c2, a, 2);
            v[l] = vdotq_laneq_s32(v[l], c3, a, 3);
        }
    }
}
// From unpacked codes and P pairs of lines, eight columns of the one beside those of the other. v[.][h] has rows 4 g + 2 h and the
// next: row 0 and line 0, 0 and 1, 1 and 0, 1 and 1.
template <int P>
I8MM INLINE void sums_of_pairs(const int8_t* c, int g, const int8_t* q, int apart, int steps, int32x4_t (*v)[2]) {
    UNROLL for (int l = 0; l < P; ++l) v[l][0] = v[l][1] = vdupq_n_s32(0);
    for (int e = 0; e < steps; ++e, c += 256, q += 32) {
        UNROLL for (int h = 0; h < 2; ++h) {
            const int8x16_t a = vld1q_s8(c + 64 * g + 16 * h), b = vld1q_s8(c + 64 * g + 32 + 16 * h);
            UNROLL for (int l = 0; l < P; ++l) {
                const int8x16_t x = vld1q_s8(q + size_t(l) * 2 * apart + 16 * h);
                v[l][0] = vmmlaq_s32(v[l][0], a, x), v[l][1] = vmmlaq_s32(v[l][1], b, x);
            }
        }
    }
}

// ---- Scales

// 16 numbers of `bits` bits (at most 8) that lie densely
INLINE uint8x16_t dense(const uint8_t* p, int bits) {
    if (bits == 8) return vld1q_u8(p);
    uint8x16_t from[2];
    int16x8_t shift[2];
    const uint16x8_t rows = {0, 1, 2, 3, 4, 5, 6, 7};
    const uint8x16_t bytes = vld1q_u8(p);
    uint8x8_t v[2];
    UNROLL for (int h = 0; h < 2; ++h) {
        const uint16x8_t bit = vmulq_n_u16(vaddq_u16(rows, vdupq_n_u16(8 * h)), uint16_t(bits)), byte = vshrq_n_u16(bit, 3);
        from[h] = vreinterpretq_u8_u16(vaddq_u16(vmulq_n_u16(byte, 257), vdupq_n_u16(256)));  // this byte and the next
        shift[h] = vnegq_s16(vreinterpretq_s16_u16(vandq_u16(bit, vdupq_n_u16(7))));
        v[h] = vmovn_u16(vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(bytes, from[h])), shift[h]));
    }
    return vandq_u8(vcombine_u8(v[0], v[1]), vdupq_n_u8(uint8_t((1 << bits) - 1)));
}
struct Floats {
    float32x4_t v[4];
};
INLINE void widen(uint8x16_t b, uint32x4_t* v) {
    const uint16x8_t low = vmovl_u8(vget_low_u8(b)), high = vmovl_high_u8(b);
    v[0] = vmovl_u16(vget_low_u16(low)), v[1] = vmovl_high_u16(low), v[2] = vmovl_u16(vget_low_u16(high)), v[3] = vmovl_high_u16(high);
}
INLINE Floats numbers(Number type, const uint8_t* p) {
    Floats f;
    if (type == F32) {
        UNROLL for (int i = 0; i < 4; ++i) f.v[i] = vreinterpretq_f32_u8(vld1q_u8(p + 16 * i));
        return f;
    }
    if (type <= BF16) {
        UNROLL for (int i = 0; i < 4; ++i) {
            const uint16x4_t half = vreinterpret_u16_u8(vld1_u8(p + 8 * i));
            f.v[i] = type == F16 ? vcvt_f32_f16(vreinterpret_f16_u16(half)) : vreinterpretq_f32_u32(vshll_n_u16(half, 16));
        }
        return f;
    }
    uint32x4_t v[4];
    widen(dense(p, moe_strips::bits_of(type)), v);
    UNROLL for (int i = 0; i < 4; ++i) {
        const uint32x4_t u = v[i];
        if (type == I8) f.v[i] = vcvtq_f32_s32(vshrq_n_s32(vreinterpretq_s32_u32(vshlq_n_u32(u, 24)), 24));
        else if (type == E4M3) f.v[i] = vmulq_n_f32(vreinterpretq_f32_u32(vorrq_u32(vshlq_n_u32(vandq_u32(u, vdupq_n_u32(127)), 20), vshlq_n_u32(vshrq_n_u32(u, 7), 31))), 0x1p120f);
        else if (type == E8M0) f.v[i] = vreinterpretq_f32_u32(vmaxq_u32(vshlq_n_u32(u, 23), vdupq_n_u32(1 << 22)));  // 0 is 2^-127
        else f.v[i] = small_float(vreinterpretq_s32_u32(u), vdupq_n_f32(type == S6 ? 12582912 + 32 : 12582912));
    }
    return f;
}

struct Matrix {
    Strips s;
    const uint8_t* at;
    int columns, strips, kind;
    float zero, factor;  // `zero` is added to what is stored; `factor` belongs to every scale
    int8x16_t table;
    Matrix(const Layout& l, const uint8_t* expert) : s(l), at(expert), columns(l.columns), strips(l.rows / ROWS), kind(s.bits), zero(float(s.add)), factor(1), table(vdupq_n_s8(0)) {
        static const int8_t iq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        static const int8_t twice_e2m1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        if (kind == 8) s.is_signed ? void(kind = SIGNED_8) : void(zero -= 128);
        if (l.type == IQ4_NL) kind = TABLE, table = vld1q_s8(iq4);
        if (l.type == NVFP4 || l.type == MXFP4) kind = TABLE, table = vld1q_s8(twice_e2m1), factor = 0.5f;
        if (s.large == OF_EXPERT) {
            float divisor;
            std::memcpy(&divisor, at + s.larges, 4);
            factor /= divisor;
        }
    }
    const uint8_t* step(int strip, int column) const { return at + s.codes + (size_t(strip) * (columns / STEP) + column / STEP) * s.step_bytes; }
};

// A weight is scale * (code - zero) + bias. The middle of the codes is taken as their zero where there are biases, which keeps both
// terms small.
struct Scales {
    float32x4_t scale[4], zero[4], bias[4];
    INLINE Scales(const Matrix& w, int strip, int g) {
        const Strips& s = w.s;
        const size_t i = size_t(strip) * s.groups + g;
        const Floats own = numbers(s.number, w.at + s.scales + i * s.scale_bytes);
        UNROLL for (int r = 0; r < 4; ++r) scale[r] = vmulq_n_f32(own.v[r], w.factor), zero[r] = vdupq_n_f32(w.zero), bias[r] = vdupq_n_f32(0);
        const uint8_t* offset = w.at + s.offsets + i * s.offset_bytes;
        const size_t super = (size_t(strip) * (w.columns / 256) + size_t(g) * s.group / 256) * 32;
        if (s.large == OF_256) {
            const Floats large = numbers(F16, w.at + s.larges + super);
            UNROLL for (int r = 0; r < 4; ++r) scale[r] = vmulq_f32(scale[r], large.v[r]);
        }
        if (s.offset == ZEROS) {
            uint32x4_t z[4];
            widen(dense(offset, s.offset_bits), z);
            UNROLL for (int r = 0; r < 4; ++r) zero[r] = small_float(vreinterpretq_s32_u32(z[r]), vdupq_n_f32(12582912 - w.zero));
        }
        if (s.offset != BIASES && s.offset != MINIMA) return;
        Floats b = numbers(s.number, offset);
        if (s.offset == MINIMA) {
            const Floats large = numbers(F16, w.at + s.large_minima + super);
            UNROLL for (int r = 0; r < 4; ++r) b.v[r] = vnegq_f32(vmulq_f32(b.v[r], large.v[r]));
        }
        UNROLL for (int r = 0; r < 4; ++r) bias[r] = vfmaq_n_f32(b.v[r], scale[r], float(s.add));
    }
};

// Adds a token's sums v [D] over a block, of rows 4 g .. 4 g + 3, to `total`. The zero points come off each digit's sum, which is
// exact, so nothing is lost where a large activation meets a code near its zero point.
template <int D, bool ZERO, bool BIAS>
INLINE void add(const Scales& w, int g, const Token& x, const int32x4_t* v, float32x4_t& total) {
    const float32x4_t scale = vld1q_f32(x.scale), sum = vld1q_f32(x.sum);
    float32x4_t dot = vdupq_n_f32(0);
#define DIGIT(d)                                                          \
    if constexpr (D > d) {                                                \
        float32x4_t f = small_float(v[d]);                                \
        if constexpr (ZERO) f = vfmsq_laneq_f32(f, w.zero[g], sum, d);    \
        dot = vfmaq_laneq_f32(dot, f, scale, d);                          \
    }
    DIGIT(0) DIGIT(1) DIGIT(2) DIGIT(3)
#undef DIGIT
    total = vfmaq_f32(total, dot, w.scale[g]);
    if constexpr (BIAS) total = vfmaq_n_f32(total, w.bias[g], x.total);
}

INLINE void store(float* y, const float32x4_t* v) {
    UNROLL for (int g = 0; g < 4; ++g) vst1q_f32(y + 4 * g, v[g]);
}

// ---- The products. A group of columns that share a scale is cut into blocks of BLOCK columns; the last may have fewer. q: the
// digits of a block's lines follow those of the blocks before it. x: [blocks][m].

template <int KIND, int D, bool ZERO, bool BIAS>
DOTPROD void one_token(const Matrix& w, const int8_t* q, const Token* x, float* y) {
    for (int strip = 0; strip < w.strips; ++strip, y += ROWS) {
        float32x4_t total[4];
        UNROLL for (int g = 0; g < 4; ++g) total[g] = vdupq_n_f32(0);
        const Token* token = x;
        const uint8_t* p = w.step(strip, 0);
        const int8_t* a = q;
        for (int group = 0; group < w.s.groups; ++group) {
            const Scales s(w, strip, group);
            for (int c = 0; c < w.s.group; c += BLOCK, ++token) {
                const int columns = least(BLOCK, w.s.group - c), steps = columns / STEP;
                UNROLL for (int g = 0; g < 4; ++g) {
                    int32x4_t v[D];
                    sums_of_strip<KIND, D>(p, w.table, g, a, columns, steps, v);
                    add<D, ZERO, BIAS>(s, g, *token, v, total[g]);
                }
                p += size_t(steps) * 32 * bits_of(KIND), a += columns * D;
            }
        }
        store(y, total);
    }
}

// T tokens by a block, whose unpacked codes lie as in a strip of 8 bits.
template <int T, int D, bool ZERO, bool BIAS>
DOTPROD void tile_dots(const Scales& s, const int8_t* c, const int8_t* q, int columns, const Token* x, float32x4_t (*total)[4]) {
    UNROLL for (int g = 0; g < 4; ++g) {
        int32x4_t v[T * D];
        sums_of_strip<SIGNED_8, T * D>(reinterpret_cast<const uint8_t*>(c), vdupq_n_s8(0), g, q, columns, columns / STEP, v);
        UNROLL for (int t = 0; t < T; ++t) add<D, ZERO, BIAS>(s, g, x[t], v + t * D, total[t][g]);
    }
}

// m <= LINES / D tokens
template <int D, bool ZERO, bool BIAS>
void several_dots(const Matrix& w, const int8_t* q, const Token* x, int m, float* y, size_t ldy) {
    const Unpack unpack = unpack_of<false>(w.kind);
    constexpr int T = TILE / D;
    for (int strip = 0; strip < w.strips; ++strip) {
        float32x4_t total[LINES / D][4];
        std::memset(total, 0, size_t(m) * sizeof total[0]);
        const Token* token = x;
        const uint8_t* p = w.step(strip, 0);
        const int8_t* a = q;
        for (int group = 0; group < w.s.groups; ++group) {
            const Scales s(w, strip, group);
            for (int c = 0; c < w.s.group; c += BLOCK, token += m) {
                const int columns = least(BLOCK, w.s.group - c);
                alignas(64) int8_t buffer[BLOCK * ROWS];
                const int8_t* codes = reinterpret_cast<const int8_t*>(p);
                if (w.kind != SIGNED_8) unpack(p, w.table, columns / STEP, buffer), codes = buffer;
                int t = 0;
                for (; t + T <= m; t += T) tile_dots<T, D, ZERO, BIAS>(s, codes, a + t * D * columns, columns, token + t, total + t);
                for (; t < m; ++t) tile_dots<1, D, ZERO, BIAS>(s, codes, a + t * D * columns, columns, token + t, total + t);
                p += columns / STEP * w.s.step_bytes, a += columns * m * D;
            }
        }
        for (int t = 0; t < m; ++t) store(y + t * ldy + strip * ROWS, total[t]);
    }
}

// Scales as smmla's sums lie: [2 i + h] of rows 4 i + 2 h and the next, each twice.
struct PairScales {
    float32x4_t scale[8], zero[8], bias[8];
    INLINE PairScales(const Scales& s) {
        UNROLL for (int g = 0; g < 4; ++g) {
            scale[2 * g] = vzip1q_f32(s.scale[g], s.scale[g]), scale[2 * g + 1] = vzip2q_f32(s.scale[g], s.scale[g]);
            zero[2 * g] = vzip1q_f32(s.zero[g], s.zero[g]), zero[2 * g + 1] = vzip2q_f32(s.zero[g], s.zero[g]);
            bias[2 * g] = vzip1q_f32(s.bias[g], s.bias[g]), bias[2 * g + 1] = vzip2q_f32(s.bias[g], s.bias[g]);
        }
    }
};

// P pairs of lines by a block, whose unpacked codes lie in pairs of rows.
template <int P, bool ZERO, bool BIAS>
I8MM void tile_pairs(const PairScales& s, const int8_t* c, const int8_t* q, int columns, const Pair* x, float32x4_t (*total)[8]) {
    UNROLL for (int g = 0; g < 4; ++g) {
        int32x4_t v[P][2];
        sums_of_pairs<P>(c, g, q, columns, columns / STEP, v);
        UNROLL for (int l = 0; l < P; ++l) {
            const float32x4_t scale = vld1q_f32(x[l].scale), sum = vld1q_f32(x[l].sum), all = vld1q_f32(x[l].all);
            UNROLL for (int h = 0; h < 2; ++h) {
                float32x4_t f = small_float(v[l][h]);
                if constexpr (ZERO) f = vfmsq_f32(f, s.zero[2 * g + h], sum);
                float32x4_t to = vfmaq_f32(total[l][2 * g + h], vmulq_f32(f, scale), s.scale[2 * g + h]);
                if constexpr (BIAS) to = vfmaq_f32(to, s.bias[2 * g + h], all);
                total[l][2 * g + h] = to;
            }
        }
    }
}

// The digits of a token are summed apart, for each lies in its own line, and put together at the end of a strip.
template <int D, bool ZERO, bool BIAS>
void several_pairs(const Matrix& w, const int8_t* q, const Pair* x, int m, float* y, size_t ldy) {
    const Unpack unpack = unpack_of<true>(w.kind);
    const int pairs = (m * D + 1) / 2;
    constexpr int P = TILE / 2;
    for (int strip = 0; strip < w.strips; ++strip) {
        float32x4_t total[LINES / 2][8];
        std::memset(total, 0, size_t(pairs) * sizeof total[0]);
        const Pair* pair = x;
        const uint8_t* p = w.step(strip, 0);
        const int8_t* a = q;
        for (int group = 0; group < w.s.groups; ++group) {
            const PairScales s(Scales(w, strip, group));
            for (int c = 0; c < w.s.group; c += BLOCK, pair += pairs) {
                const int columns = least(BLOCK, w.s.group - c);
                alignas(64) int8_t codes[BLOCK * ROWS];
                unpack(p, w.table, columns / STEP, codes);
                int l = 0;
                for (; l + P <= pairs; l += P) tile_pairs<P, ZERO, BIAS>(s, codes, a + l * 2 * columns, columns, pair + l, total + l);
                for (; l < pairs; ++l) tile_pairs<1, ZERO, BIAS>(s, codes, a + l * 2 * columns, columns, pair + l, total + l);
                p += columns / STEP * w.s.step_bytes, a += columns * 2 * pairs;
            }
        }
        for (int t = 0; t < m; ++t) {
            float32x4_t v[4];
            UNROLL for (int g = 0; g < 4; ++g) {
                const float32x4_t* u = total[t * D / 2] + 2 * g;
                if constexpr (D == 1) v[g] = t % 2 ? vuzp2q_f32(u[0], u[1]) : vuzp1q_f32(u[0], u[1]);
                else v[g] = vpaddq_f32(u[0], u[1]);
                if constexpr (D == 4) v[g] = vaddq_f32(v[g], vpaddq_f32(u[8], u[9]));
            }
            store(y + t * ldy + strip * ROWS, v);
        }
    }
}

template <int D, bool ZERO, bool BIAS>
void one_of(const Matrix& w, const int8_t* q, const Token* x, float* y) {
    switch (w.kind) {
        case 2: return one_token<2, D, ZERO, BIAS>(w, q, x, y);
        case 3: return one_token<3, D, ZERO, BIAS>(w, q, x, y);
        case 4: return one_token<4, D, ZERO, BIAS>(w, q, x, y);
        case 5: return one_token<5, D, ZERO, BIAS>(w, q, x, y);
        case 6: return one_token<6, D, ZERO, BIAS>(w, q, x, y);
        case 8: return one_token<8, D, ZERO, BIAS>(w, q, x, y);
        case SIGNED_8: return one_token<SIGNED_8, D, ZERO, BIAS>(w, q, x, y);
        default: return one_token<TABLE, D, ZERO, BIAS>(w, q, x, y);
    }
}

// ---- Rounding the activations

INLINE int8x16_t narrow(const int32x4_t* c) {
    return vqmovn_high_s16(vqmovn_s16(vqmovn_high_s32(vqmovn_s32(c[0]), c[1])), vqmovn_high_s32(vqmovn_s32(c[2]), c[3]));
}
float peak_of(const float* x, int columns) {
    float32x4_t most[4];
    UNROLL for (int i = 0; i < 4; ++i) most[i] = vdupq_n_f32(0);
    for (int j = 0; j < columns; j += 16)
        UNROLL for (int i = 0; i < 4; ++i) most[i] = vmaxq_f32(most[i], vabsq_f32(vld1q_f32(x + j + 4 * i)));
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(most[0], most[1]), vmaxq_f32(most[2], most[3])));
}
// q = round(x * inverse), held to 8 bits; `rest` = x - q * scale, in one rounding. Gives the sum of q.
float round_digit(const float* x, int columns, float inverse, float scale, int8_t* q, float* rest) {
    int32_t sum = 0;
    for (int j = 0; j < columns; j += 16) {
        int32x4_t c[4];
        UNROLL for (int i = 0; i < 4; ++i) {
            const float32x4_t v = vld1q_f32(x + j + 4 * i);
            c[i] = vcvtnq_s32_f32(vmulq_n_f32(v, inverse));  // halves to even
            vst1q_f32(rest + j + 4 * i, vfmsq_n_f32(v, vcvtq_f32_s32(c[i]), scale));
        }
        const int8x16_t b = narrow(c);
        vst1q_s8(q + j, b);
        sum += vaddlvq_s8(b);
    }
    return float(sum);
}

// The digits of `columns` values, DIGITS lines.
void round_block(const float* x, int columns, int8_t* q, Token& to) {
    float rest[BLOCK];
    const float peak = peak_of(x, columns);
    float scale = peak / 127.f, inverse = peak > 0 ? 127.f / peak : 0.f;
    constexpr float BASE = 254;  // a digit is worth so much less than the one before: what a rounding leaves is never above 127 of it
    to = {};
    for (int d = 0; d < DIGITS; ++d, x = rest, scale /= BASE, inverse *= BASE) {
        to.sum[d] = round_digit(x, columns, inverse, scale, q + d * columns, rest);
        to.scale[d] = scale;
    }
}

// ---- Values far above the rest of their block, which would leave too few digits for it: they are taken out, and their columns
// multiplied in float32

// Moves them from x to `to`; gives their number. While at most twelve, a quarter of the columns and less than half of the values
// that are not 0 reach a 128th of the largest, it is taken out with what is close to it. The digits are off by up to 2^-31 of the
// largest, so a 128th still has 24 bits. (With biases these are needed: where a weight is zero, its code's product and the bias are
// each far from it.) More than so many are no outliers but values spread wide, as those before `down` in an expert are.
// Infinities always are taken out: as digits they would become NaN.
int take_singles(float* x, int columns, Single* to) {
    int found = 0;
    while (true) {
        const float peak = peak_of(x, columns), close = peak * 0.125f;
        const float32x4_t small = vdupq_n_f32(peak / 128);
        uint32x4_t some = vdupq_n_u32(0), high = some;  // minus their numbers
        for (int j = 0; j < columns; j += 4) {
            const float32x4_t a = vabsq_f32(vld1q_f32(x + j));
            const uint32x4_t is = vcgtzq_f32(a);
            some = vaddq_u32(some, is), high = vaddq_u32(high, vandq_u32(is, vcgeq_f32(a, small)));
        }
        const int count = -int32_t(vaddvq_u32(high));  // 0 if one is a NaN
        if (count == 0 || (peak < __builtin_inff() && (count > least(columns / 4, 12) || 2 * count >= -int32_t(vaddvq_u32(some))))) return found;
        for (int j = 0; j < columns; ++j)
            if (x[j] >= close || x[j] <= -close) to[found++] = {0, j, x[j]}, x[j] = 0;
    }
}

template <int KIND>
void add_singles(const Matrix& w, const Single* x, int count, float* y) {
    const int rows = w.strips * ROWS;
    for (int strip = 0; strip < w.strips; ++strip)
        for (int i = 0; i < count; ++i) {
            const int j = x[i].column, quarter = j % STEP / 4;
            const uint8_t* p = w.step(strip, j);
            const Scales s(w, strip, j / w.s.group);
            const int32x4_t up = vdupq_n_s32(24 - 8 * (j % 4));
            float* to = y + size_t(x[i].token) * rows + strip * ROWS;
            UNROLL for (int g = 0; g < 4; ++g) {
                const int8x16_t c = quarter == 0   ? unpack<KIND, 0>(p, g, w.table)
                                    : quarter == 1 ? unpack<KIND, 1>(p, g, w.table)
                                    : quarter == 2 ? unpack<KIND, 2>(p, g, w.table)
                                                   : unpack<KIND, 3>(p, g, w.table);
                const int32x4_t code = vshrq_n_s32(vshlq_s32(vreinterpretq_s32_s8(c), up), 24);
                const float32x4_t v = vfmaq_f32(s.bias[g], vsubq_f32(small_float(code), s.zero[g]), s.scale[g]);
                vst1q_f32(to + 4 * g, vfmaq_n_f32(vld1q_f32(to + 4 * g), v, x[i].value));
            }
        }
}
void add_singles(const Matrix& w, const Single* x, int count, float* y) {
    switch (w.kind) {
        case 2: return add_singles<2>(w, x, count, y);
        case 3: return add_singles<3>(w, x, count, y);
        case 4: return add_singles<4>(w, x, count, y);
        case 5: return add_singles<5>(w, x, count, y);
        case 6: return add_singles<6>(w, x, count, y);
        case 8: return add_singles<8>(w, x, count, y);
        case SIGNED_8: return add_singles<SIGNED_8>(w, x, count, y);
        default: return add_singles<TABLE>(w, x, count, y);
    }
}

// Two lines of 16 columns to eight columns of the one beside those of the other, all along.
void pair_lines(int8_t* q, int columns, int lines) {
    int8_t two[2 * BLOCK];
    for (int l = 0; l < lines; l += 2, q += 2 * columns) {
        for (int j = 0; j < columns; j += 16) {
            const int64x2_t a = vreinterpretq_s64_s8(vld1q_s8(q + j)), b = vreinterpretq_s64_s8(vld1q_s8(q + columns + j));
            vst1q_s8(two + 2 * j, vreinterpretq_s8_s64(vzip1q_s64(a, b))), vst1q_s8(two + 2 * j + 16, vreinterpretq_s8_s64(vzip2q_s64(a, b)));
        }
        std::memcpy(q, two, size_t(2) * columns);
    }
}

}  // namespace

bool available() { return arm_cpu::dotprod(); }
bool i8mm_available() { return arm_cpu::dotprod() && arm_cpu::i8mm(); }

size_t rounded_bytes(const Strips& s, int columns) {
    const size_t blocks = size_t(s.groups) * ((s.group + BLOCK - 1) / BLOCK);
    return aligned(blocks * TOKENS * sizeof(Token)) + aligned(blocks * (LINES / 2) * sizeof(Pair)) + aligned(size_t(columns) * TOKENS * sizeof(Single)) + size_t(columns) * LINES;
}

Rounded round(const Strips& s, int columns, const float* x, int count, void* memory, bool i8mm) {
    const size_t blocks = size_t(s.groups) * ((s.group + BLOCK - 1) / BLOCK);
    auto* free = static_cast<char*>(memory);
    Rounded r{count, int(blocks), 0, i8mm && count > 1, nullptr, nullptr, nullptr, nullptr};
    r.tokens = reinterpret_cast<Token*>(free), free += aligned(blocks * TOKENS * sizeof(Token));
    r.two = reinterpret_cast<Pair*>(free), free += aligned(blocks * (LINES / 2) * sizeof(Pair));
    r.singles = reinterpret_cast<Single*>(free), free += aligned(size_t(columns) * TOKENS * sizeof(Single));
    r.q = reinterpret_cast<int8_t*>(free);
    const int lines = count * DIGITS;
    Token* token = r.tokens;
    for (int j = 0; j < columns;) {
        const int width = least(BLOCK, s.group - j % s.group);
        int8_t* to = r.q + size_t(j) * lines;
        for (int t = 0; t < count; ++t, ++token) {
            float v[BLOCK];
            std::memcpy(v, x + size_t(t) * columns + j, size_t(width) * 4);
            const int more = take_singles(v, width, r.singles + r.alone);
            for (int i = 0; i < more; ++i, ++r.alone) r.singles[r.alone].token = t, r.singles[r.alone].column += j;
            round_block(v, width, to + t * DIGITS * width, *token);
            for (int d = 0; d < DIGITS; ++d) token->all[d] = token->scale[d] * token->sum[d], token->total += token->all[d];
        }
        if (r.pairs) {
            pair_lines(to, width, lines);
            for (int l = 0; l < lines; l += 2) {  // both of the same token
                const Token& u = token[l / DIGITS - count];
                Pair& p = r.two[(size_t(token - r.tokens - count) * DIGITS + l) / 2];
                UNROLL for (int i = 0; i < 4; ++i) p.scale[i] = u.scale[l % DIGITS + i % 2], p.sum[i] = u.sum[l % DIGITS + i % 2], p.all[i] = u.all[l % DIGITS + i % 2];
            }
        }
        j += width;
    }
    return r;
}

void multiply(const Layout& l, const uint8_t* expert, const Rounded& x, float* y) {
    const Matrix w(l, expert);
    const auto run = [&](auto zero, auto bias) {
        constexpr bool ZERO = decltype(zero)::value, BIAS = decltype(bias)::value;
        if (x.count == 1) one_of<DIGITS, ZERO, BIAS>(w, x.q, x.tokens, y);
        else if (x.pairs) several_pairs<DIGITS, ZERO, BIAS>(w, x.q, x.two, x.count, y, l.rows);
        else several_dots<DIGITS, ZERO, BIAS>(w, x.q, x.tokens, x.count, y, l.rows);
    };
    using Yes = std::integral_constant<bool, true>;
    using No = std::integral_constant<bool, false>;
    const bool zero = w.s.offset == ZEROS || w.zero != 0;
    if (w.s.offset == BIASES || w.s.offset == MINIMA) zero ? run(Yes(), Yes()) : run(No(), Yes());
    else zero ? run(Yes(), No()) : run(No(), No());
    if (x.alone) add_singles(w, x.singles, x.alone, y);
}

}  // namespace moe_strips
