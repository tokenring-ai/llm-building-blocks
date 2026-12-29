// See integer_matmul.h and strips.h. In every operation the activations are lines of 8-bit integers, one to four for a token. A
// block of up to 128 columns is summed exactly as integers, the zero points are taken off exactly, and only then come the scales.
#include "integer_matmul.h"

#include <cstring>
#include <type_traits>

#include "arm_cpu.h"

namespace integer_matmul {
namespace {

using arm_cpu::right;

constexpr int LINES = 32;   // of digits at once: a block's unpacked codes and its digits stay in the L1 cache
constexpr int TILE = 8;     // lines in a product
constexpr int BLOCK = 128;  // most columns: 128 * 127 * 128 < 2^22, see small_float

constexpr int least(int a, int b) { return a < b ? a : b; }

// Integers below 2^22 as floats, exactly: they become the low bits of 1.5 * 2^23. (Arm's Neoverse cores convert four integers
// only every other cycle, but add eight in one.)
INLINE float32x4_t small_float(int32x4_t v, float32x4_t less = vdupq_n_f32(12582912)) {
    return vsubq_f32(vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(vdupq_n_f32(12582912)), v)), less);
}

// ---- Codes

// Rows 4 g .. 4 g + 3, columns 4 Q .. 4 Q + 3 of a step.
template <int BITS, int Q>
INLINE int8x16_t unpack(const uint8_t* p, int g) {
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
        return vreinterpretq_s8_u8(v);
    }
}

// The codes of `steps` steps, 256 bytes each. For smmla (PAIRS) eight columns of two rows are together, [g][two rows][columns];
// else as in a strip of 8 bits.
template <int BITS, bool PAIRS>
void unpack_block(const uint8_t* p, int steps, int8_t* to) {
    for (int e = 0; e < steps; ++e, p += 32 * BITS, to += 256) {
        UNROLL for (int g = 0; g < 4; ++g) {
            const int8x16_t a = unpack<BITS, 0>(p, g), b = unpack<BITS, 1>(p, g), c = unpack<BITS, 2>(p, g), d = unpack<BITS, 3>(p, g);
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
using Unpack = void (*)(const uint8_t*, int, int8_t*);
template <bool PAIRS>
Unpack unpack_of(int bits) {
    switch (bits) {
        case 2: return unpack_block<2, PAIRS>;
        case 3: return unpack_block<3, PAIRS>;
        case 4: return unpack_block<4, PAIRS>;
        case 5: return unpack_block<5, PAIRS>;
        case 6: return unpack_block<6, PAIRS>;
        default: return unpack_block<8, PAIRS>;
    }
}

// ---- Sums of products: rows 4 g .. 4 g + 3 of a block by L lines

// One line after the other, `apart` bytes; the codes come straight from the strip.
template <int BITS, int L>
DOTPROD INLINE void sums_of_strip(const uint8_t* p, int g, const int8_t* q, int apart, int steps, int32x4_t* v) {
    UNROLL for (int l = 0; l < L; ++l) v[l] = vdupq_n_s32(0);
    for (int e = 0; e < steps; ++e, p += 32 * BITS, q += STEP) {
        const int8x16_t c0 = unpack<BITS, 0>(p, g), c1 = unpack<BITS, 1>(p, g), c2 = unpack<BITS, 2>(p, g), c3 = unpack<BITS, 3>(p, g);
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

// What a token has for a block beside its digits: their scales, their sums, and scale * sum, this one from the first block of the
// part on, with the total of all digits. (A part: up to BLOCK columns of a group.)
struct Token {
    float scale[4], sum[4], all[4], total, unused[3];
};
// The same of a pair of lines, as smmla puts them.
struct Pair {
    float32x4_t scale, sum, all;
};

struct Matrix {
    const uint8_t *scales, *offsets, *codes;
    const int32_t* sums;
    size_t step_bytes;
    int n, k, bits, group, groups, strips, zero;
    bool zeros, biases;
    Matrix(const Layout& l, const uint8_t* packed) {
        const Strips s(l);
        scales = packed + s.scales, offsets = packed + s.offsets, codes = packed + s.codes, sums = reinterpret_cast<const int32_t*>(packed + s.sums);
        step_bytes = s.step_bytes, n = l.n, k = l.k, bits = l.bits, group = l.group, groups = s.groups, strips = s.strips, zero = s.zero;
        zeros = s.zeros, biases = s.biases;
    }
    const uint8_t* step(int strip, int column) const { return codes + (size_t(strip) * (k / STEP) + column / STEP) * step_bytes; }
};

struct Scales {
    float32x4_t scale[4], zero[4], bias[4];
    INLINE Scales(const Matrix& w, int strip, int g) {
        const size_t at = (size_t(strip) * w.groups + g) * ROWS;
        UNROLL for (int i = 0; i < 4; ++i) {
            scale[i] = vld1q_f32(reinterpret_cast<const float*>(w.scales) + at + 4 * i);
            bias[i] = w.biases ? vld1q_f32(reinterpret_cast<const float*>(w.offsets) + at + 4 * i) : vdupq_n_f32(0);
            zero[i] = vdupq_n_f32(float(w.zero));
        }
        if (w.zeros) {
            const int8x16_t z = vld1q_s8(reinterpret_cast<const int8_t*>(w.offsets) + at);
            const int16x8_t a = vmovl_s8(vget_low_s8(z)), b = vmovl_high_s8(z);
            const int32x4_t v[4] = {vmovl_s16(vget_low_s16(a)), vmovl_high_s16(a), vmovl_s16(vget_low_s16(b)), vmovl_high_s16(b)};
            UNROLL for (int i = 0; i < 4; ++i) zero[i] = small_float(v[i], vdupq_n_f32(12582912 - float(w.zero)));
        }
    }
};

// Adds a token's sums v [D] over a block, of rows 4 g .. 4 g + 3, to `dot`. The zero points come off each digit's sum, which is
// exact, so nothing is lost where a large activation meets a code near its zero point.
template <int D, bool ZERO>
INLINE void add(float32x4_t zeros, const Token& x, const int32x4_t* v, float32x4_t& dot) {
    const float32x4_t scale = vld1q_f32(x.scale), sum = vld1q_f32(x.sum);
#define DIGIT(d)                                                     \
    if constexpr (D > d) {                                           \
        float32x4_t f = small_float(v[d]);                           \
        if constexpr (ZERO) f = vfmsq_laneq_f32(f, zeros, sum, d);   \
        dot = vfmaq_laneq_f32(dot, f, scale, d);                     \
    }
    DIGIT(0) DIGIT(1) DIGIT(2) DIGIT(3)
#undef DIGIT
}
// And at the end of a part, from its last block on.
template <bool BIAS>
INLINE void close(const Scales& w, int g, const Token& x, float32x4_t dot, float32x4_t& total) {
    total = vfmaq_f32(total, dot, w.scale[g]);
    if constexpr (BIAS) total = vfmaq_n_f32(total, w.bias[g], x.total);
}

INLINE void store(float* y, int rows, const float32x4_t* v) {
    if (rows >= ROWS) {
        UNROLL for (int g = 0; g < 4; ++g) vst1q_f32(y + 4 * g, v[g]);
        return;
    }
    float all[ROWS];
    UNROLL for (int g = 0; g < 4; ++g) vst1q_f32(all + 4 * g, v[g]);
    std::memcpy(y, all, size_t(rows) * 4);
}

// ---- The products. A group of columns that share a scale is cut into parts of BLOCK columns, and those into blocks of `most`
// columns; the last of either may have fewer. q: the digits of a block's lines follow those of the blocks before it. x: [blocks][m].

struct Part {
    int blocks, columns;  // of a block
    INLINE Part(const Matrix& w, int most, int c) {
        const int all = least(BLOCK, w.group - c);
        columns = least(most, all), blocks = all / columns;
    }
};

template <int BITS, int D, bool ZERO, bool BIAS>
DOTPROD void one_token(const Matrix& w, int most, const int8_t* q, const Token* x, float* y) {
    for (int strip = 0; strip < w.strips; ++strip) {
        float32x4_t total[4];
        UNROLL for (int g = 0; g < 4; ++g) total[g] = vdupq_n_f32(0);
        const Token* token = x;
        const uint8_t* p = w.step(strip, 0);
        const int8_t* a = q;
        for (int group = 0; group < w.groups; ++group) {
            const Scales s(w, strip, group);
            for (int c = 0; c < w.group; c += BLOCK) {
                const Part part(w, most, c);
                const int steps = part.columns / STEP;
                UNROLL for (int g = 0; g < 4; ++g) {
                    float32x4_t dot = vdupq_n_f32(0);
                    for (int b = 0; b < part.blocks; ++b) {
                        int32x4_t v[D];
                        sums_of_strip<BITS, D>(p + size_t(b) * steps * 32 * BITS, g, a + size_t(b) * part.columns * D, part.columns, steps, v);
                        add<D, ZERO>(s.zero[g], token[b], v, dot);
                    }
                    close<BIAS>(s, g, token[part.blocks - 1], dot, total[g]);
                }
                p += size_t(part.blocks) * steps * 32 * BITS, a += size_t(part.blocks) * part.columns * D, token += part.blocks;
            }
        }
        store(y + strip * ROWS, w.n - strip * ROWS, total);
    }
}

// T of m tokens by a part, whose unpacked codes lie as in a strip of 8 bits.
template <int T, int D, bool ZERO, bool BIAS>
DOTPROD void tile_dots(const Scales& s, const int8_t* c, const int8_t* q, Part part, const Token* x, int m, float32x4_t (*total)[4]) {
    const int columns = part.columns;
    UNROLL for (int g = 0; g < 4; ++g) {
        float32x4_t dot[T];
        UNROLL for (int t = 0; t < T; ++t) dot[t] = vdupq_n_f32(0);
        for (int b = 0; b < part.blocks; ++b) {
            int32x4_t v[T * D];
            sums_of_strip<8, T * D>(reinterpret_cast<const uint8_t*>(c) + b * columns * ROWS, g, q + size_t(b) * m * D * columns, columns, columns / STEP, v);
            UNROLL for (int t = 0; t < T; ++t) add<D, ZERO>(s.zero[g], x[b * m + t], v + t * D, dot[t]);
        }
        UNROLL for (int t = 0; t < T; ++t) close<BIAS>(s, g, x[(part.blocks - 1) * m + t], dot[t], total[t][g]);
    }
}

// m <= LINES / D tokens
template <int D, bool ZERO, bool BIAS>
void several_dots(const Matrix& w, int most, const int8_t* q, const Token* x, int m, float* y, size_t ldy) {
    const Unpack unpack = unpack_of<false>(w.bits);
    constexpr int T = TILE / D;
    for (int strip = 0; strip < w.strips; ++strip) {
        float32x4_t total[LINES / D][4];
        std::memset(total, 0, size_t(m) * sizeof total[0]);
        const Token* token = x;
        const uint8_t* p = w.step(strip, 0);
        const int8_t* a = q;
        for (int group = 0; group < w.groups; ++group) {
            const Scales s(w, strip, group);
            for (int c = 0; c < w.group; c += BLOCK) {
                const Part part(w, most, c);
                const int columns = part.blocks * part.columns;
                alignas(64) int8_t buffer[BLOCK * ROWS];
                const int8_t* codes = reinterpret_cast<const int8_t*>(p);
                if (w.bits != 8) unpack(p, columns / STEP, buffer), codes = buffer;
                int t = 0;
                for (; t + T <= m; t += T) tile_dots<T, D, ZERO, BIAS>(s, codes, a + size_t(t) * D * part.columns, part, token + t, m, total + t);
                for (; t < m; ++t) tile_dots<1, D, ZERO, BIAS>(s, codes, a + size_t(t) * D * part.columns, part, token + t, m, total + t);
                p += columns / STEP * w.step_bytes, a += size_t(columns) * m * D, token += part.blocks * m;
            }
        }
        for (int t = 0; t < m; ++t) store(y + t * ldy + strip * ROWS, w.n - strip * ROWS, total[t]);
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

// P of `pairs` pairs of lines by a part, whose unpacked codes lie in pairs of rows.
template <int P, bool ZERO, bool BIAS>
I8MM void tile_pairs(const PairScales& s, const int8_t* c, const int8_t* q, Part part, const Pair* x, int pairs, float32x4_t (*total)[8]) {
    const int columns = part.columns;
    UNROLL for (int g = 0; g < 4; ++g) {
        float32x4_t dot[P][2];
        UNROLL for (int l = 0; l < P; ++l) dot[l][0] = dot[l][1] = vdupq_n_f32(0);
        for (int b = 0; b < part.blocks; ++b) {
            int32x4_t v[P][2];
            sums_of_pairs<P>(c + b * columns * ROWS, g, q + size_t(b) * pairs * 2 * columns, columns, columns / STEP, v);
            UNROLL for (int l = 0; l < P; ++l) {
                const Pair& a = x[b * pairs + l];
                UNROLL for (int h = 0; h < 2; ++h) {
                    float32x4_t f = small_float(v[l][h]);
                    if constexpr (ZERO) f = vfmsq_f32(f, s.zero[2 * g + h], a.sum);
                    dot[l][h] = vfmaq_f32(dot[l][h], f, a.scale);
                }
            }
        }
        UNROLL for (int l = 0; l < P; ++l) {
            UNROLL for (int h = 0; h < 2; ++h) {
                float32x4_t to = vfmaq_f32(total[l][2 * g + h], dot[l][h], s.scale[2 * g + h]);
                if constexpr (BIAS) to = vfmaq_f32(to, s.bias[2 * g + h], x[(part.blocks - 1) * pairs + l].all);
                total[l][2 * g + h] = to;
            }
        }
    }
}

// The digits of a token are summed apart, for each lies in its own line, and put together at the end of a strip.
template <int D, bool ZERO, bool BIAS>
void several_pairs(const Matrix& w, int most, const int8_t* q, const Pair* x, int m, float* y, size_t ldy) {
    const Unpack unpack = unpack_of<true>(w.bits);
    const int pairs = (m * D + 1) / 2;
    constexpr int P = TILE / 2;
    for (int strip = 0; strip < w.strips; ++strip) {
        float32x4_t total[LINES / 2][8];
        std::memset(total, 0, size_t(pairs) * sizeof total[0]);
        const Pair* pair = x;
        const uint8_t* p = w.step(strip, 0);
        const int8_t* a = q;
        for (int group = 0; group < w.groups; ++group) {
            const PairScales s(Scales(w, strip, group));
            for (int c = 0; c < w.group; c += BLOCK) {
                const Part part(w, most, c);
                const int columns = part.blocks * part.columns;
                alignas(64) int8_t codes[BLOCK * ROWS];
                unpack(p, columns / STEP, codes);
                int l = 0;
                for (; l + P <= pairs; l += P) tile_pairs<P, ZERO, BIAS>(s, codes, a + size_t(l) * 2 * part.columns, part, pair + l, pairs, total + l);
                for (; l < pairs; ++l) tile_pairs<1, ZERO, BIAS>(s, codes, a + size_t(l) * 2 * part.columns, part, pair + l, pairs, total + l);
                p += columns / STEP * w.step_bytes, a += size_t(columns) * 2 * pairs, pair += part.blocks * pairs;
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
            store(y + t * ldy + strip * ROWS, w.n - strip * ROWS, v);
        }
    }
}

template <int D, bool ZERO, bool BIAS>
void one_of(const Matrix& w, int most, const int8_t* q, const Token* x, float* y) {
    switch (w.bits) {
        case 2: return one_token<2, D, ZERO, BIAS>(w, most, q, x, y);
        case 3: return one_token<3, D, ZERO, BIAS>(w, most, q, x, y);
        case 4: return one_token<4, D, ZERO, BIAS>(w, most, q, x, y);
        case 5: return one_token<5, D, ZERO, BIAS>(w, most, q, x, y);
        case 6: return one_token<6, D, ZERO, BIAS>(w, most, q, x, y);
        default: return one_token<8, D, ZERO, BIAS>(w, most, q, x, y);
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

// The digits of `columns` values, D lines.
template <int D>
void round_block(const float* x, int columns, bool own, int8_t* q, Token& to) {
    float rest[BLOCK];
    const float peak = peak_of(x, columns);
    float scale = peak / 127.f, inverse = peak > 0 ? 127.f / peak : 0.f;
    // Each of four digits is worth a 254th of the one before: what a rounding leaves is never above 127 of the next.
    constexpr float BASE = D == 2 ? 256 : 254;
    to = {};
    for (int d = 0; d < D; ++d, x = rest) {
        if (d) {
            if (own) {
                const float a = peak_of(rest, columns);
                scale = a / 127.f, inverse = a > 0 ? 127.f / a : 0.f;
            } else {
                scale /= BASE, inverse *= BASE;
            }
        }
        to.sum[d] = round_digit(x, columns, inverse, scale, q + d * columns, rest);
        to.scale[d] = scale;
    }
}

// ---- Values far above the rest of their block, which would leave too few digits for it: mul takes them out and multiplies
// their columns in float32

struct Single {
    int token, column;
    float value;
};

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

template <int BITS>
void add_singles(const Matrix& w, const Single* x, int count, float* y, size_t ldy) {
    for (int strip = 0; strip < w.strips; ++strip)
        for (int i = 0; i < count; ++i) {
            const int j = x[i].column, quarter = j % STEP / 4;
            const uint8_t* p = w.step(strip, j);
            const Scales s(w, strip, j / w.group);
            const int32x4_t up = vdupq_n_s32(24 - 8 * (j % 4));
            float32x4_t v[4];
            UNROLL for (int g = 0; g < 4; ++g) {
                const int8x16_t c = quarter == 0 ? unpack<BITS, 0>(p, g) : quarter == 1 ? unpack<BITS, 1>(p, g) : quarter == 2 ? unpack<BITS, 2>(p, g) : unpack<BITS, 3>(p, g);
                const int32x4_t code = vshrq_n_s32(vshlq_s32(vreinterpretq_s32_s8(c), up), 24);
                v[g] = vmulq_n_f32(vfmaq_f32(s.bias[g], vsubq_f32(small_float(code), s.zero[g]), s.scale[g]), x[i].value);
            }
            float all[ROWS];
            store(all, ROWS, v);
            float* to = y + size_t(x[i].token) * ldy + strip * ROWS;
            for (int r = 0; r < least(ROWS, w.n - strip * ROWS); ++r) to[r] += all[r];
        }
}
void add_singles(const Matrix& w, const Single* x, int count, float* y, size_t ldy) {
    switch (w.bits) {
        case 2: return add_singles<2>(w, x, count, y, ldy);
        case 3: return add_singles<3>(w, x, count, y, ldy);
        case 4: return add_singles<4>(w, x, count, y, ldy);
        case 5: return add_singles<5>(w, x, count, y, ldy);
        case 6: return add_singles<6>(w, x, count, y, ldy);
        default: return add_singles<8>(w, x, count, y, ldy);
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

// `offset`: only the first of two digits is multiplied by the codes, but the zero points and biases by both.
template <int D>
void product(const Layout& l, const uint8_t* packed, int most, bool own, bool offset, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    const Matrix w(l, packed);
    const int tokens = LINES / D, blocks = w.groups * ((w.group + most - 1) / most);
    auto* free = static_cast<char*>(scratch);
    auto* sorted = reinterpret_cast<float*>(free);
    if (l.order) free += aligned(size_t(least(m, tokens)) * w.k * 4);
    auto* info = reinterpret_cast<Token*>(free);
    free += aligned(size_t(blocks) * least(m, tokens) * sizeof(Token));
    auto* two = reinterpret_cast<Pair*>(free);
    if (i8mm) free += aligned(size_t(blocks) * ((least(m, tokens) * D + 1) / 2) * sizeof(Pair));
    auto* singles = reinterpret_cast<Single*>(free);
    if (D == 4) free += aligned(size_t(w.k) * least(m, tokens) * sizeof(Single));
    auto* q = reinterpret_cast<int8_t*>(free);
    for (int t0 = 0; t0 < m; t0 += tokens, y += size_t(tokens) * ldy, x += size_t(tokens) * w.k) {
        const int count = least(tokens, m - t0);
        const bool pairs = i8mm && count > 1;
        const int lines = pairs ? (count * D + 1) / 2 * 2 : count * D;
        const float* from = x;
        if (l.order) {
            const auto* column = reinterpret_cast<const int32_t*>(packed);
            for (int t = 0; t < count; ++t)
                for (int j = 0; j < w.k; ++j) sorted[size_t(t) * w.k + j] = x[size_t(t) * w.k + column[j]];
            from = sorted;
        }
        Token* token = info;
        int alone = 0;
        for (int j = 0; j < w.k;) {
            const int columns = least(most, w.group - j % w.group);
            int8_t* to = q + size_t(j) * lines;
            for (int t = 0; t < count; ++t, ++token) {
                const float* v = from + size_t(t) * w.k + j;
                if (offset) {
                    int8_t digits[2 * BLOCK];
                    round_block<2>(v, columns, false, digits, *token);
                    std::memcpy(to + t * columns, digits, columns);
                    token->sum[0] += token->sum[1] / 256;
                } else {
                    float copy[BLOCK];
                    if constexpr (D == 4) {
                        std::memcpy(copy, v, size_t(columns) * 4), v = copy;
                        const int more = take_singles(copy, columns, singles + alone);
                        for (int i = 0; i < more; ++i, ++alone) singles[alone].token = t, singles[alone].column += j;
                    }
                    round_block<D>(v, columns, own, to + t * D * columns, *token);
                }
                for (int d = 0; d < D; ++d) token->all[d] = (j % w.group % BLOCK ? token[-count].all[d] : 0) + token->scale[d] * token->sum[d], token->total += token->all[d];
            }
            if (pairs) pair_lines(to, columns, lines);
            j += columns;
        }
        if (pairs)
            for (int b = 0; b < blocks; ++b)
                for (int l = 0; l < lines; l += 2) {
                    const Token *u = info + size_t(b) * count + l / D, *v = info + size_t(b) * count + least(l + 1, count * D - 1) / D;
                    const auto both = [&](const float* a, const float* b) { return vreinterpretq_f32_f64(vdupq_lane_f64(vreinterpret_f64_f32(vset_lane_f32(b[(l + 1) % D], vdup_n_f32(a[l % D]), 1)), 0)); };
                    two[(size_t(b) * lines + l) / 2] = {both(u->scale, v->scale), both(u->sum, v->sum), both(u->all, v->all)};
                }
        const auto run = [&](auto zero, auto bias) {
            constexpr bool ZERO = decltype(zero)::value, BIAS = decltype(bias)::value;
            if (count == 1) one_of<D, ZERO, BIAS>(w, most, q, info, y);
            else if (pairs) several_pairs<D, ZERO, BIAS>(w, most, q, two, count, y, ldy);
            else several_dots<D, ZERO, BIAS>(w, most, q, info, count, y, ldy);
        };
        using Yes = std::integral_constant<bool, true>;
        using No = std::integral_constant<bool, false>;
        const bool zero = w.zeros || w.zero;
        if (w.biases) zero ? run(Yes(), Yes()) : run(No(), Yes());
        else zero ? run(Yes(), No()) : run(No(), No());
        if (alone) add_singles(w, singles, alone, y, ldy);
    }
}

// ---- mul_a8: one activation scale a token, so whole rows are summed as integers

// Rounds k values as compressed-tensors does. Gives the scale; `zero` is taken or found.
float round_row(Rounding act, const float* x, int k, float scale, int* zero, int8_t* q) {
    if (act == DYNAMIC || act == DYNAMIC_ASYMMETRIC) {
        float32x4_t low = vdupq_n_f32(0), high = low;
        for (int j = 0; j < k; j += 4) low = vminq_f32(low, vld1q_f32(x + j)), high = vmaxq_f32(high, vld1q_f32(x + j));
        const float a = vminvq_f32(low), b = vmaxvq_f32(high);
        scale = act == DYNAMIC ? (-a > b ? -a : b) / 127.5f : (b - a) / 255.f;
        *zero = 0;
        if (scale == 0) {
            std::memset(q, 0, k);
            return 0;
        }
        if (act == DYNAMIC_ASYMMETRIC) {
            const float z = -128.f - a / scale;
            *zero = vcvtns_s32_f32(z < -128.f ? -128.f : z > 127.f ? 127.f : z);  // halves to even
        }
    }
    const float32x4_t s = vdupq_n_f32(scale), z = vdupq_n_f32(float(*zero));
    for (int j = 0; j < k; j += 16) {
        int32x4_t c[4];
        UNROLL for (int i = 0; i < 4; ++i)
            c[i] = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vdivq_f32(vld1q_f32(x + j + 4 * i), s), z), vdupq_n_f32(-128)), vdupq_n_f32(127)));
        vst1q_s8(q + j, narrow(c));
    }
    return scale;
}

template <int L>
DOTPROD void bytes_dots(const int8_t* c, const int8_t* q, int columns, int32x4_t (*total)[4]) {
    UNROLL for (int g = 0; g < 4; ++g) {
        int32x4_t v[L];
        sums_of_strip<8, L>(reinterpret_cast<const uint8_t*>(c), g, q, columns, columns / STEP, v);
        UNROLL for (int l = 0; l < L; ++l) total[l][g] = vaddq_s32(total[l][g], v[l]);
    }
}
template <int P>
I8MM void bytes_pairs(const int8_t* c, const int8_t* q, int columns, int32x4_t (*total)[4]) {
    UNROLL for (int g = 0; g < 4; ++g) {
        int32x4_t v[P][2];
        sums_of_pairs<P>(c, g, q, columns, columns / STEP, v);
        UNROLL for (int l = 0; l < P; ++l) {
            total[2 * l][g] = vaddq_s32(total[2 * l][g], vuzp1q_s32(v[l][0], v[l][1]));
            total[2 * l + 1][g] = vaddq_s32(total[2 * l + 1][g], vuzp2q_s32(v[l][0], v[l][1]));
        }
    }
}

// q: [blocks of 128 columns][lines]; m <= LINES
void bytes_product(const Matrix& w, const int8_t* q, const float* scale, const int* zero, int m, bool pairs, float* y, size_t ldy) {
    const int lines = pairs ? (m + 1) / 2 * 2 : m, few = pairs ? 2 : 1;
    const auto tile = pairs ? bytes_pairs<TILE / 2> : bytes_dots<TILE>, small = pairs ? bytes_pairs<1> : bytes_dots<1>;
    for (int strip = 0; strip < w.strips; ++strip) {
        int32x4_t total[LINES][4];
        std::memset(total, 0, size_t(lines) * sizeof total[0]);
        for (int j = 0; j < w.k; j += BLOCK) {
            const int columns = least(BLOCK, w.k - j);
            const uint8_t* p = w.step(strip, j);
            const int8_t* a = q + size_t(j) * lines;
            alignas(64) int8_t buffer[BLOCK * ROWS];
            if (pairs) unpack_block<8, true>(p, columns / STEP, buffer);
            const int8_t* codes = pairs ? buffer : reinterpret_cast<const int8_t*>(p);
            int l = 0;
            for (; l + TILE <= lines; l += TILE) tile(codes, a + size_t(l) * columns, columns, total + l);
            for (; l < lines; l += few) small(codes, a + size_t(l) * columns, columns, total + l);
        }
        for (int t = 0; t < m; ++t) {
            float32x4_t v[4];
            UNROLL for (int g = 0; g < 4; ++g) {
                const int32x4_t s = vmlsq_n_s32(total[t][g], vld1q_s32(w.sums + strip * ROWS + 4 * g), zero[t]);
                v[g] = vmulq_f32(vcvtq_f32_s32(s), vmulq_n_f32(vld1q_f32(reinterpret_cast<const float*>(w.scales) + strip * ROWS + 4 * g), scale[t]));
            }
            store(y + t * ldy + strip * ROWS, w.n - strip * ROWS, v);
        }
    }
}

}  // namespace

bool available() { return arm_cpu::dotprod(); }
bool i8mm_available() { return arm_cpu::dotprod() && arm_cpu::i8mm(); }

size_t scratch_bytes(const Layout& l, int m) {
    const size_t tokens = least(m, LINES), lines = least(4 * m, LINES);  // `lines` is even for more than one token
    return (l.order ? aligned(tokens * l.k * 4) : 0) + aligned(tokens * (l.k / 32) * sizeof(Token)) +
           aligned((lines + 1) / 2 * (l.k / 32) * sizeof(Pair)) + aligned(tokens * l.k * sizeof(Single)) + (lines + 1) * l.k;
}

void mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    product<4>(l, packed, BLOCK, false, false, x, m, y, ldy, scratch, i8mm);
}

void mul_q8(const Layout& l, const uint8_t* packed, Digits digits, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    if (digits == ONE || digits == ONE_OFFSET) product<1>(l, packed, 32, false, digits == ONE_OFFSET, x, m, y, ldy, scratch, i8mm);
    else product<2>(l, packed, 32, digits == TWO_OWN, false, x, m, y, ldy, scratch, i8mm);
}

void mul_a8(const Layout& l, const uint8_t* packed, Rounding act, const float* x, int m, float x_scale, int x_zero, float* y,
            size_t ldy, void* scratch, bool i8mm) {
    const Matrix w(l, packed);
    auto* q = static_cast<int8_t*>(scratch);
    for (int t0 = 0; t0 < m; t0 += LINES) {
        const int count = least(LINES, m - t0);
        const bool pairs = i8mm && count > 1;
        const int lines = pairs ? (count + 1) / 2 * 2 : count;
        float scale[LINES];
        int zero[LINES];
        auto* row = q + size_t(lines) * w.k;  // one token's, before its columns go to their blocks
        for (int t = 0; t < count; ++t) {
            zero[t] = act == STATIC_ASYMMETRIC ? x_zero : 0;
            scale[t] = round_row(act, x + size_t(t0 + t) * w.k, w.k, x_scale, zero + t, row);
            for (int j = 0; j < w.k; j += BLOCK) {
                const int columns = least(BLOCK, w.k - j);
                std::memcpy(q + size_t(j) * lines + size_t(t) * columns, row + j, columns);
            }
        }
        if (pairs)
            for (int j = 0; j < w.k; j += BLOCK) pair_lines(q + size_t(j) * lines, least(BLOCK, w.k - j), lines);
        bytes_product(w, q, scale, zero, count, pairs, y + t0 * ldy, ldy);
    }
}

}  // namespace integer_matmul
