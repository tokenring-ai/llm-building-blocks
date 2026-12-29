// See small_float_digits.h. The integers of a group of columns are added up as such, exactly, and only then scaled.
#include "small_float_digits.h"

#include <cstring>
#include <limits>

#include "arm_cpu.h"

namespace small_float {
namespace {

constexpr int ROWS = 8;     // decoded at once for several tokens
constexpr int BLOCK = 32;   // columns in 16 bytes of codes
constexpr float BASE = 254;  // a digit is worth 1 / 254 of the one before: what a rounding leaves is never above 127

constexpr int least(int a, int b) { return a < b ? a : b; }

// The value of every scale byte of the two formats.
struct Table {
    float value[256];
    constexpr Table(bool power) : value() {
        for (int b = 0; b < 256; ++b) {
            const int e = b == 255 ? 0 : power ? b - 127 : (b >> 3 & 15) ? (b >> 3 & 15) - 10 : -9;
            float v = power ? 1 : (b >> 3 & 15) ? 8 + b % 8 : b % 8;
            for (int i = 0; i < e; ++i) v *= 2;
            for (int i = 0; i > e; --i) v /= 2;
            value[b] = !power && b & 128 ? -v : v;
        }
        value[255] = std::numeric_limits<float>::quiet_NaN();
        if (!power) value[127] = value[255];
    }
};
template <int GROUP>
struct Scales {
    alignas(64) static constexpr Table table{GROUP == 32};
};

INLINE int8x16_t twice_e2m1() {
    const int8x16_t t = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return t;
}

// Integers below 2^22 as floats, exactly: they become the low bits of 1.5 * 2^23. (Arm's Neoverse cores convert four integers
// only every other cycle, but add eight in one.)
INLINE float32x4_t small_float32(int32x4_t v) {
    const float32x4_t base = vdupq_n_f32(12582912);
    return vsubq_f32(vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(base), v)), base);
}

// Codes and scale bytes of 256 columns of a row; past its end, zeros.
template <int GROUP>
struct Codes {
    const uint8_t *q, *scale;
    uint8_t rest_q[PANEL / 2], rest_scale[PANEL / GROUP];
    INLINE Codes(const Matrix& w, int r, int p) {
        q = w.W + size_t(r) * (w.k / 2) + p * (PANEL / 2);
        scale = w.scale8 + size_t(r) * (w.k / GROUP) + p * (PANEL / GROUP);
        const int left = w.k - p * PANEL;
        if (left >= PANEL) return;
        std::memset(rest_q, 0, sizeof rest_q), std::memset(rest_scale, 0, sizeof rest_scale);
        std::memcpy(rest_q, q, left / 2), std::memcpy(rest_scale, scale, left / GROUP);
        q = rest_q, scale = rest_scale;
    }
};
template <int GROUP>
INLINE float32x4_t four_scales(const uint8_t* s) {
    const float* t = Scales<GROUP>::table.value;
    return vld1q_lane_f32(t + s[3], vld1q_lane_f32(t + s[2], vld1q_lane_f32(t + s[1], vld1q_dup_f32(t + s[0]), 1), 2), 3);
}

// ---- One token

// large: the activations that are not in the digits, ended by one in a column past the last.
template <int GROUP, int D>
DOTPROD void rows_by_token(const Matrix& w, const Digits<D>* x, const Large* large, float* y) {
    const int8x16_t values = twice_e2m1();
    const uint8x16_t low = vdupq_n_u8(15);
    for (int r = 0; r < w.n; ++r) {
        float32x4_t total = vdupq_n_f32(0);
        const Large* next = large;
        for (int p = 0; p * PANEL < w.k; ++p) {
            const Codes<GROUP> c(w, r, p);
            const Digits<D>& a = x[p];
            float32x4_t sum = vdupq_n_f32(0);
            for (int g = 0; g < PANEL / GROUP; g += 4) {  // four groups: their sums and their scales are a register each
                constexpr int REGISTERS = 4 * GROUP / BLOCK;
                int32x4_t v[D][REGISTERS];
                UNROLL for (int i = 0; i < REGISTERS; ++i) {
                    const int at = g * GROUP + i * BLOCK;
                    const uint8x16_t codes = vld1q_u8(c.q + at / 2);
                    const int8x16_t even = vqtbl1q_s8(values, vandq_u8(codes, low)), odd = vqtbl1q_s8(values, vshrq_n_u8(codes, 4));
                    UNROLL for (int d = 0; d < D; ++d)
                        v[d][i] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), even, vld1q_s8(a.q[d] + at)), odd, vld1q_s8(a.q[d] + at + 16));
                }
                float32x4_t f = vdupq_n_f32(0);
                UNROLL for (int d = 0; d < D; ++d) {
                    int32x4_t s = vpaddq_s32(v[d][0], v[d][1]);
                    if constexpr (REGISTERS == 4) s = vpaddq_s32(s, vpaddq_s32(v[d][2], v[d][3]));
                    const float32x4_t scale = vld1q_f32(a.scale[d] + g);
                    f = d ? vfmaq_f32(f, small_float32(s), scale) : vmulq_f32(small_float32(s), scale);
                }
                sum = vfmaq_f32(sum, f, four_scales<GROUP>(c.scale + g));
            }
            if constexpr (D == 3)
                for (; next->column < (p + 1) * PANEL; ++next) {
                    const int j = next->column % PANEL;
                    const float weight = 0.5f * float(vgetq_lane_s8(vqtbl1q_s8(values, vdupq_n_u8(c.q[j / 2] >> j % 2 * 4 & 15)), 0)) * Scales<GROUP>::table.value[c.scale[j / GROUP]];
                    sum = vsetq_lane_f32(__builtin_fmaf(weight, next->value, vgetq_lane_f32(sum, 0)), sum, 0);
                }
            total = vaddq_f32(total, sum);
        }
        y[r] = vaddvq_f32(total);
    }
}

// ---- Pairs of rows by pairs of tokens: eight columns of the one lie beside the same eight of the other, as smmla takes them.
// Four numbers belong to row 0 and token 0, 0 and 1, 1 and 0, 1 and 1.

template <int D>
struct TwoTokens {
    int8_t q[D][2 * PANEL];
    float32x4_t scale[D][16];
};
struct TwoRows {
    int8_t q[2 * PANEL];
    float32x4_t scale[16];
};

INLINE void zip(int8x16_t a, int8x16_t b, int8_t* first, int8_t* second) {
    const int64x2_t u = vreinterpretq_s64_s8(a), v = vreinterpretq_s64_s8(b);
    vst1q_s8(first, vreinterpretq_s8_s64(vzip1q_s64(u, v))), vst1q_s8(second, vreinterpretq_s8_s64(vzip2q_s64(u, v)));
}

template <int D>
void pair_tokens(const Digits<D>& a, const Digits<D>& b, TwoTokens<D>& to) {
    for (int d = 0; d < D; ++d) {
        for (int j = 0; j < PANEL; j += BLOCK)  // so that 16 columns are together
            UNROLL for (int h = 0; h < 2; ++h) {
                int8_t* at = to.q[d] + 2 * j + 16 * h;
                zip(vld1q_s8(a.q[d] + j + 16 * h), vld1q_s8(b.q[d] + j + 16 * h), at, at + 32);
            }
        for (int g = 0; g < 16; g += 4) {
            const float32x4_t u = vld1q_f32(a.scale[d] + g), v = vld1q_f32(b.scale[d] + g), l = vzip1q_f32(u, v), h = vzip2q_f32(u, v);
            const auto twice = [](float32x4_t x, bool high) {
                const float64x2_t f = vreinterpretq_f64_f32(x);
                return vreinterpretq_f32_f64(high ? vdupq_laneq_f64(f, 1) : vdupq_laneq_f64(f, 0));
            };
            to.scale[d][g] = twice(l, false), to.scale[d][g + 1] = twice(l, true), to.scale[d][g + 2] = twice(h, false), to.scale[d][g + 3] = twice(h, true);
        }
    }
}

template <int GROUP>
void pair_rows(const Codes<GROUP>& a, const Codes<GROUP>& b, TwoRows& to) {
    const int8x16_t values = twice_e2m1();
    const uint8x16_t low = vdupq_n_u8(15);
    for (int j = 0; j < PANEL; j += BLOCK) {
        const uint8x16_t u = vld1q_u8(a.q + j / 2), v = vld1q_u8(b.q + j / 2);
        int8_t* at = to.q + 2 * j;
        zip(vqtbl1q_s8(values, vandq_u8(u, low)), vqtbl1q_s8(values, vandq_u8(v, low)), at, at + 32);
        zip(vqtbl1q_s8(values, vshrq_n_u8(u, 4)), vqtbl1q_s8(values, vshrq_n_u8(v, 4)), at + 16, at + 48);
    }
    const float* t = Scales<GROUP>::table.value;
    for (int g = 0; g < PANEL / GROUP; ++g) to.scale[g] = vcombine_f32(vld1_dup_f32(t + a.scale[g]), vld1_dup_f32(t + b.scale[g]));
}

// R pairs of rows by C pairs of tokens: each load of codes and of digits serves several products. Groups of 32 columns come here
// only with integer_digits, whose scale is the same for the 256 columns, so the first digit's waits until the end.
template <int GROUP, int D, int R, int C>
I8MM INLINE void tile(const TwoRows* r, const TwoTokens<D>* t, float32x4_t (*y)[ROWS / 2]) {
    constexpr bool SAME = GROUP == 32;
    float32x4_t sum[C][R], second[C];  // `second`: the second digit's scale over the first's
    UNROLL for (int x = 0; x < C; ++x) {
        UNROLL for (int i = 0; i < R; ++i) sum[x][i] = vdupq_n_f32(0);
        const float32x4_t first = t[x].scale[0][0];
        second[x] = vbslq_f32(vceqzq_f32(first), first, vdivq_f32(t[x].scale[D - 1][0], first));
    }
    for (int g = 0; g < PANEL / GROUP; ++g) {
        float32x4_t f[C][R];
        UNROLL for (int d = 0; d < D; ++d) {
            int32x4_t v[C][R];
            UNROLL for (int x = 0; x < C; ++x)
                UNROLL for (int i = 0; i < R; ++i) v[x][i] = vdupq_n_s32(0);
            UNROLL for (int h = 0; h < 2 * GROUP / 16; ++h) {
                const int at = 2 * GROUP * g + 16 * h;
                int8x16_t a[C];
                UNROLL for (int x = 0; x < C; ++x) a[x] = vld1q_s8(t[x].q[d] + at);
                UNROLL for (int i = 0; i < R; ++i) {
                    const int8x16_t q = vld1q_s8(r[i].q + at);
                    UNROLL for (int x = 0; x < C; ++x) v[x][i] = vmmlaq_s32(v[x][i], q, a[x]);
                }
            }
            UNROLL for (int x = 0; x < C; ++x) {
                const float32x4_t scale = SAME ? second[x] : t[x].scale[d][g];
                UNROLL for (int i = 0; i < R; ++i) {
                    const float32x4_t s = small_float32(v[x][i]);
                    f[x][i] = d ? vfmaq_f32(f[x][i], s, scale) : SAME ? s : vmulq_f32(s, scale);
                }
            }
        }
        UNROLL for (int i = 0; i < R; ++i) {
            const float32x4_t scale = r[i].scale[g];
            UNROLL for (int x = 0; x < C; ++x) sum[x][i] = vfmaq_f32(sum[x][i], f[x][i], scale);
        }
    }
    UNROLL for (int x = 0; x < C; ++x)
        UNROLL for (int i = 0; i < R; ++i) y[x][i] = SAME ? vfmaq_f32(y[x][i], sum[x][i], t[x].scale[0][0]) : vaddq_f32(y[x][i], sum[x][i]);
}

template <int GROUP, int D>
I8MM void pairs_by_pairs(const Matrix& w, const TwoTokens<D>* x, int m, float* y, size_t ldy) {
    constexpr int PAIRS = MOST_TOKENS / 2;
    const int pairs = (m + 1) / 2;
    for (int r0 = 0; r0 < w.n; r0 += ROWS) {
        const int rows = least(ROWS, w.n - r0);
        float32x4_t sum[PAIRS][ROWS / 2];
        std::memset(sum, 0, sizeof sum);
        for (int p = 0; p * PANEL < w.k; ++p) {
            TwoRows two[ROWS / 2];
            for (int r = 0; r < rows; r += 2) pair_rows(Codes<GROUP>(w, r0 + r, p), Codes<GROUP>(w, r0 + least(r + 1, rows - 1), p), two[r / 2]);
            for (int r = (rows + 1) / 2; r < ROWS / 2; ++r) two[r] = two[0];
            const TwoTokens<D>* a = x + size_t(p) * pairs;
            int t = 0;
            if constexpr (D == 1)  // two digits need more registers
                for (; t + 2 <= pairs; t += 2) tile<GROUP, D, 4, 2>(two, a + t, sum + t);
            for (; t < pairs; ++t) tile<GROUP, D, 4, 1>(two, a + t, sum + t);
        }
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < rows; ++r) {
                float v[4];
                vst1q_f32(v, sum[t / 2][r / 2]);
                y[t * ldy + r0 + r] = v[r % 2 * 2 + t % 2];
            }
    }
}

// ---- Rounding

INLINE float32x4_t largest(const float32x4_t* v, int n) {
    float32x4_t most = vabsq_f32(v[0]);
    UNROLL for (int i = 1; i < n; ++i) most = vmaxq_f32(most, vabsq_f32(v[i]));
    return most;
}
INLINE int8x16_t narrow(const int32x4_t* c) {
    return vqmovn_high_s16(vqmovn_s16(vqmovn_high_s32(vqmovn_s32(c[0]), c[1])), vqmovn_high_s32(vqmovn_s32(c[2]), c[3]));
}
// Digits of 32 columns in their order, put into that of the weights.
INLINE void store(const int32x4_t* c, int8_t* q) {
    const int8x16_t a = narrow(c), b = narrow(c + 4);
    vst1q_s8(q, vuzp1q_s8(a, b)), vst1q_s8(q + 16, vuzp2q_s8(a, b));
}
// 32 columns; past the end, zeros.
INLINE void load(const float* x, int left, float32x4_t* v) {
    float rest[BLOCK];
    if (left < BLOCK) {
        std::memset(rest, 0, sizeof rest), std::memcpy(rest, x, size_t(left) * 4);
        x = rest;
    }
    UNROLL for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(x + 4 * i);
}

// The activations of a group (N registers) beside which the others would lose digits: 0 in `v` then, and noted in `to`. While at
// most four of 32 or three of 16, and less than half of those that are not 0, reach a 32nd of the largest, it is taken out with what
// is close to it. (The digits are off by at most 2^-24 of the largest. More than so many are no outliers but values spread wide, as
// those between a feed-forward layer's matrices.) `peak` becomes the largest of the others.
template <int N>
INLINE void take_large(float32x4_t* v, int first, float& peak, Large*& to) {
    while (true) {
        uint32x4_t high = vdupq_n_u32(0), zeros = high;  // minus their numbers
        UNROLL for (int i = 0; i < N; ++i) high = vaddq_u32(high, vcageq_f32(v[i], vdupq_n_f32(peak * 0x1p-5f)));
        const int count = -int32_t(vaddvq_u32(high));
        if (__builtin_expect(count > 2 + N / 4, 1)) return;
        UNROLL for (int i = 0; i < N; ++i) zeros = vaddq_u32(zeros, vceqzq_f32(v[i]));
        if (2 * count >= 4 * N + int32_t(vaddvq_u32(zeros))) return;
        const float close = peak * 0.125f;
        float all[4 * N];
        std::memcpy(all, v, sizeof all);
        for (int j = 0; j < 4 * N; ++j)
            if (__builtin_fabsf(all[j]) >= close) *to++ = {first + j, all[j]}, all[j] = 0;
        std::memcpy(v, all, sizeof all);
        peak = vmaxvq_f32(largest(v, N));
    }
}

template <int GROUP>
bool three(const float* x, int k, Digits<3>* to, Large* large) {
    std::memset(to, 0, digits_bytes(k, 0));
    for (int j = 0; j < k; j += BLOCK) {
        Digits<3>& t = to[j / PANEL];
        const int at = j % PANEL;
        float32x4_t v[8];
        load(x + j, k - j, v);
        float scale[2], inverse[2];
        constexpr int PARTS = BLOCK / GROUP;
        UNROLL for (int h = 0; h < PARTS; ++h) {
            float peak = vmaxvq_f32(largest(v + 4 * h, 8 / PARTS));
            if (peak < 1e36f) take_large<8 / PARTS>(v + 4 * h, j + GROUP * h, peak, large);
            if (peak != 0 && !(peak > 1e-29f && peak < 1e36f)) return false;
            scale[h] = peak / 127.f, inverse[h] = peak > 0 ? 127.f / peak : 0.f;
        }
        UNROLL for (int d = 0; d < 3; ++d) {
            int32x4_t c[8];
            UNROLL for (int i = 0; i < 8; ++i) {
                const int h = i / 4 * (PARTS - 1);
                c[i] = vcvtnq_s32_f32(vmulq_n_f32(v[i], inverse[h]));
                v[i] = vfmsq_n_f32(v[i], vcvtq_f32_s32(c[i]), scale[h]);
            }
            store(c, t.q[d] + at);
            UNROLL for (int h = 0; h < PARTS; ++h) t.scale[d][at / GROUP + h] = 0.5f * scale[h], scale[h] /= BASE, inverse[h] *= BASE;
        }
    }
    *large = {std::numeric_limits<int>::max(), 0};
    return true;
}

}  // namespace

size_t digits_bytes(int k, int m) {
    const size_t panels = (size_t(k) + PANEL - 1) / PANEL, tokens = least(m, MOST_TOKENS);
    if (m == 0) return panels * sizeof(Digits<3>);
    const size_t several = panels * (tokens * sizeof(Digits<2>) + (tokens + 1) / 2 * sizeof(TwoTokens<2>));
    return several > panels * sizeof(Digits<3>) ? several : panels * sizeof(Digits<3>);
}

bool three_digits(const Matrix& w, const float* x, Digits<3>* to, Large* large) { return w.format == NVFP4 ? three<16>(x, w.k, to, large) : three<32>(x, w.k, to, large); }

void nvfp4_digits(const float* x, int k, float global, Digits<1>* to) {
    for (int p = 0; p * PANEL < k; ++p) std::memset(to + p, 0, sizeof *to);
    for (int j = 0; j < k; j += BLOCK) {
        Digits<1>& t = to[j / PANEL];
        const int at = j % PANEL;
        float32x4_t v[8];
        load(x + j, k - j, v);
        int32x4_t c[8];
        UNROLL for (int h = 0; h < 2; ++h) {
            const float s = nvfp4_scale(vmaxvq_f32(largest(v + 4 * h, 4)), global);
            const float32x4_t divisor = vdupq_n_f32(s > 0 ? s : 1);
            UNROLL for (int i = 4 * h; i < 4 * h + 4; ++i) c[i] = vcvtq_s32_f32(vmulq_n_f32(nearest<1, 0>(clip(vdivq_f32(v[i], divisor), s > 0 ? 6.f : 0.f)), 2));
            t.scale[0][at / 16 + h] = 0.25f * s;  // twice the weights, twice the activations
        }
        store(c, t.q[0] + at);
    }
}

template <int D>
void integer_digits(const float* x, int k, Digits<D>* to) {
    for (int p = 0; p * PANEL < k; ++p, x += PANEL) {
        const int cols = least(PANEL, k - p * PANEL);
        std::memset(to + p, 0, sizeof *to);
        float rest[PANEL];
        const float* from = x;
        for (int d = 0; d < D; ++d) {
            float32x4_t v[8], most = vdupq_n_f32(0);
            for (int j = 0; j < cols; j += BLOCK) load(from + j, cols - j, v), most = vmaxq_f32(most, largest(v, 8));
            const float peak = vmaxvq_f32(most), scale = peak / 127.f, inverse = peak > 0 ? 127.f / peak : 0.f;
            for (int j = 0; j < cols; j += BLOCK) {
                load(from + j, cols - j, v);
                int32x4_t c[8];
                UNROLL for (int i = 0; i < 8; ++i) {
                    c[i] = vcvtnq_s32_f32(vmulq_n_f32(v[i], inverse));
                    vst1q_f32(rest + j + 4 * i, vfmsq_n_f32(v[i], vcvtq_f32_s32(c[i]), scale));
                }
                store(c, to[p].q[d] + j);
            }
            for (float& s : to[p].scale[d]) s = 0.5f * scale;
            from = rest;
        }
    }
}

template <int D>
void one_token(const Matrix& w, const Digits<D>* x, float* y, const Large* large) {
    (w.format == NVFP4 ? rows_by_token<16, D> : rows_by_token<32, D>)(w, x, large, y);
}

template <int D>
void token_pairs(const Matrix& w, const Digits<D>* x, int m, float* y, size_t ldy, void* scratch) {
    auto* two = static_cast<TwoTokens<D>*>(scratch);
    const int panels = (w.k + PANEL - 1) / PANEL, pairs = (m + 1) / 2;
    for (int p = 0; p < panels; ++p)
        for (int t = 0; t < pairs; ++t) pair_tokens(x[size_t(2 * t) * panels + p], x[size_t(least(2 * t + 1, m - 1)) * panels + p], two[size_t(p) * pairs + t]);
    (w.format == NVFP4 ? pairs_by_pairs<16, D> : pairs_by_pairs<32, D>)(w, two, m, y, ldy);
}

template void integer_digits(const float*, int, Digits<1>*);
template void integer_digits(const float*, int, Digits<2>*);
template void one_token(const Matrix&, const Digits<1>*, float*, const Large*);
template void one_token(const Matrix&, const Digits<2>*, float*, const Large*);
template void one_token(const Matrix&, const Digits<3>*, float*, const Large*);
template void token_pairs(const Matrix&, const Digits<1>*, int, float*, size_t, void*);
template void token_pairs(const Matrix&, const Digits<2>*, int, float*, size_t, void*);

}  // namespace small_float
