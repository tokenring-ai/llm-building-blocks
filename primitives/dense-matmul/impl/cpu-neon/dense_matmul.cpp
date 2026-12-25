// See dense_matmul.h. Every sum starts again after 256 columns: adding thousands of products one by one to a total that is
// already large would round each of them to the total's size.
#include "dense_matmul.h"

#include <cstring>
#include <type_traits>

#include "arm_cpu.h"

namespace dense_matmul {
namespace {

constexpr int PANEL = 256;        // columns
constexpr int ROWS = 16;          // widened, or paired, at once
constexpr int MOST_TOKENS = 32;   // at once: their 256 columns stay in the L1 cache beside the rows'

constexpr int least(int a, int b) { return a < b ? a : b; }
constexpr int up(int a, int b) { return (a + b - 1) / b * b; }
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }
constexpr int bytes_of(Type t) { return t == F32 ? 4 : 2; }

// Four numbers as float32.
template <Type T>
INLINE float32x4_t load(const uint8_t* p) {
    if constexpr (T == F32) return vreinterpretq_f32_u8(vld1q_u8(p));
    else if constexpr (T == F16) return vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(p)));
    else return vreinterpretq_f32_u32(vshll_n_u16(vreinterpret_u16_u8(vld1_u8(p)), 16));
}

// The nearest bfloat16, halves to even, as float32. NaN stays.
INLINE float32x4_t nearest_bf16(float32x4_t v) {
    const uint32x4_t bits = vreinterpretq_u32_f32(v), last = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    const uint32x4_t r = vandq_u32(vaddq_u32(bits, vaddq_u32(last, vdupq_n_u32(0x7fff))), vdupq_n_u32(0xffff0000));
    return vbslq_f32(vceqq_f32(v, v), vreinterpretq_f32_u32(r), v);
}

// ---- Float32: R rows of W by T tokens, where they lie

template <Type TYPE, int R, int T>
void rows(const uint8_t* w, int k, const float* x, float* y, size_t ldy) {
    constexpr int B = bytes_of(TYPE), A = R * T <= 4 ? 4 : 2, STEP = 4 * A;  // sums each, so that enough products are in flight
    const size_t row = size_t(k) * B;
    float32x4_t total[T][R];
    UNROLL for (int t = 0; t < T; ++t)
        UNROLL for (int r = 0; r < R; ++r) total[t][r] = vdupq_n_f32(0);
    for (int first = 0; first < k; first += PANEL) {
        const int end = least(k, first + PANEL);
        float32x4_t sum[T][R][A];
        UNROLL for (int t = 0; t < T; ++t)
            UNROLL for (int r = 0; r < R; ++r)
                UNROLL for (int a = 0; a < A; ++a) sum[t][r][a] = vdupq_n_f32(0);
        const auto step = [&](const uint8_t* p, size_t apart, const float* q, size_t tokens_apart) __attribute__((always_inline)) {
            UNROLL for (int a = 0; a < A; ++a) {
                float32x4_t v[T];
                UNROLL for (int t = 0; t < T; ++t) v[t] = vld1q_f32(q + t * tokens_apart + 4 * a);
                UNROLL for (int r = 0; r < R; ++r) {
                    const float32x4_t c = load<TYPE>(p + r * apart + 4 * B * a);
                    UNROLL for (int t = 0; t < T; ++t) sum[t][r][a] = vfmaq_f32(sum[t][r][a], c, v[t]);
                }
            }
        };
        int j = first;
        for (; j + STEP <= end; j += STEP) step(w + size_t(j) * B, row, x + j, k);
        if (j < end) {  // the last columns, filled up with zeros
            uint8_t rest[R][16 * B] = {};
            float last[T][16] = {};
            for (int r = 0; r < R; ++r) std::memcpy(rest[r], w + r * row + size_t(j) * B, size_t(end - j) * B);
            for (int t = 0; t < T; ++t) std::memcpy(last[t], x + size_t(t) * k + j, size_t(end - j) * 4);
            step(rest[0], sizeof rest[0], last[0], 16);
        }
        UNROLL for (int t = 0; t < T; ++t)
            UNROLL for (int r = 0; r < R; ++r) {
                float32x4_t s = vaddq_f32(sum[t][r][0], sum[t][r][1]);
                if constexpr (A == 4) s = vaddq_f32(s, vaddq_f32(sum[t][r][2], sum[t][r][3]));
                total[t][r] = vaddq_f32(total[t][r], s);
            }
    }
    UNROLL for (int t = 0; t < T; ++t)
        UNROLL for (int r = 0; r < R; ++r) y[t * ldy + r] = vaddvq_f32(total[t][r]);
}

template <Type TYPE, int T>
void all_rows(const Matrix& w, const float* x, float* y, size_t ldy) {
    constexpr int R = T == 1 ? 4 : 2;
    const size_t row = size_t(w.k) * bytes_of(TYPE);
    int r = 0;
    for (; r + R <= w.n; r += R) rows<TYPE, R, T>(w.W + r * row, w.k, x, y + r, ldy);
    for (; r < w.n; ++r) rows<TYPE, 1, T>(w.W + r * row, w.k, x, y + r, ldy);
}

// ---- Float32: ROWS rows by PANEL columns are widened once and multiplied by all tokens

template <Type TYPE>
void widen(const uint8_t* w, int columns, float* to) {
    constexpr int B = bytes_of(TYPE);
    int j = 0;
    for (; j + 16 <= columns; j += 16)
        UNROLL for (int i = 0; i < 16; i += 4) vst1q_f32(to + j + i, load<TYPE>(w + size_t(j + i) * B));
    if (j == columns) return;
    uint8_t rest[16 * B] = {};
    std::memcpy(rest, w + size_t(j) * B, size_t(columns - j) * B);
    for (int i = 0; i < 16; i += 4) vst1q_f32(to + j + i, load<TYPE>(rest + i * B));
}

// Four rows by T tokens, both `columns` floats apart but the rows PANEL, added to `total` [T][ROWS].
template <int T>
void tile(const float (*w)[PANEL], const float* x, int columns, float* total) {
    float32x4_t sum[T][4];
    UNROLL for (int t = 0; t < T; ++t)
        UNROLL for (int r = 0; r < 4; ++r) sum[t][r] = vdupq_n_f32(0);
    for (int j = 0; j < columns; j += 4) {
        float32x4_t v[4];
        UNROLL for (int r = 0; r < 4; ++r) v[r] = vld1q_f32(w[r] + j);
        UNROLL for (int t = 0; t < T; ++t) {
            const float32x4_t a = vld1q_f32(x + size_t(t) * columns + j);
            UNROLL for (int r = 0; r < 4; ++r) sum[t][r] = vfmaq_f32(sum[t][r], v[r], a);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) {
        const float32x4_t s = vpaddq_f32(vpaddq_f32(sum[t][0], sum[t][1]), vpaddq_f32(sum[t][2], sum[t][3]));
        vst1q_f32(total + t * ROWS, vaddq_f32(vld1q_f32(total + t * ROWS), s));
    }
}

template <Type TYPE>
void panels(const Matrix& w, const float* x, int m, float* y, size_t ldy, char* scratch) {
    constexpr int B = bytes_of(TYPE);
    alignas(64) float panel[ROWS][PANEL];
    auto* total = reinterpret_cast<float*>(scratch);  // [m][ROWS]
    auto* parts = reinterpret_cast<float*>(scratch + aligned(size_t(m) * ROWS * 4));
    // The tokens' first 256 columns one after the other, then their next ones: rows of 4096 columns would share cache sets.
    float* to = parts;
    for (int j = 0; j < w.k; j += PANEL) {
        const int columns = least(PANEL, w.k - j), whole = up(columns, 16);
        for (int t = 0; t < m; ++t, to += whole)
            std::memcpy(to, x + size_t(t) * w.k + j, size_t(columns) * 4), std::memset(to + columns, 0, size_t(whole - columns) * 4);
    }
    for (int r0 = 0; r0 < w.n; r0 += ROWS) {
        const int count = least(ROWS, w.n - r0);
        std::memset(total, 0, size_t(m) * ROWS * 4);
        for (int j = 0; j < w.k; j += PANEL) {
            const int columns = least(PANEL, w.k - j), whole = up(columns, 16);
            const float* a = parts + size_t(j) * m;
            for (int r = 0; r < count; ++r) widen<TYPE>(w.W + (size_t(r0 + r) * w.k + j) * B, columns, panel[r]);
            for (int r = count; r % 4; ++r) std::memset(panel[r], 0, sizeof panel[r]);
            for (int t0 = 0; t0 < m; t0 += MOST_TOKENS)
                for (int r = 0; r < count; r += 4) {
                    int t = t0;
                    const int end = least(m, t0 + MOST_TOKENS);
                    for (; t + 4 <= end; t += 4) tile<4>(panel + r, a + size_t(t) * whole, whole, total + size_t(t) * ROWS + r);
                    if (t + 2 <= end) tile<2>(panel + r, a + size_t(t) * whole, whole, total + size_t(t) * ROWS + r), t += 2;
                    if (t < end) tile<1>(panel + r, a + size_t(t) * whole, whole, total + size_t(t) * ROWS + r);
                }
        }
        for (int t = 0; t < m; ++t) std::memcpy(y + t * ldy + r0, total + size_t(t) * ROWS, size_t(count) * 4);
    }
}

template <Type TYPE>
void in_float32(const Matrix& w, const float* x, int m, float* y, size_t ldy, char* scratch) {
    if (m == 1) all_rows<TYPE, 1>(w, x, y, ldy);
    else if (m == 2) all_rows<TYPE, 2>(w, x, y, ldy);
    else if (m == 3) all_rows<TYPE, 3>(w, x, y, ldy);
    else panels<TYPE>(w, x, m, y, ldy, scratch);
}

// ---- Bfloat16 products. An activation is the sum of D bfloat16, each the nearest to what the ones before leave, in D lines.

// `columns` values to D lines `apart` numbers from each other, filled up with zeros to a multiple of 16.
template <int D>
void split(const float* x, int columns, uint16_t* to, size_t apart) {
    for (int j = 0; j < columns; j += 16) {
        float rest[16] = {};
        const float* from = x + j;
        if (columns - j < 16) std::memcpy(rest, from, size_t(columns - j) * 4), from = rest;
        UNROLL for (int i = 0; i < 16; i += 4) {
            float32x4_t v = vld1q_f32(from + i);
            UNROLL for (int d = 0; d < D; ++d) {
                const float32x4_t h = nearest_bf16(v);
                vst1_u16(to + d * apart + j + i, vshrn_n_u32(vreinterpretq_u32_f32(h), 16));
                v = vsubq_f32(v, h);
            }
        }
    }
}

MATRIX INLINE bfloat16x8_t eight(const void* p) { return vreinterpretq_bf16_u8(vld1q_u8(static_cast<const uint8_t*>(p))); }

// bfdot and bfmmla round their sums to odd, which errs twice as much as to nearest, so after this many columns their sums are
// added to others by an ordinary addition.
constexpr int DOT_PART = 128, MATRIX_PART = 64;

// R rows where they lie by L lines of activations, `apart` numbers from each other, to y [L][R].
template <int R, int L>
MATRIX void rows_bf16(const uint8_t* w, int k, const uint16_t* x, size_t apart, float (*y)[R]) {
    constexpr int A = R * L <= 8 ? 2 : 1;  // sums each
    const size_t row = size_t(k) * 2;
    float32x4_t total[L][R];
    UNROLL for (int l = 0; l < L; ++l)
        UNROLL for (int r = 0; r < R; ++r) total[l][r] = vdupq_n_f32(0);
    for (int first = 0; first < k; first += DOT_PART) {
        const int end = least(k, first + DOT_PART);
        float32x4_t sum[L][R][A];
        UNROLL for (int l = 0; l < L; ++l)
            UNROLL for (int r = 0; r < R; ++r)
                UNROLL for (int h = 0; h < A; ++h) sum[l][r][h] = vdupq_n_f32(0);
        for (int j = first; j < end; j += 16) {
            uint8_t rest[R][32];
            const uint8_t* p = w + size_t(j) * 2;
            size_t rows_apart = row;
            if (end - j < 16) {
                std::memset(rest, 0, sizeof rest);
                for (int r = 0; r < R; ++r) std::memcpy(rest[r], p + r * row, size_t(end - j) * 2);
                p = rest[0], rows_apart = 32;
            }
            UNROLL for (int h = 0; h < 2; ++h) {
                bfloat16x8_t a[L];
                UNROLL for (int l = 0; l < L; ++l) a[l] = eight(x + l * apart + j + 8 * h);
                UNROLL for (int r = 0; r < R; ++r) {
                    const bfloat16x8_t c = eight(p + r * rows_apart + 16 * h);
                    UNROLL for (int l = 0; l < L; ++l) sum[l][r][h % A] = vbfdotq_f32(sum[l][r][h % A], c, a[l]);
                }
            }
        }
        UNROLL for (int l = 0; l < L; ++l)
            UNROLL for (int r = 0; r < R; ++r)
                total[l][r] = vaddq_f32(total[l][r], A == 2 ? vaddq_f32(sum[l][r][0], sum[l][r][A - 1]) : sum[l][r][0]);
    }
    UNROLL for (int l = 0; l < L; ++l)
        UNROLL for (int r = 0; r < R; ++r) y[l][r] = vaddvq_f32(total[l][r]);
}

// T tokens of D lines each.
template <int T, int D>
void all_rows_bf16(const Matrix& w, const float* x, float* y, size_t ldy, char* scratch) {
    auto* lines = reinterpret_cast<uint16_t*>(scratch);
    const size_t row = size_t(w.k) * 2, apart = up(w.k, 16);
    for (int t = 0; t < T; ++t) split<D>(x + size_t(t) * w.k, w.k, lines + t * D * apart, apart);
    const auto some = [&](auto rows, int r) {
        constexpr int R = decltype(rows)::value;
        float part[T * D][R];
        rows_bf16<R, T * D>(w.W + r * row, w.k, lines, apart, part);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < R; ++i) {
                float v = 0;
                for (int d = D - 1; d >= 0; --d) v += part[t * D + d][i];
                y[t * ldy + r + i] = v;
            }
    };
    int r = 0;
    for (; r + 4 <= w.n; r += 4) some(std::integral_constant<int, 4>(), r);
    for (; r < w.n; ++r) some(std::integral_constant<int, 1>(), r);
}

// Two lines of `columns` numbers to four of the one beside the same four of the other.
void pair(const uint8_t* a, const uint8_t* b, int columns, uint16_t* to) {
    const auto put = [&](const uint8_t* p, const uint8_t* q) {
        const uint64x2_t u = vreinterpretq_u64_u8(vld1q_u8(p)), v = vreinterpretq_u64_u8(vld1q_u8(q));
        vst1q_u16(to, vreinterpretq_u16_u64(vzip1q_u64(u, v))), vst1q_u16(to + 8, vreinterpretq_u16_u64(vzip2q_u64(u, v)));
        to += 16;
    };
    int j = 0;
    for (; j + 8 <= columns; j += 8) put(a + 2 * j, b + 2 * j);
    for (; j < up(columns, 16); j += 8) {
        uint8_t rest[2][16] = {};
        if (j < columns) std::memcpy(rest[0], a + 2 * j, size_t(columns - j) * 2), std::memcpy(rest[1], b + 2 * j, size_t(columns - j) * 2);
        put(rest[0], rest[1]);
    }
}

// Four pairs of rows by P pairs of lines. A sum has row 0 and line 0, 0 and 1, 1 and 0, 1 and 1.
template <int P>
MATRIX void tile_bf16(const uint16_t (*w)[2 * PANEL], const uint16_t* x, int columns, float32x4_t (*total)[ROWS / 2]) {
    float32x4_t all[P][4];
    UNROLL for (int l = 0; l < P; ++l)
        UNROLL for (int r = 0; r < 4; ++r) all[l][r] = vdupq_n_f32(0);
    for (int first = 0; first < 2 * columns; first += 2 * MATRIX_PART) {
        float32x4_t sum[P][4];
        UNROLL for (int l = 0; l < P; ++l)
            UNROLL for (int r = 0; r < 4; ++r) sum[l][r] = vdupq_n_f32(0);
        for (int j = first; j < least(2 * columns, first + 2 * MATRIX_PART); j += 8) {
            bfloat16x8_t a[P];
            UNROLL for (int l = 0; l < P; ++l) a[l] = eight(x + size_t(l) * 2 * columns + j);
            UNROLL for (int r = 0; r < 4; ++r) {
                const bfloat16x8_t c = eight(w[r] + j);
                UNROLL for (int l = 0; l < P; ++l) sum[l][r] = vbfmmlaq_f32(sum[l][r], c, a[l]);
            }
        }
        UNROLL for (int l = 0; l < P; ++l)
            UNROLL for (int r = 0; r < 4; ++r) all[l][r] = vaddq_f32(all[l][r], sum[l][r]);
    }
    UNROLL for (int l = 0; l < P; ++l)
        UNROLL for (int r = 0; r < 4; ++r) total[l][r] = vaddq_f32(total[l][r], all[l][r]);
}

template <int D>
void in_bf16(const Matrix& w, const float* x, int m, float* y, size_t ldy, char* scratch) {
    // A few tokens: bfdot reads the rows where they lie, bfmmla needs them in pairs.
    if (m == 1) return all_rows_bf16<1, D>(w, x, y, ldy, scratch);
    if (m == 2) return all_rows_bf16<2, D>(w, x, y, ldy, scratch);
    if constexpr (D == 1) {
        if (m == 3) return all_rows_bf16<3, D>(w, x, y, ldy, scratch);
        if (m == 4) return all_rows_bf16<4, D>(w, x, y, ldy, scratch);
    }
    constexpr int LINES = 48, P = 3;  // lines at once
    const int pairs = (m * D + 1) / 2;
    alignas(64) uint16_t panel[ROWS / 2][2 * PANEL];
    auto* total = reinterpret_cast<float32x4_t(*)[ROWS / 2]>(scratch);  // [pairs]
    auto* parts = reinterpret_cast<uint16_t*>(scratch + aligned(size_t(pairs) * sizeof total[0]));
    uint16_t* to = parts;
    for (int j = 0; j < w.k; j += PANEL) {
        const int columns = least(PANEL, w.k - j), whole = up(columns, 16);
        uint16_t lines[2 * D][PANEL];
        for (int t = 0; t < m; t += 2) {  // two tokens are D pairs of lines; one alone may leave half a pair
            split<D>(x + size_t(t) * w.k + j, columns, lines[0], PANEL);
            if (t + 1 < m) split<D>(x + size_t(t + 1) * w.k + j, columns, lines[D], PANEL);
            else std::memset(lines[D], 0, D * sizeof lines[0]);
            const int count = t + 1 < m ? D : (D + 1) / 2;
            for (int l = 0; l < count; ++l, to += 2 * whole)
                pair(reinterpret_cast<const uint8_t*>(lines[2 * l]), reinterpret_cast<const uint8_t*>(lines[2 * l + 1]), whole, to);
        }
    }
    for (int r0 = 0; r0 < w.n; r0 += ROWS) {
        const int count = least(ROWS, w.n - r0);
        std::memset(total, 0, size_t(pairs) * sizeof total[0]);
        for (int j = 0; j < w.k; j += PANEL) {
            const int columns = least(PANEL, w.k - j), whole = up(columns, 16);
            const uint16_t* a = parts + size_t(j) * 2 * pairs;
            const auto at = [&](int r) { return w.W + (size_t(r0 + least(r, count - 1)) * w.k + j) * 2; };
            for (int r = 0; r < up(count, 8); r += 2) pair(at(r), at(r + 1), columns, panel[r / 2]);
            for (int first = 0; first < pairs; first += LINES / 2)
                for (int r = 0; r < up(count, 8) / 2; r += 4) {
                    const int end = least(pairs, first + LINES / 2);
                    int l = first;
                    const auto sums = [&](int i) { return reinterpret_cast<float32x4_t(*)[ROWS / 2]>(&total[i][r]); };
                    for (; l + P <= end; l += P) tile_bf16<P>(panel + r, a + size_t(l) * 2 * whole, whole, sums(l));
                    for (; l < end; ++l) tile_bf16<1>(panel + r, a + size_t(l) * 2 * whole, whole, sums(l));
                }
        }
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < count; ++r) {
                float v = 0;
                for (int d = D - 1; d >= 0; --d) v += reinterpret_cast<const float*>(&total[(t * D + d) / 2][r / 2])[r % 2 * 2 + (t * D + d) % 2];
                y[t * ldy + r0 + r] = v;
            }
    }
}

// With each activation the sum of D bfloat16, which is exact in float32: all are multiples of x's last bit.
template <int D>
void rounded(const Matrix& w, const float* x, int m, float* y, size_t ldy, char* scratch) {
    auto* r = reinterpret_cast<float*>(scratch);
    const size_t count = size_t(m) * w.k;
    for (size_t j = 0; j < count; j += 4) {
        float some[4] = {};
        std::memcpy(some, x + j, (count - j < 4 ? count - j : 4) * 4);
        const float32x4_t v = vld1q_f32(some);
        float32x4_t h = nearest_bf16(v);
        if constexpr (D == 2) h = vaddq_f32(h, nearest_bf16(vsubq_f32(v, h)));
        vst1q_f32(r + j, h);
    }
    in_float32<BF16>(w, r, m, y, ldy, scratch + aligned((count + 3) * 4));
}

}  // namespace

bool bf16_available() { return arm_cpu::bf16(); }

size_t scratch_bytes(int k, int m) {
    const size_t whole = up(k, 16), floats = aligned(size_t(m) * ROWS * 4) + size_t(m) * whole * 4 + aligned((size_t(m) * k + 3) * 4);
    const size_t pairs = (size_t(m) * 3 + 1) / 2, lines = aligned(pairs * ROWS * 8) + pairs * 2 * whole * 2;
    return aligned(floats > lines ? floats : lines);
}

void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool bf16) {
    auto* s = static_cast<char*>(scratch);
    if (w.type == F32) in_float32<F32>(w, x, m, y, ldy, s);
    else if (w.type == F16) in_float32<F16>(w, x, m, y, ldy, s);
    else if (bf16) in_bf16<3>(w, x, m, y, ldy, s);
    else in_float32<BF16>(w, x, m, y, ldy, s);
}
void mul_bf16(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool bf16) {
    (bf16 ? in_bf16<1> : rounded<1>)(w, x, m, y, ldy, static_cast<char*>(scratch));
}
void mul_bf16x2(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool bf16) {
    (bf16 ? in_bf16<2> : rounded<2>)(w, x, m, y, ldy, static_cast<char*>(scratch));
}

}  // namespace dense_matmul
