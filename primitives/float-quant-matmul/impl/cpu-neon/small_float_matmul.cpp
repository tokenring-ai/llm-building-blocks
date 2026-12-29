// See small_float_matmul.h. Three ways through the matrix:
//
// - 4-bit weights with a few tokens, or with activations of 8 bits and less: as integers (small_float_digits.h);
// - FP8 and MXFP8 with a few tokens: a row at a time, the codes decoded into registers;
// - more tokens: 16 rows by 256 columns decoded once into float32, then multiplied by all tokens.
//
// Rounding the activations to small floats and multiplying them as float32 numbers loses nothing: a code times its scale is one.
#include "small_float_matmul.h"

#include <cstring>
#include <limits>

#include "small_float_digits.h"

namespace small_float {
namespace {

constexpr int ROWS = 16;    // decoded at once
constexpr int FEW = 3;      // tokens up to which rows are not decoded into memory
constexpr int TOGETHER = 4;  // rows, and tokens, in a product

constexpr int least(int a, int b) { return a < b ? a : b; }
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }
constexpr float NOT_A_NUMBER = std::numeric_limits<float>::quiet_NaN();

INLINE float e8m0(uint8_t byte) {
    const uint32_t bits = byte == 255 ? 0x7fc00000 : byte ? uint32_t(byte) << 23 : 0x00400000;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}
INLINE float e4m3(uint8_t c) {  // of a scale: no sign
    return c == 127 ? NOT_A_NUMBER : vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(uint16_t(c << 7)))), 0) * 256;
}

// Columns that share a scale, and the scale of a row's columns j ...
INLINE int group(const Matrix& w) { return w.format == NVFP4 ? 16 : w.format >= MXFP4 ? 32 : 128; }
INLINE float scale_of(const Matrix& w, int r, int j) {
    switch (w.format) {
        case NVFP4: return e4m3(w.scale8[(size_t(r) * w.k + j) / 16] & 127) / w.global_scale;
        case FP8_TENSOR: return w.scale[0];
        case FP8_ROW: return w.scale[r];
        case FP8_BLOCK: return w.scale[size_t(r / 128) * ((w.k + 127) / 128) + j / 128];
        default: return e8m0(w.scale8[(size_t(r) * w.k + j) / 32]);
    }
}

// 16 E4M3 numbers divided by 256. A byte moved into a float16's bits is that, subnormal ones included; NaN becomes 480 / 256.
struct Sixteen {
    float32x4_t v[4];
};
INLINE Sixteen e4m3(int8x16_t bytes) {
    const int16x8_t keep = vdupq_n_s16(int16_t(0xbf80));
    const float16x8_t a = vreinterpretq_f16_s16(vandq_s16(vshll_n_s8(vget_low_s8(bytes), 7), keep));
    const float16x8_t b = vreinterpretq_f16_s16(vandq_s16(vshll_high_n_s8(bytes, 7), keep));
    return {{vcvt_f32_f16(vget_low_f16(a)), vcvt_high_f32_f16(a), vcvt_f32_f16(vget_low_f16(b)), vcvt_high_f32_f16(b)}};
}
INLINE uint8x16_t unsigned_bytes(int8x16_t v) { return vreinterpretq_u8_s8(vorrq_s8(v, vdupq_n_s8(-128))); }  // 255 is NaN

// ---- FP8 and MXFP8, a row by T tokens

template <int T>
void fp8_row(const Matrix& w, int r, const float* x, float* y, size_t ldy) {
    const int k = w.k, columns = group(w);
    const auto* q = reinterpret_cast<const int8_t*>(w.W) + size_t(r) * k;
    uint8x16_t top = vdupq_n_u8(0);
    float32x4_t total[T];
    UNROLL for (int t = 0; t < T; ++t) total[t] = vdupq_n_f32(0);
    for (int j0 = 0; j0 < k; j0 += columns) {
        const int end = least(k, j0 + columns);
        float32x4_t sum[T][4];
        UNROLL for (int t = 0; t < T; ++t)
            UNROLL for (int i = 0; i < 4; ++i) sum[t][i] = vdupq_n_f32(0);
        int j = j0;
        for (; j + 16 <= end; j += 16) {
            const int8x16_t codes = vld1q_s8(q + j);
            top = vmaxq_u8(top, unsigned_bytes(codes));
            const Sixteen v = e4m3(codes);
            UNROLL for (int t = 0; t < T; ++t)
                UNROLL for (int i = 0; i < 4; ++i) sum[t][i] = vfmaq_f32(sum[t][i], v.v[i], vld1q_f32(x + size_t(t) * k + j + 4 * i));
        }
        if (j < end) {
            int8_t rest[16] = {};
            std::memcpy(rest, q + j, end - j);
            top = vmaxq_u8(top, unsigned_bytes(vld1q_s8(rest)));
            const Sixteen v = e4m3(vld1q_s8(rest));
            for (int t = 0; t < T; ++t) {
                float last[16] = {};
                std::memcpy(last, x + size_t(t) * k + j, size_t(end - j) * 4);
                for (int i = 0; i < 4; ++i) sum[t][i] = vfmaq_f32(sum[t][i], v.v[i], vld1q_f32(last + 4 * i));
            }
        }
        const float scale = 256 * scale_of(w, r, j0);
        UNROLL for (int t = 0; t < T; ++t) total[t] = vfmaq_n_f32(total[t], vaddq_f32(vaddq_f32(sum[t][0], sum[t][1]), vaddq_f32(sum[t][2], sum[t][3])), scale);
    }
    const bool nan = vmaxvq_u8(top) == 255;
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = nan ? NOT_A_NUMBER : vaddvq_f32(total[t]);
}

// ---- Rows decoded into float32

// Columns j .. j + cols of row r, filled up with zeros to a multiple of 16. A row that has a NaN is made of them.
void decode(const Matrix& w, int r, int j, int cols, float* to) {
    const int columns = group(w);
    if (w.format == NVFP4 || w.format == MXFP4) {
        // The upper halves of the float32 numbers, by bytes.
        const uint8x16_t high = {0, 0x3f, 0x3f, 0x3f, 0x40, 0x40, 0x40, 0x40, 0x80, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc0};
        const uint8x16_t low = {0, 0, 0x80, 0xc0, 0, 0x40, 0x80, 0xc0, 0, 0, 0x80, 0xc0, 0, 0x40, 0x80, 0xc0};
        const uint8_t* q = w.W + (size_t(r) * w.k + j) / 2;
        float32x4_t scale = vdupq_n_f32(0);
        for (int c = 0; c < cols; c += 16) {
            if (c % columns == 0) scale = vdupq_n_f32(scale_of(w, r, j + c));
            const uint8x8_t codes = vld1_u8(q + c / 2), even = vand_u8(codes, vdup_n_u8(15)), odd = vshr_n_u8(codes, 4);
            const uint8x16_t index = vcombine_u8(vzip1_u8(even, odd), vzip2_u8(even, odd));
            const uint8x16_t h = vqtbl1q_u8(high, index), l = vqtbl1q_u8(low, index);
            const uint16x8_t a = vreinterpretq_u16_u8(vzip1q_u8(l, h)), b = vreinterpretq_u16_u8(vzip2q_u8(l, h));
            const uint32x4_t v[4] = {vshll_n_u16(vget_low_u16(a), 16), vshll_high_n_u16(a, 16), vshll_n_u16(vget_low_u16(b), 16), vshll_high_n_u16(b, 16)};
            UNROLL for (int i = 0; i < 4; ++i) vst1q_f32(to + c + 4 * i, vmulq_f32(vreinterpretq_f32_u32(v[i]), scale));
        }
        return;
    }
    const uint8_t* q = w.W + size_t(r) * w.k + j;
    float32x4_t scale = vdupq_n_f32(0);
    uint8x16_t top = vdupq_n_u8(0);
    for (int c = 0; c < cols; c += 16) {
        if (c % columns == 0) scale = vdupq_n_f32(256 * scale_of(w, r, j + c));
        int8_t rest[16] = {};
        const int8_t* from = reinterpret_cast<const int8_t*>(q + c);
        if (cols - c < 16) std::memcpy(rest, from, cols - c), from = rest;
        const int8x16_t codes = vld1q_s8(from);
        top = vmaxq_u8(top, unsigned_bytes(codes));
        const Sixteen v = e4m3(codes);
        UNROLL for (int i = 0; i < 4; ++i) vst1q_f32(to + c + 4 * i, vmulq_f32(v.v[i], scale));
    }
    if (vmaxvq_u8(top) == 255)
        for (int c = 0; c < cols; ++c) to[c] = NOT_A_NUMBER;
}

struct Panel {
    alignas(64) float w[ROWS][PANEL];
};

// Four rows by T tokens [cols], added to `total` [T][ROWS]. The panel's own sums start at zero: adding its 256 products one by
// one to a total that is already large would round each of them to the total's size.
template <int T>
void tile(const float (*w)[PANEL], const float* x, int cols, float* total) {
    float32x4_t sum[T][TOGETHER];
    UNROLL for (int t = 0; t < T; ++t)
        UNROLL for (int r = 0; r < TOGETHER; ++r) sum[t][r] = vdupq_n_f32(0);
    for (int j = 0; j < cols; j += 4) {
        float32x4_t v[TOGETHER];
        UNROLL for (int r = 0; r < TOGETHER; ++r) v[r] = vld1q_f32(w[r] + j);
        UNROLL for (int t = 0; t < T; ++t) {
            const float32x4_t a = vld1q_f32(x + t * cols + j);
            UNROLL for (int r = 0; r < TOGETHER; ++r) sum[t][r] = vfmaq_f32(sum[t][r], v[r], a);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) {
        const float32x4_t s = vpaddq_f32(vpaddq_f32(sum[t][0], sum[t][1]), vpaddq_f32(sum[t][2], sum[t][3]));
        vst1q_f32(total + t * ROWS, vaddq_f32(vld1q_f32(total + t * ROWS), s));
    }
}

void panels(const Matrix& w, const float* x, int m, float* y, size_t ldy, char* scratch) {
    Panel& panel = *reinterpret_cast<Panel*>(scratch);
    auto* total = reinterpret_cast<float*>(scratch + sizeof(Panel));  // [m][ROWS]
    float* parts = total + size_t(m) * ROWS;
    // The tokens' first 256 columns one after the other, then their next ones: rows of 4096 columns would share cache sets.
    float* to = parts;
    for (int j = 0; j < w.k; j += PANEL) {
        const int cols = least(PANEL, w.k - j), whole = (cols + 15) & ~15;
        for (int t = 0; t < m; ++t, to += whole) std::memcpy(to, x + size_t(t) * w.k + j, size_t(cols) * 4), std::memset(to + cols, 0, size_t(whole - cols) * 4);
    }
    for (int r0 = 0; r0 < w.n; r0 += ROWS) {
        const int rows = least(ROWS, w.n - r0);
        std::memset(total, 0, size_t(m) * ROWS * 4);
        for (int j = 0; j < w.k; j += PANEL) {
            const int cols = least(PANEL, w.k - j), whole = (cols + 15) & ~15;
            const float* a = parts + size_t(j) * m;
            for (int r = 0; r < rows; ++r) decode(w, r0 + r, j, cols, panel.w[r]);
            for (int r = rows; r % TOGETHER; ++r) std::memset(panel.w[r], 0, sizeof panel.w[r]);
            for (int t0 = 0; t0 < m; t0 += MOST_TOKENS)
                for (int r = 0; r < rows; r += TOGETHER) {
                    int t = t0;
                    const int end = least(m, t0 + MOST_TOKENS);
                    for (; t + 4 <= end; t += 4) tile<4>(panel.w + r, a + size_t(t) * whole, whole, total + size_t(t) * ROWS + r);
                    if (t + 2 <= end) tile<2>(panel.w + r, a + size_t(t) * whole, whole, total + size_t(t) * ROWS + r), t += 2;
                    if (t < end) tile<1>(panel.w + r, a + size_t(t) * whole, whole, total + size_t(t) * ROWS + r);
                }
        }
        for (int t = 0; t < m; ++t) std::memcpy(y + t * ldy + r0, total + size_t(t) * ROWS, size_t(rows) * 4);
    }
}

void divide(const Matrix& w, int m, float* y, size_t ldy) {
    if (w.format != NVFP4) return;
    for (int t = 0; t < m; ++t)
        for (int r = 0; r < w.n; ++r) y[t * ldy + r] /= w.global_scale;
}

// ---- Rounding the activations

void round_fp8(const float* x, int count, float scale, float* out) {
    const float32x4_t s = vdupq_n_f32(scale > 0 ? scale : 1);
    const float most = scale > 0 ? 448.f : 0.f;
    int j = 0;
    for (; j + 4 <= count; j += 4) vst1q_f32(out + j, vmulq_n_f32(nearest<3, -6>(clip(vdivq_f32(vld1q_f32(x + j), s), most)), scale));
    for (; j < count; ++j) out[j] = vgetq_lane_f32((nearest<3, -6>(clip(vdivq_f32(vdupq_n_f32(x[j]), s), most))), 0) * scale;
}
float peak_of(const float* x, int count) {
    float32x4_t most = vdupq_n_f32(0);
    int j = 0;
    for (; j + 4 <= count; j += 4) most = vmaxq_f32(most, vabsq_f32(vld1q_f32(x + j)));
    for (; j < count; ++j) most = vmaxq_f32(most, vabsq_f32(vdupq_n_f32(x[j])));
    return vmaxvq_f32(most);
}
void round_mxfp8(const float* x, int k, float* out) {
    for (int j = 0; j < k; j += 32) {
        const float peak = peak_of(x + j, 32);
        uint32_t bits;
        std::memcpy(&bits, &peak, 4);
        // peak <= 448 * 2^e, and 448 = 1.75 * 2^8
        const int e = int(bits >> 23) - 127 - 8 + ((bits & 0x7fffff) > 0x600000);
        const bool some = peak > 0 && e >= -126;
        const uint32_t up = uint32_t(127 + e) << 23, down = uint32_t(127 - e) << 23;
        float scale = 0, inverse = 0;
        if (some) std::memcpy(&scale, &up, 4), std::memcpy(&inverse, &down, 4);
        for (int i = 0; i < 32; i += 4) vst1q_f32(out + j + i, vmulq_n_f32(nearest<3, -6>(vmulq_n_f32(vld1q_f32(x + j + i), inverse)), scale));
    }
}

template <int D>
void by_digits(const Matrix& w, float x_scale, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    const size_t parts = (size_t(w.k) + PANEL - 1) / PANEL;
    auto* a = static_cast<Digits<D>*>(scratch);
    for (int t0 = 0; t0 < m; t0 += MOST_TOKENS) {
        const int count = least(MOST_TOKENS, m - t0);
        for (int t = 0; t < count; ++t) {
            const float* from = x + size_t(t0 + t) * w.k;
            if constexpr (D == 1)
                if (w.format == NVFP4) {
                    nvfp4_digits(from, w.k, x_scale, a + t * parts);
                    continue;
                }
            integer_digits<D>(from, w.k, a + t * parts);
        }
        if (i8mm && count > 1) token_pairs<D>(w, a, count, y + t0 * ldy, ldy, a + count * parts);
        else
            for (int t = 0; t < count; ++t) one_token<D>(w, a + t * parts, y + (t0 + t) * ldy);
    }
    divide(w, m, y, ldy);
}

size_t rounded_at(int k, int m) {  // where the scratch has room for the rounded activations
    const size_t floats = sizeof(Panel) + size_t(m) * ROWS * 4 + size_t(m) * ((size_t(k) + 15) & ~size_t(15)) * 4;
    const size_t digits = digits_bytes(k, m), three = digits_bytes(k, 0) + (size_t(k) + 1) * sizeof(Large);
    return aligned(floats > digits && floats > three ? floats : digits > three ? digits : three);
}

}  // namespace

bool available() { return arm_cpu::dotprod(); }
bool i8mm_available() { return arm_cpu::dotprod() && arm_cpu::i8mm(); }

size_t scratch_bytes(int k, int m) { return rounded_at(k, m) + aligned(size_t(m) * k * 4); }

void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) {
    if (m > FEW) return panels(w, x, m, y, ldy, static_cast<char*>(scratch));
    if (w.format == NVFP4 || w.format == MXFP4) {
        auto* a = static_cast<Digits<3>*>(scratch);
        auto* large = reinterpret_cast<Large*>(static_cast<char*>(scratch) + digits_bytes(w.k, 0));
        for (int t = 0; t < m; ++t) {
            const float* from = x + size_t(t) * w.k;
            if (three_digits(w, from, a, large)) one_token<3>(w, a, y + t * ldy, large), divide(w, 1, y + t * ldy, ldy);
            else panels(w, from, 1, y + t * ldy, ldy, static_cast<char*>(scratch));
        }
        return;
    }
    const auto row = m == 1 ? fp8_row<1> : m == 2 ? fp8_row<2> : fp8_row<3>;
    static_assert(FEW == 3, "a version for each number of tokens");
    for (int r = 0; r < w.n; ++r) row(w, r, x, y + r, ldy);
}

void mul_quant(const Matrix& w, float x_scale, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) {
    if (w.format == NVFP4) return by_digits<1>(w, x_scale, x, m, y, ldy, scratch, i8mm);
    auto* rounded = reinterpret_cast<float*>(static_cast<char*>(scratch) + rounded_at(w.k, m));
    const int columns = w.format == FP8_BLOCK ? 128 : w.k;
    for (int t = 0; t < m; ++t)
        for (int j = 0; j < w.k; j += columns) {
            const float* from = x + size_t(t) * w.k + j;
            const int count = least(columns, w.k - j);
            round_fp8(from, count, w.format == FP8_TENSOR ? x_scale : peak_of(from, count) / 448.f, rounded + size_t(t) * w.k + j);
        }
    mul(w, rounded, m, y, ldy, scratch);
}

void mul_mxfp8(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch) {
    auto* rounded = reinterpret_cast<float*>(static_cast<char*>(scratch) + rounded_at(w.k, m));
    for (int t = 0; t < m; ++t) round_mxfp8(x + size_t(t) * w.k, w.k, rounded + size_t(t) * w.k);
    mul(w, rounded, m, y, ldy, scratch);
}

void mul_q8x1(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) { by_digits<1>(w, 0, x, m, y, ldy, scratch, i8mm); }
void mul_q8x2_own(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm) { by_digits<2>(w, 0, x, m, y, ldy, scratch, i8mm); }

}  // namespace small_float
