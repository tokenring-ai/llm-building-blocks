// Products of 4-bit floats with activations held as 8-bit integers: twice an E2M1 number is an integer up to 12.
#pragma once
#include "arm_cpu.h"
#include "small_float_matmul.h"

namespace small_float {

constexpr int PANEL = 256;       // columns
constexpr int MOST_TOKENS = 32;  // at once: their 256 columns stay in the L1 cache beside the rows

// v at the nearest number with MANTISSA bits and the smallest normal exponent LOWEST, halves to even: adding
// 2^(exponent + 23 - MANTISSA) leaves no room for the others.
template <int MANTISSA, int LOWEST>
INLINE float32x4_t nearest(float32x4_t v) {
    const float32x4_t a = vabsq_f32(v);
    const uint32x4_t exponent = vmaxq_u32(vandq_u32(vreinterpretq_u32_f32(a), vdupq_n_u32(0x7f800000)), vdupq_n_u32((127 + LOWEST) << 23));
    const float32x4_t big = vreinterpretq_f32_u32(vaddq_u32(exponent, vdupq_n_u32((23 - MANTISSA) << 23)));
    return vbslq_f32(vdupq_n_u32(0x80000000), v, vsubq_f32(vaddq_f32(a, big), big));
}
INLINE float32x4_t clip(float32x4_t v, float most) { return vmaxq_f32(vminq_f32(v, vdupq_n_f32(most)), vdupq_n_f32(-most)); }
// The scale of 16 activations rounded to NVFP4, the largest of which is `peak`.
INLINE float nvfp4_scale(float peak, float global) { return vgetq_lane_f32((nearest<3, -6>(clip(vdupq_n_f32(peak / 6.f * global), 448.f))), 0) / global; }

// 256 columns of a token as D digits. Those of 32 columns lie in the order of the weights' nibbles: the 16 even ones, then the odd ones.
template <int D>
struct Digits {
    int8_t q[D][PANEL];
    float scale[D][16];  // of each group: 16 of 16 columns for NVFP4, 8 of 32 for MXFP4. For twice the weights
};

// Of scratch, for m tokens: their digits (one or two each, or three of one token), and room for token_pairs.
size_t digits_bytes(int k, int m);

// An activation that is not in the digits, for it would take those of the others of its group.
struct Large {
    int column;
    float value;
};
// `x` as 3 digits, and `large` [k + 1]. False if a value is too small or too large for that.
bool three_digits(const Matrix& w, const float* x, Digits<3>* to, Large* large);
// Rounded to NVFP4; the digit is twice the E2M1 number.
void nvfp4_digits(const float* x, int k, float global, Digits<1>* to);
// Rounded to D 8-bit integers by 256 columns.
template <int D>
void integer_digits(const float* x, int k, Digits<D>* to);

// y[r] = row r . x, not divided by the global scale; x [ceil(k / 256)]. `large`: for 3 digits, from three_digits.
template <int D>
void one_token(const Matrix& w, const Digits<D>* x, float* y, const Large* large = nullptr);

// The same for up to MOST_TOKENS tokens x [m][ceil(k / 256)], with smmla.
template <int D>
void token_pairs(const Matrix& w, const Digits<D>* x, int m, float* y, size_t ldy, void* scratch);

}  // namespace small_float
