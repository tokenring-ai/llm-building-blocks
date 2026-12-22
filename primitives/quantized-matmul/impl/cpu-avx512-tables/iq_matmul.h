// A matrix in one of GGUF's IQ formats times float32 activations on one thread, AVX-512.
// Formulas and block layouts: ../../SPEC.md.
//
// W is read as it lies in the GGUF file, at any alignment: nothing is repacked or kept between
// calls. No allocation, no global state but constant tables; the caller brings the scratch memory.
// For several threads, give each its own rows: W + first * row_bytes(type, k), y + first, and its own
// scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace iq_matmul_avx512 {

enum Type { IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23 };  // ggml's numbers

bool available();  // this CPU has AVX-512F, BW, DQ, VL, VBMI and VNNI, and GFNI

constexpr size_t block_bytes(Type t) {
    return t == IQ2_XXS ? 66 : t == IQ2_XS ? 74 : t == IQ2_S ? 82 : t == IQ3_XXS ? 98 : t == IQ3_S ? 110 : 136;
}
// k: a multiple of 256.
constexpr size_t row_bytes(Type t, int k) { return size_t(k) / 256 * block_bytes(t); }

// Bytes of `scratch` for either operation, 64-byte aligned.
size_t scratch_bytes(int k, int m);

// y[t][r] = sum over j of W[r][j] x[t][j], for m rows of x [m][k] and n rows of W. `ldy`: floats
// from one token's outputs to the next, at least n.
//
// Many tokens multiply in float32. A few (below PANEL_MIN in the source) take each 32 activations as
// integers of 24 bits (28 for IQ4_XS) times a power of two, relative to the largest of the 32, and add up
// their products without rounding. An activation is off by at most 2^-24 (2^-28) of that largest one. No
// code of these formats is zero, so the largest one takes part in every output, unless the scale of all
// 32 columns is zero. The errors count more where it meets a small code and its neighbours large ones: at
// most 5 times for IQ2, 16 for IQ3 and 127 for IQ4_XS, which has the 4 bits more for that.
// Range for a few tokens: activations below 1e-31 lose precision, and above 1e33 the result may not be
// finite. NaN or infinity in x makes the outputs of its token NaN, or infinite with many tokens.
void mul(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch);

// The same with x first rounded to 8-bit integers, as llama.cpp does on a CPU: faster, and less
// accurate. x must be finite.
void mul_q8(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch);

}  // namespace iq_matmul_avx512
