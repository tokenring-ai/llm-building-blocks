// A matrix in one of GGUF's quantised formats times float32 activations, on one thread of an Arm CPU with NEON's
// 8-bit dot products (dotprod). Formulas and block layouts: ../../SPEC.md.
//
// mul and mul_q8 read W as it lies in the GGUF file, at any alignment. mul_q8x1 and mul_q8x2 read a copy in strips of 16
// rows, about as large as the original, which `pack` writes. No allocation, no global state but constant tables; the
// caller brings the scratch memory. For several threads, give each its own rows (W + first * row_bytes(type, k), y + first;
// of the strips, whole ones) and its own scratch.
//
// `i8mm`: use the 8-bit matrix products (smmla) too, which are faster from two tokens; only where i8mm_available().
// The results are the same, but for the order of a few float32 sums. (Apple's M5 multiplies as much with sdot, so mul_q8x1
// and mul_q8x2 are a tenth faster there without it.)
#pragma once
#include <cstddef>
#include <cstdint>

namespace gguf_neon {

enum Type { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS = 16, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M = 29 };  // ggml's numbers

bool available();  // this CPU has dotprod
bool i8mm_available();

constexpr int block_columns(Type t) { return t <= Q8_0 || t == IQ4_NL ? 32 : 256; }
constexpr size_t block_bytes(Type t) {
    return t == Q4_0 || t == IQ4_NL ? 18 : t == Q4_1 ? 20 : t == Q5_0 ? 22 : t == Q5_1 ? 24 : t == Q8_0 ? 34 : t == Q2_K ? 84 : t == Q3_K ? 110
         : t == Q4_K ? 144 : t == Q5_K ? 176 : t == Q6_K ? 210 : t == IQ2_XXS ? 66 : t == IQ2_XS ? 74 : t == IQ3_XXS ? 98 : t == IQ1_S ? 50
         : t == IQ3_S ? 110 : t == IQ2_S ? 82 : t == IQ4_XS ? 136 : 56;
}
// k: a multiple of block_columns.
constexpr size_t row_bytes(Type t, int k) { return size_t(k / block_columns(t)) * block_bytes(t); }

// Bytes of `scratch` for any of the operations, 64-byte aligned.
size_t scratch_bytes(int k, int m);

// y[t][r] = sum over j of W[r][j] x[t][j], for m rows of x [m][k] and n rows of W. `ldy`: floats from one token's
// outputs to the next, at least n.
//
// The activations are held as three 8-bit digits, relative to the largest of each 32: about 24 bits, so one is off by at most
// 2^-24 of that largest one. IQ4_NL, IQ4_XS and Q8_0, whose codes differ most, take four digits and are off by 2^-31. Up to
// four values of the 32 that are more than 32 times as large as the rest (Q8_0: 2048 times) are multiplied apart, in float32, for
// the others would lose too much where the weights of these are zero. (Not in the IQ formats: none has a zero there but for all
// 32.) With more than four such values the digits stay relative to the largest. x must be finite, and a group's largest value
// zero or between 1e-29 and 1e36.
void mul(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);

// The same with x first rounded to 8-bit integers, as llama.cpp does on a CPU. x must be finite.
void mul_q8(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);

// With x rounded to one or two 8-bit digits by 32 columns, from strips. Not for IQ1, IQ2 and IQ3.
bool has_strips(Type type);
size_t packed_bytes(Type type, int n, int k);  // 64-byte aligned
void pack(Type type, const uint8_t* W, int n, int k, uint8_t* packed);
size_t strips_scratch_bytes(int k, int m);
void mul_q8x1(Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);
void mul_q8x2(Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool i8mm);

}  // namespace gguf_neon
