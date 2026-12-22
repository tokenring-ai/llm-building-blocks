// A GGUF block-quantized matrix times float32 activations on one thread, AVX-512.
// Formulas and block layouts: ../../SPEC.md.
//
// W is read as it lies in the GGUF file, at any alignment: nothing is repacked or kept between
// calls. No allocation, no global state; the caller brings the scratch memory. For several threads,
// give each its own rows: W + first * row_bytes(type, k), y + first, and its own scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace quantized_matmul_avx512 {

enum Type { Q8_0 = 8, Q4_K = 12 };  // ggml's numbers

bool available();     // this CPU runs mul: AVX-512F, BW, DQ and VL
bool available_q8();  // and mul_q8: VNNI as well

// k: a multiple of 32 for Q8_0, of 256 for Q4_K.
inline size_t row_bytes(Type type, int k) { return type == Q8_0 ? size_t(k) / 32 * 34 : size_t(k) / 256 * 144; }

// Bytes of `scratch` for either operation, 64-byte aligned.
size_t scratch_bytes(int k, int m);

// y[t][r] = sum over j of W[r][j] x[t][j], for m rows of x [m][k] and n rows of W. `ldy`: floats
// from one token's outputs to the next, at least n. Float32 arithmetic throughout.
void mul(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch);

// The same with x first rounded to 8-bit integers, as llama.cpp does on a CPU: faster for batches,
// and less accurate. x must be finite.
void mul_q8(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch);

}  // namespace quantized_matmul_avx512
