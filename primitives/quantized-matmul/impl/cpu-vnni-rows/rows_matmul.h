// A matrix in one of GGUF's quantised formats times float32 activations, on one thread of an x86-64 CPU.
// Formulas and block layouts: ../../SPEC.md.
//
// mul and mul_q8 read W as it lies in the GGUF file, at any alignment. mul_q8x1, for the two IQ1 formats,
// reads a copy with the bytes of 16 rows side by side, as large as the original.
// No allocation, no global state but constant tables; the caller brings the scratch memory. For several
// threads, give each its own rows (W + first * row_bytes(type, k), y + first; for the packed copy, whole
// strips of 16 rows) and its own scratch. x must be finite.
#pragma once
#include <cstddef>
#include <cstdint>

namespace gguf_rows {

enum Type { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q2_K = 10, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S = 19, IQ4_NL = 20, IQ1_M = 29 };

bool available();  // this CPU has AVX-512F, BW, DQ, VL and VNNI

constexpr int block_columns(Type t) { return t <= Q5_1 || t == IQ4_NL ? 32 : 256; }
constexpr size_t block_bytes(Type t) {
    return t == Q4_0 || t == IQ4_NL ? 18 : t == Q4_1 ? 20 : t == Q5_0 ? 22 : t == Q5_1 ? 24 : t == Q2_K ? 84 : t == Q3_K ? 110
         : t == Q4_K ? 144 : t == Q5_K ? 176 : t == Q6_K ? 210 : t == IQ1_S ? 50 : 56;
}
// k: a multiple of block_columns.
constexpr size_t row_bytes(Type t, int k) { return size_t(k / block_columns(t)) * block_bytes(t); }

// Bytes of `scratch` for any of the operations, 64-byte aligned.
size_t scratch_bytes(int k, int m);

// y[t][r] = sum over j of W[r][j] x[t][j], for m rows of x [m][k] and n rows of W. `ldy`: floats from one
// token's outputs to the next, at least n.
void mul(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch);

// The same with x first rounded to 8-bit integers, as llama.cpp does on a CPU.
void mul_q8(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch);

// IQ1_S and IQ1_M with x first rounded to 8-bit integers by 32 columns.
size_t packed_bytes(Type type, int n, int k);
void pack(Type type, const uint8_t* W, int n, int k, uint8_t* packed);
bool amx_available();  // AMX-INT8 is there, and the operating system has granted it to this process
void mul_q8x1(Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx);

}  // namespace gguf_rows
