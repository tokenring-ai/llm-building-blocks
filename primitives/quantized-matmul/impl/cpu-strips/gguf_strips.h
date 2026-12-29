// A matrix in one of GGUF's quantised formats times float32 activations, on one thread of an x86-64 CPU with AVX-512 VNNI
// and, for batches, AMX-INT8. Formulas and block layouts: ../../SPEC.md.
//
// The products do not read the file's bytes but strips, which `pack` writes once, at load: 16 rows with their codes side by
// side, as large as the original. So a register holds four columns of 16 rows, one token's sums need no adding across a
// register, and many tokens share codes that are unpacked once. No allocation, no global state but constants; the caller
// brings the memory. For several threads, give each whole strips (packed + s * strip_bytes(type, k), y + 16 s) and its own
// scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace gguf_strips {

enum Type { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL = 20, IQ4_XS = 23 };  // ggml's numbers

bool available();      // AVX-512F, BW, DQ, VL and VNNI
bool amx_available();  // AMX-INT8 is there, and the operating system has granted it to this process

constexpr bool supported(int t) { return t == Q4_0 || t == Q4_1 || (t >= Q5_0 && t <= Q8_0) || (t >= Q2_K && t <= Q6_K) || t == IQ4_NL || t == IQ4_XS; }
constexpr int block_columns(Type t) { return t <= Q8_0 || t == IQ4_NL ? 32 : 256; }
constexpr size_t block_bytes(Type t) {
    return t == Q4_0 || t == IQ4_NL ? 18 : t == Q4_1 ? 20 : t == Q5_0 ? 22 : t == Q5_1 ? 24 : t == Q8_0 ? 34 : t == Q2_K ? 84 : t == Q3_K ? 110
         : t == Q4_K ? 144 : t == Q5_K ? 176 : t == Q6_K ? 210 : 136;
}
// k: a multiple of block_columns.
constexpr size_t row_bytes(Type t, int k) { return size_t(k / block_columns(t)) * block_bytes(t); }

// From n rows of the file, at any alignment, to strips, aligned to 64 bytes. The last strip is filled up with rows of zeros.
size_t strip_bytes(Type type, int k);
inline size_t packed_bytes(Type type, int n, int k) { return size_t(n + 15) / 16 * strip_bytes(type, k); }
void pack(Type type, const uint8_t* W, int n, int k, uint8_t* packed);

// The four operations of SPEC.md, which differ in how x is rounded. In all of them it becomes signed 8-bit digits by 32
// columns, whose products with the codes are summed exactly.
//   MUL: four digits, so that an activation is off by at most 2^-29 of the largest of its 32, and not at all if it has more
//        than a 32nd of that one's size. The largest: zero or between 1e-29 and 1e36. Beside one that is more than 128 times
//        as large as most of the 32, the others would lose too much where its weight is zero: it is multiplied apart, in float32.
//   Q8: one digit, as llama.cpp rounds on a CPU. Q8X1, Q8X2: one digit or two by 32 columns.
enum Rounding { MUL, Q8, Q8X1, Q8X2 };

size_t scratch_bytes(int k, int m);  // for any type and rounding; aligned to 64 bytes

// y[t][r] for m rows of x [m][k], which must be finite. `ldy`: floats from one token's outputs to the next, at least n.
// `amx`: use the tiles for batches, only where amx_available(); the results are the same bits without.
void multiply(Rounding rounding, Type type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx);

}  // namespace gguf_strips
