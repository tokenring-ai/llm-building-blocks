// The row of a Q8_0 matrix with the largest product, AVX-512 VNNI. Formulas: ../../SPEC.md.
//
// The matrix is rearranged in place, once: the high 4 bits of its codes go apart from the low 4 bits. The high ones give every row an
// upper bound; the low ones are read only for the rows that can still win. It takes no memory besides the matrix's own.
//
// Layout: tiles of 64 rows (the last may have fewer), each as many bytes as the same rows had before. With nb = k / 32 blocks a row:
//     high  [rows][nb][18]   a block: its float16 scale, then 32 half bytes: column j in the low half of byte j, j + 16 in the high half
//     low   [rows][nb][16]   the low half bytes, in the same order
// A half byte is of u = code + 128, so code = 16 * high + low - 128.
//
// It pays for one token at a time whose winner stands out. For two or more, or where bounds rule out little, all products of
// quantized-matmul/cpu-amx or cpu-avx512 are faster (see the recorded times).
//
// No allocation and no global state; the caller brings the scratch memory. `argmax` runs on one thread. For several, use what it is
// made of: each thread takes its rows for `bounds`, one finds the row with the largest estimate and takes its product as the bar,
// and each thread takes its rows for `refine`.
#pragma once
#include <cstddef>
#include <cstdint>

namespace split_head {

bool available();  // AVX-512 F, BW, VL and VNNI, and F16C

struct Matrix {
    const uint8_t* W;  // packed, [n][k / 32 * 34]
    int n, k;          // k is a multiple of 32
};

// GGUF's Q8_0 [n][k / 32 * 34] to the layout above, in place. scratch: pack_scratch_bytes(k).
size_t pack_scratch_bytes(int k);
void pack(uint8_t* W, int n, int k, void* scratch);
// Row r as it was before, for a model that also takes its embeddings from this matrix.
void unpack_row(const Matrix& w, int r, uint8_t* to);

// xq [m][k], codes of -127 to 127; xd [m][k / 32], the bits of finite float16 scales. row [m]. The tokens share the pass over the high
// halves. scratch: scratch_bytes(n, k, m), 64-byte aligned.
size_t scratch_bytes(int n, int k, int m);
void argmax(const Matrix& w, const int8_t* xq, const uint16_t* xd, int m, int32_t* row, void* scratch);

// ---- The parts of argmax ----

struct Token {        // each [k / 32] but the first
    const int8_t* q;  // the caller's codes
    float *d, *scale, *offset, *spread;
    int32_t* sum;
};
struct Best {
    float value;
    int row;
};
// Fills t, whose arrays start at `memory`: token_bytes(k).
size_t token_bytes(int k);
void prepare(const int8_t* xq, const uint16_t* xd, int k, void* memory, Token& t);
// An upper bound of the product for the rows from .. to - 1, to bound[0 ..]; returns the row with the largest estimate. Reads the high halves.
Best bounds(const Matrix& w, int from, int to, const Token& t, float* bound);
float product(const Matrix& w, int r, const Token& t);
// The best of `best`, whose value is a row's product, and of the rows from .. to - 1 whose bound is not below it.
Best refine(const Matrix& w, int from, int to, const Token& t, const float* bound, Best best);

}  // namespace split_head
