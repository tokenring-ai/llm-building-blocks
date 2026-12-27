// The row of a BF16 matrix with the largest product, or all rows whose product is within a gap of it, on CUDA. Formulas: ../../SPEC.md,
// `argmax_f32` and `within_f32`. All pointers are device memory.
//
// The matrix is rearranged in place, once: the byte with a weight's sign, exponent and first 2 bits of the mantissa goes apart from the
// byte with the rest. The first bytes give every row an upper bound; the others are read only for the rows that can still win.
//
// For up to 8 tokens it took 55 to 80% of the time of a full product on an RTX PRO 6000 (248,320 x 2,048); for
// 16 it pays only if the winners stand out.
//
// Layout: tiles of 64 rows (the last may have fewer), each as many bytes as the same rows had before:
//     high [rows][k]   sign 1 bit, exponent code 5 bits, the mantissa's upper 2 bits
//     low  [rows][k]   escape 3 bits, the mantissa's lower 5 bits
// The exponent is base + code - 1, `base` being the tile's. Code 0 is a weight 2^1 to 2^7 below the others: its exponent is
// base - escape; or, with escape 0, it is a zero. So a tile holds exponents up to 37 apart. Nothing is rounded.
//
// A call queues kernels on `stream` and returns: 0, or nonzero with the reason in float_head_error(). Only float_head_pack waits, and
// nothing is allocated. Limits: k a multiple of 128; W and x 16-byte aligned.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* float_head_error();  // of the last failed call on this thread

// What is kept beside the matrix: `rest` [n] and `base` [float_head_tiles(n)].
int float_head_tiles(int n);

// BF16 [n][k] to the layout above, in place. If a tile's exponents are more than 37 apart, or a weight is subnormal or not finite,
// it returns an error and has not changed W. `staging`: `staging_bytes`, at least float_head_tile_bytes(k), 4-byte aligned, needed
// until the kernels have run. More makes it faster.
size_t float_head_tile_bytes(int k);
int float_head_pack(void* W, int n, int k, float* rest, uint8_t* base, void* staging, size_t staging_bytes, cudaStream_t stream);

// Rows ids [count] of the packed matrix as float32 [count][k], for a model that also takes its embeddings from it.
int float_head_rows(const void* W, const uint8_t* base, int n, int k, const int32_t* ids, int count, float* to, cudaStream_t stream);

// x [m][k], row [m]. Up to 16 tokens share a pass over the matrix. scratch: float_head_scratch_bytes(n, m), 16-byte aligned; calls that
// may overlap need one each.
size_t float_head_scratch_bytes(int n, int m);
int float_head_argmax(const void* W, const float* rest, const uint8_t* base, int n, int k, const float* x, int m, int32_t* row, void* scratch, cudaStream_t stream);

// Token t's rows whose products are at least the largest minus gap[t], in ascending order: how many in count [m], their numbers in
// row [m][most] and their products in logit [m][most]. If there are more than `most`, count is still their number, and what row and
// logit hold for that token means nothing. gap [m] is finite and not negative.
// It pays if the winners stand out. A row that any token of a pass keeps is read once more for all of them, so tokens without a clear winner
// cost up to 2.8 times a plain product with all rows.
size_t float_head_within_scratch_bytes(int n, int m);
int float_head_within(const void* W, const float* rest, const uint8_t* base, int n, int k, const float* x, int m, const float* gap, int most, int32_t* count,
                      int32_t* row, float* logit, void* scratch, cudaStream_t stream);
}
