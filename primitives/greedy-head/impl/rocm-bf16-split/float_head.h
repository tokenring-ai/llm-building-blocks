// The row of a BF16 matrix with the largest product, on ROCm. Formulas: ../../SPEC.md, `argmax_f32`. All pointers are device memory.
//
// The matrix is rearranged in place, once: the byte with a weight's sign, exponent and first 2 bits of the mantissa goes apart from the
// byte with the rest. The first bytes give every row an upper bound; the others are read only for the rows that can still win.
//
// For up to 16 tokens it took 60 to 90% of the time of a full product on a Radeon 8060S (248,320 x 2,048).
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
#include <hip/hip_runtime.h>

extern "C" {
const char* float_head_error();  // of the last failed call on this thread

// What is kept beside the matrix: `rest` [n] and `base` [float_head_tiles(n)].
int float_head_tiles(int n);

// BF16 [n][k] to the layout above, in place. If a tile's exponents are more than 37 apart, or a weight is subnormal or not finite,
// it returns an error and has not changed W. `staging`: `staging_bytes`, at least float_head_tile_bytes(k), 4-byte aligned, needed
// until the kernels have run. More makes it faster.
size_t float_head_tile_bytes(int k);
int float_head_pack(void* W, int n, int k, float* rest, uint8_t* base, void* staging, size_t staging_bytes, hipStream_t stream);

// Rows ids [count] of the packed matrix as float32 [count][k], for a model that also takes its embeddings from it.
int float_head_rows(const void* W, const uint8_t* base, int n, int k, const int32_t* ids, int count, float* to, hipStream_t stream);

// x [m][k], row [m]. Up to 16 tokens share a pass over the matrix. scratch: float_head_scratch_bytes(n, k, m), 16-byte aligned; calls that
// may overlap need one each.
size_t float_head_scratch_bytes(int n, int k, int m);
int float_head_argmax(const void* W, const float* rest, const uint8_t* base, int n, int k, const float* x, int m, int32_t* row, void* scratch, hipStream_t stream);
}
