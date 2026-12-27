// The row of a Q8_0 matrix with the largest product, on CUDA. Formulas: ../../SPEC.md. All pointers are device memory.
//
// The matrix is rearranged in place, once: the high 4 bits of its codes go apart from the low 4 bits. The high ones give every row an
// upper bound; the low ones are read only for the rows that can still win. It takes no memory besides the matrix's own.
//
// Layout: tiles of 64 rows (the last may have fewer), each as many bytes as the same rows had before. With nb = k / 32 blocks a row:
//     scale [rows][nb]       float16
//     high  [rows][nb][16]   the high half bytes: column j in the low half of byte j, j + 16 in the high half
//     low   [rows][nb][16]   the low half bytes, in the same order
// A half byte is of u = code + 128, so code = 16 * high + low - 128.
//
// It pays for one token at a time whose winner stands out. cuda-strata shares a pass between tokens, for a 4-bit copy of the matrix.
//
// A call queues kernels on `stream` and returns: 0, or nonzero with the reason in split_head_error(). Nothing is allocated.
// Limits: k a multiple of 256, which keeps the half bytes of the last tile aligned; W 16-byte aligned.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* split_head_error();  // of the last failed call on this thread

// GGUF's Q8_0 [n][k / 32 * 34] to the layout above, in place. `staging` is needed only until the kernels have run: `staging_bytes` of
// it, at least split_head_tile_bytes(k). More makes it faster.
size_t split_head_tile_bytes(int k);
int split_head_pack(void* W, int n, int k, void* staging, size_t staging_bytes, cudaStream_t stream);

// Rows ids [count] of the packed matrix as float32 [count][k], for a model that also takes its embeddings from it.
int split_head_rows(const void* W, int n, int k, const int32_t* ids, int count, float* to, cudaStream_t stream);

// xq [m][k], codes of -127 to 127, 4-byte aligned; xd [m][k / 32], the bits of finite float16 scales. row [m]. The tokens go one after the
// other, five kernels each. scratch: split_head_scratch_bytes(n, k), 16-byte aligned; calls that may overlap need one each.
size_t split_head_scratch_bytes(int n, int k);
int split_head_argmax(const void* W, int n, int k, const int8_t* xq, const uint16_t* xd, int m, int32_t* row, void* scratch, cudaStream_t stream);
}
