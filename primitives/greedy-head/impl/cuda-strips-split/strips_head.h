// The row of a Q6_K matrix with the largest product, on CUDA. Formulas: ../../SPEC.md. All pointers are device memory.
//
// The matrix is re-laid in place, once: strips of 16 rows, with the high 3 bits of each code apart from the low 3. The high ones give
// every row an estimate and an upper bound; the low ones are read only for the rows that can still win.
//
// Layout: tiles of 64 rows, that is 4 strips (the last tile may have fewer), each as many bytes as the same rows had before. A step is
// 32 columns; a tile of s strips and steps = k / 32 has
//     high   [s][steps][3][16]   uint32: bits 5 and 4 of columns 0 to 15, those of 16 to 31, bit 3 of all 32
//     low    [s * 16][steps][3]  uint32: bits 1 and 0 of columns 0 to 15, those of 16 to 31, bit 2 of all 32
//     scale  [s][k / 16][16]     int8, of 16 columns
//     large  [s][k / 256][16]    float16, of 256 columns
// where [16] are the strip's rows. Column c of 16 is in byte c % 4: at bit 2 * (c / 4) of a word of pairs, and at bit c / 4 (columns 0
// to 15) or 4 + c / 4 (16 to 31) of a word of single bits.
//
// It pays for one token at a time whose winner stands out. The tokens of a call go one after the other.
//
// A call queues kernels on `stream` and returns: 0, or nonzero with the reason in strips_head_error(). Nothing is allocated.
// Limits: k a multiple of 256; W 16-byte aligned.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* strips_head_error();  // of the last failed call on this thread

// The size of W: that of n rounded up to a multiple of 16 rows.
size_t strips_head_bytes(int n, int k);

// GGUF's Q6_K [n][k / 256 * 210], at the beginning of W, to the layout above, in place. norm [n]: what the bound needs besides, 4 bytes
// a row. `staging` is needed only until the kernels have run: `staging_bytes` of it, at least strips_head_tile_bytes(k). More is faster.
size_t strips_head_tile_bytes(int k);
int strips_head_pack(void* W, int n, int k, float* norm, void* staging, size_t staging_bytes, cudaStream_t stream);

// Rows ids [count] of the packed matrix as float32 [count][k], for a model that also takes its embeddings from it.
int strips_head_rows(const void* W, int n, int k, const int32_t* ids, int count, float* to, cudaStream_t stream);

// xq [m][k], codes of -127 to 127, 16-byte aligned; xd [m][k / 32], the bits of finite float16 scales. row [m]. The tokens go one after
// the other, five kernels each. scratch: strips_head_scratch_bytes(n, k), 16-byte aligned; calls that may overlap need one each.
size_t strips_head_scratch_bytes(int n, int k);
int strips_head_argmax(const void* W, const float* norm, int n, int k, const int8_t* xq, const uint16_t* xd, int m, int32_t* row, void* scratch,
                       cudaStream_t stream);
}
