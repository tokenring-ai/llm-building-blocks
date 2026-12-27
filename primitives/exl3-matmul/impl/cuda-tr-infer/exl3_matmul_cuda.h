// The EXL3 matrix product on CUDA. Formulas, layouts and operations: ../../SPEC.md. All pointers are device memory.
// Each call queues kernels on `stream` and returns: 0, or nonzero with the reason in exl3_matmul_cuda_error().
// Nothing is allocated.
//
// `rate2` is twice the bits a weight: 2, 3, 4, 5, 6, 7, 8, 10, 12, 14 or 16. n and k are multiples of 128. A matrix
// has n k rate2 / 32 uint16. trellis, tiles, r and scratch start on a 16-byte boundary. suh [k] and svh [n] are the
// file's float16 bits. Two calls that may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* exl3_matmul_cuda_error();  // of the last failed call on this thread

// The tiles as the products read them, [n / 16][k / 16][8 rate2], from the file's [k / 16][n / 16][8 rate2].
int exl3_matmul_cuda_rows_first(const uint16_t* trellis, int n, int k, int rate2, uint16_t* tiles, cudaStream_t stream);

// The rotated weights [k][n] as float16 bits, from the file's order.
int exl3_matmul_cuda_decode(const uint16_t* trellis, int n, int k, int rate2, uint16_t* r, cudaStream_t stream);

// Bytes of `scratch` for m tokens. `f16`: for mul_f16.
// For the current device: its number of multiprocessors counts. Call it with the same device as the product.
size_t exl3_matmul_cuda_scratch_bytes(int n, int k, int m, bool f16);

// y [m][n] = x [m][k] times the matrix, in float32. `tiles` is what rows_first wrote.
int exl3_matmul_cuda_mul(const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2,
                         const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// The same with the rotated activations rounded to float16, on the tensor cores (compute capability 8.0 and later):
// much faster for a batch, and less accurate. The rotated activations must stay below 65,520.
int exl3_matmul_cuda_mul_f16(const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2,
                             const float* x, int m, float* y, void* scratch, cudaStream_t stream);
}
