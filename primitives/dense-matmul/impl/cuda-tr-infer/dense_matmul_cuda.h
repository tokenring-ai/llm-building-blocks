// A float32, float16 or bfloat16 matrix times float32 activations on CUDA. Formulas and byte layouts: ../../SPEC.md.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with
// the reason in dense_matmul_cuda_error(). Nothing is allocated.
//
// W is read as it lies in the checkpoint, not repacked. W, x and `scratch` must start on a 16-byte
// boundary; rows may have any length. Two calls that may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { DM_F32 = 0, DM_F16 = 1, DM_BF16 = 30 };  // ggml's numbers

typedef struct {
    int type, n, k;  // rows (outputs) and columns (inputs)
    const void* W;   // [n][k]
} dm_matrix;

extern "C" {
const char* dense_matmul_cuda_error();  // of the last failed call on this thread

// Bytes of `scratch` for m rows of activations and either operation, on the current device.
size_t dense_matmul_cuda_scratch_bytes(const dm_matrix* w, int m);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's
// outputs to the next, at least n.
int dense_matmul_cuda_mul(const dm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);

// The same with each activation first rounded to bfloat16. For DM_BF16 only.
int dense_matmul_cuda_mul_bf16(const dm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch,
                               cudaStream_t stream);
}
