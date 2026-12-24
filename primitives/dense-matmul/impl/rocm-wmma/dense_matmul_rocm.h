// A float32, float16 or bfloat16 matrix times float32 activations on AMD GPUs with matrix instructions (WMMA, RDNA3).
// Formulas and byte layouts: ../../SPEC.md. All pointers are device memory. Each call queues kernels on `stream` and returns:
// 0, or nonzero with the reason in dense_matmul_rocm_error(). Nothing is allocated.
//
// W is read as it lies in the checkpoint, not repacked. W must start on a boundary of its numbers, x and `scratch` on one of 16
// bytes; rows may have any length. Two calls that may overlap need two scratch buffers.
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

enum { DMR_F32 = 0, DMR_F16 = 1, DMR_BF16 = 30 };  // ggml's numbers

typedef struct {
    int type, n, k;  // rows (outputs) and columns (inputs)
    const void* W;   // [n][k]
} dmr_matrix;

extern "C" {
const char* dense_matmul_rocm_error();  // of the last failed call on this thread

// Bytes of `scratch` for m rows of activations, enough for each of the operations.
size_t dense_matmul_rocm_scratch_bytes(const dmr_matrix* w, int m);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's outputs to the next, at least n.
int dense_matmul_rocm_mul(const dmr_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream);

// The same with each activation first rounded to one bfloat16, or to the sum of two. For DMR_BF16 only.
int dense_matmul_rocm_mul_bf16(const dmr_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream);
int dense_matmul_rocm_mul_bf16x2(const dmr_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, hipStream_t stream);
}
