// A bfloat16 matrix times activations as one, two or three bfloat16, on the tensor cores of NVIDIA Thor (sm_110a).
// Formulas and byte layouts: ../../SPEC.md, `type` 30.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the
// reason in bf16_tcgen05_error(). Nothing is allocated.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

typedef struct {
    int n, k;       // rows (outputs) and columns (inputs)
    const void* W;  // [n][k] as in the checkpoint where k is a multiple of 8, else what bf16_tcgen05_pack wrote; on a 16-byte boundary
} bf16_matrix;

extern "C" {
const char* bf16_tcgen05_error();  // of the last failed call on this thread

// Whether the current device and this binary have the instructions.
bool bf16_tcgen05_available();

// Only where k is no multiple of 8 (else the bytes are 0), once for each matrix, at load: a copy whose rows end on
// a 16-byte boundary, as the copy engine wants them.
size_t bf16_tcgen05_packed_bytes(int n, int k);
int bf16_tcgen05_pack(int n, int k, const void* W, void* packed, cudaStream_t stream);

// Bytes of `scratch` for m rows of activations; `parts`: 3 for mul, 1 for mul_bf16, 2 for mul_bf16x2.
size_t bf16_tcgen05_scratch_bytes(int n, int k, int m, int parts);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's outputs to the
// next, at least n. x and `scratch` on a 16-byte boundary; two calls that may overlap need two scratch buffers.
int bf16_tcgen05_mul(const bf16_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);

// The same with each activation first rounded to one bfloat16, or to the sum of two.
int bf16_tcgen05_mul_bf16(const bf16_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);
int bf16_tcgen05_mul_bf16x2(const bf16_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);
}
