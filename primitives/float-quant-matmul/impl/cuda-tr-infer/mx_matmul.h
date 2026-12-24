// A matrix of MXFP4 or MXFP8 numbers times float32 activations on CUDA. What each function computes exactly, and the checkpoints'
// layouts: ../../SPEC.md.
//
// The products read strips, not a checkpoint's bytes: `pack` in mx_strips.h writes them, on the CPU; copy them to the card as they
// are. `packed` and all other pointers here are device memory; `packed`, x and `scratch` are aligned to 16 bytes. Each call queues
// kernels on `stream` and returns 0, or nonzero with the reason in mx_matmul_error(). Nothing is allocated. Two calls that may
// overlap need two scratch buffers. y is [m][n] without gaps. x must be finite.
//
// The tensor cores' block-scaled products are only in the architecture's "a" variant: compile with
// -gencode arch=compute_120a,code=sm_120a (nvcc 13.5's -arch=sm_120a also compiles for compute_120, which fails).
#pragma once
#include <cuda_runtime.h>

#include "mx_strips.h"

namespace mx_matmul {

enum Operation { MUL, MUL_MXFP8 };

const char* mx_matmul_error();  // of the last failed call on this thread

// Bytes of `scratch` for m <= 65528 tokens on the current device, at least 1; 0 and an error for a call that would be refused.
size_t scratch_bytes(Operation op, const Layout& l, int m);

// The product, in float32 for a few tokens and on the bfloat16 tensor cores for more.
int mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// The activations rounded to MXFP8; the tensor cores multiply both formats as they are.
int mul_mxfp8(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

}  // namespace mx_matmul
