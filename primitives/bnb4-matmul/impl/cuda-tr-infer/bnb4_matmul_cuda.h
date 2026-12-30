// A matrix in bitsandbytes' 4-bit types (NF4, FP4) times float32 activations on CUDA. What each function computes exactly, and the
// checkpoint's layout: ../../SPEC.md.
//
// The products read strips, not a checkpoint's bytes: `pack` in strips.h writes them, on the CPU; copy them to the card as they are.
// `packed` and all other pointers here are device memory; `packed`, x and `scratch` are aligned to 16 bytes. Each call queues
// kernels on `stream` and returns 0, or nonzero with the reason in bnb4_matmul_error(). Nothing is allocated. Two calls that may
// overlap need two scratch buffers. x is [m][k], y [m][n], without gaps. x must be finite.
#pragma once
#include <cuda_runtime.h>

#include "strips.h"

namespace bnb4_matmul {

enum Operation { MUL, MUL_F16 };

const char* bnb4_matmul_error();  // of the last failed call on this thread

// Bytes of `scratch` for m <= 65528 tokens on the current device, at least 1; 0 and an error for a call that would be refused.
size_t scratch_bytes(Operation op, const Layout& l, int m);

// The product to float32's precision: in float32 for a few tokens, on the bfloat16 tensor cores for more.
int mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// Weights and activations rounded to float16, on the tensor cores. Meant for 6 tokens and more.
int mul_f16(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

}  // namespace bnb4_matmul
