// A matrix of grouped integers (AWQ, GPTQ, compressed-tensors, MLX) times float32 activations on CUDA. What each function
// computes exactly, and the checkpoints' layouts: ../../SPEC.md.
//
// The products read strips, not a checkpoint's bytes: `pack` in strips.h writes them, on the CPU; copy them to the card as
// they are. `packed` and all other pointers here are device memory; `packed`, x and `scratch` are aligned to 16 bytes. Each
// call queues kernels on `stream` and returns 0, or nonzero with the reason in integer_matmul_error(). Nothing is
// allocated. Two calls that may overlap need two scratch buffers. y is [m][n] without gaps. x must be finite.
#pragma once
#include <cuda_runtime.h>

#include "strips.h"

namespace integer_matmul {

enum Operation { MUL, MUL_Q8X1_OFFSET, MUL_Q8X2, MUL_F16, MUL_A8 };
enum Rounding { DYNAMIC, DYNAMIC_ASYMMETRIC, STATIC, STATIC_ASYMMETRIC };  // of mul_a8's activations

const char* integer_matmul_error();  // of the last failed call on this thread

// Bytes of `scratch` for m <= 65528 tokens on the current device, at least 1; 0 and an error for a call that would be refused.
size_t scratch_bytes(Operation op, const Layout& l, int m);

// The product, in float32 for up to 15 tokens (8 bits: 8) and on the bfloat16 tensor cores for more.
int mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// The activations as 8-bit digits, one or two for each, with a scale for every 32. Meant for a few tokens: neither uses the
// tensor cores.
int mul_q8x1_offset(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
int mul_q8x2(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// Weights and activations as float16, on the tensor cores. Meant for 6 tokens and more.
int mul_f16(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// The activations rounded to 8 bits as compressed-tensors does; CT_INT8 with group = k <= 65536 and no zero points.
int mul_a8(const Layout& l, const uint8_t* packed, Rounding act, const float* x, int m, float x_scale, int x_zero, float* y,
           void* scratch, cudaStream_t stream);

}  // namespace integer_matmul
