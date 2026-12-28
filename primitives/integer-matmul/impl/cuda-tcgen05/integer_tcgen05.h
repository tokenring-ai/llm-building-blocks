// A matrix of grouped integers (AWQ, GPTQ, compressed-tensors, MLX) times activations, both as float16, on the tensor cores of
// NVIDIA Thor (sm_110a). What it computes exactly (`mul_f16`) and the checkpoints' layouts: ../../SPEC.md.
//
// It reads strips, not a checkpoint's bytes: `pack` in strips.h writes them, on the CPU; copy them to the card as they are.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the reason in
// integer_tcgen05_error(). Nothing is allocated.
#pragma once
#include <cuda_runtime.h>

#include "strips.h"

namespace integer_matmul {

const char* integer_tcgen05_error();  // of the last failed call on this thread

// Whether the current device and this binary have the instructions.
bool integer_tcgen05_available();

// Bytes of `scratch` for m rows of activations on the current device; 0 and an error for arguments that the call would refuse.
size_t integer_tcgen05_scratch_bytes(const Layout& l, int m);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's outputs to the next, at least
// n. `packed` on a 64-byte boundary, x and `scratch` on one of 16; two calls that may overlap need two scratch buffers. Every
// weight must be below 65504 in magnitude, and the largest activation of a token must lie between 1e-30 and 3e38 or be zero.
int integer_tcgen05_mul_f16(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);

}  // namespace integer_matmul
