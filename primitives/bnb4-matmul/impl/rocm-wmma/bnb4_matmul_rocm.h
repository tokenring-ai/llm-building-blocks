// A matrix in bitsandbytes' 4-bit types (NF4, FP4) times float32 activations on AMD GPUs with matrix instructions (WMMA, RDNA3).
// What each function computes exactly, and the checkpoint's layout: ../../SPEC.md.
//
// The products read strips, not a checkpoint's bytes: `pack` in strips.h writes them, on the CPU; copy them to the GPU as they
// are. `packed` and all other pointers here are device memory; `packed`, x and `scratch` are aligned to 16 bytes. Each call queues
// kernels on `stream` and returns 0, or nonzero with the reason in bnb4_matmul_rocm_error(). Nothing is allocated. Two calls that
// may overlap need two scratch buffers. y is [m][n] without gaps. x must be finite.
#pragma once
#include <hip/hip_runtime.h>

#include "strips.h"

namespace bnb4_matmul {

enum Operation { MUL, MUL_F16 };

const char* bnb4_matmul_rocm_error();  // of the last failed call on this thread

// Bytes of `scratch` for m tokens, at least 1; 0 and an error for a layout that strips.h does not know.
size_t scratch_bytes(Operation op, const Layout& l, int m);

int multiply(Operation op, const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, hipStream_t stream);

}  // namespace bnb4_matmul
