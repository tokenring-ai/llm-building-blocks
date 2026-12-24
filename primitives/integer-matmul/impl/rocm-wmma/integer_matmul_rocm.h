// A matrix of grouped integers (AWQ, GPTQ, compressed-tensors, MLX) times float32 activations on AMD GPUs with matrix
// instructions (WMMA, RDNA3). What each function computes exactly, and the checkpoints' layouts: ../../SPEC.md.
//
// The products read strips, not a checkpoint's bytes: `pack` in strips.h writes them, on the CPU; copy them to the GPU as
// they are. `packed` and all other pointers here are device memory; `packed`, x and `scratch` are aligned to 16 bytes. Each
// call queues kernels on `stream` and returns 0, or nonzero with the reason in integer_matmul_rocm_error(). Nothing is
// allocated. Two calls that may overlap need two scratch buffers. y is [m][n] without gaps. x must be finite.
#pragma once
#include <hip/hip_runtime.h>

#include "strips.h"

namespace integer_matmul {

enum Operation { MUL, MUL_Q8X1, MUL_Q8X1_OFFSET, MUL_Q8X2, MUL_Q8X2_OWN, MUL_F16, MUL_A8 };
enum Rounding { DYNAMIC, DYNAMIC_ASYMMETRIC, STATIC, STATIC_ASYMMETRIC };  // of mul_a8's activations

struct Activations8 {  // for mul_a8 only
    Rounding act;
    float scale;  // static ones
    int zero;     // STATIC_ASYMMETRIC
};

const char* integer_matmul_rocm_error();  // of the last failed call on this thread

// Bytes of `scratch` for m tokens, at least 1; 0 and an error for a call that would be refused: a layout that strips.h does not
// know, or MUL_A8 for anything but CT_INT8 with group = k <= 65536 and no zero points.
size_t scratch_bytes(Operation op, const Layout& l, int m);

// The product, or one of those that round the activations first.
int multiply(Operation op, const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, hipStream_t stream,
             Activations8 a = {DYNAMIC, 1.f, 0});

}  // namespace integer_matmul
