// A matrix of grouped integers (AWQ, GPTQ, compressed-tensors, MLX) times float32 activations, on one thread of an
// x86-64 CPU with AVX-512 VNNI and, for batches, AMX-INT8. Formulas and the checkpoints' layouts: ../../SPEC.md.
//
// The products read strips, not a checkpoint's bytes: `pack` in strips.h writes them. No allocation, no global state; the
// caller brings the memory. For several threads, pack a part of the rows for each and give each its own scratch.
#pragma once
#include "strips.h"

namespace integer_matmul {

bool available();      // AVX-512F, BW, DQ, VL and VNNI
bool amx_available();  // AMX-INT8 is there, and the operating system has granted it to this process

// y[t][r] for m rows of x [m][k]. `ldy`: floats from one token's outputs to the next, at least n. scratch: aligned to 64 bytes.
size_t scratch_bytes(const Layout& l, int m);

void mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch);

// x rounded to one 8-bit digit by 32 columns, or to two, the second with a scale of its own.
void mul_q8x1(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx);
void mul_q8x2_own(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch);

// x rounded to 8 bits as compressed-tensors does; CT_INT8 with group = k <= 65536 and no zero points.
enum Rounding { DYNAMIC, DYNAMIC_ASYMMETRIC, STATIC, STATIC_ASYMMETRIC };
void mul_a8(const Layout& l, const uint8_t* packed, Rounding act, const float* x, int m, float x_scale, int x_zero, float* y,
            size_t ldy, void* scratch, bool amx);

}  // namespace integer_matmul
