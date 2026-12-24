// A matrix of MXFP4 or MXFP8 numbers times float32 activations, on one thread of an x86-64 CPU with AVX-512 and, for 8-bit
// activations, AMX-INT8. Formulas and the checkpoints' layouts: ../../SPEC.md.
//
// The products with MXFP4 read strips (mx_strips.h), those with MXFP8 the checkpoint's bytes. No allocation, no global state; the
// caller brings the memory. For several threads, give each a part of the rows and its own scratch.
#pragma once
#include "mx_strips.h"

namespace mx_matmul {

bool available();      // AVX-512F, BW, DQ and VL
bool amx_available();  // AMX-INT8 is there, and the operating system has granted it to this process

// All: y[t][r] for m rows of x [m][k]. `ldy`: floats from one token's outputs to the next, at least n.

// `mul`, in float32.
void mul_mxfp4(int n, int k, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch);
void mul_mxfp8(int n, int k, const uint8_t* W, const uint8_t* scale, const float* x, int m, float* y, size_t ldy, void* scratch);
size_t mul_scratch_bytes(int k, int m);  // for either; aligned to 64 bytes

// `mul_q8x1` and `mul_q8x2_own` with MXFP4: x rounded to one 8-bit integer by 256 columns, or to two.
void mul_q8x1(int n, int k, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx);
void mul_q8x2_own(int n, int k, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx);
size_t q8_scratch_bytes(int k, int m);  // for either; aligned to 64 bytes

}  // namespace mx_matmul
