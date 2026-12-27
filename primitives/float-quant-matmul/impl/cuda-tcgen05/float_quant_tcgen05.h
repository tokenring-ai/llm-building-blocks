// A matrix of NVFP4, MXFP4 or MXFP8 weights times activations rounded to such numbers, on the tensor cores of NVIDIA
// Thor (sm_110a). Formulas and byte layouts: ../../SPEC.md, `mul_quant` with `format` 0, `mul_mxfp8` and `mul_mxfp8x2`.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the
// reason in float_quant_tcgen05_error(). Nothing is allocated.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// The operations: what the activations are rounded to.
enum {
    FLOAT_QUANT_NVFP4 = 0,    // mul_quant, for `format` 0
    FLOAT_QUANT_MXFP8 = 1,    // mul_mxfp8, for `format` 4 and 5
    FLOAT_QUANT_MXFP8X2 = 2,  // mul_mxfp8x2, for `format` 4 and 5
};

typedef struct {
    int format;             // 0 NVFP4, 4 MXFP4, 5 MXFP8
    int n, k;               // rows (outputs) and columns (inputs), k a multiple of 16 (NVFP4) or 32
    const uint8_t* W;       // [n][k / 2], or [n][k] for MXFP8, as in the checkpoint, on a 32-byte boundary
    const uint8_t* packed;  // what float_quant_tcgen05_pack wrote
    float global_scale;     // NVFP4: divides (a host value)
    float x_scale;          // NVFP4: the activations' static scale, input_global_scale (a host value)
} float_quant_matrix;

extern "C" {
const char* float_quant_tcgen05_error();  // of the last failed call on this thread

// Whether the current device and this binary have the instructions.
bool float_quant_tcgen05_available();

// Once for each matrix, at load: the scales in the order in which the tensor cores take them, somewhat more
// than in the checkpoint where n and k are no whole tiles. W stays as it is and is still read, unless k is
// no multiple of 32 (NVFP4) or 128 (MXFP4): the copy engine cannot step through such rows, so they are packed as well.
// `scale` as in the checkpoint; `packed` on a 32-byte boundary.
size_t float_quant_tcgen05_packed_bytes(int format, int n, int k);
int float_quant_tcgen05_pack(int format, int n, int k, const uint8_t* W, const uint8_t* scale, uint8_t* packed, cudaStream_t stream);

// y[t][r] = sum over j of w[r][j] rounded(x[t][j]), for m rows of x [m][k]. `ldy`: floats from one token's
// outputs to the next, at least n. x and `scratch` on a 16-byte boundary; two calls that may overlap need two scratch buffers.
size_t float_quant_tcgen05_scratch_bytes(int format, int op, int n, int k, int m);
int float_quant_tcgen05_mul(const float_quant_matrix* w, int op, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);
}
