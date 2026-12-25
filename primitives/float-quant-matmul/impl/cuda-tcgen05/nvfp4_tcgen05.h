// An NVFP4 matrix times activations rounded to NVFP4, on the tensor cores of NVIDIA Thor (sm_110a). Formulas
// and byte layouts: ../../SPEC.md, `mul_quant` with `format` 0.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the
// reason in nvfp4_tcgen05_error(). Nothing is allocated.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

typedef struct {
    int n, k;               // rows (outputs) and columns (inputs), k a multiple of 16
    const uint8_t* W;       // [n][k / 2], as in the checkpoint, on a 16-byte boundary
    const uint8_t* packed;  // what nvfp4_tcgen05_pack wrote
    float global_scale;     // divides (a host value)
    float x_scale;          // the activations' static scale, input_global_scale (a host value)
} nvfp4_matrix;

extern "C" {
const char* nvfp4_tcgen05_error();  // of the last failed call on this thread

// Whether the current device and this binary have the instructions.
bool nvfp4_tcgen05_available();

// Once for each matrix, at load: the scales in the order in which the tensor cores take them, an eighth more
// than in the checkpoint where n and k are no whole tiles. W stays as it is and is still read, unless k is
// no multiple of 32: the copy engine cannot step through such rows, so they are packed as well.
// `scale` [n][k / 16] and `packed` on a 16-byte boundary.
size_t nvfp4_tcgen05_packed_bytes(int n, int k);
int nvfp4_tcgen05_pack(int n, int k, const uint8_t* W, const uint8_t* scale, uint8_t* packed, cudaStream_t stream);

// y[t][r] = sum over j of w[r][j] nvfp4(x[t][j]), for m rows of x [m][k]. `ldy`: floats from one token's
// outputs to the next, at least n. `scratch` on a 16-byte boundary; two calls that may overlap need two.
size_t nvfp4_tcgen05_scratch_bytes(int n, int k, int m);
int nvfp4_tcgen05_mul_quant(const nvfp4_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream);
}
