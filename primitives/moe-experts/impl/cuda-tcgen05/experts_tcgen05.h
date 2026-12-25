// The `experts_quant` step of a mixture of experts for NVIDIA Thor (compute capability 11.0). Formulas and layouts:
// ../../SPEC.md. All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero
// with the reason in moe_tcgen05_error(). Nothing is allocated, and nothing is read back. Two calls that may
// overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// One projection of all n experts, [n][rows][columns], as the checkpoint has it: `codes` [n][rows][columns / 2],
// `scale` [n][rows][columns / 16], both aligned to 16 bytes, and `global` [n], by which each expert's weights are divided.
struct MoeStack {
    const uint8_t* codes;
    const uint8_t* scale;
    const float* global;
    const uint8_t* packed;  // the scales once more, as moe_tcgen05_pack leaves them
};

extern "C" {
const char* moe_tcgen05_error();  // of the last failed call on this thread
bool moe_tcgen05_available();     // whether the current device is one these kernels run on

// Once for each projection: its scales in the order the tensor cores read. `packed` is aligned to 16 bytes.
size_t moe_tcgen05_packed_bytes(int n, int rows, int columns);
int moe_tcgen05_pack(int n, int rows, int columns, const uint8_t* scale, uint8_t* packed, cudaStream_t stream);

// Bytes of `scratch` (aligned to 256) for a call of m tokens with k picks each.
size_t moe_tcgen05_scratch(int n, int k, int h, int ffn, int m);

// gate and up map h to ffn, down ffn to h, both multiples of 32; x and y are [m][h]. n: at most 512. k: at most 128.
// x_scale and f_scale [n]: the experts' static scales of the activations.
int moe_tcgen05_experts_quant(const MoeStack* gate, const MoeStack* up, const MoeStack* down, const float* x_scale, const float* f_scale, int n,
                              int h, int ffn, const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch,
                              cudaStream_t stream);
}
