// The `experts` and `experts_quant` steps of a mixture of experts on CUDA, for NVFP4, bfloat16 and GGUF
// experts. Formulas and layouts: ../../SPEC.md. All pointers are device memory. Each call queues kernels on
// `stream` and returns: 0, or nonzero with the reason in moe_tr_error(). Nothing is allocated, and nothing is
// read back. Weights are read as they lie in the file. Two calls that may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// One projection of all n experts, [n][rows][columns]. For `type` 100 (NVFP4) `data` holds the codes,
// `scale` a byte for each 16 columns, and `global` a float for each expert, by which its weights are divided;
// for the other types the last two are null. `data` is aligned to 16 bytes, `scale` to 16.
struct MoeStack {
    const uint8_t* data;
    const uint8_t* scale;
    const float* global;
};

extern "C" {
const char* moe_tr_error();  // of the last failed call on this thread

// Bytes of `scratch` (aligned to 256) for a call of m tokens with k picks each, on the current device.
size_t moe_tr_experts_scratch(int n, int k, int h, int ffn, int m);
size_t moe_tr_experts_quant_scratch(int n, int k, int h, int ffn, int m);

// y[t] = sum over j of weight[t][j] * down(silu(gate x[t]) * (up x[t])) of expert idx[t][j], in float32.
// gate and up map h to ffn, down ffn to h; x and y are [m][h]. n: at most 512. m k: at most 4,000,000.
// `type`: 100 NVFP4, 30 bfloat16 (h and ffn multiples of 16); ggml's numbers 2, 3, 6, 7, 8 (of 32) and
// 10 to 14 (of 256).
int moe_tr_experts(int type, const MoeStack* gate, const MoeStack* up, const MoeStack* down, int n, int h, int ffn, const int* idx,
                   const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// The same with NVFP4 experts whose inputs are rounded to NVFP4 with the experts' own x_scale and f_scale [n], and
// whose three products and the gated activation are rounded to bfloat16. Needs compute capability 12.0. h and
// ffn: multiples of 128. k: at most 128.
int moe_tr_experts_quant(const MoeStack* gate, const MoeStack* up, const MoeStack* down, const float* x_scale, const float* f_scale, int n,
                         int h, int ffn, const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch,
                         cudaStream_t stream);
}
