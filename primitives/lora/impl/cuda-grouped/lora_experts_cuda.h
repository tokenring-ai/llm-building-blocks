// Gated experts with LoRA adapters on CUDA: experts in GGUF blocks, adapters in float32, float16 or bfloat16.
// Formulas and layouts: ../../SPEC.md. All pointers are device memory. A call queues kernels on `stream` and returns: 0, or nonzero with
// the reason in lora_experts_cuda_error(). Nothing is allocated, and nothing is read back.
//
// The weights and the adapters are read as they lie in their files, not repacked; gate, up, down, the adapters, x and `scratch`
// must be aligned to 16 bytes (GGUF aligns tensors to 32). Two calls that may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* lora_experts_cuda_error();  // of the last failed call on this thread

// What is added to the matrices of the n experts: B diag(scale) A. A matrix without an adapter has two null pointers.
struct lora_experts_cuda_adapter {
    int type;            // 0 float32, 1 float16, 30 bfloat16
    int r;               // the rank. A multiple of 4 is faster in a batch
    const float* scale;  // [r]: lora_alpha / rank, or what SPEC.md says
    const void *gate_a, *gate_b;  // [n][r][h], [n][ffn][r]
    const void *up_a, *up_b;      // the same
    const void *down_a, *down_b;  // [n][r][ffn], [n][h][r]
};

// Bytes of `scratch` on the current device. For a batch it is about 4 h + 12 ffn + 12 r bytes for
// each pick, and up to 7 picks more for each expert: split a very large batch into several calls.
size_t lora_experts_cuda_scratch_bytes(int n, int k, int h, int ffn, int m, int r);

// y[t] = sum over j of weight[t][j] * down'(silu(gate' x[t]) * (up' x[t])) of expert idx[t][j], where
// gate' = gate + B diag(scale) A, and so for up' and down'.
// `type` is ggml's number: 8 for Q8_0 (h and ffn multiples of 32), 12 for Q4_K (of 256).
// gate, up: [n][ffn][row bytes of h]; down: [n][h][row bytes of ffn]; x, y: [m][h]. n: at most 1024.
//
// A few tokens multiply in float32. In a batch the experts' own products run on the integer tensor cores (compute capability
// 8.0 and later): each 32 activations become 24-bit integers times a power of two, relative to the largest of the
// 32, and their products with the codes of the weights add up without rounding. An activation is off by at
// most 2^-23 of that largest one. In a sum that the largest one takes part in, that is float32 rounding; in
// a sum where its weight is zero it is not, so activations more than 32 times as large as most of the 32 are
// taken out, and their products added in float32. Range: activations (x, and silu(gate' x) * (up' x)) below 1e-31
// lose precision, and above 1e33 the result is not finite. The adapters' products are in float32 throughout.
int lora_experts_cuda(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, const lora_experts_cuda_adapter* adapter, int n, int h,
                      int ffn, const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
}
