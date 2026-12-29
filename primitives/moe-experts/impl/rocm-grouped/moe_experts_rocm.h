// The mixture-of-experts step on ROCm, with experts in GGUF blocks. Formulas and layouts: ../../SPEC.md. All pointers are
// device memory. A call queues kernels on `stream` and returns: 0, or nonzero with the reason in moe_experts_rocm_error().
// Nothing is allocated, and nothing is read back.
//
// The weights are read as they lie in the GGUF file, not repacked; x and `scratch` must be aligned to 16 bytes, gate, up and
// down to 2. The GPU needs WMMA and 32-lane waves (RDNA3).
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

const char* moe_experts_rocm_error();  // of the last failed call on this thread

// logits [m][n] -> idx [m][k] and weight [m][k], the best expert first. `score`: 0 softmax, 1 sigmoid. `bias` [n] may be null.
// n: at most 1024.
int moe_experts_rocm_route(const float* logits, const float* bias, int m, int n, int k, int score, bool norm, float eps, float scale,
                           int* idx, float* weight, hipStream_t stream);

// Bytes of `scratch` for `experts`. For a batch it is about 12 ffn + 4 h bytes for each pick, and room for up to 15 picks more
// for each expert: split a very large batch into several calls. Two calls that may overlap need two.
size_t moe_experts_rocm_scratch_bytes(int type, int n, int k, int h, int ffn, int m);

// y[t] = sum over j of weight[t][j] * down(silu(gate x[t]) * (up x[t])) of expert idx[t][j].
// `type` is ggml's number: 8 for Q8_0 and 20 for IQ4_NL (h and ffn multiples of 32), 12 for Q4_K (of 256).
// gate, up: [n][ffn][row bytes of h]; down: [n][h][row bytes of ffn]; x, y: [m][h]. n: at most 1024.
//
// One token multiplies in float32. In a batch each 32 activations become 24-bit integers times a power of two, relative to
// the largest of the 32: an activation is off by at most 2^-23 of that one. For Q8_0 and Q4_K activations more than 32 times
// as large as most of the 32 (128 times before down), and no more than a few of them, are taken out first, and their products added in float32. Activations (x, and
// silu(gate x) * (up x)) below 1e-31 lose precision, and above 1e33 the result is not finite.
int moe_experts_rocm_experts(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                             const float* weight, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream);
