// The mixture-of-experts step on CUDA, with experts in GGUF blocks. Formulas and layouts: ../../SPEC.md.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with
// the reason in moe_experts_cuda_error(). Nothing is allocated, and nothing is read back.
//
// The weights are read as they lie in the GGUF file, not repacked; gate, up, down, x and `scratch` must
// be aligned to 16 bytes (GGUF aligns tensors to 32). Two calls that may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* moe_experts_cuda_error();  // of the last failed call on this thread

// logits [m][n] -> idx [m][k] and weight [m][k], the best expert first. `score`: 0 softmax, 1 sigmoid.
// `bias` [n] may be null. n: at most 1024.
int moe_experts_cuda_route(const float* logits, const float* bias, int m, int n, int k, int score, bool norm, float eps,
                           float scale, int* idx, float* weight, cudaStream_t stream);

// Bytes of `scratch` for `experts`, on the current device. For a batch it is about 4 h + 8 ffn bytes for
// each pick, and up to 7 picks more for each expert: split a very large batch into several calls.
size_t moe_experts_cuda_scratch_bytes(int type, int n, int k, int h, int ffn, int m);

// y[t] = sum over j of weight[t][j] * down(silu(gate x[t]) * (up x[t])) of expert idx[t][j].
// `type` is ggml's number: 2 Q4_0, 3 Q4_1, 6 Q5_0, 7 Q5_1, 8 Q8_0, 20 IQ4_NL (h and ffn multiples of 32);
// 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K (of 256).
// gate, up: [n][ffn][row bytes of h]; down: [n][h][row bytes of ffn]; x, y: [m][h]. n: at most 1024.
//
// A few tokens multiply in float32. A batch runs on the integer tensor cores (compute capability 8.0 and
// later): each 32 activations become 24-bit integers times a power of two, relative to the largest of the
// 32, and their products with the codes of the weights add up without rounding. An activation is off by at
// most 2^-23 of that largest one. In a sum that the largest one takes part in, that is float32 rounding; in
// a sum where its weight is zero it is not, so activations more than 32 times as large as most of the 32 are
// taken out, and their products added in float32. Range: activations (x, and silu(gate x) * (up x)) below 1e-31
// lose precision, and above 1e33 the result is not finite.
int moe_experts_cuda_experts(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
                             const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch,
                             cudaStream_t stream);
}
