// The `experts` step of a mixture of experts on CUDA, for GGUF weights and grouped integers (AWQ, GPTQ, compressed-tensors, MLX) that
// were rearranged into strips of 16 rows once, at load (gguf_strips.h, strips.h). Formulas and layouts of the originals: ../../SPEC.md.
// All pointers are device memory; gate, up and down aligned to 64 bytes, x to 16, scratch to 256. Each call queues kernels on `stream`
// and returns: 0, or nonzero with the reason in moe_strips_error(). Nothing is allocated, and nothing is read back. Two calls that
// may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "gguf_strips.h"
#include "strips.h"

const char* moe_strips_error();  // of the last failed call on this thread

// Bytes of `scratch` for a call of m tokens with k picks each.
size_t moe_strips_scratch(int n, int k, int h, int ffn, int m);

// y[t] = sum over j of weight[t][j] * down(silu(gate x[t]) * (up x[t])) of expert idx[t][j], in float32.
// `type`: ggml's 2, 3, 6, 7, 8, 12, 13, 14 or 20 (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL). gate, up and down as `pack`
// leaves them: Layout(type, ffn, h) for gate and up, Layout(type, h, ffn) for down. h, ffn: multiples of 32, for the K types of 256.
// n: at most 512. x and y are [m][h].
int moe_strips_gguf(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                    const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// The same for grouped integers, `w` of type AWQ to MLX, with h and ffn multiples of 32.
int moe_strips_integers(const moe_strips::Weights* w, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
                        const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
