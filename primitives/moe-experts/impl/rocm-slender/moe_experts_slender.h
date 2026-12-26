// The experts of a prompt on ROCm in float16, `experts_f16` of ../../SPEC.md, with weights in GGUF blocks. All pointers are device
// memory. A call queues kernels on `stream` and returns: 0, or nonzero with the reason in moe_experts_slender_error(). Nothing is
// allocated, and nothing is read back.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
//
// The GPU needs WMMA and 32-lane waves (RDNA3). Made for prompts of 100 tokens and more; for fewer, `experts` in
// ../rocm-grouped is as fast, and does not round to float16.
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

const char* moe_experts_slender_error();  // of the last failed call on this thread

// Bytes of `scratch`: about 6 ffn + 4 h for each pick and 2 h for each token. Two calls that may overlap need two.
size_t moe_experts_slender_scratch_bytes(int n, int k, int h, int ffn, int m);

// y[t] = sum over j of weight[t][j] * down(silu(gate x[t]) * (up x[t])) of expert idx[t][j], all weights and activations as float16,
// the activations of a row times the power of two that brings the largest to 2^13 or above.
// `type` is ggml's number: 8 for Q8_0 (h and ffn multiples of 32), 12, 13, 14 for Q4_K, Q5_K, Q6_K (of 256).
// gate, up: [n][ffn][row bytes of h], down: [n][h][row bytes of ffn], as they lie in the GGUF file; aligned to 2 bytes.
// x, y: [m][h]; x and scratch aligned to 16 bytes. n: at most 1024.
int moe_experts_slender_experts_f16(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                                    const float* weight, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream);
