// Mixture-of-experts on CUDA with weights in strips of 16 rows and activations rounded to 8 bits. LOSSY: an approximation of the
// operation `experts` of ../../SPEC.md, whose formulas it has. For batches, where tokens share experts.
//
// What is rounded: x, and silu(gate x) * (up x). Every 32 columns v of a row become scale * q with
//     scale = max|v| / 127,   q = v * (127 / max|v|) to the nearest integer, halves to even, -127 to 127,
// each operation in float32. Where a weight has an offset (a zero point, a bias, a minimum), that is multiplied by the sum of the 32
// scale * q: with the same rounded numbers as the codes, for the codes and the offset of a weight nearly cancel, and so do then the
// errors. Only with codes of 8 bits the sum has a second digit for each activation, 256 times finer: there the offset is small, and
// this is closer. The weights are used as they are, and the sums are float32.
//
// The strips are made once, at load, on the CPU: gguf_strips.h for GGUF blocks, strips.h for grouped integers (AWQ, GPTQ,
// compressed-tensors, MLX). All pointers are device memory; gate, up and down aligned to 64 bytes, x to 16, scratch to 256. Each
// call queues kernels on `stream` and returns 0, or nonzero with the reason in moe_strips_lossy_error(). Two calls that may
// overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "gguf_strips.h"
#include "strips.h"

const char* moe_strips_lossy_error();  // of the last failed call on this thread

size_t moe_strips_lossy_scratch(int n, int k, int h, int ffn, int m);

// `type`: ggml's 2, 3, 6, 7, 8, 12, 13, 14 or 20: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL. h, ffn: multiples of 32, of 256 for
// the K types. n: at most 512. idx, weight: [m][k]; x, y: [m][h].
int moe_strips_lossy_gguf(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                          const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);

// The same for grouped integers, `w` of type AWQ to MLX, with h and ffn multiples of 32.
int moe_strips_lossy_integers(const moe_strips::Weights* w, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
                              const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
