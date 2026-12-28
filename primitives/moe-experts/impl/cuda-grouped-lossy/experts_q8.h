// Mixture-of-experts on CUDA with GGUF weights, activations rounded to 8 bits. LOSSY: an approximation of the operation
// `experts` of ../../SPEC.md, whose formulas and layouts it has. For batches, where tokens share experts.
//
// What is rounded: x, and silu(gate x) * (up x). Every 32 columns v of a row become scale * q with
//     scale = max|v| / 127,   q = v * (127 / max|v|) to the nearest integer, halves to even, -127 to 127,
// each operation in float32. The weights are used as they are, and the sums are float32.
//
// All pointers are device memory; gate, up, down, x and scratch aligned to 16 bytes. Each call queues kernels on `stream` and
// returns 0, or nonzero with the reason in moe_grouped_lossy_error(). Two calls that may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

const char* moe_grouped_lossy_error();  // of the last failed call on this thread

size_t moe_grouped_lossy_scratch_bytes(int n, int k, int h, int ffn, int m);

// `type`: ggml's 2, 3, 6, 7, 8, 12, 13 or 20: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, IQ4_NL. h, ffn: multiples of 32, of 256 for
// Q4_K and Q5_K. n: at most 512. idx, weight: [m][k]; x, y: [m][h].
int moe_grouped_lossy_experts(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                              const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
