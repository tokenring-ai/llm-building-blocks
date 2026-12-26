// Mixture-of-experts on CUDA with K-quant weights, activations rounded to 8 bits. LOSSY: an approximation of the operation
// `experts` of ../../SPEC.md, whose formulas and layouts it has. For batches, where tokens share experts.
//
// What is rounded: x, and silu(gate x) * (up x), each 32 columns to integers of -127 to 127 times their largest magnitude / 127.
// The weights are used as they are, and the sums are float32.
//
// All pointers are device memory; gate, up, down and scratch aligned to 16 bytes. Each call queues kernels on `stream` and
// returns 0, or nonzero with the reason in moe_strata_kq_error(). Two calls that may overlap need two scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

const char* moe_strata_kq_error();  // of the last failed call on this thread

size_t moe_strata_kq_scratch_bytes(int n, int k, int h, int ffn, int m);

// `type`: ggml's 10 to 14, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K. h, ffn: multiples of 256. n: at most 512. idx, weight: [m][k]; x, y: [m][h].
int moe_strata_kq_experts(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                          const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
