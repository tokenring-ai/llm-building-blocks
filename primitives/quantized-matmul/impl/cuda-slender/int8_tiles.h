// Q8_0, Q4_K, Q5_K and Q6_K weights times activations rounded to 8 bits, on CUDA: mul_q8 and mul_q8x1 of ../../SPEC.md.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
//
// All pointers are device memory. A call queues its kernels on `stream` and returns: 0, or nonzero with the reason in
// int8_tiles_error(). Nothing is allocated. Needs compute capability 8.0.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

extern "C" {
const char* int8_tiles_error();  // of the last failed call on this thread

size_t int8_tiles_scratch_bytes(int k, int m);

// W [n][k] in blocks of ggml's `type` 8, 12, 13 or 14, aligned to 16 bytes; x [m][k]; y [m][n]; scratch aligned to 16 bytes.
// k is a multiple of 256, m at most 65,535. `ggml_rounding`: 1 for mul_q8, 0 for mul_q8x1. Meant for 64 tokens or more.
// Where a matrix and a batch make few tiles, several blocks of threads add up in y: the last bits may differ from call to call.
int int8_tiles_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, int ggml_rounding, float* y, void* scratch, cudaStream_t stream);
}
