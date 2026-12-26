// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// A Q8_0 matrix times activations rounded to 8 bits, on CUDA, for a few tokens at a time: `mul_q8` of ../../SPEC.md for
// type 8 and k a multiple of 256. Blocks of 16 rows by 8 tokens keep every processor busy where larger tiles leave some
// idle, but more than 8 tokens read the matrix more than once.
//
// All pointers are device memory aligned to 16 bytes. W is read as it lies in the GGUF file. A call queues two kernels on
// `stream` and returns: 0, or nonzero with the reason in q8_0_matmul_error(). Nothing is allocated.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {
const char* q8_0_matmul_error();  // of the last failed call on this thread

// What `scratch` needs for m tokens. Its contents need not survive the call; the next call on the stream may reuse it.
size_t q8_0_matmul_scratch_bytes(int k, int m);

// y[t][r] = sum over j of W[r][j] x'[t][j], x' being x [m][k] rounded by 32 columns. W has n rows; y is [m][n]. x must be
// finite and below 8.3e6 in magnitude. Limits: compute capability 8.0, m at most 65,535.
int q8_0_matmul(const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
}
