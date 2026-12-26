// A GGUF Q4_K, Q5_K or Q6_K matrix times activations rounded to 8 bits, for a few tokens, on ROCm: mul_q8x1 of ../../SPEC.md.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {
const char* quantized_rows_slender_error();  // of the last failed call on this thread

size_t quantized_rows_slender_scratch_bytes(int k, int m);

// y[t][r] = sum over j of W[r][j] * (x[t][j] rounded to 8 bits), for m rows of x [m][k] and n rows of W, as it lies in the GGUF file.
// `type` is ggml's number: 12 (Q4_K), 13 (Q5_K) or 14 (Q6_K). k is a multiple of 256. `ldy`: floats from one token's outputs to the next,
// at least n. x is rounded by 32 columns, with one scale each; it must be finite. Any m, in passes of up to 8, each of which reads W: this is
// for one to about four tokens. W and scratch must be aligned to 4 bytes. All pointers are device memory; nothing is allocated. Two
// calls that may overlap need two scratch buffers.
int quantized_rows_slender_mul_q8x1(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch,
                                    hipStream_t stream);
}
