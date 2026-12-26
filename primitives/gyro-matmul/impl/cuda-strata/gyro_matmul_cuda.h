// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// A matrix in one of the Gyro trellis formats times float32 activations on CUDA. ../../SPEC.md defines the formats and the
// operations. All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the reason in
// gyro_matmul_cuda_error(). Nothing is allocated. Two calls that may overlap need two scratch buffers.
//
// W is read as it lies in the GGUF file and must start at an even address; x, y, w and `scratch` are aligned to 16 bytes.
// `type`: 144 TQ2_T, 145 TQK6, 146 TQK7, 147 TQP5, 148 TQP6, 149 TQP7. k: a multiple of 128, at most 1,048,576. m: at most 65,528.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
const char* gyro_matmul_cuda_error();  // of the last failed call on this thread

// Bytes of `scratch` for a product with m tokens, on the current device.
size_t gyro_matmul_cuda_scratch_bytes(int n, int k, int m);

// x [m][k] -> y [m][n]. An activation is taken with at least 22 bits. NaN or infinity in x makes the
// token's outputs NaN.
int gyro_matmul_cuda_mul(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
// The same with the activations rounded to float16. Every |x| must be below 65520.
int gyro_matmul_cuda_mul_f16(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
// The same with codebook and activations rounded to 8 bits: faster and less accurate. x must be finite.
int gyro_matmul_cuda_mul_q8x1(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream);
// The weights [n][k].
int gyro_matmul_cuda_decode(int type, const uint8_t* W, int n, int k, float* w, cudaStream_t stream);
}
