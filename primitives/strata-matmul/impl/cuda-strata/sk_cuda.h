// SPDX-License-Identifier: MIT
// Matrix products and routed experts with Strata's S_K weights on an NVIDIA GPU, compute capability 8.0 or later.
//
// All pointers are to device memory and all calls are asynchronous on `stream`. They return the first error of a launch. The
// formats are described in ../../SPEC.md. Weights are read in aligned words of four bytes: up to three bytes on either side of a
// matrix are read and ignored.
#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace strata_sk {

constexpr int kMaxExperts = 4096;

__host__ __device__ constexpr int block_bytes(int code) {
    return code == 0 ? 48 : code == 1 ? 58 : code >= 2 && code <= 6 ? 6 + 32 * code : code == 7 ? 70 : code == 8 ? 262 : 0;
}

// Asks the driver for the shared memory the kernels need. Call it once for each device, before anything else.
cudaError_t prepare();

// y[m][n] = x[m][k] times the transpose of W[n][k]. k and n are such that k % 128 == 0 and n * k % 256 == 0. `a8`: x is rounded to
// 8 bits by 64 columns first.
size_t mul_scratch_bytes(int k, int m);
cudaError_t mul(int code, const uint8_t* W, int n, int k, const float* x, int m, float* y, bool a8, void* scratch, cudaStream_t stream);

// n experts. Matrix i of expert e (0: gate and up, [2 ffn][h]; 1: down, [h][ffn]) begins at W + at[2 e + i].
struct Experts {
    const uint8_t* W;
    const int64_t* at;     // [n][2]
    const int32_t* codes;  // [n][2]
    const uint16_t* s;     // [n][ffn] of float16, or null
    int n, h, ffn;
    uint32_t formats[2];  // of the gate-and-up and of the down matrices: bit c is set if one has format c
};

// y[m][h]: for each token the sum over its k experts, see SPEC.md.
size_t experts_scratch_bytes(const Experts& e, int m, int k);
cudaError_t experts(const Experts& e, const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, bool a8, void* scratch,
                    cudaStream_t stream);

}  // namespace strata_sk
