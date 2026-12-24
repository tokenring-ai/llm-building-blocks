// SPDX-License-Identifier: MIT
// Attention over a shared latent cache with sinks, and the choice of its pooled index, on CUDA. Formulas, shapes and the meaning
// of every argument: ../../SPEC.md.
//
// Every function queues its kernels on `stream` and returns 0, or 1 with the reason in pooled_latent_attention_cuda_error().
// Pointers are to device memory, aligned to 16 bytes. `scratch` is memory of the size the function beside it names; it
// must not be used by anything else until the kernels have run.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// Element types of the latent rows: ggml's numbers, and FP8 for E4M3 codes with a scale a row.
enum {
    POOLED_LATENT_F32 = 0,
    POOLED_LATENT_F16 = 1,
    POOLED_LATENT_Q8_0 = 8,
    POOLED_LATENT_BF16 = 30,
    POOLED_LATENT_FP8 = 100
};

const char* pooled_latent_attention_cuda_error();

// m <= 65535
int pooled_latent_attention_cuda_select(const float* scores, const int* pos, int m, int n, int ratio, int top, int* idx,
                                        cudaStream_t stream);

// What `attend` and `attend_fp8` read. latent: a multiple of 64 up to 512; rope: a multiple of 16 up to 64.
struct pooled_latent_attention_input {
    const float *ql, *qr;  // [m][heads][latent], [m][heads][rope]
    const float* sink;     // [heads]
    const void* c;         // [cap][latent]: numbers of the type, or its codes
    const void* c_scales;  // Q8_0: uint16 [cap][latent / 32]; FP8: float32 [cap]; else unused
    const float* kr;       // [cap][rope]
    const int* span;       // [m][2] if k is 0
    const int* idx;        // [m][k] if it is not
    int m, heads, latent, rope, cap, window, k, type;
    float scale;
};

size_t pooled_latent_attention_cuda_attend_scratch(int m, int heads, int latent, int window, int k);  // bytes, on the current device
int pooled_latent_attention_cuda_attend(const pooled_latent_attention_input* in, float* y, void* scratch, cudaStream_t stream);

// Only for FP8 rows, and from compute capability 8.9. parts: from 1 on.
size_t pooled_latent_attention_cuda_attend_fp8_scratch(int m, int heads, int latent, int parts);  // bytes
int pooled_latent_attention_cuda_attend_fp8(const pooled_latent_attention_input* in, int parts, float* y, void* scratch,
                                            cudaStream_t stream);
