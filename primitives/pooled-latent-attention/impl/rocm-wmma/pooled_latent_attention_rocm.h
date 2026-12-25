// SPDX-License-Identifier: MIT
// Attention over a shared latent cache with sinks, and the choice of its pooled index, on ROCm. Formulas, shapes and the meaning
// of every argument: ../../SPEC.md.
//
// Every function queues its kernels on `stream` and returns 0, or 1 with the reason in pooled_latent_attention_rocm_error().
// Pointers are to device memory, aligned to 16 bytes. `scratch` is memory of the size the function beside it names; nothing
// else may use it until the kernels have run.
#pragma once
#include <hip/hip_runtime.h>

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

const char* pooled_latent_attention_rocm_error();

int pooled_latent_attention_rocm_select(const float* scores, const int* pos, int m, int n, int ratio, int top, int* idx, hipStream_t stream);

// What `attend` and `attend_fp8` read. latent: a multiple of 32 up to 512; rope: a multiple of 16 up to 64.
struct PooledLatentAttentionInput {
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

size_t pooled_latent_attention_rocm_attend_scratch(const PooledLatentAttentionInput& in);  // bytes, on the current device
int pooled_latent_attention_rocm_attend(const PooledLatentAttentionInput& in, float* y, void* scratch, hipStream_t stream);

// Only for FP8 rows. parts: from 1 on.
size_t pooled_latent_attention_rocm_attend_fp8_scratch(const PooledLatentAttentionInput& in, int parts);  // bytes
int pooled_latent_attention_rocm_attend_fp8(const PooledLatentAttentionInput& in, int parts, float* y, void* scratch, hipStream_t stream);
