// SPDX-License-Identifier: MIT
// Attention over a window and compressed blocks on CUDA. Formulas, shapes and the meaning of every argument: ../../SPEC.md.
//
// Every function queues its kernels on `stream` and returns 0, or 1 with the reason in compressed_attention_cuda_error().
// Pointers are to device memory, aligned to 16 bytes. `scratch` is memory of the size the function beside it names; it
// must not be used by anything else until the kernels have run.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// Element types of the cache rows, by ggml's numbers.
enum { COMPRESSED_ATTENTION_F32 = 0, COMPRESSED_ATTENTION_F16 = 1, COMPRESSED_ATTENTION_Q8_0 = 8, COMPRESSED_ATTENTION_BF16 = 30 };

const char* compressed_attention_cuda_error();

// dim <= 1024
int compressed_attention_cuda_pool(const float* v, const float* g, const float* norm, const float* turn, int blocks, int ratio,
                                   int dim, int overlap, int before, int rot, float eps, float* c, cudaStream_t stream);

size_t compressed_attention_cuda_candidates_scratch(int m, int n, int size);  // bytes
int compressed_attention_cuda_candidates(const float* scores, const int* visible, int m, int n, int top, int size,
                                         uint8_t* mask, void* scratch, cudaStream_t stream);

// heads <= 64; dim a multiple of 16 up to 128; m <= 65535
int compressed_attention_cuda_score_bf16(const float* q, const float* w, const float* keys, const int* visible, int m, int n,
                                         int heads, int dim, float scale, float* scores, cudaStream_t stream);

// Rows of a cache: values in the type's own form, or for Q8_0 the codes [rows][dim] and the scales [rows][dim / 32].
struct compressed_attention_rows {
    const void* values;
    const uint16_t* scales;
};

// What `attend` and `attend_bf16` read. dim: a multiple of 16 up to 512, of 32 for Q8_0.
struct compressed_attention_input {
    const float* q;      // [m][heads][dim]
    const float* sink;   // [heads]
    compressed_attention_rows kv, ckv;
    const int *span, *picks, *count;  // [m][2], [m][k], [m]
    const float* turn;   // [m][rot / 2][2]
    int m, heads, dim, cap, window, k, rot, type;
    float scale;
};

size_t compressed_attention_cuda_attend_scratch(int m, int heads, int dim, int window, int k);  // bytes, on the current device
int compressed_attention_cuda_attend(const compressed_attention_input* in, float* y, void* scratch, cudaStream_t stream);

// A fast number of parts for a call on the current device: many for one token, 0 (one walk) for a long prompt.
int compressed_attention_cuda_parts(int m, int heads, int window, int k);
size_t compressed_attention_cuda_attend_bf16_scratch(int m, int heads, int dim, int parts);  // bytes
int compressed_attention_cuda_attend_bf16(const compressed_attention_input* in, int parts, float* y, void* scratch,
                                          cudaStream_t stream);
