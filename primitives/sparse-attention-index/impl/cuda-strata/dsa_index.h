// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// The sparse attention index on CUDA. All pointers are device memory in the shapes of ../../SPEC.md: q [m][heads][dim],
// w [m][heads], keys [n][dim], scores [m][n], visible [m], idx [m][k]. q and keys start at a multiple of 16 bytes. Each
// call queues kernels on `stream` and returns: 0, or nonzero with the reason in dsa_index_error(). Nothing is allocated.
//
// Limits: compute capability 8.0, heads 1 to 64, dim a multiple of 4 from 16 to 256 (with fewer products a score
// shows the rounding of the float16 pairs), m at most 65,535. n and k have none.
//
// Where cuda-tiled is faster, on the one card measured (188 processors): the scores of fewer than about 16 tokens, and a
// choice from 8,192 to 16,384 positions a token for up to 128 tokens.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {
const char* dsa_index_error();  // of the last failed call on this thread

// What `scratch` needs, in words, aligned to 16 bytes; heads and dim are 0 for a choice alone. Its contents do not matter,
// and the next call on the stream may use it again. 0: none is used.
size_t dsa_index_scratch_words(int m, int n, int heads, int dim);

int dsa_index_score(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads, int dim, float scale,
                    uint32_t* scratch, float* scores, cudaStream_t stream);

int dsa_index_select(const float* scores, const int* visible, int m, int n, int k, uint32_t* scratch, int* idx, cudaStream_t stream);

// Both. `scores` is [m][n] floats to work in: the scores, but only of tokens that see more than k positions, and only of
// positions they see. The rest is left as it was.
int dsa_index(const float* q, const float* w, const float* keys, const int* visible, int m, int n, int heads, int dim, int k, float scale,
              float* scores, uint32_t* scratch, int* idx, cudaStream_t stream);
}
