// The operation `index` of Qwen's sparse attention on CUDA: ../../SPEC.md. 4 heads and 128 channels.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
//
// All pointers are device memory. Each call queues its kernels on `stream` and returns: 0, or nonzero with the reason in
// qsa_index_error(). Nothing is allocated. Needs compute capability 8.0.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

extern "C" {
const char* qsa_index_error();  // of the last failed call on this thread

// The rounded copy of the keys, 136 bytes a block, for up to `capacity` blocks. Aligned to 16 bytes.
size_t qsa_index_plane_bytes(int capacity);

// Writes the blocks first .. first + count - 1 of keys [capacity][128] into the plane. To be called when blocks are added.
int qsa_index_pack(const float* keys, int first, int count, int capacity, void* plane, cudaStream_t stream);

// Memory for a call with m tokens and `blocks` blocks: 4 bytes for each token and block, and 33 KiB a token. Aligned to 16 bytes.
// Clear it once with qsa_index_clear() for these m and blocks, and again when either changes; a call leaves it as it found it.
size_t qsa_index_scratch_bytes(int m, int blocks);
int qsa_index_clear(int m, int blocks, void* scratch, cudaStream_t stream);

// q [m][4][128], keys [capacity][128] and their plane, visible [m] -> idx [m][k + ratio - 1]. k is a multiple of ratio up to 2,048.
// blocks <= capacity: no token sees more than blocks * ratio + ratio - 1 positions. m up to 65,535.
int qsa_index(const float* q, const float* keys, const void* plane, const int* visible, int m, int blocks, int capacity, int ratio, int k, int fill,
              int* idx, void* scratch, cudaStream_t stream);
}
