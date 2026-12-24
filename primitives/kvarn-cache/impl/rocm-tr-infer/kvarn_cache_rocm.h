// The variance-normalised key/value cache (KVarN, kvarn_k4v2_g128) on AMD GPUs with 32-lane waves (RDNA). All pointers are device memory,
// in the shapes of ../../SPEC.md. A call queues its kernels on `stream` and returns: 0, or nonzero with the
// reason in kvarn_cache_rocm_error(). Nothing is allocated. `dim` is 32, 64, 128 or 256.
//
// Copyright 2026 Huawei Technologies Switzerland AG
// Copyright contributors to the vLLM project
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// Modified: written for this repository around code derived from KVarN; see kvarn_cache_rocm.hip.
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

struct KvarnCacheShape {
    int m, n;             // queries, positions in the cache; the queries are those of the last m
    int heads, kv_heads;  // query heads, heads of the cache
    int dim;
    int window;  // positions a token sees, its own included; 0: all
    int ring;    // rows of the ring in the plain part, a multiple of 128
    float scale;
};

extern "C" {
const char* kvarn_cache_rocm_error();  // of the last failed call on this thread

size_t kvarn_cache_rocm_record_bytes(int dim);

// Float16 bits k, v [tiles][128][kv_heads][dim] -> records [tiles][kv_heads][record_bytes].
int kvarn_cache_rocm_encode(const uint16_t* k, const uint16_t* v, int tiles, int kv_heads, int dim, uint8_t* records,
                            hipStream_t stream);

// The way back, to float32.
int kvarn_cache_rocm_decode(const uint8_t* records, int tiles, int kv_heads, int dim, float* k, float* v,
                            hipStream_t stream);

// q [m][heads][dim], k and v [128 + ring][kv_heads][dim] -> y [m][heads][dim]. `scratch` is at least
// kvarn_cache_rocm_scratch_bytes(shape), aligned to 4 bytes.
size_t kvarn_cache_rocm_scratch_bytes(const KvarnCacheShape& shape);
int kvarn_cache_rocm_attend(const KvarnCacheShape& shape, const float* q, const uint16_t* k, const uint16_t* v,
                            const uint8_t* records, float* y, void* scratch, hipStream_t stream);
}
