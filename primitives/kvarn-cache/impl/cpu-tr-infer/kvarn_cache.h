// The variance-normalised key/value cache (KVarN, kvarn_k4v2_g128) on one thread, AVX-512F/BW/VL. No
// allocation, no global state. Formulas, shapes and byte layout: ../../SPEC.md. `dim` is a power of two from
// 4 to 512. To use several threads, give each its own heads or tiles, and its own scratch.
//
// Copyright 2026 Huawei Technologies Switzerland AG
// Copyright contributors to the vLLM project
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// Modified: written for this repository around code derived from KVarN; see kvarn_cache.cpp.
#pragma once
#include <cstddef>
#include <cstdint>

namespace kvarn_cache_avx512 {

constexpr int MAX_DIM = 512;

bool available();  // this CPU has what the functions below need

size_t record_bytes(int dim);

// Both are aligned to 64 bytes.
size_t encode_scratch_bytes(int dim);
size_t decode_scratch_bytes(int dim);

// One head of one tile: float16 bits k, v [128][dim] with `stride` numbers from one position to the next
// -> a record.
void encode(const uint16_t* k, const uint16_t* v, size_t stride, int dim, uint8_t* record, void* scratch);

// The way back, to float32 with the same kind of stride.
void decode(const uint8_t* record, int dim, float* k, float* v, size_t stride, void* scratch);

struct Shape {
    int m, n;             // queries, positions in the cache; the queries are those of the last m
    int heads, kv_heads;  // query heads, heads of the cache
    int dim;
    int window;  // positions a token sees, its own included; 0: all
    int ring;    // rows of the ring in the plain part, a multiple of 128
    float scale;
};

size_t attend_scratch_bytes(const Shape& s);  // aligned to 64 bytes

// q [m][heads][dim], k and v [128 + ring][kv_heads][dim], records [tiles][kv_heads][record_bytes]
// -> y [m][heads][dim], for the query heads of the cache heads first_kv .. first_kv + count_kv - 1.
// Subnormal float32 numbers count as zero.
void attend(const Shape& s, const float* q, const uint16_t* k, const uint16_t* v, const uint8_t* records, float* y,
            void* scratch, int first_kv, int count_kv);

}  // namespace kvarn_cache_avx512
