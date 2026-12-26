// The whole read of hyper-connections with channel gates and Q8_0 weights on ROCm: read_q8 and post_read_q8 of ../../SPEC.md.
// For a few tokens at a time: from about four on, the separate steps are as fast or faster.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {
const char* hyper_connections_slender_error();  // of the last failed call on this thread

// A Q8_0 matrix [n][k] as it lies in a GGUF file -> the same bytes in another order, which the kernels read: first all codes
// [n][k], then all float16 scales [n][k / 32]. n k / 32 * 34 bytes, both of them. `packed` must be aligned to 16 bytes and must not
// overlap `gguf`, which must be at an even address. Once for a matrix.
int hyper_connections_slender_pack(const uint8_t* gguf, int n, int k, uint8_t* packed, hipStream_t stream);

// Bytes of `scratch`, whatever the number of tokens.
size_t hyper_connections_slender_scratch_bytes(int hc, int h, int rank);

// read_q8; with y and post not null, post_read_q8, which changes `streams`. down [rank][hc h], up [hc h][rank] and inject [hc][hc h]
// are packed. m tokens in passes of up to four, two dispatches each. hc is 1 to 8, h a multiple of 32 up to 16384, rank a multiple of 32 up to
// 1024. All pointers are device memory aligned to 16 bytes; next_post must not be the same memory as post. Two calls that may
// overlap need two scratch buffers.
int hyper_connections_slender_read(float* streams, const float* y, const float* post, const float* norms, const uint8_t* inject,
                                   const uint8_t* down, const uint8_t* up, int m, int hc, int h, int rank, float rms_eps, float* x,
                                   float* next_post, void* scratch, hipStream_t stream);
}
