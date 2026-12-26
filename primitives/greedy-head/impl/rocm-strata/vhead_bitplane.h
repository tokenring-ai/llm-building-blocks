// vhead_bitplane.h - exact 2-stage bit-plane LM head: the row with the largest logit, without computing all logits.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// From Strata (https://github.com/Niko1221/Strata), engine/include/strata/kernels/vhead_bitplane.hpp at 464a7bde8c67; changed for
// llm-building-blocks as described in vhead_bitplane.hip.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct BitplaneHeadHandle;

/// True when the current ROCm device has the matrix instructions used (RDNA3 and RDNA4: gfx11xx, gfx1200 and gfx1201).
bool vhead_bitplane_supported();

/// Builds the 4-bit view of a matrix in device memory, [n_out][n_in] in GGUF's Q8_0 (ggml_type 8), Q4_K (12), Q5_K (13) or
/// Q6_K (14). n_in must be a multiple of 256. The matrix itself must stay where it is: the second stage reads it.
/// Waits for the device. Returns nullptr if unsupported or out of memory.
BitplaneHeadHandle* vhead_bitplane_create(int ggml_type, const void* d_weights, int n_in, int n_out);

/// Frees the handle's device memory. Safe on nullptr. No call may still be running.
void vhead_bitplane_destroy(BitplaneHeadHandle* h);

/// Device memory held by `h`, in bytes, besides the matrix.
size_t vhead_bitplane_bytes(const BitplaneHeadHandle* h);

/// The row with the largest product for each of T tokens; the lowest row of equal ones. More than 64 tokens run 64 at a time.
/// `x_q8_1`, in device memory: T rows of n_in / 32 blocks of 36 bytes, each { float16 scale, float16 unused, int8 codes[32] }.
/// `out_tokens`, in device memory: T row numbers. The handle holds the scratch memory, so one call at a time for each handle.
/// `stream` is a hipStream_t; the call does not wait for it. Returns false if a launch failed.
bool vhead_bitplane_argmax(BitplaneHeadHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream);

}  // namespace strata::kernels
