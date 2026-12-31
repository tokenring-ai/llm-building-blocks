// One token through its experts on ROCm, IQ4_NL as it lies in the GGUF file, in a single launch. Formulas and layouts: ../../SPEC.md.
// All pointers are device memory. A call queues one kernel on `stream` and returns: 0, or nonzero with the reason in
// moe_experts_one_launch_error(). Nothing is allocated, and nothing is read back.
//
// The GPU needs 32-lane waves and dot4 (RDNA3). Waves wait for others of the same launch with a lower number, which relies on
// the GPU starting workgroups in order.
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

const char* moe_experts_one_launch_error();  // of the last failed call on this thread

// Bytes of `scratch`. Two calls that may overlap need two.
size_t moe_experts_one_launch_scratch_bytes(int k, int h, int ffn);

// Once before the first call with this `scratch`, and again if k changes, something else wrote to it or a call was aborted:
// zeroes its counters. Each call leaves them zeroed.
int moe_experts_one_launch_init(void* scratch, int k, hipStream_t stream);

// y = sum over j of weight[j] * down(silu(gate x) * (up x)) of expert idx[j]. h and ffn are multiples of 32.
// gate, up: [n][ffn][h / 32 * 18], down: [n][h][ffn / 32 * 18], aligned to 2 bytes; idx, weight: [k]; x, y: [h]; scratch
// aligned to 16. An idx outside 0 .. n - 1 adds nothing.
//
// Activations (x, and silu(gate x) * (up x) * weight) are off by at most 2^-23 of the largest of their 32.
int moe_experts_one_launch(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                           const float* weight, int k, const float* x, float* y, void* scratch, hipStream_t stream);
