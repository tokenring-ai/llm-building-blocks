// The experts of a mixture-of-experts layer on ROCm, from strips of 16 rows: `experts` and `experts_f16` of ../../SPEC.md. All
// pointers are device memory. A call queues kernels on `stream` and returns: 0, or nonzero with the reason in
// moe_experts_strips_error(). Nothing is allocated, and nothing is read back.
//
// `gate`, `up` and `down` are not a checkpoint's bytes but what `pack` in strips.h writes from them, on the CPU, for [n][ffn][h],
// [n][ffn][h] and [n][h][ffn]; copy it to the GPU as it is. The GPU needs WMMA and 32-lane waves (RDNA3).
#pragma once
#include <hip/hip_runtime.h>

#include "strips.h"

const char* moe_experts_strips_error();  // of the last failed call on this thread

// Bytes of `scratch`: for `experts` about 9 ffn + 4 h for each pick and 5 h for each token. Two calls that may overlap need two.
size_t moe_experts_strips_scratch_bytes(int n, int k, int h, int ffn, int m, bool f16);

// y[t] = sum over j of weight[t][j] * down(silu(gate x[t]) * (up x[t])) of expert idx[t][j], or with a `limit` above 0 of
// down((limit * tanh(max(up x[t], 0) / limit))^2); `gate` is not read then. idx, weight: [m][k]; x, y: [m][h].
// f16: weights and activations are rounded to float16 first, as `experts_f16` has it.
// All pointers but idx, weight and y are aligned to 16 bytes, gate, up and down to 64. n: at most 1024. x must be finite.
int moe_experts_strips(const moe_strips::Weights& how, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
                       const int* idx, const float* weight, int k, const float* x, int m, float limit, bool f16, float* y, void* scratch,
                       hipStream_t stream);
