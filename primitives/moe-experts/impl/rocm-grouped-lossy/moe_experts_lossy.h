// LOSSY, for speed: the experts of a prompt in bfloat16 on ROCm, from GGUF blocks. Not within the accuracy bound of `experts` in
// ../../SPEC.md, whose formulas and layouts these are. Rounded to bfloat16 (8 significant bits), each number by itself, to the
// nearest and halves to even; there is no scale that numbers share:
//
// - x;
// - the weights, after they are decoded in float32;
// - silu(gate x) * (up x), times the pick's weight, before `down`; for IQ4_NL without the pick's weight;
// - what `down` gives for each pick, before a token's picks are added up; for IQ4_NL they are multiplied by their weights then.
//
// All sums are in float32.
//
// All pointers are device memory. A call queues kernels on `stream` and returns: 0, or nonzero with the reason in
// moe_experts_lossy_error(). Nothing is allocated, and nothing is read back. The weights are read as they lie in the GGUF file, not
// repacked. The GPU needs WMMA with bfloat16 and 32-lane waves (RDNA3).
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

const char* moe_experts_lossy_error();  // of the last failed call on this thread

// Bytes of `scratch`: about 2 (h + ffn) for each pick. Two calls that may overlap need two.
size_t moe_experts_lossy_scratch_bytes(int n, int k, int h, int ffn, int m);

// y[t] = sum over j of weight[t][j] * down(silu(gate x[t]) * (up x[t])) of expert idx[t][j], rounded as said above.
// `type` is ggml's number: 8 for Q8_0 and 20 for IQ4_NL (h and ffn multiples of 32), 12 and 13 for Q4_K and Q5_K (of 256).
// gate, up: [n][ffn][row bytes of h]; down: [n][h][row bytes of ffn]; x, y: [m][h]. n: at most 1024.
// x, y and `scratch` must be aligned to 16 bytes, gate, up and down to 2.
int moe_experts_lossy(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                      const float* weight, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream);
