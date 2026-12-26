// Mixtures of experts with EXL3 matrices, on AMD GPUs. See ../../SPEC.md, and exl3_experts_rocm.hip for where this comes from.
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

// One of the three matrices of all experts, one expert after the other, as the files have them.
struct Exl3Matrices {
    const uint16_t* trellis;    // [pool][k / 16][n / 16][8 rate2], aligned to 4 bytes
    const uint16_t *suh, *svh;  // float16, aligned to 8 bytes
    int rate2;                  // twice the bits a weight takes: 2, 3, 4, 5, 6, 7, 8, 10, 12, 14 or 16
};
struct Exl3Experts {
    int pool, h, ffn;  // pool: at most 1024; h and ffn: multiples of 128
    Exl3Matrices gate, up, down;
    bool shared_suh;  // gate.suh and up.suh hold the same numbers, for every expert
};

// Scratch for m tokens with `picks` experts each. It holds nothing between calls.
size_t exl3_experts_rocm_scratch_bytes(const Exl3Experts& e, int m, int picks);

// `experts_f16`: y[t] = sum over j of weight[t][j] * expert idx[t][j] of x[t]. An idx that is no expert adds nothing. x is aligned to 16 bytes, no
// output overlaps an input. It only queues work into the stream. Returns 0, or 1 and exl3_experts_rocm_error() says why.
int exl3_experts_rocm_f16(const Exl3Experts& e, const int* idx, const float* weight, int m, int picks, const float* x, float* y, void* scratch, hipStream_t stream);

const char* exl3_experts_rocm_error();
