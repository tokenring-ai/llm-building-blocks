// Mixtures of experts with EXL3 matrices, on NVIDIA GPUs. See ../../SPEC.md, and exl3_experts_cuda.cu for where this comes from.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// One of the three matrices of all experts, one expert after the other. `lanes` is the trellis as exl3_experts_cuda_lanes leaves it.
struct Exl3Matrices {
    const uint32_t* lanes;    // aligned to 16 bytes
    const uint16_t *suh, *svh;  // float16, aligned to 8 bytes
    int rate2;                // twice the bits a weight takes: 2, 3, 4, 5, 6, 7, 8, 10, 12, 14 or 16
};
struct Exl3Experts {
    int pool, h, ffn;  // h and ffn: multiples of 128
    Exl3Matrices gate, up, down;
    bool shared_suh;  // gate.suh and up.suh hold the same numbers, for every expert
};

// All return 0, or 1 and exl3_experts_cuda_error() says why. They only queue work into the stream.

// `count` trellises [k / 16][n / 16][8 rate2] uint16, one after the other, into the layout that the kernels read (see exl3_lanes.cuh).
// It takes the same room and is done once.
int exl3_experts_cuda_lanes(const uint16_t* trellis, int count, int n, int k, int rate2, uint32_t* lanes, cudaStream_t stream);

// Scratch for m tokens with `picks` experts each. It holds nothing between calls.
size_t exl3_experts_cuda_scratch_bytes(const Exl3Experts& e, int m, int picks, bool f16);

// y[t] = sum over j of weight[t][j] * expert idx[t][j] of x[t]. An idx that is no expert adds nothing. x is aligned to 16 bytes, no output overlaps an input.
// experts: float32, made for one token; every pick is computed by itself.
int exl3_experts_cuda(const Exl3Experts& e, const int* idx, const float* weight, int m, int picks, const float* x, float* y, void* scratch, cudaStream_t stream);
// experts_f16: made for several tokens; picks of the same expert share its decoded weights, up to 64 at a time. pool <= 512.
int exl3_experts_cuda_f16(const Exl3Experts& e, const int* idx, const float* weight, int m, int picks, const float* x, float* y, void* scratch, cudaStream_t stream);

const char* exl3_experts_cuda_error();
