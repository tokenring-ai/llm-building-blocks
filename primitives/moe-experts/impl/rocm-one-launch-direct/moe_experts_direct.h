// One token through its experts on an AMD GPU, IQ4_NL as it lies in the GGUF file, in a single launch that does not go through HIP.
// Formulas and layouts: ../../SPEC.md. The kernel is moe_experts_kernel.cpp, compiled by clang alone:
//   clang++ -x c++ --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -O3 -std=c++17 -nogpulib -ffp-contract=fast moe_experts_kernel.cpp -o kernel.co
// amd_direct.h says which GPUs it runs on, how it goes together with HIP, and what is dangerous.
//
// Waves wait for others of the same launch with a lower number, which relies on the GPU starting workgroups in order.
#pragma once
#include "amd_direct.h"

constexpr const char* MOE_EXPERTS_KERNEL = "moe_experts_one_launch";  // its name, for Gpu::load

size_t moe_experts_direct_scratch_bytes(int k, int h, int ffn);

// Bytes at the start of `scratch` that have to be zero before the first call, and again if k changes, something else wrote to
// it or a call was aborted. Each call leaves them zeroed.
size_t moe_experts_direct_counter_bytes(int k);

// Queues y = sum over j of weight[j] * down(silu(gate x) * (up x)) of expert idx[j], after all that was launched on `gpu` before. That
// wait is necessary: two calls at once with one `scratch` would wait for each other for ever. Throws amd_direct::Error.
//
// All pointers are memory of the GPU, from Gpu::alloc or from HIP. h and ffn are multiples of 32.
// gate, up: [n][ffn][h / 32 * 18], down: [n][h][ffn / 32 * 18], aligned to 2 bytes; idx, weight: [k]; x, y: [h]; scratch
// aligned to 16. An idx outside 0 .. n - 1 adds nothing.
//
// Activations (x, and silu(gate x) * (up x) * weight) are off by at most 2^-23 of the largest of their 32.
void moe_experts_direct(amd_direct::Gpu& gpu, const amd_direct::Kernel& kernel, const uint8_t* gate, const uint8_t* up, const uint8_t* down,
                        int n, int h, int ffn, const int* idx, const float* weight, int k, const float* x, float* y, void* scratch);
