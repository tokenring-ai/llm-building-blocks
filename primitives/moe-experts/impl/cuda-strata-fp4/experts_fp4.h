// Mixture-of-experts on CUDA with NVFP4 weights and activations rounded to NVFP4 too. LOSSY: an approximation of the operation
// `experts` of ../../SPEC.md, whose formulas it has. For batches, where tokens share experts.
//
// What is rounded: x, and silu(gate x) * (up x), to 4-bit E2M1 codes. Each 64 columns share a float32 scale (their largest
// magnitude / 2688) and each 16 an E4M3 scale. No calibration is needed; the operation `experts_quant` is the other way, with a
// static scale of each expert from the checkpoint and bfloat16 between the products.
//
// All pointers are device memory; packed and scratch aligned to 256 bytes. Each call queues kernels on `stream` and returns 0,
// or nonzero with the reason in moe_strata_fp4_error(). Two calls that may overlap need two scratch buffers.
// Needs compute capability 12.x and a build for 120a (or 121a).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

const char* moe_strata_fp4_error();  // of the last failed call on this thread

// Once for a layer: gate, up and down, their scales and their global scales (which divide), as in the SPEC -> `packed`, of about
// the same size. h: a multiple of 256; ffn: of 128. n: at most 512.
size_t moe_strata_fp4_packed_bytes(int n, int h, int ffn);
int moe_strata_fp4_pack(const uint8_t* const w[3], const uint8_t* const scale[3], const float* const global[3], int n, int h, int ffn,
                        void* packed, cudaStream_t stream);

// idx, weight: [m][k]; x, y: [m][h].
size_t moe_strata_fp4_scratch_bytes(int n, int k, int h, int ffn, int m);
int moe_strata_fp4_experts(const void* packed, int n, int h, int ffn, const int* idx, const float* weight, int k, const float* x, int m,
                           float* y, void* scratch, cudaStream_t stream);
