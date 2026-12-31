// One step of the chain as a HIP kernel. Formula: ../../SPEC.md. Queues it on `stream` and returns 0, or HIP's error.
#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>

// from, to: [groups * 32], device memory
hipError_t chain_step(const uint32_t* from, uint32_t* to, uint32_t groups, hipStream_t stream);
