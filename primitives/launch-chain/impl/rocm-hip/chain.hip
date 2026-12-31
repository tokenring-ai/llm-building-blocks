#include "chain.h"

namespace {
__global__ void __launch_bounds__(32) step(const uint32_t* from, uint32_t* to, uint32_t n) {
    const uint32_t i = blockIdx.x * 32 + threadIdx.x;
    to[i] = from[(uint64_t(i) * 97 + 32) % n] + 1;
}
}  // namespace

hipError_t chain_step(const uint32_t* from, uint32_t* to, uint32_t groups, hipStream_t stream) {
    (void)hipGetLastError();
    step<<<groups, 32, 0, stream>>>(from, to, groups * 32);
    return hipGetLastError();
}
