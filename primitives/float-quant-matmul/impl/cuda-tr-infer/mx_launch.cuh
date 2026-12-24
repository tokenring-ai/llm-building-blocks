// How a call's kernels are launched and its work is shared out.
#pragma once
#include <algorithm>

#include "mx_common.cuh"

namespace mx_matmul {

struct Call {
    Matrix w;
    const float* x;
    int m;
    float* y;
    uint8_t* scratch;  // null: nothing runs, only `bytes` is set
    cudaStream_t stream;
    int sms;  // multiprocessors of the card
    size_t bytes = 0;
    cudaError_t error = cudaSuccess;

    template <typename... KArgs, typename... Args>
    void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, Args... args) {
        if (error != cudaSuccess || !scratch) return;
        if (shared > 32 * 1024) error = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared));
        if (error != cudaSuccess) return;
        cudaLaunchConfig_t c = {};
        c.gridDim = grid;
        c.blockDim = dim3(threads);
        c.dynamicSmemBytes = shared;
        c.stream = stream;
        cudaLaunchAttribute a[1];
        a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        a[0].val.programmaticStreamSerializationAllowed = 1;
        c.attrs = a;
        c.numAttrs = 1;
        error = cudaLaunchKernelEx(&c, kernel, static_cast<KArgs>(args)...);
    }
    uint8_t* take(size_t n) {  // of the scratch
        uint8_t* at = scratch + bytes;
        bytes += aligned_256(n);
        return at;
    }
    dim3 split_grid() const { return dim3(unsigned(std::min<size_t>((size_t(m) * w.n + 255) / 256, 4096))); }
};

void run_rounded_tiles(Call& c, Format f, const Rounded& x);  // in mx_tiles.cu

// y = the sum of the splits, in their order.
static __global__ void add_splits(const float* __restrict__ part, int splits, size_t count, float* __restrict__ y) {
    WAIT();
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        float v = part[i];
        for (int s = 1; s < splits; ++s) v += part[s * count + i];
        y[i] = v;
    }
}

}  // namespace mx_matmul
