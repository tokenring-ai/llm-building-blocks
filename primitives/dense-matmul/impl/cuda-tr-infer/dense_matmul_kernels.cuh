// What the three files of kernels share. Not part of the interface.
#pragma once
#include "dense_matmul_cuda.h"

#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

#define UNROLL _Pragma("unroll")

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT waits for that one's writes and then lets the
// next one in. On older cards both compile to a plain launch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif

namespace dense_matmul_cuda {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int attribute(cudaDeviceAttr a);  // of the current device; asked for once

void allow_shared(const void* kernel, int bytes);  // more than the usual 48 KiB; set once for a device

template <class... KArgs, class... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, cudaStream_t stream, Args... args) {
    if (shared > 48 << 10) allow_shared((const void*)kernel, int(shared));
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = attribute(cudaDevAttrComputeCapabilityMajor) >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

inline int up(int a, int b) { return (a + b - 1) / b; }

// dense_matmul_rows.cu
void rows_f32(const dm_matrix& w, const float* x, int m, bool rounded, float* y, size_t ldy, cudaStream_t s);
void rows_bf16(const dm_matrix& w, const float* x, int m, float* y, size_t ldy, cudaStream_t s);  // m <= 8, k a multiple of 8

// dense_matmul_tiles.cu: x rounded to `parts` bfloat16, 1 or 3, on the tensor cores
void tiles(const dm_matrix& w, const float* x, int m, int parts, float* y, size_t ldy, void* scratch, cudaStream_t s);
size_t tiles_scratch_bytes(const dm_matrix& w, int m, int parts);

}  // namespace dense_matmul_cuda
