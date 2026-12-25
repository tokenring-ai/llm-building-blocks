// What the two files of kernels share. Not part of the interface.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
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

namespace attention_residuals {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int attribute(cudaDeviceAttr a);  // of the current device; asked for once

void allow_shared(const void* kernel, int bytes);  // more than the usual 48 KiB; set once for a device

// cluster: blocks that can read each other's shared memory, compute capability 9.0 and later.
template <class... KArgs, class... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, int cluster, cudaStream_t stream, Args... args) {
    if (shared > 48 << 10) allow_shared((const void*)kernel, int(shared));
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = {};
    if (attribute(cudaDevAttrComputeCapabilityMajor) >= 9) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 1;
        if (cluster > 1) {
            attr[1].id = cudaLaunchAttributeClusterDimension;
            attr[1].val.clusterDim.x = cluster, attr[1].val.clusterDim.y = attr[1].val.clusterDim.z = 1;
            cfg.numAttrs = 2;
        }
    }
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

inline int up(int a, int b) { return (a + b - 1) / b; }

// The tensor cores' product of 16 tokens and 8 rows for 16 columns, added to d.
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// tiles.cu: z [reads][m][rank], z[r][t][i] = sum over j of W[r][i][j] x[r][t][j] on the tensor cores. x [reads][m][k, to a multiple of 8]
// with zeros after column k, W[r] [rank][k].
void tiles(const uint16_t* const* W, int rank, int k, const uint16_t* x, int m, int reads, float* z, void* scratch, cudaStream_t s);
size_t tiles_scratch_bytes(int m, int rank, int reads);

}  // namespace attention_residuals
