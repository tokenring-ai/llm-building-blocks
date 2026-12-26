// From this repository's moe-experts/cuda-tr-infer (MIT, copyright Mark Dierolf): dependent launches, scratch and errors.
#pragma once
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

// The first statement of every kernel launched with `launch`: waits for the kernel before it in the stream, whose
// writes are then visible, and lets the next one be placed on the card.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define WAIT_FOR_PREVIOUS()                                             \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define WAIT_FOR_PREVIOUS() \
    do {                    \
    } while (0)
#endif

namespace exl3_slender {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Card {
    int major = 0, minor = 0, sms = 0;
};
inline Card card() {
    int device = 0;
    Card c;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&c.major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
    check(cudaDeviceGetAttribute(&c.minor, cudaDevAttrComputeCapabilityMinor, device), "cudaDeviceGetAttribute");
    check(cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
    return c;
}

// A kernel that may be placed on the card while the one before it still runs (compute capability 9.0 and later).
template <class... P, class... A>
void launch(const Card& c, void (*kernel)(P...), dim3 grid, unsigned threads, size_t shared, cudaStream_t stream, A... args) {
    if (shared > 48 * 1024)
        check(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)),
              "cudaFuncSetAttribute");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attribute;
    cfg.numAttrs = c.major >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<P>(args)...), "launch");
}

inline thread_local char error_text[256];
template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error_text, sizeof error_text, "%s", e.what());
        return 1;
    }
}

// Hands out pieces of a buffer, each aligned to 256 bytes. With base 0 it only counts.
struct Pieces {
    uintptr_t base;
    size_t used = 0;
    template <class T>
    T* take(size_t count) {
        T* p = reinterpret_cast<T*>(base + used);
        used += (count * sizeof(T) + 255) / 256 * 256;
        return p;
    }
};

__device__ __forceinline__ bool in_pool(int expert, int n) { return unsigned(expert) < unsigned(n); }

}  // namespace exl3_slender
