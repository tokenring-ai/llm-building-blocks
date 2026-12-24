// See dense_matmul_cuda.h. Here: which kernel takes what.
#include "dense_matmul_kernels.cuh"

#include <atomic>
#include <map>
#include <mutex>
#include <utility>

namespace dense_matmul_cuda {

int attribute(cudaDeviceAttr a) {
    static std::atomic<int> known[16][3];  // value + 1
    const int slot = a == cudaDevAttrComputeCapabilityMajor ? 0 : a == cudaDevAttrComputeCapabilityMinor ? 1 : 2;
    int device, value;
    check(cudaGetDevice(&device), "cudaGetDevice");
    if (slot < 2 || a == cudaDevAttrMultiProcessorCount)
        if (device < 16 && (value = known[device][slot])) return value - 1;
    check(cudaDeviceGetAttribute(&value, a, device), "cudaDeviceGetAttribute");
    if (device < 16 && (slot < 2 || a == cudaDevAttrMultiProcessorCount)) known[device][slot] = value + 1;
    return value;
}

void allow_shared(const void* kernel, int bytes) {
    static std::mutex mutex;
    static std::map<std::pair<const void*, int>, int> known;
    int device;
    check(cudaGetDevice(&device), "cudaGetDevice");
    const std::lock_guard<std::mutex> lock(mutex);
    int& have = known[{kernel, device}];
    if (have >= bytes) return;
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), "shared memory");
    have = bytes;
}

namespace {

thread_local std::string g_err;

int guard(const dm_matrix* w, const float* x, int m, size_t ldy, const void* scratch, bool rounded,
          void (*run)(const dm_matrix&, const float*, int, float*, size_t, void*, cudaStream_t),
          float* y, cudaStream_t s) {
    try {
        if (w->type != DM_BF16 && (rounded || (w->type != DM_F32 && w->type != DM_F16))) throw std::runtime_error("no such type here");
        if (w->n < 1 || w->k < 1 || m < 1 || ldy < size_t(w->n)) throw std::runtime_error("bad sizes");
        if (((uintptr_t)w->W | (uintptr_t)x | (uintptr_t)scratch) & 15) throw std::runtime_error("W, x and scratch must be aligned to 16 bytes");
        if (attribute(cudaDevAttrComputeCapabilityMajor) < 8) throw std::runtime_error("needs compute capability 8.0 or later");
        run(*w, x, m, y, ldy, const_cast<void*>(scratch), s);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

// Whether the tensor cores are faster, as measured on compute capability 12.0. They need two or three launches, about
// 7 to 10 us, however small the product is. And within one instruction they cut off the smaller of 16 products, which so few rows show.
bool on_tensor_cores(const dm_matrix& w, int m, bool rounded) {
    const size_t outputs = size_t(m) * w.n, work = outputs * w.k;
    if (w.n < 16) return false;
    if (rounded) return m > 8 || w.k % 8 || (m > 1 && work > size_t(1) << 24);
    if (w.type != DM_BF16 || w.k % 8 || m == 1 || attribute(cudaDevAttrComputeCapabilityMajor) != 12) return false;
    if (w.k < 256) return m > 16 && m <= 96 && outputs >= size_t(1) << 17;
    return w.k >= 4096 || (w.k >= 1024 && m > 16) || work >= size_t(1) << 25;
}

}  // namespace
}  // namespace dense_matmul_cuda

using namespace dense_matmul_cuda;

extern "C" {
const char* dense_matmul_cuda_error() { return g_err.c_str(); }

size_t dense_matmul_cuda_scratch_bytes(const dm_matrix* w, int m) { return w->type == DM_BF16 ? tiles_scratch_bytes(*w, m, 3) : 16; }

int dense_matmul_cuda_mul(const dm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guard(w, x, m, ldy, scratch, false, [](const dm_matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t s) {
        if (on_tensor_cores(w, m, false)) tiles(w, x, m, 3, y, ldy, scratch, s);
        else rows_f32(w, x, m, false, y, ldy, s);
    }, y, stream);
}

int dense_matmul_cuda_mul_bf16(const dm_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guard(w, x, m, ldy, scratch, true, [](const dm_matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t s) {
        if (on_tensor_cores(w, m, true)) tiles(w, x, m, 1, y, ldy, scratch, s);
        else if (m <= 8 && w.k % 8 == 0) rows_bf16(w, x, m, y, ldy, s);
        else rows_f32(w, x, m, true, y, ldy, s);
    }, y, stream);
}
}
