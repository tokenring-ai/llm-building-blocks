// See dense_ffn_cuda.h. Here: which kernels take what.
#include "dense_ffn_common.cuh"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <utility>

namespace dense_ffn_cuda_impl {

int attribute(cudaDeviceAttr a) {
    static std::atomic<int> known[16][3];  // value + 1
    const int slot = a == cudaDevAttrComputeCapabilityMajor ? 0 : a == cudaDevAttrMultiProcessorCount ? 1 : a == cudaDevAttrMaxSharedMemoryPerBlockOptin ? 2 : -1;
    int device, value;
    check(cudaGetDevice(&device), "cudaGetDevice");
    const bool keep = slot >= 0 && device < 16;
    if (keep && (value = known[device][slot])) return value - 1;
    check(cudaDeviceGetAttribute(&value, a, device), "cudaDeviceGetAttribute");
    if (keep) known[device][slot] = value + 1;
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

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

int guarded(const Call& c) {
    try {
        const dff_block& b = c.b;
        need(b.type == BF16 || (!c.rounded && (b.type == Q8_0 || b.type == Q4_K || b.type == NVFP4)), "no such type here");
        need(!c.rounded || !b.norm_weight, "ffn_bf16 has no norm");
        const int group = b.type == Q4_K ? 256 : b.type == Q8_0 ? 32 : 16;
        need(b.h > 0 && b.ffn > 0 && b.h % group == 0 && b.ffn % group == 0, "h and ffn must be multiples of 16, for Q8_0 of 32, for Q4_K of 256");
        need(c.m > 0 && c.m <= 21824, "1 to 21,824 tokens a call");
        need(b.act >= DFF_SILU && b.act <= DFF_SWIGLU_OAI, "no such activation");
        uintptr_t all = uintptr_t(c.x) | uintptr_t(c.y) | uintptr_t(c.residual) | uintptr_t(c.scratch) | uintptr_t(b.norm_weight) | uintptr_t(b.token_gate), scales = 0;
        for (const dff_matrix* w : {&b.gate, &b.up, &b.down}) all |= uintptr_t(w->W), scales |= uintptr_t(w->scale8);
        need(all % 16 == 0 && (b.type != NVFP4 || scales % 4 == 0), "the pointers must be aligned to 16 bytes, those of scales to 4");
        need(attribute(cudaDevAttrComputeCapabilityMajor) >= 8, "needs compute capability 8.0 or later");
        if (rows_take(b, c.m, c.rounded)) rows(c);
        else batch(c);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace
}  // namespace dense_ffn_cuda_impl

using namespace dense_ffn_cuda_impl;

extern "C" {
const char* dense_ffn_cuda_error() { return g_err.c_str(); }

size_t dense_ffn_cuda_scratch_bytes(const dff_block* b, int m, bool rounded) {
    // fewer tokens can need more: they are multiplied in more parts
    size_t most = rows_scratch_bytes(*b, m);
    for (int t : {16, 32, 64, 128, 256})
        if (t < m) most = std::max(most, batch_scratch_bytes(*b, t, rounded));
    return std::max(most, batch_scratch_bytes(*b, m, rounded));
}

int dense_ffn_cuda(const dff_block* b, const float* x, int m, const float* residual, float* y, void* scratch, cudaStream_t stream) {
    return guarded({*b, x, residual, m, false, y, static_cast<uint8_t*>(scratch), stream});
}
int dense_ffn_cuda_bf16(const dff_block* b, const float* x, int m, const float* residual, float* y, void* scratch, cudaStream_t stream) {
    return guarded({*b, x, residual, m, true, y, static_cast<uint8_t*>(scratch), stream});
}
}
