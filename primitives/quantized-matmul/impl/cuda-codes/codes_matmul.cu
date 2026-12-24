#include "codes_launch.cuh"

#include <cstdio>

using namespace gguf_codes;

namespace {
thread_local char message[256];

int fail(const char* what) {
    std::snprintf(message, sizeof message, "%s", what);
    return 1;
}

int call(int digits, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream, size_t* bytes) {
    if (!block_bytes(type)) return fail("a type that is not supported");
    if (n < 1 || k < 1 || m < 1 || m > 65528) return fail("sizes must be positive, and at most 65,528 tokens a call");
    if (k % block_columns(type)) return fail("k is not a whole number of blocks");
    if (!bytes) {
        if (!W || !x || !y || !scratch) return fail("a null pointer");
        if ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15) return fail("W, x and scratch must be aligned to 16 bytes");
    }
    Call c{W, n, k, x, m, y, static_cast<uint8_t*>(scratch), stream, digits, 0, false};
    int device = 0, major = 0;
    c.error = cudaGetDevice(&device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    c.dependent = major >= 9;
    if (c.error == cudaSuccess) run_legacy(type, c) || run_k_few_bits(type, c) || run_k_more_bits(type, c) || run_iq_grids(type, c) || run_iq_values(type, c);
    if (c.error != cudaSuccess) return fail(cudaGetErrorString(c.error));
    if (bytes) *bytes = c.bytes;
    return 0;
}

size_t bytes(int digits, int type, int n, int k, int m) {
    size_t b = 0;
    return call(digits, type, nullptr, n, k, nullptr, m, nullptr, nullptr, nullptr, &b) ? 0 : b;
}
}  // namespace

extern "C" {
const char* codes_matmul_error() { return message; }
size_t codes_matmul_row_bytes(int type, int k) { return block_bytes(type) && k > 0 && k % block_columns(type) == 0 ? size_t(k / block_columns(type)) * block_bytes(type) : 0; }
size_t codes_matmul_q8x1_scratch_bytes(int type, int n, int k, int m) { return bytes(1, type, n, k, m); }
size_t codes_matmul_q8x2_scratch_bytes(int type, int n, int k, int m) { return bytes(2, type, n, k, m); }
size_t codes_matmul_f16_scratch_bytes(int type, int n, int k, int m) { return bytes(0, type, n, k, m); }
int codes_matmul_q8x1(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(1, type, W, n, k, x, m, y, scratch, stream, nullptr);
}
int codes_matmul_q8x2(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(2, type, W, n, k, x, m, y, scratch, stream, nullptr);
}
int codes_matmul_f16(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(0, type, W, n, k, x, m, y, scratch, stream, nullptr);
}
}
