// See integer_matmul.h.
#include "integer_launch.cuh"

namespace integer_matmul {
namespace {

thread_local const char* message = "";

int fail(const char* what) {
    message = what;
    return 1;
}

struct A8 {
    Rounding act = DYNAMIC;
    float scale = 1;
    int zero = 0;
};

// With `bytes`, only counts the scratch.
int call(Operation op, const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream, A8 a, size_t* bytes) {
    if (!supported(l)) return fail("no such layout");
    if (m < 1 || m > 65528) return fail("1 to 65,528 tokens a call");
    if (op == MUL_A8 && (l.format != CT_INT8 || l.zeros || l.group != l.k || l.k > 65536)) return fail("mul_a8 is for int8 weights with one scale a row, no zero points and at most 65,536 columns");
    if (!bytes) {
        if (!packed || !x || !y || !scratch) return fail("a null pointer");
        if ((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15) return fail("packed, x and scratch must be aligned to 16 bytes");
    }
    const Strips s(l);
    Matrix w;
    w.codes = packed + s.codes, w.scales = packed + s.scales, w.offsets = packed + s.offsets;
    w.n = l.n, w.k = l.k, w.groups = s.groups, w.group = l.group;
    w.shift = -1;
    for (int i = 5; i < 31; ++i)
        if (l.group == 1 << i) w.shift = i;
    w.zero_bits = s.zero_bits, w.add = s.add, w.number = l.scale_type, w.offset = s.offset, w.is_signed = s.is_signed;
    Call c{w, l.order, reinterpret_cast<const int*>(packed), x, m, y, bytes ? nullptr : static_cast<uint8_t*>(scratch), stream,
           reinterpret_cast<const int*>(packed + s.sums), 0, false};
    int device = 0, major = 0;
    c.error = cudaGetDevice(&device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    c.dependent = major >= 9;
    if (c.error == cudaSuccess) {
        if (op == MUL_A8) run_a8(c, a.act, a.scale, a.zero);
        else if (op == MUL_F16 || (op == MUL && m >= tiles_from(l.bits))) run_tiles(c, op, l.bits);
        else run_few(c, op, l.bits);
    }
    if (c.error != cudaSuccess) return fail(cudaGetErrorString(c.error));
    if (bytes) *bytes = std::max<size_t>(c.bytes, 1);
    return 0;
}

}  // namespace

const char* integer_matmul_error() { return message; }

size_t scratch_bytes(Operation op, const Layout& l, int m) {
    size_t bytes = 0;
    return call(op, l, nullptr, nullptr, m, nullptr, nullptr, nullptr, {}, &bytes) ? 0 : bytes;
}
int mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(MUL, l, packed, x, m, y, scratch, stream, {}, nullptr);
}
int mul_q8x1_offset(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(MUL_Q8X1_OFFSET, l, packed, x, m, y, scratch, stream, {}, nullptr);
}
int mul_q8x2(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(MUL_Q8X2, l, packed, x, m, y, scratch, stream, {}, nullptr);
}
int mul_f16(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(MUL_F16, l, packed, x, m, y, scratch, stream, {}, nullptr);
}
int mul_a8(const Layout& l, const uint8_t* packed, Rounding act, const float* x, int m, float x_scale, int x_zero, float* y, void* scratch,
           cudaStream_t stream) {
    return call(MUL_A8, l, packed, x, m, y, scratch, stream, {act, x_scale, x_zero}, nullptr);
}

}  // namespace integer_matmul
