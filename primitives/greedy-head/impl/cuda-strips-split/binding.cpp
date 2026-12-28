#include "plugin.h"
#include "strips_head.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void ok(int status) {
    if (status) throw std::runtime_error(strips_head_error());
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t n = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    void alloc(size_t count) {
        n = count;
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, 0xa5, n * sizeof(T)), "cudaMemset");
    }
    void load(const T* host, size_t count, size_t pad = 0) {
        alloc(count + pad);
        check(cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
    std::vector<T> read(size_t from, size_t count) const {
        std::vector<T> v(count);
        check(cudaMemcpy(v.data(), p + from, count * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
        return v;
    }
    void untouched(size_t from) const {
        const std::vector<T> v = read(from, n - from);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(v.data());
        if (std::any_of(b, b + v.size() * sizeof(T), [](uint8_t x) { return x != 0xa5; })) throw std::runtime_error("wrote past an array");
    }
};

constexpr size_t PAD = 64;  // elements after each array, which must stay as they are

struct State {
    int device, m, n, k;
    size_t size, scratch_size;
    Buffer<uint8_t> W, scratch;
    Buffer<int8_t> xq;
    Buffer<uint16_t> xd;
    Buffer<int32_t> row;
    Buffer<float> norm;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        if (std::strcmp(c.op, "argmax")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (int(lbb::param(c, "type")) != 14) throw lbb::Unsupported("only Q6_K (type 14)");
        if (m < 1 || n < 1 || k < 256 || k % 256) throw lbb::Unsupported("k must be a multiple of 256");
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("needs compute capability 8.0");
        const size_t line = size_t(k / 256) * 210;
        size = strips_head_bytes(n, k), scratch_size = strips_head_scratch_bytes(n, k);
        const uint8_t* given = lbb::input<uint8_t>(c, "W", int64_t(n * line));
        W.load(given, n * line, size - n * line + PAD), norm.alloc(n + PAD);
        {
            Buffer<uint8_t> staging;
            staging.alloc(std::max<size_t>(strips_head_tile_bytes(k), 8 << 20));
            ok(strips_head_pack(W.p, n, k, norm.p, staging.p, staging.n, nullptr));
            check(cudaDeviceSynchronize(), "pack");
        }
        compare(given, line);
        xq.load(lbb::input<int8_t>(c, "xq", int64_t(m) * k), size_t(m) * k);
        xd.load(lbb::input<uint16_t>(c, "xd", int64_t(m) * (k / 32)), size_t(m) * (k / 32));
        row.alloc(m + PAD), scratch.alloc(scratch_size + PAD);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    // Some rows, the last tile's among them, must come back as they were.
    void compare(const uint8_t* given, size_t line) {
        std::vector<int32_t> which;
        for (int r = std::max(0, n - 70); r < n; ++r) which.push_back(r);
        for (int i = 0; i < 64; ++i) which.push_back(int(int64_t(n) * i / 64));
        Buffer<int32_t> ids;
        Buffer<float> out;
        ids.load(which.data(), which.size()), out.alloc(which.size() * k);
        ok(strips_head_rows(W.p, n, k, ids.p, int(which.size()), out.p, nullptr));
        const std::vector<float> got = out.read(0, out.n);
        for (size_t i = 0; i < which.size(); ++i)
            for (int j = 0; j < k; ++j) {
                const uint8_t* b = given + which[i] * line + size_t(j / 256) * 210;
                const int c = j % 256, at = c / 128 * 64 + c % 64, bits = b[208] | b[209] << 8, e = bits >> 10 & 31, f = bits & 1023;
                const int u = (b[at] >> c % 128 / 64 * 4 & 15) | (b[128 + c / 128 * 32 + c % 32] >> c % 128 / 32 * 2 & 3) << 4;
                const float d = std::ldexp(float(e ? f + 1024 : f), (e ? e : 1) - 25) * (bits >> 15 ? -1.f : 1.f);
                if (got[i * k + j] != d * float(int8_t(b[192 + c / 16])) * float(u - 32)) throw std::runtime_error("row " + std::to_string(which[i]) + " does not unpack to what it was");
            }
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) ok(strips_head_argmax(W.p, norm.p, n, k, xq.p, xd.p, m, row.p, scratch.p, stream));
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        W.untouched(size), norm.untouched(n), row.untouched(m), scratch.untouched(scratch_size);
        const std::vector<int32_t> v = row.read(0, m);
        std::memcpy(lbb::output<int32_t>(c, "row", m), v.data(), size_t(m) * 4);
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c, device); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->run(reps); });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
