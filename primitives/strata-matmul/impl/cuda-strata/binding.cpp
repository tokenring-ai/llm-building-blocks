// SPDX-License-Identifier: MIT
#include <string>

#include "plugin.h"
#include "sk_cuda.h"

namespace {
namespace sk = strata_sk;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Buffer {
    T* p = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with ones: NaN as a float, -1 as an integer.
    void alloc(size_t n) {
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, 0xff, n * sizeof(T)), "cudaMemset");
    }
    void load(const T* host, size_t n) {
        alloc(n);
        check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
};

const lbb_tensor& tensor(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_inputs; ++i)
        if (!std::strcmp(c.inputs[i].name, name)) return c.inputs[i];
    throw std::runtime_error(std::string("missing tensor ") + name);
}

struct State {
    int device, m, n, k, code = 0;
    bool single, a8;
    size_t outputs;
    Buffer<uint8_t> W, scratch;
    Buffer<float> x, y, weight;
    Buffer<int64_t> at;
    Buffer<int32_t> codes, idx;
    Buffer<uint16_t> s;
    sk::Experts table{};
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const std::string op = c.op;
        single = op == "mul" || op == "mul_a8";
        a8 = op == "mul_a8" || op == "experts_a8";
        if (!single && op != "experts" && op != "experts_a8") throw lbb::Unsupported("no operation " + op);
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("needs compute capability 8.0");
        size_t bytes;
        if (single) {
            code = int(lbb::param(c, "code"));
            if (!sk::block_bytes(code)) throw lbb::Unsupported("a code of 0 to 8");
            if (k < 1 || k % 128 || int64_t(n) * k % 256) throw lbb::Unsupported("k is a multiple of 128, the matrix of 256 weights");
            const size_t size = size_t(n) * k / 256 * sk::block_bytes(code);
            W.load(lbb::input<uint8_t>(c, "W", int64_t(size)), size);
            x.load(lbb::input(c, "x", int64_t(m) * k), size_t(m) * k);
            outputs = size_t(m) * n;
            bytes = sk::mul_scratch_bytes(k, m);
        } else {
            const int h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn"));
            if (h < 1 || h % 128 || ffn < 1 || ffn % 128 || int64_t(h) * ffn % 256) throw lbb::Unsupported("h and ffn are multiples of 128");
            if (n > sk::kMaxExperts) throw lbb::Unsupported("at most 4096 experts");
            const lbb_tensor& w = tensor(c, "W");
            const int64_t* host_at = lbb::input<int64_t>(c, "at", 2 * int64_t(n));
            const int32_t* host_codes = lbb::input<int32_t>(c, "codes", 2 * int64_t(n));
            for (int i = 0; i < 2 * n; ++i) {
                const int64_t size = int64_t(h) * ffn / 256 * (2 - i % 2) * sk::block_bytes(host_codes[i]);
                if (!size) throw lbb::Unsupported("a code of 0 to 8");
                if (host_at[i] < 0 || host_at[i] % 2 || host_at[i] + size > w.count) throw std::runtime_error("an expert lies outside W");
            }
            const int64_t places = int64_t(m) * k;
            const int32_t* host_idx = lbb::input<int32_t>(c, "idx", places);
            for (int64_t i = 0; i < places; ++i)
                if (host_idx[i] < 0 || host_idx[i] >= n) throw std::runtime_error("no such expert");
            W.load(lbb::input<uint8_t>(c, "W", w.count), size_t(w.count));
            at.load(host_at, 2 * size_t(n)), codes.load(host_codes, 2 * size_t(n));
            idx.load(host_idx, size_t(places)), weight.load(lbb::input(c, "weight", places), size_t(places));
            if (lbb::param(c, "scaled")) s.load(lbb::input<uint16_t>(c, "s", int64_t(n) * ffn), size_t(n) * ffn);
            for (int i = 0; i < 2 * n; ++i) table.formats[i % 2] |= 1u << host_codes[i];
            table.W = W.p, table.at = at.p, table.codes = codes.p, table.s = s.p;
            table.n = n, table.h = h, table.ffn = ffn;
            x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
            outputs = size_t(m) * h;
            bytes = sk::experts_scratch_bytes(table, m, k);
        }
        scratch.alloc(bytes), y.alloc(outputs);
        check(sk::prepare(), "prepare");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            check(single ? sk::mul(code, W.p, n, k, x.p, m, y.p, a8, scratch.p, stream)
                         : sk::experts(table, idx.p, weight.p, k, x.p, m, y.p, a8, scratch.p, stream), "launch");
        }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output(c, "y", int64_t(outputs)), y.p, outputs * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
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
