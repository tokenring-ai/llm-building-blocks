#include "experts_q8.h"
#include "plugin.h"

#include <map>
#include <utility>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr size_t GUARD = 256;  // bytes behind each buffer that must stay as they are

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with NaN, so an output that is never written cannot pass.
    void alloc(size_t count) {
        bytes = count * sizeof(T);
        check(cudaMalloc(&p, bytes + GUARD), "cudaMalloc");
        check(cudaMemset(p, 0xff, bytes + GUARD), "cudaMemset");
    }
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(T* host) const {
        check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back");
        intact();
    }
    void intact() const {
        std::vector<uint8_t> behind(GUARD);
        check(cudaMemcpy(behind.data(), reinterpret_cast<const uint8_t*>(p) + bytes, GUARD, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : behind)
            if (b != 0xff) throw std::runtime_error("wrote behind a buffer");
    }
};

struct State {
    int device, m, n, k, h, ffn, type;
    Buffer<float> weight, x, y;
    Buffer<int> idx;
    Buffer<uint8_t> gate, up, down, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), h(int(lbb::param(c, "h"))),
          ffn(int(lbb::param(c, "ffn"))), type(int(lbb::param(c, "type"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        for (int i = 0; i < c.n_params; ++i)
            if (!std::strcmp(c.params[i].name, "act") && c.params[i].value != 0) throw lbb::Unsupported("act 0 only");
        if (n < 1 || n > 512) throw lbb::Unsupported("at most 512 experts");
        // columns and bytes of a block
        const std::map<int, std::pair<int, int>> types = {{2, {32, 18}}, {3, {32, 20}}, {6, {32, 22}}, {7, {32, 24}}, {8, {32, 34}}, {12, {256, 144}}, {13, {256, 176}}, {20, {32, 18}}};
        if (!types.count(type)) throw lbb::Unsupported("type 2, 3, 6, 7, 8, 12, 13 or 20 (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, IQ4_NL)");
        const auto [columns, block] = types.at(type);
        if (h < 1 || ffn < 1 || h % columns || ffn % columns) throw lbb::Unsupported("h and ffn must be multiples of a block's columns");
        check(cudaSetDevice(device), "cudaSetDevice");
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("needs compute capability 8.0");
        const size_t bytes = size_t(n) * h * ffn / columns * block;
        gate.load(lbb::input<uint8_t>(c, "gate", int64_t(bytes)), bytes);
        up.load(lbb::input<uint8_t>(c, "up", int64_t(bytes)), bytes);
        down.load(lbb::input<uint8_t>(c, "down", int64_t(bytes)), bytes);
        const size_t picks = size_t(m) * k;
        idx.load(lbb::input<int32_t>(c, "idx", int64_t(picks)), picks);
        weight.load(lbb::input(c, "weight", int64_t(picks)), picks);
        x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(moe_grouped_lossy_scratch_bytes(n, k, h, ffn, m));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (moe_grouped_lossy_experts(type, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream))
                throw std::runtime_error(moe_grouped_lossy_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        y.read(lbb::output(c, "y", int64_t(m) * h));
        scratch.intact();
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
