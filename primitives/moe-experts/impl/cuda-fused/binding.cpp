#include "moe_step.h"
#include "plugin.h"

#include <string>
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
    int device, m;
    moe_step_layer layer = {};
    moe_step_choice choice = {};
    Buffer<float> router, bias, x, shared, shared_gate, weight, y;
    Buffer<int> idx;
    struct Stack {
        Buffer<uint8_t> data, scale;
        Buffer<float> global;
    } gate, up, down;
    Buffer<uint8_t> scratch, counters;
    cudaStream_t stream = nullptr;

    void load(Stack& s, moe_step_stack& to, const lbb_case& c, const std::string& name, int rows, int k) {
        const size_t blocks = size_t(layer.n) * rows * k / 256;  // of 256 weights; there are at least 32 x 32 weights
        const size_t size = layer.type == 8 ? 272 : layer.type == 12 ? 144 : layer.type == 14 ? 210 : 128, bytes = blocks * size;
        s.data.load(lbb::input<uint8_t>(c, name.c_str(), int64_t(bytes)), bytes);
        if (layer.type == 100) {
            s.scale.load(lbb::input<uint8_t>(c, (name + "_scale").c_str(), int64_t(blocks * 16)), blocks * 16);
            s.global.load(lbb::input(c, (name + "_global").c_str(), layer.n), layer.n);
        }
        to = {s.data.p, s.scale.p, s.global.p};
    }
    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (std::strcmp(c.op, "step")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        const int n = param("n"), h = param("h"), ffn = param("ffn"), type = param("type"), k = param("k"), score = param("score"), with = param("shared");
        if (n > 512) throw lbb::Unsupported("at most 512 experts");
        if (type != 8 && type != 12 && type != 14 && type != 100) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 14 (Q6_K) or 100 (NVFP4)");
        const int block = type == 12 || type == 14 ? 256 : 32;
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h and ffn: multiples of 32, or of 256 for Q4_K and Q6_K");
        if (score != 0 && score != 1) throw lbb::Unsupported("score 0 (softmax) or 1 (sigmoid)");
        if (k < 1 || k > n) throw lbb::Unsupported("k from 1 to n");
        if (with < 0 || with > 2) throw lbb::Unsupported("shared from 0 to 2");
        check(cudaSetDevice(device), "cudaSetDevice");
        layer.type = type, layer.n = n, layer.h = h, layer.ffn = ffn;
        choice = {k, score, lbb::param(c, "norm") != 0, float(lbb::param(c, "eps")), float(lbb::param(c, "scale"))};
        router.load(lbb::input(c, "router", int64_t(n) * h), size_t(n) * h);
        bias.load(lbb::input(c, "bias", n), n);
        layer.router = router.p, layer.bias = bias.p;
        load(gate, layer.gate, c, "gate", ffn, h);
        load(up, layer.up, c, "up", ffn, h);
        load(down, layer.down, c, "down", h, ffn);
        x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
        if (with) shared.load(lbb::input(c, "shared", int64_t(m) * h), size_t(m) * h);
        if (with == 2) shared_gate.load(lbb::input(c, "shared_gate", h), h);
        layer.shared_gate = shared_gate.p;
        idx.alloc(size_t(m) * k);
        weight.alloc(size_t(m) * k);
        y.alloc(size_t(m) * h);
        scratch.alloc(moe_step_scratch_bytes(&layer, k, m));
        counters.alloc(moe_step_counter_bytes(m));
        check(cudaMemset(counters.p, 0, counters.bytes), "cudaMemset");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (moe_step(&layer, &choice, x.p, shared.p, m, idx.p, weight.p, y.p, scratch.p, counters.p, stream)) throw std::runtime_error(moe_step_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        idx.read(lbb::output<int32_t>(c, "idx", int64_t(m) * choice.k));
        weight.read(lbb::output(c, "weight", int64_t(m) * choice.k));
        y.read(lbb::output(c, "y", int64_t(m) * layer.h));
        scratch.intact();
        counters.intact();
        std::vector<uint8_t> left(counters.bytes);
        check(cudaMemcpy(left.data(), counters.p, left.size(), cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : left)
            if (b) throw std::runtime_error("left a counter that is not zero");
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
