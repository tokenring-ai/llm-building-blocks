#include "ngram_memory_cuda.h"
#include "plugin.h"

#include <string>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(ngram_memory_cuda_error());
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with 0xff, which is NaN, so an output that is never written cannot pass. 64 more bytes show writes past the end.
    void alloc(size_t n) {
        bytes = n;
        check(cudaMalloc(&p, n + 64), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
        check(cudaMemset(static_cast<char*>(p) + n, 0xa5, 64), "cudaMemset");
    }
    void load(const void* host, size_t n) {
        alloc(n);
        check(cudaMemcpy(p, host, n, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(void* host) const {
        check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back");
        unsigned char after[64];
        check(cudaMemcpy(after, static_cast<char*>(p) + bytes, 64, cudaMemcpyDeviceToHost), "copy back");
        for (unsigned char b : after)
            if (b != 0xa5) throw std::runtime_error("wrote past the end of a buffer");
    }
    float* f() const { return static_cast<float*>(p); }
};

struct State {
    std::string op;
    int device, m, hc, h;
    NgramMemoryCudaGate gate = {};
    NgramMemoryCudaNormed normed = {};
    NgramMemoryCudaConv conv = {};
    Buffer streams, key, value, live, key_norm, query_norm, key_bias, value_bias, value_gain, offset, weight, conv_norm, history, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : op(c.op), device(dev) {
        if (op == "hash" || op == "lookup_norm") throw lbb::Unsupported("done on the host");
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), hc = p("hc"), h = p("h");
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto in = [&](Buffer& b, const char* name, size_t count) {
            b.load(lbb::input(c, name, int64_t(count)), count * 4);
            return b.f();
        };
        const size_t width = size_t(hc) * h;
        in(streams, "streams", m * width);
        in(key, "key", m * width);
        in(value, "value", size_t(m) * h);
        gate = {in(key_norm, "key_norm", width), in(query_norm, "query_norm", width), float(lbb::param(c, "eps")), p("zero_sign")};
        if (op != "inject_conv") live.load(lbb::input<uint8_t>(c, "live", m), m);
        if (op == "inject_norm")
            normed = {in(key_bias, "key_bias", width), in(value_bias, "value_bias", h), in(value_gain, "value_gain", h), in(offset, "offset", width)};
        if (op == "inject_conv") {
            conv.kernel = p("kernel"), conv.dilation = p("dilation");
            conv.weight = in(weight, "conv", width * conv.kernel);
            conv.norm = in(conv_norm, "conv_norm", width);
            conv.history = in(history, "history", size_t(conv.kernel - 1) * conv.dilation * width);
            scratch.alloc(size_t(m) * hc * 8);
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto* alive = static_cast<const unsigned char*>(live.p);
        for (int i = 0; i < reps; ++i) {
            if (op == "inject") check(ngram_memory_cuda_inject(streams.f(), key.f(), value.f(), alive, m, hc, h, &gate, stream));
            else if (op == "inject_norm") check(ngram_memory_cuda_inject_norm(streams.f(), key.f(), value.f(), alive, m, hc, h, &gate, &normed, stream));
            else check(ngram_memory_cuda_inject_conv(streams.f(), key.f(), value.f(), m, hc, h, &gate, &conv, scratch.f(), stream));
        }
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        streams.read(lbb::output<float>(c, "streams", int64_t(streams.bytes / 4)));
        if (op == "inject_conv") {
            history.read(lbb::output<float>(c, "history", int64_t(history.bytes / 4)));
            std::vector<char> rest(scratch.bytes);
            scratch.read(rest.data());  // for what lies behind it
        }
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
