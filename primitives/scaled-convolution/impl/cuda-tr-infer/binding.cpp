#include "plugin.h"
#include "scaled_convolution_cuda.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Buffer {
    float* p = nullptr;
    size_t count = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with NaN, so an output that is never written cannot pass.
    void alloc(size_t n) {
        count = n;
        check(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc");
        check(cudaMemset(p, 0xff, n * sizeof(float)), "cudaMemset");
    }
    void load(const lbb_case& c, const char* name, int64_t n) {
        const float* host = lbb::input(c, name, n);
        alloc(size_t(n));
        check(cudaMemcpy(p, host, count * sizeof(float), cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(const lbb_case& c, const char* name) const {
        check(cudaMemcpy(lbb::output(c, name, int64_t(count)), p, count * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
    }
};

struct State {
    int device;
    ScaledConvolution s;
    Buffer x, history, weight, own, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const bool dynamic = !std::strcmp(c.op, "dynamic");
        if (!dynamic && std::strcmp(c.op, "static")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("m"), p("channels"), p("taps"), dynamic ? p("heads") : 0, float(lbb::param(c, "scale")), nullptr, nullptr};
        if (s.taps < 2 || s.taps > 8) throw lbb::Unsupported("2 to 8 taps");
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        x.load(c, "x", int64_t(s.m) * s.channels);
        history.load(c, "history", int64_t(s.taps - 1) * s.channels);
        weight.load(c, "weight", int64_t(s.taps) * s.channels);
        if (dynamic) own.load(c, "own", int64_t(s.m) * s.heads * s.taps);
        y.alloc(x.count);
        s.weight = weight.p;
        s.own = own.p;
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (scaled_convolution_cuda(s, x.p, history.p, y.p, stream)) throw std::runtime_error(scaled_convolution_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        y.read(c, "y");
        history.read(c, "history");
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
