#include "plugin.h"
#include "conformer_convolution_cuda.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t count = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with NaN, so an output that is never written cannot pass.
    void alloc(size_t n) {
        count = n;
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, 0xff, n * sizeof(T)), "cudaMemset");
    }
    void load(const lbb_case& c, const char* name, int64_t n) {
        const T* host = lbb::input<T>(c, name, n);
        alloc(size_t(n));
        check(cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(const lbb_case& c, const char* name) const {
        check(cudaMemcpy(lbb::output<T>(c, name, int64_t(count)), p, count * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
    }
};

struct State {
    int device;
    bool gate;
    int n, channels, valid = 0;
    ConformerConvolution s = {};
    Buffer<float> x, weight, bias, norm_scale, norm_shift, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        gate = !std::strcmp(c.op, "gate");
        if (!gate && std::strcmp(c.op, "convolve")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        n = p("n"), channels = p("channels");
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        x.load(c, "x", int64_t(n) * channels * (gate ? 2 : 1));
        if (gate) {
            valid = p("valid");
        } else {
            s = {channels, p("taps"), p("before"), p("silu") != 0};
            weight.load(c, "weight", int64_t(channels) * s.taps);
            bias.load(c, "bias", channels);
            if (p("norm")) norm_scale.load(c, "norm_scale", channels), norm_shift.load(c, "norm_shift", channels);
        }
        y.alloc(size_t(n) * channels);
        check(cudaStreamSynchronize(stream), "setup");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            const int failed = gate ? conformer_convolution_cuda_gate(n, channels, valid, x.p, y.p, stream)
                                    : conformer_convolution_cuda_convolve(s, n, x.p, weight.p, bias.p, norm_scale.p, norm_shift.p, y.p, stream);
            if (failed) throw std::runtime_error(conformer_convolution_cuda_error());
        }
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        y.read(c, "y");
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
