#include "plugin.h"
#include "conv_subsampling_cuda.h"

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
    ConvSubsampling s;
    Buffer<float> x, weight, bias, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (std::strcmp(c.op, "convolve")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("in"), p("out"), p("frames"), p("bins"), p("valid"), p("kernel"), p("stride"), p("pad"), p("pad_end"), p("depthwise") != 0, p("relu") != 0};
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        x.load(c, "x", int64_t(s.in) * s.frames * s.bins);
        weight.load(c, "weight", int64_t(s.out) * (s.depthwise ? 1 : s.in) * s.kernel * s.kernel);
        bias.load(c, "bias", s.out);
        const ConvSubsamplingSize to = conv_subsampling_cuda_size(s);
        y.alloc(size_t(s.out) * to.frames * to.bins);
        check(cudaStreamSynchronize(stream), "setup");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            if (conv_subsampling_cuda(s, x.p, weight.p, bias.p, y.p, stream)) throw std::runtime_error(conv_subsampling_cuda_error());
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
