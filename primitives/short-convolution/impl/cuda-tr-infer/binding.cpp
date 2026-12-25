#include "plugin.h"
#include "short_convolution_cuda.h"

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
    ShortConvolution a{};
    BlockConvolution b{};
    ShortConvolutionForm form = ShortConvolutionForm::silu;
    bool block;
    Buffer<float> in, history, weight, own, y;
    Buffer<int32_t> segment;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const std::string op = c.op;
        block = op == "block";
        if (op == "silu_bf16") form = ShortConvolutionForm::silu_bf16;
        else if (op == "gated") form = ShortConvolutionForm::gated;
        else if (op != "silu" && !block) throw lbb::Unsupported("no operation " + op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const int m = p("m"), channels = p("channels"), taps = p("taps");
        const int64_t numbers = int64_t(m) * channels;
        if (taps < (block ? 1 : 2) || taps > 8) throw lbb::Unsupported("too few or too many taps");
        if (m > (block ? 65535 : 524280) || (block && channels > 32768)) throw lbb::Unsupported("too many tokens or channels");
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        y.alloc(size_t(numbers));
        if (block) {
            const int group = p("group"), sides = p("sides");
            in.load(c, "x", numbers);
            weight.load(c, "weight", int64_t(sides) * taps * channels);
            own.load(c, "own", int64_t(m) * sides * taps * (channels / group));
            segment.load(c, "segment", m);
            b = {m, channels, taps, group, sides, p("side"), weight.p, own.p, segment.p};
            return;
        }
        if (form == ShortConvolutionForm::gated) in.load(c, "bcx", 3 * numbers);
        else in.load(c, "x", numbers);
        history.load(c, "history", int64_t(taps - 1) * channels);
        weight.load(c, "weight", int64_t(taps) * channels);
        a = {m, channels, taps, weight.p};
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (block ? block_convolution_cuda(b, in.p, y.p, stream) : short_convolution_cuda(form, a, in.p, history.p, y.p, stream))
                throw std::runtime_error(short_convolution_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        y.read(c, "y");
        if (!block) history.read(c, "history");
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
