#include "plugin.h"
#include "encoder_attention_cuda.h"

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
    int device, n, heads;
    bool attend;
    EncoderRotation r = {};
    EncoderAttentionShape s = {};
    Buffer<float> x, freq, q, k, v, y;
    Buffer<int32_t> pos, begin, end;
    Buffer<uint8_t> scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), attend(!std::strcmp(c.op, "attend")) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (!attend && std::strcmp(c.op, "rotate")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        n = p("n"), heads = p("heads");
        const int dim = p("dim");
        if (attend && dim > 128) throw lbb::Unsupported("heads of at most 128 channels");
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        const int64_t count = int64_t(n) * heads * dim;
        if (attend) {
            s = {n, heads, dim, float(lbb::param(c, "scale"))};
            q.load(c, "q", count);
            k.load(c, "k", count);
            v.load(c, "v", count);
            if (p("ranges")) begin.load(c, "begin", n), end.load(c, "end", n);
            y.alloc(size_t(count));
            scratch.alloc(encoder_attention_cuda_scratch_bytes(s));
        } else {
            r = {dim, p("sections"), p("adjacent"), p("split")};
            x.load(c, "x", count);
            pos.load(c, "pos", int64_t(n) * 2);
            freq.load(c, "freq", dim / 2);
        }
        check(cudaStreamSynchronize(stream), "setup");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            const int failed = attend ? encoder_attention_cuda_attend(s, q.p, k.p, v.p, begin.p, end.p, y.p, scratch.p, stream)
                                      : encoder_attention_cuda_rotate(r, n, heads, pos.p, freq.p, x.p, stream);
            if (failed) throw std::runtime_error(encoder_attention_cuda_error());
        }
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        attend ? y.read(c, "y") : x.read(c, "x");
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
