#include "per_layer_embedding_cuda.h"
#include "plugin.h"

#include <string>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(per_layer_embedding_cuda_error());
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
    int device, m = 0, layers = 0, dim = 0, layer = 0, hidden = 0;  // `dim` is h for add
    float eps = 0, scale = 0;
    bool table = false;
    Buffer projected, rows, gain, in, x, out;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : op(c.op), device(dev) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto load = [&](Buffer& b, const char* name, size_t count) { b.load(lbb::input(c, name, int64_t(count)), count * 4); };
        m = p("m");
        if (op == "add") {
            dim = p("h"), eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
            load(x, "x", size_t(m) * dim);
            load(in, "y", size_t(m) * dim);
            load(gain, "norm", dim);
        } else {
            layers = p("layers"), dim = p("dim");
            const size_t all = size_t(m) * layers * dim;
            if (op == "gate") {
                layer = p("layer");
                load(x, "a", size_t(m) * dim);
                load(in, "inputs", all);
                out.alloc(size_t(m) * dim * 4);  // not in place: run again and again on its own result, it would end at zero
            } else {
                hidden = p("hidden"), eps = float(lbb::param(c, "eps")), table = p("table");
                load(projected, "projected", all);
                load(gain, "gain", dim);
                if (table) load(rows, "rows", all);
                out.alloc(all * 4);
            }
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            if (op == "add") check(per_layer_embedding_cuda_add(x.f(), in.f(), gain.f(), m, dim, eps, scale, stream));
            else if (op == "gate") check(per_layer_embedding_cuda_gate(x.f(), in.f(), m, layers, dim, layer, out.f(), stream));
            else check(per_layer_embedding_cuda_inputs(projected.f(), rows.f(), gain.f(), m, layers, dim, hidden, eps, out.f(), stream));
        }
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const Buffer& b = op == "add" ? x : out;
        b.read(lbb::output<float>(c, op == "add" ? "x" : op == "gate" ? "a" : "inputs", int64_t(b.bytes / 4)));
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
