#include "kv_attention_tcgen05_lossy.h"
#include "plugin.h"

#include <memory>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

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
        check(cudaMalloc(&p, bytes), "cudaMalloc");
        check(cudaMemset(p, 0xff, bytes), "cudaMemset");
    }
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
};

constexpr size_t PAD = 64;  // numbers after the output, which must stay as they are

struct State {
    int device;
    KvTcgen05LossyShape s;
    Buffer<float> q, y;
    Buffer<uint16_t> k, v;
    KvTcgen05LossyCache keys, values;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        if (!kv_attention_tcgen05_lossy_available()) throw lbb::Unavailable("needs NVIDIA Thor (compute capability 11.0)");
        if (std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("m"), p("n"), p("heads"), p("kv_heads"), p("dim"), p("window"), float(lbb::param(c, "scale"))};
        if (s.dim != 128 && s.dim != 256) throw lbb::Unsupported("heads of 128 or 256 channels");
        for (const char* name : {"k_type", "v_type"}) {
            const int t = p(name);
            if (t != KV_TCGEN05_LOSSY_F16 && t != KV_TCGEN05_LOSSY_BF16) throw lbb::Unsupported("a cache of float16 or bfloat16");
        }
        const size_t outputs = size_t(s.m) * s.heads * s.dim;
        const int64_t count = int64_t(p("cap")) * s.kv_heads * s.dim;
        q.load(lbb::input(c, "q", int64_t(outputs)), outputs);
        k.load(lbb::input<uint16_t>(c, "k", count), size_t(count));
        v.load(lbb::input<uint16_t>(c, "v", count), size_t(count));
        keys = {p("k_type"), k.p}, values = {p("v_type"), v.p};
        y.alloc(outputs + PAD);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (kv_attention_tcgen05_lossy(&s, q.p, &keys, &values, y.p, stream)) throw std::runtime_error(kv_attention_tcgen05_lossy_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t count = y.bytes / sizeof(float) - PAD;
        uint32_t end[PAD];
        check(cudaMemcpy(end, y.p + count, sizeof(end), cudaMemcpyDeviceToHost), "copy back");
        for (uint32_t x : end)
            if (x != 0xffffffffu) throw std::runtime_error("wrote past the output");
        check(cudaMemcpy(lbb::output(c, "y", int64_t(count)), y.p, count * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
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
