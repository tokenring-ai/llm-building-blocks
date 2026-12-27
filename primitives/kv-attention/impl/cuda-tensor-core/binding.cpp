#include "kv_attention_cuda.h"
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

struct Stored {
    Buffer<uint8_t> codes;
    Buffer<uint16_t> halves, scales;
    Buffer<float> floats;
    KvAttentionCache cache = {};

    void load(const lbb_case& c, const std::string& name, int type, int64_t count, int dim) {
        cache.type = type;
        if (type == KV_ATTENTION_Q8_0) {
            codes.load(lbb::input<uint8_t>(c, (name + "_codes").c_str(), count), size_t(count));
            scales.load(lbb::input<uint16_t>(c, (name + "_scales").c_str(), count / 32), size_t(count / 32));
            cache.data = codes.p;
            cache.scales = scales.p;
        } else if (type == KV_ATTENTION_FP8) {
            codes.load(lbb::input<uint8_t>(c, (name + "_codes").c_str(), count), size_t(count));
            floats.load(lbb::input(c, (name + "_scales").c_str(), count / dim), size_t(count / dim));
            cache.data = codes.p;
            cache.scales = floats.p;
        } else if (type == KV_ATTENTION_F32) {
            floats.load(lbb::input(c, name.c_str(), count), size_t(count));
            cache.data = floats.p;
        } else {
            halves.load(lbb::input<uint16_t>(c, name.c_str(), count), size_t(count));
            cache.data = halves.p;
        }
    }
};

struct State {
    int device;
    KvAttentionShape s;
    Buffer<float> q, y;
    Stored k, v;
    Buffer<uint8_t> scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const bool fp8 = !std::strcmp(c.op, "attend_fp8");
        if (!fp8 && std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("m"), p("n"), p("heads"), p("kv_heads"), p("dim"), p("window"), float(lbb::param(c, "scale"))};
        if (s.dim < 32 || s.dim > 256 || s.dim % 32) throw lbb::Unsupported("heads of 32, 64, ... 256 channels");
        for (const char* name : {"k_type", "v_type"}) {
            if (fp8) break;
            const int t = p(name);
            if (t != KV_ATTENTION_F32 && t != KV_ATTENTION_F16 && t != KV_ATTENTION_BF16 && t != KV_ATTENTION_Q8_0)
                throw lbb::Unsupported("a cache of float32, float16, bfloat16 or Q8_0");
        }
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t values = size_t(s.m) * s.heads * s.dim;
        const int64_t count = int64_t(p("cap")) * s.kv_heads * s.dim;
        q.load(lbb::input(c, "q", int64_t(values)), values);
        k.load(c, "k", fp8 ? int(KV_ATTENTION_FP8) : p("k_type"), count, s.dim);
        v.load(c, "v", fp8 ? int(KV_ATTENTION_FP8) : p("v_type"), count, s.dim);
        y.alloc(values);
        scratch.alloc(kv_attention_cuda_scratch_bytes(s, k.cache, v.cache));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (kv_attention_cuda(s, q.p, k.cache, v.cache, y.p, scratch.p, stream)) throw std::runtime_error(kv_attention_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output(c, "y", int64_t(y.bytes / sizeof(float))), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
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
