#include "plugin.h"
#include "relative_attention_cuda.h"

#include <memory>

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

struct Stored {
    std::string name;
    Buffer<uint8_t> codes;
    Buffer<uint16_t> halves, scales;
    Buffer<float> floats;
    RelativeAttentionCache cache = {};

    void load(const lbb_case& c, const char* as, int type, int64_t count) {
        name = as;
        cache.type = type;
        if (type == RELATIVE_ATTENTION_Q8_0) {
            codes.load(c, (name + "_codes").c_str(), count);
            scales.load(c, (name + "_scales").c_str(), count / 32);
            cache.data = codes.p;
            cache.scales = scales.p;
        } else if (type == RELATIVE_ATTENTION_F32) {
            floats.load(c, as, count);
            cache.data = floats.p;
        } else {
            halves.load(c, as, count);
            cache.data = halves.p;
        }
    }
    void read(const lbb_case& c) const {
        if (codes.p) codes.read(c, (name + "_codes").c_str()), scales.read(c, (name + "_scales").c_str());
        if (halves.p) halves.read(c, name.c_str());
        if (floats.p) floats.read(c, name.c_str());
    }
};

struct State {
    int device;
    bool attend;
    RelativeAttentionShape s;
    RelativeAttentionScores a = {};
    RelativeAttentionPrologue b = {};
    Buffer<float> q, r, gate, sink, table, by_distance, y, k_new, v_new, q_scale, r_scale, q_out, r_out, gate_out;
    Stored k, v;
    Buffer<uint8_t> scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), attend(!std::strcmp(c.op, "attend")) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (!attend && std::strcmp(c.op, "prepare")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const auto f = [&](const char* name) { return float(lbb::param(c, name)); };
        s = {p("m"), p("n"), p("cap"), p("heads"), p("kv_heads"), p("dim"), p("rel")};
        if (attend && s.dim != 64 && s.dim != 128 && s.dim != 192 && s.dim != 256) throw lbb::Unsupported("heads of 64, 128, 192 or 256 channels");
        if (s.dim % 32) throw lbb::Unsupported("heads of a multiple of 32 channels");
        if (s.rel % 4 || s.rel > 32) throw lbb::Unsupported("a relative input of 4, 8, ... 32 channels");
        for (const char* name : {"k_type", "v_type"}) {
            const int t = p(name);
            if (t != RELATIVE_ATTENTION_F32 && t != RELATIVE_ATTENTION_F16 && t != RELATIVE_ATTENTION_BF16 && t != RELATIVE_ATTENTION_Q8_0)
                throw lbb::Unsupported("a cache of float32, float16, bfloat16 or Q8_0");
        }
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        const int64_t rows = int64_t(s.m) * s.heads, count = int64_t(s.cap) * s.kv_heads * s.dim, added = int64_t(s.m) * s.kv_heads * s.dim;
        q.load(c, "q", rows * s.dim);
        r.load(c, "r", rows * s.rel);
        gate.load(c, "gate", rows * s.dim);
        k.load(c, "k", p("k_type"), count);
        v.load(c, "v", p("v_type"), count);
        if (attend) {
            a = {p("window"), p("extent"), f("scale"), nullptr};
            sink.load(c, "sink", rows);
            table.load(c, "table", int64_t(s.rel) * a.extent);
            by_distance.alloc(table.count);
            if (relative_attention_cuda_table(table.p, s.rel, a.extent, by_distance.p, stream)) throw std::runtime_error(relative_attention_cuda_error());
            a.by_distance = by_distance.p;
            y.alloc(q.count);
            scratch.alloc(relative_attention_cuda_scratch_bytes(s, a));
        } else {
            k_new.load(c, "k_new", added);
            v_new.load(c, "v_new", added);
            q_scale.load(c, "q_scale", int64_t(s.heads) * s.dim);
            r_scale.load(c, "r_scale", int64_t(s.heads) * s.rel);
            q_out.alloc(q.count);
            r_out.alloc(r.count);
            gate_out.alloc(gate.count);
            b = {f("qk_max"), f("rel_max"), f("norm_eps"), f("log_floor"), f("log_alpha"), q_scale.p, r_scale.p};
        }
        check(cudaStreamSynchronize(stream), "setup");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            const int failed = attend ? relative_attention_cuda_attend(s, a, q.p, r.p, sink.p, gate.p, k.cache, v.cache, y.p, scratch.p, stream)
                                      : relative_attention_cuda_prepare(s, b, q.p, r.p, gate.p, k_new.p, v_new.p, q_out.p, r_out.p, gate_out.p, k.cache, v.cache, stream);
            if (failed) throw std::runtime_error(relative_attention_cuda_error());
        }
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        if (attend) return y.read(c, "y");
        q_out.read(c, "q");
        r_out.read(c, "r");
        gate_out.read(c, "gate");
        k.read(c);
        v.read(c);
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
