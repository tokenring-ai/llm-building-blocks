#include "plugin.h"
#include "qwen_sparse_attention_cuda.h"

#include <memory>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(qsa_cuda_error());
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    void alloc(size_t n) {  // filled with ones: NaN as a float
        bytes = n;
        check(cudaMalloc(&p, n), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
    }
    template <class T>
    void load(const lbb_case& c, const std::string& name, int64_t count) {
        alloc(size_t(count) * sizeof(T));
        check(cudaMemcpy(p, lbb::input<T>(c, name.c_str(), count), bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

struct Param {
    const lbb_case& c;
    int operator()(const char* name) const { return int(lbb::param(c, name)); }
};

struct State {
    int device = 0;
    cudaStream_t stream = nullptr;
    Buffer out;
    virtual ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    virtual void run() = 0;
    virtual void read(const lbb_case& c) const = 0;
    template <class T>
    void read_as(const lbb_case& c, const char* name) const {
        check(cudaMemcpy(lbb::output<T>(c, name, int64_t(out.bytes / sizeof(T))), out.p, out.bytes, cudaMemcpyDeviceToHost), "copy back");
    }
};

struct Score : State {
    int m, blocks, ratio, heads, dim;
    Buffer q, keys, visible;

    explicit Score(const lbb_case& c) {
        const Param p{c};
        m = p("m"), blocks = p("blocks"), ratio = p("ratio"), heads = p("heads"), dim = p("dim");
        if (dim % 32 || dim > 256) throw lbb::Unsupported("dim must be a multiple of 32 up to 256");
        q.load<float>(c, "q", int64_t(m) * heads * dim);
        keys.load<float>(c, "keys", int64_t(blocks) * dim);
        visible.load<int32_t>(c, "visible", m);
        out.alloc(size_t(m) * blocks * 4);
    }
    void run() override {
        check(qsa_cuda_score(q.as<float>(), keys.as<float>(), visible.as<int>(), m, blocks, ratio, heads, dim, out.as<float>(), stream));
    }
    void read(const lbb_case& c) const override { read_as<float>(c, "scores"); }
};

struct Select : State {
    int m, blocks, ratio, k, fill;
    Buffer scores, visible;

    explicit Select(const lbb_case& c) {
        const Param p{c};
        m = p("m"), blocks = p("blocks"), ratio = p("ratio"), k = p("k"), fill = p("fill");
        if (k < ratio || k % ratio) throw lbb::Unsupported("k must be a multiple of ratio");
        scores.load<float>(c, "scores", int64_t(m) * blocks);
        visible.load<int32_t>(c, "visible", m);
        out.alloc(size_t(m) * (k + ratio - 1) * 4);
    }
    void run() override {
        check(qsa_cuda_select(scores.as<float>(), visible.as<int>(), m, blocks, ratio, k, fill, out.as<int>(), stream));
    }
    void read(const lbb_case& c) const override { read_as<int32_t>(c, "idx"); }
};

struct Attend : State {
    bool f16;
    int m, k, heads, kv_heads, dim;
    float scale;
    Buffer q, idx, scratch, data[2], scales[2];
    QsaCudaCache cache[2];

    explicit Attend(const lbb_case& c) : f16(std::string(c.op) == "attend_f16") {
        const Param p{c};
        m = p("m"), k = p("k"), heads = p("heads"), kv_heads = p("kv_heads"), dim = p("dim");
        scale = float(lbb::param(c, "scale"));
        const int types[2] = {p("k_type"), p("v_type")};
        if (f16) {
            if (dim != 64 && dim != 128 && dim != 192 && dim != 256) throw lbb::Unsupported("dim must be 64, 128, 192 or 256");
            if (types[0] != 1 || types[1] != 1) throw lbb::Unsupported("attend_f16 needs a float16 cache");
        } else if (dim > 320 || heads > 64 || k > 12000) {
            throw lbb::Unsupported("at most 12,000 positions a token, 64 heads and 320 channels");
        }
        const int64_t queries = int64_t(m) * heads * dim, count = int64_t(p("cap")) * kv_heads * dim;
        q.load<float>(c, "q", queries);
        idx.load<int32_t>(c, "idx", int64_t(m) * k);
        for (int i = 0; i < 2; ++i) {
            const std::string name = i ? "v" : "k";
            if (types[i] == 0) {
                data[i].load<float>(c, name, count);
            } else if (types[i] == 1 || types[i] == 30) {
                data[i].load<uint16_t>(c, name, count);
            } else if (types[i] == 8 && dim % 32 == 0) {
                data[i].load<uint8_t>(c, name + "_codes", count);
                scales[i].load<uint16_t>(c, name + "_scales", count / 32);
            } else {
                throw lbb::Unsupported("a cache is float32, float16, bfloat16, or Q8_0 with whole blocks of 32 channels");
            }
            cache[i] = {types[i], data[i].p, scales[i].as<uint16_t>()};
        }
        out.alloc(size_t(queries) * 4);
        if (!f16) scratch.alloc(qsa_cuda_attend_scratch_bytes(m, heads, k));
    }
    void run() override {
        if (f16)
            check(qsa_cuda_attend_f16(q.as<float>(), data[0].as<uint16_t>(), data[1].as<uint16_t>(), idx.as<int>(), m, k, heads, kv_heads, dim, scale,
                                      out.as<float>(), stream));
        else
            check(qsa_cuda_attend(q.as<float>(), &cache[0], &cache[1], idx.as<int>(), m, k, heads, kv_heads, dim, scale, out.as<float>(), scratch.p, stream));
    }
    void read(const lbb_case& c) const override { read_as<float>(c, "y"); }
};

State* open(const lbb_case& c, int device) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
    check(cudaSetDevice(device), "cudaSetDevice");
    const std::string op = c.op;
    std::unique_ptr<State> s;
    if (op == "score")
        s.reset(new Score(c));
    else if (op == "select")
        s.reset(new Select(c));
    else if (op == "attend" || op == "attend_f16")
        s.reset(new Attend(c));
    else
        throw lbb::Unsupported("no operation " + op);
    s->device = device;
    check(cudaStreamCreate(&s->stream), "cudaStreamCreate");
    return s.release();
}

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = open(*c, device); });
}
int lbb_run(void* p, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        State* s = static_cast<State*>(p);
        check(cudaSetDevice(s->device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) s->run();
        check(cudaStreamSynchronize(s->stream), "run");
    });
}
int lbb_read(void* p, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        check(cudaSetDevice(static_cast<State*>(p)->device), "cudaSetDevice");
        static_cast<State*>(p)->read(*c);
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
