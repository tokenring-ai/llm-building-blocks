#include "qwen_sparse_attention_rocm.h"
#include "rocm.h"

#include <memory>

namespace {

using lbb::rocm::Buffer;

void check(int rc) {
    if (rc) throw std::runtime_error(qsa_rocm_error());
}

struct Operation {
    virtual ~Operation() = default;
    virtual void run(hipStream_t stream) = 0;
    virtual void read(const lbb_case& c) = 0;
};

struct Param {
    const lbb_case& c;
    int operator()(const char* name) const { return int(lbb::param(c, name)); }
};

struct Score : Operation {
    bool bf16;
    int m, blocks, ratio, heads, dim;
    Buffer<> q, keys, scores;
    Buffer<int32_t> visible;

    explicit Score(const lbb_case& c) : bf16(!std::strcmp(c.op, "score_bf16")) {
        const Param p{c};
        m = p("m"), blocks = p("blocks"), ratio = p("ratio"), heads = p("heads"), dim = p("dim");
        if (dim % (bf16 ? 16 : 4) || dim > 256) throw lbb::Unsupported("dim must be a multiple of 4, for score_bf16 of 16, up to 256");
        if (heads > 64) throw lbb::Unsupported("at most 64 heads");
        q.load(c, "q", size_t(m) * heads * dim);
        keys.load(c, "keys", size_t(blocks) * dim);
        visible.load(c, "visible", m);
        scores.alloc(size_t(m) * blocks);
    }
    void run(hipStream_t s) override {
        check((bf16 ? qsa_rocm_score_bf16 : qsa_rocm_score)(q.p, keys.p, visible.p, m, blocks, ratio, heads, dim, scores.p, s));
    }
    void read(const lbb_case& c) override { scores.read(c, "scores"); }
};

struct Select : Operation {
    int m, blocks, ratio, k, fill;
    Buffer<> scores;
    Buffer<int32_t> visible, idx;

    explicit Select(const lbb_case& c) {
        const Param p{c};
        m = p("m"), blocks = p("blocks"), ratio = p("ratio"), k = p("k"), fill = p("fill");
        if (k < ratio || k % ratio) throw lbb::Unsupported("k must be a multiple of ratio");
        scores.load(c, "scores", size_t(m) * blocks);
        visible.load(c, "visible", m);
        idx.alloc(size_t(m) * (k + ratio - 1));
    }
    void run(hipStream_t s) override { check(qsa_rocm_select(scores.p, visible.p, m, blocks, ratio, k, fill, idx.p, s)); }
    void read(const lbb_case& c) override { idx.read(c, "idx"); }
};

struct Attend : Operation {
    bool f16;
    QsaRocmShape s;
    Buffer<> q, y, floats[2];
    Buffer<int32_t> idx;
    Buffer<uint8_t> codes[2], scratch;
    Buffer<uint16_t> halves[2], scales[2];
    QsaRocmCache cache[2] = {};

    explicit Attend(const lbb_case& c) : f16(!std::strcmp(c.op, "attend_f16")) {
        const Param p{c};
        s = {p("m"), p("k"), p("heads"), p("kv_heads"), p("dim"), float(lbb::param(c, "scale"))};
        if (s.dim < 8 || s.dim % 8 || s.dim > 320) throw lbb::Unsupported("dim must be a multiple of 8 up to 320");
        const size_t queries = size_t(s.m) * s.heads * s.dim, count = size_t(p("cap")) * s.kv_heads * s.dim;
        q.load(c, "q", queries);
        idx.load(c, "idx", size_t(s.m) * s.k);
        for (int i = 0; i < 2; ++i) {
            const std::string name = i ? "v" : "k";
            const int type = cache[i].type = p(i ? "v_type" : "k_type");
            if (f16 && type != 1) throw lbb::Unsupported("attend_f16 needs a float16 cache");
            if (type == 0) {
                floats[i].load(c, name.c_str(), count);
                cache[i].data = floats[i].p;
            } else if (type == 1 || type == 30) {
                halves[i].load(c, name.c_str(), count);
                cache[i].data = halves[i].p;
            } else if (type == 8 && s.dim % 32 == 0) {
                codes[i].load(c, (name + "_codes").c_str(), count);
                scales[i].load(c, (name + "_scales").c_str(), count / 32);
                cache[i].data = codes[i].p;
                cache[i].scales = scales[i].p;
            } else {
                throw lbb::Unsupported("a cache is float32, float16, bfloat16, or Q8_0 with whole blocks of 32 channels");
            }
        }
        y.alloc(queries);
        if (!f16) scratch.alloc(qsa_rocm_attend_scratch_bytes(s));
    }
    void run(hipStream_t stream) override {
        check(f16 ? qsa_rocm_attend_f16(s, q.p, halves[0].p, halves[1].p, idx.p, y.p, stream)
                  : qsa_rocm_attend(s, q.p, cache[0], cache[1], idx.p, y.p, scratch.p, stream));
    }
    void read(const lbb_case& c) override { y.read(c, "y"); }
};

struct State {
    lbb::rocm::Device device;
    std::unique_ptr<Operation> op;

    State(const lbb_case& c, int index) : device(index) {
        const std::string name = c.op;
        if (name == "score" || name == "score_bf16") op.reset(new Score(c));
        else if (name == "select") op.reset(new Select(c));
        else if (name == "attend" || name == "attend_f16") op.reset(new Attend(c));
        else throw lbb::Unsupported("no operation " + name);
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) op->run(device.stream);
        device.wait();
    }
    void read(const lbb_case& c) { op->read(c); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
