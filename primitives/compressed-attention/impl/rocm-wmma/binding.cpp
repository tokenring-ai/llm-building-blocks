#include "compressed_attention_rocm.h"
#include "rocm.h"

#include <memory>

namespace {

using lbb::rocm::Buffer;

void check(int rc) {
    if (rc) throw std::runtime_error(compressed_attention_rocm_error());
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

struct Pool : Operation {
    int blocks, ratio, dim, overlap, before, rot;
    float eps;
    Buffer<> v, g, norm, turn, c;

    explicit Pool(const lbb_case& a) : eps(float(lbb::param(a, "eps"))) {
        const Param p{a};
        blocks = p("blocks"), ratio = p("ratio"), dim = p("dim"), overlap = p("overlap"), before = p("before"), rot = p("rot");
        if (dim > 1024) throw lbb::Unsupported("dim must be at most 1024");
        const size_t values = size_t(before + blocks) * ratio * dim * (1 + overlap);
        v.load(a, "v", values);
        g.load(a, "g", values);
        norm.load(a, "norm", dim);
        turn.load(a, "turn", size_t(blocks) * (rot / 2) * 2);
        c.alloc(size_t(blocks) * dim);
    }
    void run(hipStream_t s) override {
        check(compressed_attention_rocm_pool(v.p, g.p, norm.p, turn.p, blocks, ratio, dim, overlap, before, rot, eps, c.p, s));
    }
    void read(const lbb_case& a) override { c.read(a, "c"); }
};

struct Candidates : Operation {
    int m, n, top, size;
    Buffer<> scores;
    Buffer<int32_t> visible;
    Buffer<uint8_t> mask, scratch;

    explicit Candidates(const lbb_case& a) {
        const Param p{a};
        m = p("m"), n = p("n"), top = p("top"), size = p("size");
        scores.load(a, "scores", size_t(m) * n);
        visible.load(a, "visible", m);
        mask.alloc(size_t(m) * n);
        scratch.alloc(compressed_attention_rocm_candidates_scratch(m, n, size));
    }
    void run(hipStream_t s) override { check(compressed_attention_rocm_candidates(scores.p, visible.p, m, n, top, size, mask.p, scratch.p, s)); }
    void read(const lbb_case& a) override { mask.read(a, "mask"); }
};

struct Score : Operation {
    int m, n, heads, dim;
    float scale;
    Buffer<> q, w, keys, scores;
    Buffer<int32_t> visible;

    explicit Score(const lbb_case& a) : scale(float(lbb::param(a, "scale"))) {
        const Param p{a};
        m = p("m"), n = p("n"), heads = p("heads"), dim = p("dim");
        if (heads > 64 || dim % 16 || dim > 128) throw lbb::Unsupported("at most 64 heads of a multiple of 16 channels up to 128");
        q.load(a, "q", size_t(m) * heads * dim);
        w.load(a, "w", size_t(m) * heads);
        keys.load(a, "keys", size_t(n) * dim);
        visible.load(a, "visible", m);
        scores.alloc(size_t(m) * n);
    }
    void run(hipStream_t s) override {
        check(compressed_attention_rocm_score_bf16(q.p, w.p, keys.p, visible.p, m, n, heads, dim, scale, scores.p, s));
    }
    void read(const lbb_case& a) override { scores.read(a, "scores"); }
};

struct Stored {
    Buffer<> floats;
    Buffer<uint16_t> halves, scales;
    Buffer<uint8_t> codes;

    CompressedAttentionRows load(const lbb_case& a, const std::string& name, int type, size_t count) {
        if (type == COMPRESSED_ATTENTION_Q8_0) {
            codes.load(a, (name + "_codes").c_str(), count);
            scales.load(a, (name + "_scales").c_str(), count / 32);
            return {codes.p, scales.p};
        }
        if (type == COMPRESSED_ATTENTION_F32) {
            floats.load(a, name.c_str(), count);
            return {floats.p, nullptr};
        }
        halves.load(a, name.c_str(), count);
        return {halves.p, nullptr};
    }
};

struct Attend : Operation {
    bool rounded;
    int parts = 0;
    CompressedAttentionInput in = {};
    Buffer<> q, sink, turn, y;
    Buffer<int32_t> span, picks, count;
    Buffer<uint8_t> scratch;
    Stored kv, ckv;

    explicit Attend(const lbb_case& a) : rounded(!std::strcmp(a.op, "attend_bf16")) {
        const Param p{a};
        in.m = p("m"), in.heads = p("heads"), in.dim = p("dim"), in.cap = p("cap"), in.window = p("window"), in.k = p("k");
        in.rot = p("rot"), in.type = p("type"), in.scale = float(lbb::param(a, "scale"));
        if (in.dim % 16 || in.dim > 512) throw lbb::Unsupported("dim must be a multiple of 16 up to 512");
        if (in.type != 0 && in.type != 1 && in.type != 30 && (in.type != 8 || in.dim % 32))
            throw lbb::Unsupported("a cache of float32, float16, bfloat16, or Q8_0 with whole blocks of 32 columns");
        const size_t values = size_t(in.m) * in.heads * in.dim;
        q.load(a, "q", values);
        sink.load(a, "sink", in.heads);
        in.kv = kv.load(a, "kv", in.type, size_t(in.cap) * in.dim);
        in.ckv = ckv.load(a, "ckv", in.type, size_t(p("blocks")) * in.dim);
        span.load(a, "span", size_t(in.m) * 2);
        picks.load(a, "picks", size_t(in.m) * in.k);
        count.load(a, "count", in.m);
        turn.load(a, "turn", size_t(in.m) * (in.rot / 2) * 2);
        in.q = q.p, in.sink = sink.p, in.span = span.p, in.picks = picks.p, in.count = count.p, in.turn = turn.p;
        y.alloc(values);
        if (rounded) parts = p("parts");
        scratch.alloc(rounded ? compressed_attention_rocm_attend_bf16_scratch(in, parts) : compressed_attention_rocm_attend_scratch(in));
    }
    void run(hipStream_t s) override {
        check(rounded ? compressed_attention_rocm_attend_bf16(in, parts, y.p, scratch.p, s) : compressed_attention_rocm_attend(in, y.p, scratch.p, s));
    }
    void read(const lbb_case& a) override { y.read(a, "y"); }
};

struct State {
    lbb::rocm::Device device;
    std::unique_ptr<Operation> op;

    State(const lbb_case& a, int index) : device(index) {
        const std::string name = a.op;
        if (name == "pool") op.reset(new Pool(a));
        else if (name == "candidates") op.reset(new Candidates(a));
        else if (name == "score_bf16") op.reset(new Score(a));
        else if (name == "attend" || name == "attend_bf16") op.reset(new Attend(a));
        else throw lbb::Unsupported("no operation " + name);
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) op->run(device.stream);
        device.wait();
    }
    void read(const lbb_case& a) { op->read(a); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
