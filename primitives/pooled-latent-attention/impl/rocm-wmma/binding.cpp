#include "pooled_latent_attention_rocm.h"
#include "rocm.h"

#include <memory>

namespace {

using lbb::rocm::Buffer;

void check(int rc) {
    if (rc) throw std::runtime_error(pooled_latent_attention_rocm_error());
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

struct Select : Operation {
    int m, n, ratio, top;
    Buffer<> scores;
    Buffer<int32_t> pos, idx;

    explicit Select(const lbb_case& a) {
        const Param p{a};
        m = p("m"), n = p("n"), ratio = p("ratio"), top = p("top");
        scores.load(a, "scores", size_t(m) * n);
        pos.load(a, "pos", m);
        idx.alloc(size_t(m) * (top + 1) * ratio);
    }
    void run(hipStream_t s) override { check(pooled_latent_attention_rocm_select(scores.p, pos.p, m, n, ratio, top, idx.p, s)); }
    void read(const lbb_case& a) override { idx.read(a, "idx"); }
};

struct Attend : Operation {
    bool rounded;
    int parts = 0;
    PooledLatentAttentionInput in = {};
    Buffer<> ql, qr, sink, kr, floats, row_scales, y;
    Buffer<uint16_t> halves, block_scales;
    Buffer<int32_t> reads;
    Buffer<uint8_t> codes, scratch;

    explicit Attend(const lbb_case& a) : rounded(!std::strcmp(a.op, "attend_fp8")) {
        const Param p{a};
        in.m = p("m"), in.heads = p("heads"), in.latent = p("latent"), in.rope = p("rope"), in.cap = p("cap"), in.window = p("window"), in.k = p("k");
        in.type = p("type"), in.scale = float(lbb::param(a, "scale"));
        if (in.latent % 32 || in.latent > 512 || in.rope % 16 || in.rope > 64) throw lbb::Unsupported("latent must be a multiple of 32 up to 512, rope one of 16 up to 64");
        const size_t rows = size_t(in.m) * in.heads, values = size_t(in.cap) * in.latent;
        ql.load(a, "ql", rows * in.latent);
        qr.load(a, "qr", rows * in.rope);
        sink.load(a, "sink", in.heads);
        kr.load(a, "kr", size_t(in.cap) * in.rope);
        in.ql = ql.p, in.qr = qr.p, in.sink = sink.p, in.kr = kr.p;
        if (in.type == POOLED_LATENT_F32) {
            floats.load(a, "c", values);
            in.c = floats.p;
        } else if (in.type == POOLED_LATENT_F16 || in.type == POOLED_LATENT_BF16) {
            halves.load(a, "c", values);
            in.c = halves.p;
        } else if (in.type == POOLED_LATENT_Q8_0) {
            codes.load(a, "c_codes", values);
            block_scales.load(a, "c_scales", values / 32);
            in.c = codes.p, in.c_scales = block_scales.p;
        } else if (in.type == POOLED_LATENT_FP8) {
            codes.load(a, "c_codes", values);
            row_scales.load(a, "c_scales", in.cap);
            in.c = codes.p, in.c_scales = row_scales.p;
        } else {
            throw lbb::Unsupported("unknown type of latent rows");
        }
        if (in.k) {
            reads.load(a, "idx", size_t(in.m) * in.k);
            in.idx = reads.p;
        } else {
            reads.load(a, "span", size_t(in.m) * 2);
            in.span = reads.p;
        }
        y.alloc(rows * in.latent);
        if (rounded) parts = p("parts");
        scratch.alloc(rounded ? pooled_latent_attention_rocm_attend_fp8_scratch(in, parts) : pooled_latent_attention_rocm_attend_scratch(in));
    }
    void run(hipStream_t s) override {
        check(rounded ? pooled_latent_attention_rocm_attend_fp8(in, parts, y.p, scratch.p, s) : pooled_latent_attention_rocm_attend(in, y.p, scratch.p, s));
    }
    void read(const lbb_case& a) override { y.read(a, "y"); }
};

struct State {
    lbb::rocm::Device device;
    std::unique_ptr<Operation> op;

    State(const lbb_case& a, int index) : device(index) {
        const std::string name = a.op;
        if (name == "select") op.reset(new Select(a));
        else if (name == "attend" || name == "attend_fp8") op.reset(new Attend(a));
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
