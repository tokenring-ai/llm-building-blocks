#include "rocm.h"
#include "sinkhorn_rocm.h"

namespace {

struct State {
    lbb::rocm::Device device;
    std::string op;
    int m, hc, h = 0, iters = 0;
    bool src_minor = false;
    float mix_eps = 0, split_eps = 0, rms_eps = 0;
    lbb::rocm::Buffer<> streams, W, scale, base, norm, scratch, mixes, x, y, pre, post, comb;

    State(const lbb_case& c, int index)
        : device(index), op(c.op), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))) {
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (op != "split") h = int(lbb::param(c, "h"));
        const size_t rows = 2 * hc + hc * hc, M = m;
        if (op == "post") {
            src_minor = lbb::param(c, "src_minor") != 0;
            streams.load(c, "streams", M * hc * h);
            y.load(c, "y", M * h);
            post.load(c, "post", M * hc);
            comb.load(c, "comb", M * hc * hc);
            return;
        }
        if (op != "split" && op != "pre") throw lbb::Unsupported("no operation " + op);
        iters = int(lbb::param(c, "iters"));
        split_eps = float(lbb::param(c, "split_eps"));
        scale.load(c, "scale", 3);
        base.load(c, "base", rows);
        pre.alloc(M * hc);
        post.alloc(M * hc);
        comb.alloc(M * hc * hc);
        if (op == "split") {
            mixes.load(c, "mixes", M * rows);
            return;
        }
        mix_eps = float(lbb::param(c, "mix_eps"));
        rms_eps = float(lbb::param(c, "rms_eps"));
        streams.load(c, "streams", M * hc * h);
        W.load(c, "W", rows * hc * h);
        norm.load(c, "norm", h);
        scratch.alloc(sinkhorn_rocm_scratch_floats(m, hc, h), 0);
        x.alloc(M * h);
    }

    void run(int reps) {
        device.select();
        const hipStream_t s = device.stream;
        for (int i = 0; i < reps; ++i) {
            const int rc =
                op == "split" ? sinkhorn_rocm_split(mixes.p, 2 * hc + hc * hc, pre.p, post.p, comb.p, m, hc, iters, split_eps,
                                                    scale.p, base.p, s)
                : op == "pre" ? sinkhorn_rocm_pre(streams.p, W.p, hc, h, m, mix_eps, scale.p, base.p, iters, split_eps, norm.p,
                                                  rms_eps, scratch.p, pre.p, post.p, comb.p, x.p, s)
                              : sinkhorn_rocm_post(streams.p, y.p, post.p, comb.p, hc, h, src_minor ? hc : 1, src_minor ? 1 : hc, m, s);
            if (rc) throw std::runtime_error(sinkhorn_rocm_error());
        }
        device.wait();
    }

    void read(const lbb_case& c) {
        if (op == "post") return streams.read(c, "streams");
        pre.read(c, "pre");
        post.read(c, "post");
        comb.read(c, "comb");
        if (op == "pre") x.read(c, "x");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
