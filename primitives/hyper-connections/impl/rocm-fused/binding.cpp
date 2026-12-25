#include "hyper_connections_rocm.h"
#include "rocm.h"

namespace {

using lbb::rocm::Buffer;
void check(int rc) {
    if (rc) throw std::runtime_error(hyper_connections_rocm_error());
}

struct State {
    lbb::rocm::Device device;
    std::string op;
    int m, hc, h;
    bool rounded;
    float mix_eps = 0, rms_eps = 0, gate_eps = 0, magnitude = 0;
    Buffer<> streams, y, post, W, scale, base, norm, norms, inject, xn, gates, x, next_post;
    Buffer<uint16_t> xn16, gates16;

    State(const lbb_case& c, int index)
        : device(index), op(c.op), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))), h(int(lbb::param(c, "h"))) {
        const std::string tail = "_bf16";
        rounded = op.size() > tail.size() && op.compare(op.size() - tail.size(), tail.size(), tail) == 0;
        if (rounded) op.resize(op.size() - tail.size());
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (h > 16384) throw lbb::Unsupported("h at most 16384");
        const size_t M = m, k = size_t(hc) * h;
        if (op == "mix") {
            if (rounded) xn16.load(c, "xn", M * k), gates16.load(c, "gates", M * k);
            else xn.load(c, "xn", M * k), gates.load(c, "gates", M * k);
            x.alloc(M * h);
            return;
        }
        streams.load(c, "streams", M * k);
        if (op != "post") rms_eps = float(lbb::param(c, "rms_eps"));
        if (op == "pre") {
            W.load(c, "W", 2 * hc * k);
            scale.load(c, "scale", 2);
            base.load(c, "base", 2 * hc);
            mix_eps = float(lbb::param(c, "mix_eps"));
            gate_eps = float(lbb::param(c, "gate_eps"));
            magnitude = float(lbb::param(c, "magnitude"));
            x.alloc(M * h);
            post.alloc(M * hc);
        }
        if (op == "norm_post" || op == "post" || op == "post_norm_inject") {
            y.load(c, "y", M * h);
            post.load(c, "post", M * hc);
        }
        if (op == "pre" || op == "norm_post") norm.load(c, "norm", h);
        if (op == "norm_inject" || op == "post_norm_inject") {
            norms.load(c, "norms", k);
            inject.load(c, "inject", hc * k);
            if (rounded) xn16.alloc(M * k);
            else xn.alloc(M * k);
            next_post.alloc(M * hc);
        }
    }

    int once() {
        const hipStream_t s = device.stream;
        if (op == "pre")
            return hyper_connections_rocm_pre(streams.p, W.p, scale.p, base.p, norm.p, m, hc, h, mix_eps, rms_eps, gate_eps, magnitude,
                                              x.p, post.p, s);
        if (op == "norm_post") return hyper_connections_rocm_norm_post(streams.p, y.p, post.p, norm.p, m, hc, h, rms_eps, s);
        if (op == "post") return hyper_connections_rocm_post(streams.p, y.p, post.p, m, hc, h, s);
        if (op == "mix")
            return hyper_connections_rocm_mix(rounded ? static_cast<void*>(xn16.p) : xn.p, rounded ? static_cast<void*>(gates16.p) : gates.p,
                                              rounded, m, hc, h, x.p, s);
        return hyper_connections_rocm_norm_inject(streams.p, y.p, post.p, norms.p, inject.p, m, hc, h, rms_eps,
                                                  rounded ? static_cast<void*>(xn16.p) : xn.p, rounded, next_post.p, s);
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) check(once());
        device.wait();
    }

    void read(const lbb_case& c) {
        if (op == "mix" || op == "pre") x.read(c, "x");
        if (op == "pre") post.read(c, "post");
        if (op == "norm_post" || op == "post" || op == "post_norm_inject") streams.read(c, "streams");
        if (op == "norm_inject" || op == "post_norm_inject") {
            next_post.read(c, "next_post");
            if (rounded) xn16.read(c, "xn");
            else xn.read(c, "xn");
        }
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
