#include "per_layer_embedding_rocm.h"
#include "rocm.h"

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    const std::string op;
    int m, layers = 0, dim = 0, layer = 0, hidden = 0;  // `dim` is h for add
    float eps = 0, scale = 0;
    Buffer<> projected, rows, gain, in, x, out;

    State(const lbb_case& c, int index) : device(index), op(c.op), m(int(lbb::param(c, "m"))) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        if (op == "add") {
            dim = p("h"), eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
            x.load(c, "x", size_t(m) * dim);
            in.load(c, "y", size_t(m) * dim);
            gain.load(c, "norm", dim);
            return;
        }
        layers = p("layers"), dim = p("dim");
        const size_t all = size_t(m) * layers * dim;
        if (op == "gate") {
            layer = p("layer");
            x.load(c, "a", size_t(m) * dim);
            in.load(c, "inputs", all);
            out.alloc(size_t(m) * dim);  // not in place: run again and again on its own result, it would end at zero
        } else {
            hidden = p("hidden"), eps = float(lbb::param(c, "eps"));
            projected.load(c, "projected", all);
            gain.load(c, "gain", dim);
            if (p("table")) rows.load(c, "rows", all);
            out.alloc(all);
        }
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) {
            const int failed = op == "add" ? per_layer_embedding_rocm_add(x.p, in.p, gain.p, m, dim, eps, scale, device.stream)
                             : op == "gate" ? per_layer_embedding_rocm_gate(x.p, in.p, m, layers, dim, layer, out.p, device.stream)
                                            : per_layer_embedding_rocm_inputs(projected.p, rows.p, gain.p, m, layers, dim, hidden, eps, out.p, device.stream);
            if (failed) throw std::runtime_error(per_layer_embedding_rocm_error());
        }
        device.wait();
    }
    void read(const lbb_case& c) {
        if (op == "add") x.read(c, "x");
        else out.read(c, op == "gate" ? "a" : "inputs");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
