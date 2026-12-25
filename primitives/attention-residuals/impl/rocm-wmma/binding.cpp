#include "attention_residuals_rocm.h"
#include "rocm.h"

#include <algorithm>

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    std::string op;
    arr_read r{};
    arr_gate g{};
    bool keys = true;
    Buffer<> slots, q, norm, dest, out;
    Buffer<uint16_t> down, forget, gain;
    Buffer<char> scratch;

    State(const lbb_case& c, int index) : device(index), op(c.op) {
        const auto number = [&](const char* name) { return int(lbb::param(c, name)); };
        if (op != "read" && op != "read_norm" && op != "merge_bf16") throw lbb::Unsupported("no operation " + op);
        r.m = number("m"), r.h = number("h"), r.n_slots = number("slots"), r.n_src = number("n_src"), r.reads = number("reads");
        r.scale = float(lbb::param(c, "scale")), r.eps = float(lbb::param(c, "eps"));
        if (r.n_src < 1 || r.n_src > 16) throw lbb::Unsupported("1 to 16 sources");
        if (r.reads < 1 || r.reads > 4) throw lbb::Unsupported("1 to 4 reads");
        if (r.m < 1 || r.h < 1) throw lbb::Unsupported("nothing to read");
        if (r.h > 32768) throw lbb::Unsupported("h is at most 32768");
        std::copy_n(lbb::input<int32_t>(c, "src", r.n_src), r.n_src, r.src);
        const size_t m = r.m, h = r.h, reads = r.reads;
        slots.load(c, "slots", m * r.n_slots * h);
        q.load(c, "q", reads * h);
        out.alloc(reads * m * h);
        r.slots = slots.p, r.q = q.p;
        if (op == "read_norm") norm.load(c, "norm", reads * h);
        if (op != "merge_bf16") {
            keys = number("normalize_values") != 0;
            return;
        }
        g.rank = number("rank"), g.dests = number("dests");
        if (g.rank < 1) throw lbb::Unsupported("a rank of 1 or more");
        dest.load(c, "dest", g.dests * m * h);
        down.load(c, "down", reads * g.rank * 2 * h);
        forget.load(c, "forget", reads * h * g.rank);
        gain.load(c, "gain", reads * h * g.rank);
        g.dest = dest.p, g.down = down.p, g.forget = forget.p, g.gain = gain.p;
        scratch.alloc(attention_residuals_rocm_scratch_bytes(&r, &g));
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (op == "merge_bf16" ? attention_residuals_rocm_merge(&r, &g, out.p, scratch.p, device.stream)
                                   : attention_residuals_rocm_read(&r, keys, norm.p, out.p, device.stream))
                throw std::runtime_error(attention_residuals_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) { out.read(c, op == "read" ? "u" : op == "read_norm" ? "x" : "merged"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
