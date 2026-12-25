#include "rocm.h"
#include "transformer_xl_attention_rocm.h"

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    TransformerXlShape s = {};
    Buffer<> q, k, v, pos, u, v_bias, y;
    Buffer<uint8_t> scratch;

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("n"), p("valid"), p("heads"), p("dim"), float(lbb::param(c, "scale"))};
        if (s.dim < 1 || s.dim > 256) throw lbb::Unsupported("heads of 1 to 256 channels");
        const size_t row = size_t(s.heads) * s.dim;
        q.load(c, "q", s.n * row);
        k.load(c, "k", s.n * row);
        v.load(c, "v", s.n * row);
        pos.load(c, "pos", (2 * size_t(s.n) - 1) * row);
        u.load(c, "u", row);
        v_bias.load(c, "v_bias", row);
        y.alloc(s.n * row);
        scratch.alloc(transformer_xl_attention_rocm_scratch_bytes(s));
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (transformer_xl_attention_rocm(s, q.p, k.p, v.p, pos.p, u.p, v_bias.p, y.p, scratch.p, device.stream))
                throw std::runtime_error(transformer_xl_attention_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) { y.read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
