#include "rocm.h"
#include "encoder_attention_rocm.h"

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    int n, heads;
    bool attend;
    EncoderRotation r = {};
    EncoderAttentionShape s = {};
    Buffer<> x, freq, q, k, v, y;
    Buffer<int32_t> pos, begin, end;
    Buffer<uint8_t> scratch;

    State(const lbb_case& c, int index) : device(index), attend(!std::strcmp(c.op, "attend")) {
        if (!attend && std::strcmp(c.op, "rotate")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        n = p("n"), heads = p("heads");
        const int dim = p("dim");
        const size_t count = size_t(n) * heads * dim;
        if (attend) {
            if (dim < 1 || dim > 256) throw lbb::Unsupported("heads of 1 to 256 channels");
            s = {n, heads, dim, float(lbb::param(c, "scale"))};
            q.load(c, "q", count);
            k.load(c, "k", count);
            v.load(c, "v", count);
            if (p("ranges")) begin.load(c, "begin", n), end.load(c, "end", n);
            y.alloc(count);
            scratch.alloc(encoder_attention_rocm_scratch_bytes(&s));
        } else {
            r = {dim, p("sections"), p("adjacent"), p("split")};
            x.load(c, "x", count);
            pos.load(c, "pos", size_t(n) * 2);
            freq.load(c, "freq", dim / 2);
        }
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) {
            const int failed = attend ? encoder_attention_rocm_attend(&s, q.p, k.p, v.p, begin.p, end.p, y.p, scratch.p, device.stream)
                                      : encoder_attention_rocm_rotate(&r, n, heads, pos.p, freq.p, x.p, device.stream);
            if (failed) throw std::runtime_error(encoder_attention_rocm_error());
        }
        device.wait();
    }
    void read(const lbb_case& c) { attend ? y.read(c, "y") : x.read(c, "x"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
