#include "rocm.h"
#include "conv_subsampling_rocm.h"

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    ConvSubsampling s = {};
    Buffer<> x, weight, bias, y;

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "convolve")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("in"), p("out"), p("frames"), p("bins"), p("valid"), p("kernel"), p("stride"), p("pad"), p("pad_end"), p("depthwise") != 0, p("relu") != 0};
        x.load(c, "x", size_t(s.in) * s.frames * s.bins);
        weight.load(c, "weight", size_t(s.out) * (s.depthwise ? 1 : s.in) * s.kernel * s.kernel);
        bias.load(c, "bias", s.out);
        const ConvSubsamplingSize to = conv_subsampling_rocm_size(s);
        y.alloc(size_t(s.out) * to.frames * to.bins);
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (conv_subsampling_rocm(s, x.p, weight.p, bias.p, y.p, device.stream)) throw std::runtime_error(conv_subsampling_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) { y.read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
