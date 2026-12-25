#include "rocm.h"
#include "conformer_convolution_rocm.h"

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    bool gate;
    int n, channels, valid = 0;
    ConformerConvolution s = {};
    Buffer<> x, weight, bias, norm_scale, norm_shift, y;

    State(const lbb_case& c, int index) : device(index), gate(!std::strcmp(c.op, "gate")) {
        if (!gate && std::strcmp(c.op, "convolve")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        n = p("n"), channels = p("channels");
        x.load(c, "x", size_t(n) * channels * (gate ? 2 : 1));
        if (gate) {
            valid = p("valid");
        } else {
            s = {channels, p("taps"), p("before"), p("silu") != 0};
            weight.load(c, "weight", size_t(channels) * s.taps);
            bias.load(c, "bias", channels);
            if (p("norm")) norm_scale.load(c, "norm_scale", channels), norm_shift.load(c, "norm_shift", channels);
        }
        y.alloc(size_t(n) * channels);
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) {
            const int failed = gate ? conformer_convolution_rocm_gate(n, channels, valid, x.p, y.p, device.stream)
                                    : conformer_convolution_rocm_convolve(s, n, x.p, weight.p, bias.p, norm_scale.p, norm_shift.p, y.p, device.stream);
            if (failed) throw std::runtime_error(conformer_convolution_rocm_error());
        }
        device.wait();
    }
    void read(const lbb_case& c) { y.read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
