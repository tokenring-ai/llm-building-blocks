#include "rocm.h"
#include "short_convolution_rocm.h"

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    ShortConvolution a{};
    BlockConvolution b{};
    ShortConvolutionForm form = ShortConvolutionForm::silu;
    const bool block;
    Buffer<> in, history, weight, own, y;
    Buffer<int32_t> segment;

    State(const lbb_case& c, int index) : device(index), block(!std::strcmp(c.op, "block")) {
        const std::string op = c.op;
        if (op == "silu_bf16") form = ShortConvolutionForm::silu_bf16;
        else if (op == "gated") form = ShortConvolutionForm::gated;
        else if (op != "silu" && !block) throw lbb::Unsupported("no operation " + op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const int m = p("m"), channels = p("channels"), taps = p("taps");
        const size_t numbers = size_t(m) * channels;
        if (taps < (block ? 1 : 2) || taps > 8) throw lbb::Unsupported("too few or too many taps");
        y.alloc(numbers);
        if (block) {
            const int group = p("group"), sides = p("sides");
            in.load(c, "x", numbers);
            weight.load(c, "weight", size_t(sides) * taps * channels);
            own.load(c, "own", size_t(m) * sides * taps * (channels / group));
            segment.load(c, "segment", m);
            b = {m, channels, taps, group, sides, p("side"), weight.p, own.p, segment.p};
            return;
        }
        if (form == ShortConvolutionForm::gated) in.load(c, "bcx", 3 * numbers);
        else in.load(c, "x", numbers);
        history.load(c, "history", size_t(taps - 1) * channels);
        weight.load(c, "weight", size_t(taps) * channels);
        a = {m, channels, taps, weight.p};
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (block ? block_convolution_rocm(b, in.p, y.p, device.stream) : short_convolution_rocm(form, a, in.p, history.p, y.p, device.stream))
                throw std::runtime_error(short_convolution_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) {
        y.read(c, "y");
        if (!block) history.read(c, "history");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
