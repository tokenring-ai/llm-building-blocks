#include "rocm.h"
#include "scaled_convolution_rocm.h"

namespace {

struct State {
    lbb::rocm::Device device;
    scr_convolution a{};
    lbb::rocm::Buffer<> x, history, weight, own, y;

    State(const lbb_case& c, int index) : device(index) {
        const std::string op = c.op;
        const bool dynamic = op == "dynamic";
        if (!dynamic && op != "static") throw lbb::Unsupported("no operation " + op);
        const auto number = [&](const char* name) { return int(lbb::param(c, name)); };
        a.m = number("m"), a.channels = number("channels"), a.taps = number("taps"), a.heads = dynamic ? number("heads") : 0;
        a.scale = float(lbb::param(c, "scale"));
        if (a.taps < 2 || a.taps > 8) throw lbb::Unsupported("2 to 8 taps");
        const size_t m = a.m, n = a.channels;
        x.load(c, "x", m * n);
        history.load(c, "history", (a.taps - 1) * n);
        weight.load(c, "weight", a.taps * n);
        if (dynamic) own.load(c, "own", m * a.heads * a.taps);
        y.alloc(m * n);
        a.weight = weight.p, a.own = own.p;
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (scaled_convolution_rocm(&a, x.p, history.p, y.p, device.stream)) throw std::runtime_error(scaled_convolution_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) {
        y.read(c, "y");
        history.read(c, "history");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
