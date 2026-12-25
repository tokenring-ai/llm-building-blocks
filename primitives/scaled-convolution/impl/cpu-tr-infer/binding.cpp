#include "plugin.h"
#include "scaled_convolution.h"

#include <cmath>
#include <cstdlib>
#include <memory>

namespace {

using namespace scaled_convolution;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
struct Floats {
    std::unique_ptr<float[], Free> p;
    size_t count = 0;
    void alloc(size_t n) {
        count = n;
        p.reset(static_cast<float*>(std::aligned_alloc(64, (n * sizeof(float) + 63) & ~size_t(63))));
        for (size_t i = 0; i < n; ++i) p[i] = NAN;
    }
    void load(const lbb_case& c, const char* name, int64_t n) {
        const float* in = lbb::input(c, name, n);
        alloc(size_t(n));
        std::memcpy(p.get(), in, count * sizeof(float));
    }
    void read(const lbb_case& c, const char* name) const { std::memcpy(lbb::output(c, name, int64_t(count)), p.get(), count * sizeof(float)); }
};

struct State {
    Convolution s;
    Floats x, history, weight, own, y;

    explicit State(const lbb_case& c) {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        const bool dynamic = !std::strcmp(c.op, "dynamic");
        if (!dynamic && std::strcmp(c.op, "static")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("m"), p("channels"), p("taps"), dynamic ? p("heads") : 0, float(lbb::param(c, "scale")), nullptr, nullptr};
        if (s.taps < 2 || s.taps > 8) throw lbb::Unsupported("2 to 8 taps");
        x.load(c, "x", int64_t(s.m) * s.channels);
        history.load(c, "history", int64_t(s.taps - 1) * s.channels);
        weight.load(c, "weight", int64_t(s.taps) * s.channels);
        if (dynamic) own.load(c, "own", int64_t(s.m) * s.heads * s.taps);
        y.alloc(x.count);
        s.weight = weight.p.get();
        s.own = own.p.get();
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c); });
}
int lbb_run(void* p, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        State& s = *static_cast<State*>(p);
        for (int i = 0; i < reps; ++i) convolve(s.s, s.x.p.get(), s.history.p.get(), s.y.p.get(), 0, s.s.channels);
    });
}
int lbb_read(void* p, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        static_cast<State*>(p)->y.read(*c, "y");
        static_cast<State*>(p)->history.read(*c, "history");
    });
}
void lbb_close(void* p) { delete static_cast<State*>(p); }
}
