#include "plugin.h"
#include "short_convolution.h"

#include <cmath>
#include <cstdlib>
#include <memory>

namespace {

using namespace short_convolution;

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
    Convolution a{};
    Block b{};
    Form form = Form::silu;
    bool block;
    Floats in, history, weight, own, y;
    std::unique_ptr<int32_t[]> segment;

    explicit State(const lbb_case& c) {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        const std::string op = c.op;
        block = op == "block";
        if (op == "silu_bf16") form = Form::silu_bf16;
        else if (op == "gated") form = Form::gated;
        else if (op != "silu" && !block) throw lbb::Unsupported("no operation " + op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const int m = p("m"), channels = p("channels"), taps = p("taps");
        const int64_t numbers = int64_t(m) * channels;
        if (taps < (block ? 1 : 2) || taps > 8) throw lbb::Unsupported("too few or too many taps");
        y.alloc(size_t(numbers));
        if (block) {
            const int group = p("group"), sides = p("sides");
            in.load(c, "x", numbers);
            weight.load(c, "weight", int64_t(sides) * taps * channels);
            own.load(c, "own", int64_t(m) * sides * taps * (channels / group));
            segment.reset(new int32_t[size_t(m)]);
            std::memcpy(segment.get(), lbb::input<int32_t>(c, "segment", m), size_t(m) * sizeof(int32_t));
            b = {m, channels, taps, group, sides, p("side"), weight.p.get(), own.p.get(), segment.get()};
            return;
        }
        if (form == Form::gated) in.load(c, "bcx", 3 * numbers);
        else in.load(c, "x", numbers);
        history.load(c, "history", int64_t(taps - 1) * channels);
        weight.load(c, "weight", int64_t(taps) * channels);
        a = {m, channels, taps, weight.p.get()};
    }
    void run() {
        if (block) convolve(b, in.p.get(), y.p.get(), 0, b.channels);
        else convolve(form, a, in.p.get(), history.p.get(), y.p.get(), 0, a.channels);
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
        for (int i = 0; i < reps; ++i) static_cast<State*>(p)->run();
    });
}
int lbb_read(void* p, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        const State& s = *static_cast<State*>(p);
        s.y.read(*c, "y");
        if (!s.block) s.history.read(*c, "history");
    });
}
void lbb_close(void* p) { delete static_cast<State*>(p); }
}
