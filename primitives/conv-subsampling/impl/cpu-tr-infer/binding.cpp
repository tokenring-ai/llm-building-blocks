#include "plugin.h"
#include "conv_subsampling.h"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using namespace conv_subsampling;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
std::unique_ptr<void, Free> scratch_of(size_t bytes) {
    bytes = (bytes + 63) / 64 * 64;
    std::unique_ptr<void, Free> p(std::aligned_alloc(64, bytes));
    std::memset(p.get(), 0xff, bytes);
    return p;
}
std::vector<float> load(const lbb_case& c, const char* name, int64_t count) {
    const float* in = lbb::input(c, name, count);
    return std::vector<float>(in, in + count);
}

struct State {
    Convolution s;
    std::vector<float> x, weight, bias, y;
    std::unique_ptr<void, Free> scratch;

    explicit State(const lbb_case& c) {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (std::strcmp(c.op, "convolve")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("in"), p("out"), p("frames"), p("bins"), p("valid"), p("kernel"), p("stride"), p("pad"), p("pad_end"), p("depthwise") != 0, p("relu") != 0};
        x = load(c, "x", int64_t(s.in) * s.frames * s.bins);
        weight = load(c, "weight", int64_t(s.out) * (s.depthwise ? 1 : s.in) * s.kernel * s.kernel), bias = load(c, "bias", s.out);
        const Size to = size(s);
        y.assign(size_t(s.out) * to.frames * to.bins, NAN);
        scratch = scratch_of(scratch_bytes(s));
    }
    void run() { convolve(s, x.data(), weight.data(), bias.data(), y.data(), scratch.get(), 0, s.out); }
    void read(const lbb_case& c) const { std::memcpy(lbb::output(c, "y", int64_t(y.size())), y.data(), y.size() * sizeof(float)); }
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
    return lbb::guard(err, n, [&] { static_cast<State*>(p)->read(*c); });
}
void lbb_close(void* p) { delete static_cast<State*>(p); }
}
