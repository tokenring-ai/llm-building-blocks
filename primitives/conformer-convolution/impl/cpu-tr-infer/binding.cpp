#include "plugin.h"
#include "conformer_convolution.h"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using namespace conformer_convolution;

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
    bool gated;
    int n, channels, valid = 0;
    Convolution s = {};
    std::vector<float> x, weight, bias, norm_scale, norm_shift, y;
    std::unique_ptr<void, Free> scratch;

    explicit State(const lbb_case& c) : gated(!std::strcmp(c.op, "gate")) {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (!gated && std::strcmp(c.op, "convolve")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        n = p("n"), channels = p("channels");
        x = load(c, "x", int64_t(n) * channels * (gated ? 2 : 1));
        if (gated) {
            valid = p("valid");
        } else {
            s = {channels, p("taps"), p("before"), p("silu") != 0};
            weight = load(c, "weight", int64_t(channels) * s.taps), bias = load(c, "bias", channels);
            if (p("norm")) norm_scale = load(c, "norm_scale", channels), norm_shift = load(c, "norm_shift", channels);
            scratch = scratch_of(scratch_bytes(s));
        }
        y.assign(size_t(n) * channels, NAN);
    }
    void run() {
        if (gated) gate(channels, valid, x.data(), y.data(), 0, n);
        else convolve(s, n, x.data(), weight.data(), bias.data(), norm_scale.empty() ? nullptr : norm_scale.data(),
                      norm_shift.empty() ? nullptr : norm_shift.data(), y.data(), scratch.get(), 0, n);
    }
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
