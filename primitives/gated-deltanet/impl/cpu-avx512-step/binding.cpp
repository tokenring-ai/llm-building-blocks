#include "joined_step.h"
#include "plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>

namespace {

using namespace gated_deltanet_step_avx512;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
struct Floats {
    std::unique_ptr<float[], Free> p;
    size_t count = 0;
    void alloc(size_t n) {
        count = n;
        p.reset(static_cast<float*>(std::aligned_alloc(64, (n * sizeof(float) + 63) & ~size_t(63))));
        std::fill_n(p.get(), n, NAN);  // so that an output never written cannot pass
    }
    float* load(const lbb_case& c, const char* name, size_t n) {
        const float* in = lbb::input(c, name, int64_t(n));
        alloc(n);
        std::copy_n(in, n, p.get());
        return p.get();
    }
    void read(const lbb_case& c, const char* name) const { std::copy_n(p.get(), count, lbb::output(c, name, int64_t(count))); }
};

struct State {
    Args a{};
    int n, piece;
    size_t channels;
    Floats qkv, z, alpha, b, conv, rate, dt, norm, history, state, out, scratch;

    explicit State(const lbb_case& c) {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (c.op != std::string("step")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        a.m = p("m"), a.nk = p("nk"), a.nv = p("nv"), a.dk = p("dk"), a.dv = p("dv"), a.taps = p("taps"), n = p("n"), piece = p("piece");
        if (a.m < 1 || n < 1 || a.nk < 1 || a.nv < a.nk || a.nv % a.nk || a.dk < 1 || a.dv < 1) throw lbb::Unsupported("nv is a multiple of nk");
        if (a.taps < 2 || a.taps > 8) throw lbb::Unsupported("2 to 8 taps");
        if (piece <= 0) piece = a.m;
        a.periodic = p("periodic"), a.eps = float(lbb::param(c, "eps")), a.eps_out = float(lbb::param(c, "eps_out"));
        const size_t rows = size_t(n) * a.m, nv = a.nv;
        channels = 2 * size_t(a.nk) * a.dk + nv * a.dv;
        a.qkv = qkv.load(c, "qkv", rows * channels), a.z = z.load(c, "z", rows * nv * a.dv);
        a.alpha = alpha.load(c, "alpha", rows * nv), a.b = b.load(c, "b", rows * nv);
        a.conv = conv.load(c, "conv", channels * a.taps), a.a = rate.load(c, "a", nv), a.dt = dt.load(c, "dt", nv), a.norm = norm.load(c, "norm", a.dv);
        a.history = history.load(c, "history", size_t(n) * (a.taps - 1) * channels), a.state = state.load(c, "state", size_t(n) * nv * a.dk * a.dv);
        out.alloc(rows * nv * a.dv), a.out = out.p.get();
        scratch.alloc(scratch_floats(a.dk, a.dv));
    }

    void run() {
        const size_t heads = size_t(a.nv) * a.dv;
        for (int t = 0; t < a.m; t += piece)
            for (int i = 0; i < n; ++i) {
                const size_t row = size_t(i) * a.m + t;
                Args s = a;
                s.m = std::min(piece, a.m - t);
                s.qkv += row * channels, s.z += row * heads, s.out += row * heads, s.alpha += row * a.nv, s.b += row * a.nv;
                s.history += size_t(i) * (a.taps - 1) * channels, s.state += size_t(i) * heads * a.dk;
                step(s, 0, a.nk, scratch.p.get());
            }
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        for (int i = 0; i < reps; ++i) static_cast<State*>(s)->run();
    });
}
int lbb_read(void* p, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        const State& s = *static_cast<State*>(p);
        s.out.read(*c, "out"), s.history.read(*c, "history"), s.state.read(*c, "state");
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
