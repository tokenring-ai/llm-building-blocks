#include "gated_deltanet.h"
#include "plugin.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace {

constexpr size_t PAD = 16;  // floats after the state, the outputs and the scratch memory: must stay as they are
constexpr float MARK = 12345.f;

struct State {
    int m, nk, nv, dk, dv, piece;
    std::vector<float> q, k, v, g, beta, state, y, scratch;
    gated_deltanet_neon::Args a{};

    explicit State(const lbb_case& c) {
        if (c.op != std::string("delta")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), nk = p("nk"), nv = p("nv"), dk = p("dk"), dv = p("dv"), piece = p("piece");
        if (m < 1 || nk < 1 || dk < 1 || dv < 1 || nv < nk || nv % nk) throw lbb::Unsupported("nv is a multiple of nk");
        if (piece <= 0) piece = m;
        const auto in = [&](std::vector<float>& to, const char* name, int64_t n) {
            const float* f = lbb::input(c, name, n);
            to.assign(f, f + n);
        };
        in(q, "q", int64_t(m) * nk * dk);
        in(k, "k", int64_t(m) * nk * dk);
        in(v, "v", int64_t(m) * nv * dv);
        in(g, "g", int64_t(m) * nv);
        in(beta, "beta", int64_t(m) * nv);
        in(state, "state", int64_t(nv) * dk * dv);
        state.resize(state.size() + PAD, MARK);
        y.resize(v.size() + PAD, MARK);
        scratch.resize(gated_deltanet_neon::scratch_floats(dk) + PAD, MARK);
        a.nk = nk, a.nv = nv, a.dk = dk, a.dv = dv, a.state = state.data();
        a.periodic = p("periodic"), a.l2norm = p("l2norm"), a.eps = float(lbb::param(c, "eps"));
    }

    void run() {
        for (int t = 0; t < m; t += piece) {
            const size_t row = t;
            a.m = std::min(piece, m - t);
            a.q = &q[row * nk * dk], a.k = &k[row * nk * dk], a.v = &v[row * nv * dv], a.y = &y[row * nv * dv];
            a.g = &g[row * nv], a.beta = &beta[row * nv];
            gated_deltanet_neon::delta(a, 0, nk, scratch.data());
        }
    }

    void read(const lbb_case& c) {
        for (const auto* a : {&state, &y, &scratch})
            if (std::count(a->end() - PAD, a->end(), MARK) != PAD) throw std::runtime_error("wrote past the end of a tensor");
        std::memcpy(lbb::output(c, "y", int64_t(y.size() - PAD)), y.data(), (y.size() - PAD) * sizeof(float));
        std::memcpy(lbb::output(c, "state", int64_t(state.size() - PAD)), state.data(), (state.size() - PAD) * sizeof(float));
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
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
