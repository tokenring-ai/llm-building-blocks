#include "gated_delta_product.h"
#include "plugin.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

constexpr size_t GUARD = 4096;  // floats behind the outputs that nobody may write

struct State {
    int m, nk, nv, nh, dk, dv, piece;
    std::vector<float> q, k, v, g, beta, state, y, scratch;
    gated_delta_product_serial::Args a{};

    explicit State(const lbb_case& c) {
        if (!gated_delta_product_serial::available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (c.op != std::string("delta")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), nk = p("nk"), nv = p("nv"), nh = p("nh"), dk = p("dk"), dv = p("dv"), piece = p("piece");
        if (m < 1 || nk < 1 || nh < 1 || dk < 1 || dv < 1 || nv < nk || nv % nk) throw lbb::Unsupported("nv is a multiple of nk");
        if (piece <= 0) piece = m;
        const auto in = [&](std::vector<float>& to, const char* name, int64_t n) {
            const float* f = lbb::input(c, name, n);
            to.assign(f, f + n);
        };
        in(q, "q", int64_t(m) * nk * dk);
        in(k, "k", int64_t(m) * nk * nh * dk);
        in(v, "v", int64_t(m) * nv * nh * dv);
        in(g, "g", int64_t(m) * nv);
        in(beta, "beta", int64_t(m) * nv * nh);
        in(state, "state", int64_t(nv) * dk * dv);
        y.assign(int64_t(m) * nv * dv + GUARD, NAN);
        state.resize(state.size() + GUARD, NAN);
        scratch.resize(gated_delta_product_serial::scratch_floats(nh, dk, dv));
        a.nk = nk, a.nv = nv, a.nh = nh, a.dk = dk, a.dv = dv, a.state = state.data();
        a.periodic = p("periodic"), a.l2norm = p("l2norm"), a.eps = float(lbb::param(c, "eps"));
    }

    void run() {
        for (int t = 0; t < m; t += piece) {
            const size_t row = t;
            a.m = std::min(piece, m - t);
            a.q = &q[row * nk * dk], a.k = &k[row * nk * nh * dk], a.v = &v[row * nv * nh * dv], a.y = &y[row * nv * dv];
            a.g = &g[row * nv], a.beta = &beta[row * nv * nh];
            gated_delta_product_serial::delta(a, 0, nk, scratch.data());
        }
    }

    void read(const lbb_case& c) {
        copy(y, c, "y");
        copy(state, c, "state");
    }
    static void copy(const std::vector<float>& x, const lbb_case& c, const char* name) {
        const size_t n = x.size() - GUARD;
        std::memcpy(lbb::output(c, name, int64_t(n)), x.data(), n * sizeof(float));
        for (size_t i = n; i < x.size(); ++i)
            if (!std::isnan(x[i])) throw std::runtime_error(std::string(name) + " was written past its end");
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
