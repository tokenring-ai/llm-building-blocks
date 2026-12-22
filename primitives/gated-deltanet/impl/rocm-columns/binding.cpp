#include "gated_deltanet.h"
#include "rocm.h"

#include <algorithm>

namespace {

struct State {
    lbb::rocm::Device device;
    int m, piece;
    lbb::rocm::Buffer<> q, k, v, g, beta, state, y;
    GatedDeltaNetArgs a{};

    State(const lbb_case& c, int index) : device(index) {
        if (c.op != std::string("delta")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), piece = p("piece"), a.nk = p("nk"), a.nv = p("nv"), a.dk = p("dk"), a.dv = p("dv");
        if (a.dk < 1 || a.dk > 256) throw lbb::Unsupported("1 to 256 keys a head");
        if (m < 1 || a.nk < 1 || a.nv < a.nk || a.nv % a.nk) throw lbb::Unsupported("nv is a multiple of nk");
        if (piece <= 0) piece = m;
        const size_t M = m, K = M * a.nk * a.dk, V = M * a.nv * a.dv;
        q.load(c, "q", K);
        k.load(c, "k", K);
        v.load(c, "v", V);
        g.load(c, "g", M * a.nv);
        beta.load(c, "beta", M * a.nv);
        state.load(c, "state", size_t(a.nv) * a.dk * a.dv);
        y.alloc(V);
        a.state = state.p, a.periodic = p("periodic"), a.l2norm = p("l2norm"), a.eps = float(lbb::param(c, "eps"));
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            for (int t = 0; t < m; t += piece) {
                const size_t row = t, K = row * a.nk * a.dk, V = row * a.nv * a.dv, G = row * a.nv;
                a.m = std::min(piece, m - t);
                a.q = q.p + K, a.k = k.p + K, a.v = v.p + V, a.y = y.p + V, a.g = g.p + G, a.beta = beta.p + G;
                if (gated_deltanet(&a, device.stream)) throw std::runtime_error(gated_deltanet_error());
            }
        device.wait();
    }

    void read(const lbb_case& c) {
        y.read(c, "y");
        state.read(c, "state");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
