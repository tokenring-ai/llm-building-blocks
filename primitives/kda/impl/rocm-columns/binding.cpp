#include "kda_rocm.h"
#include "rocm.h"

#include <algorithm>

namespace {

struct State {
    lbb::rocm::Device device;
    int m, heads, dk, dv, chunk;
    float eps;
    lbb::rocm::Buffer<> q, k, v, g, beta, state, y;

    State(const lbb_case& c, int index)
        : device(index), m(int(lbb::param(c, "m"))), heads(int(lbb::param(c, "heads"))), dk(int(lbb::param(c, "dk"))),
          dv(int(lbb::param(c, "dv"))), chunk(int(lbb::param(c, "chunk"))), eps(float(lbb::param(c, "qk_eps"))) {
        if (std::string(c.op) != "scan") throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (dk < 1 || dk > 256) throw lbb::Unsupported("1 to 256 key channels");
        const size_t M = m, H = heads;
        q.load(c, "q", M * H * dk);
        k.load(c, "k", M * H * dk);
        v.load(c, "v", M * H * dv);
        g.load(c, "g", M * H * dk);
        beta.load(c, "beta", M * H);
        state.load(c, "state", H * dk * dv);
        y.alloc(M * H * dv);
    }

    void run(int reps) {
        device.select();
        const size_t ldk = size_t(heads) * dk, ldv = size_t(heads) * dv, ldb = size_t(heads);
        for (int i = 0; i < reps; ++i)
            for (int t = 0; t < m; t += chunk)
                if (kda_rocm_scan(state.p, q.p + t * ldk, k.p + t * ldk, v.p + t * ldv, g.p + t * ldk, beta.p + t * ldb,
                                  y.p + t * ldv, std::min(chunk, m - t), heads, dk, dv, eps, device.stream))
                    throw std::runtime_error(kda_rocm_error());
        device.wait();
    }

    void read(const lbb_case& c) {
        y.read(c, "y");
        state.read(c, "state");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
