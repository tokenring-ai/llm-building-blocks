#include "kda.h"
#include "plugin.h"

#include <algorithm>
#include <vector>

namespace {

struct State {
    int m, heads, dk, dv, chunk;
    float eps;
    std::vector<float> q, k, v, g, beta, state, y;

    explicit State(const lbb_case& c)
        : m(int(lbb::param(c, "m"))), heads(int(lbb::param(c, "heads"))), dk(int(lbb::param(c, "dk"))),
          dv(int(lbb::param(c, "dv"))), chunk(int(lbb::param(c, "chunk"))), eps(float(lbb::param(c, "qk_eps"))) {
        if (!kda_avx512::available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (std::string(c.op) != "scan") throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (dk < 1 || dk > kda_avx512::MAX_DK) throw lbb::Unsupported("1 to 256 key channels");
        const auto in = [&](const char* name, int64_t n) {
            const float* p = lbb::input(c, name, n);
            return std::vector<float>(p, p + n);
        };
        const int64_t M = m, H = heads;
        q = in("q", M * H * dk);
        k = in("k", M * H * dk);
        v = in("v", M * H * dv);
        g = in("g", M * H * dk);
        beta = in("beta", M * H);
        state = in("state", H * dk * dv);
        y.resize(size_t(M * H * dv));
    }

    void run() {
        const size_t ldk = size_t(heads) * dk, ldv = size_t(heads) * dv, ldb = size_t(heads);
        for (int t = 0; t < m; t += chunk)
            for (size_t h = 0; h < size_t(heads); ++h)
                kda_avx512::scan(&state[h * dk * dv], &q[t * ldk + h * dk], &k[t * ldk + h * dk], &v[t * ldv + h * dv],
                                 &g[t * ldk + h * dk], &beta[t * ldb + h], &y[t * ldv + h * dv], std::min(chunk, m - t), dk,
                                 dv, ldk, ldv, ldb, eps);
    }

    void read(const lbb_case& c) {
        const auto out = [&](const char* name, const std::vector<float>& x) {
            std::memcpy(lbb::output(c, name, int64_t(x.size())), x.data(), x.size() * sizeof(float));
        };
        out("y", y);
        out("state", state);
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
