#include "plugin.h"
#include "sinkhorn.h"

#include <vector>

namespace {

struct State {
    std::string op;
    int m, hc, h = 0, iters = 0;
    float mix_eps = 0, split_eps = 0, rms_eps = 0;
    std::vector<float> streams, W, scale, base, norm, mixes, x, y, pre, post, comb;

    explicit State(const lbb_case& c) : op(c.op), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))) {
        if (!sinkhorn_avx512::available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (hc < 1 || hc > sinkhorn_avx512::MAX_HC) throw lbb::Unsupported("1 to 8 streams");
        const int64_t rows = 2 * hc + hc * hc;
        const auto in = [&](const char* name, int64_t n) {
            const float* p = lbb::input(c, name, n);
            return std::vector<float>(p, p + n);
        };
        if (op == "post") {
            if (lbb::param(c, "src_minor") != 0) throw lbb::Unsupported("comb is read as split stores it (src_minor = 0)");
            h = int(lbb::param(c, "h"));
            streams = in("streams", int64_t(m) * hc * h);
            y = in("y", int64_t(m) * h);
            post = in("post", int64_t(m) * hc);
            comb = in("comb", int64_t(m) * hc * hc);
            return;
        }
        iters = int(lbb::param(c, "iters"));
        split_eps = float(lbb::param(c, "split_eps"));
        scale = in("scale", 3);
        base = in("base", rows);
        pre.resize(size_t(m) * hc);
        post.resize(size_t(m) * hc);
        comb.resize(size_t(m) * hc * hc);
        if (op == "split") {
            mixes = in("mixes", m * rows);
        } else if (op == "pre") {
            h = int(lbb::param(c, "h"));
            mix_eps = float(lbb::param(c, "mix_eps"));
            rms_eps = float(lbb::param(c, "rms_eps"));
            streams = in("streams", int64_t(m) * hc * h);
            W = in("W", rows * hc * h);
            norm = in("norm", h);
            x.resize(size_t(m) * h);
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
    }

    void run() {
        const size_t c2 = size_t(hc) * hc, k = size_t(hc) * h, rows = 2 * hc + c2;
        for (size_t t = 0; t < size_t(m); ++t) {
            if (op == "split")
                sinkhorn_avx512::split(&mixes[t * rows], scale.data(), base.data(), hc, iters, split_eps, &pre[t * hc],
                                       &post[t * hc], &comb[t * c2]);
            else if (op == "pre")
                sinkhorn_avx512::pre(&streams[t * k], W.data(), scale.data(), base.data(), norm.data(), hc, h, iters, mix_eps,
                                     split_eps, rms_eps, &x[t * h], &pre[t * hc], &post[t * hc], &comb[t * c2]);
            else
                sinkhorn_avx512::post(&streams[t * k], &y[t * h], &post[t * hc], &comb[t * c2], hc, h);
        }
    }

    void read(const lbb_case& c) {
        const auto out = [&](const char* name, const std::vector<float>& v) {
            std::memcpy(lbb::output(c, name, int64_t(v.size())), v.data(), v.size() * sizeof(float));
        };
        if (op == "post") return out("streams", streams);
        out("pre", pre);
        out("post", post);
        out("comb", comb);
        if (op == "pre") out("x", x);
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
