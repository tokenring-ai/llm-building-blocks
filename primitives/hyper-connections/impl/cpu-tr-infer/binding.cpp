#include "hyper_connections.h"
#include "plugin.h"

#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
namespace hc_cpu = hyper_connections_cpu;

// An array with a few numbers after its end that must stay as they are.
template <class T>
struct Array {
    static constexpr size_t GUARD = 32;
    std::vector<T> v;
    size_t n = 0;
    void alloc(size_t count) {
        n = count;
        v.assign(n + GUARD, T(12345));
        const T blank = std::is_same<T, float>::value ? T(std::numeric_limits<float>::quiet_NaN()) : T(0xffff);
        std::fill(v.begin(), v.begin() + n, blank);
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        alloc(count);
        std::memcpy(v.data(), lbb::input<T>(c, name, int64_t(n)), n * sizeof(T));
    }
    void read(const lbb_case& c, const char* name) const {
        for (size_t i = n; i < v.size(); ++i)
            if (v[i] != T(12345)) throw std::runtime_error(std::string("wrote past the end of ") + name);
        std::memcpy(lbb::output<T>(c, name, int64_t(n)), v.data(), n * sizeof(T));
    }
    T* p() { return n ? v.data() : nullptr; }
};

struct State {
    std::string op;
    int m, hc, h;
    bool rounded;
    float rms_eps = 0;
    hc_cpu::PreEps eps{};
    Array<float> streams, y, post, W, scale, base, norm, norms, inject, xn, gates, x, next_post;
    Array<uint16_t> xn16, gates16;

    explicit State(const lbb_case& c) : op(c.op), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))), h(int(lbb::param(c, "h"))) {
        if (!hc_cpu::available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (hc < 1 || hc > hc_cpu::MAX_HC) throw lbb::Unsupported("1 to 8 streams");
        const std::string tail = "_bf16";
        rounded = op.size() > tail.size() && op.compare(op.size() - tail.size(), tail.size(), tail) == 0;
        if (rounded) op.resize(op.size() - tail.size());
        const size_t M = m, k = size_t(hc) * h;
        if (op == "mix") {
            if (rounded) xn16.load(c, "xn", M * k), gates16.load(c, "gates", M * k);
            else xn.load(c, "xn", M * k), gates.load(c, "gates", M * k);
            x.alloc(M * h);
            return;
        }
        streams.load(c, "streams", M * k);
        if (op == "pre") {
            W.load(c, "W", 2 * hc * k);
            scale.load(c, "scale", 2);
            base.load(c, "base", 2 * hc);
            norm.load(c, "norm", h);
            eps = {float(lbb::param(c, "mix_eps")), float(lbb::param(c, "rms_eps")), float(lbb::param(c, "gate_eps")),
                   float(lbb::param(c, "magnitude"))};
            x.alloc(M * h);
            post.alloc(M * hc);
            return;
        }
        if (op != "norm_inject") {
            y.load(c, "y", M * h);
            post.load(c, "post", M * hc);
        }
        if (op == "post") return;
        rms_eps = float(lbb::param(c, "rms_eps"));
        if (op == "norm_post") {
            norm.load(c, "norm", h);
            return;
        }
        norms.load(c, "norms", k);
        inject.load(c, "inject", hc * k);
        next_post.alloc(M * hc);
        if (rounded) xn16.alloc(M * k);
        else xn.alloc(M * k);
    }

    void run() {
        if (op == "pre") return hc_cpu::pre(streams.p(), W.p(), scale.p(), base.p(), norm.p(), m, hc, h, eps, x.p(), post.p());
        if (op == "norm_post") return hc_cpu::norm_post(streams.p(), y.p(), post.p(), norm.p(), m, hc, h, rms_eps);
        if (op == "post") return hc_cpu::post(streams.p(), y.p(), post.p(), m, hc, h);
        if (op == "mix") return rounded ? hc_cpu::mix(xn16.p(), gates16.p(), m, hc, h, x.p()) : hc_cpu::mix(xn.p(), gates.p(), m, hc, h, x.p());
        if (rounded) hc_cpu::norm_inject(streams.p(), y.p(), post.p(), norms.p(), inject.p(), m, hc, h, rms_eps, xn16.p(), next_post.p());
        else hc_cpu::norm_inject(streams.p(), y.p(), post.p(), norms.p(), inject.p(), m, hc, h, rms_eps, xn.p(), next_post.p());
    }

    void read(const lbb_case& c) {
        if (op == "mix" || op == "pre") x.read(c, "x");
        if (op == "pre") post.read(c, "post");
        if (op == "norm_post" || op == "post" || op == "post_norm_inject") streams.read(c, "streams");
        if (op == "norm_inject" || op == "post_norm_inject") {
            next_post.read(c, "next_post");
            if (rounded) xn16.read(c, "xn");
            else xn.read(c, "xn");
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
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
