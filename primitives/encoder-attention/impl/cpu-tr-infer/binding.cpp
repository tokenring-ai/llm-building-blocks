#include "plugin.h"
#include "encoder_attention.h"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using namespace encoder_attention;

struct Free {
    void operator()(void* p) const { std::free(p); }
};

struct State {
    bool attend;
    int n, heads;
    Rotation r = {};
    Shape s = {};
    std::vector<float> x, freq, q, k, v, y;
    std::vector<int32_t> pos, begin, end;
    std::unique_ptr<void, Free> scratch;

    explicit State(const lbb_case& c) : attend(std::string(c.op) == "attend") {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (!attend && std::string(c.op) != "rotate") throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const auto load = [&](auto& to, const char* name, int64_t count) {
            const auto* in = lbb::input<std::decay_t<decltype(to[0])>>(c, name, count);
            to.assign(in, in + count);
        };
        n = p("n"), heads = p("heads");
        const int dim = p("dim");
        const int64_t count = int64_t(n) * heads * dim;
        if (attend) {
            s = {n, heads, dim, float(lbb::param(c, "scale"))};
            load(q, "q", count);
            load(k, "k", count);
            load(v, "v", count);
            if (p("ranges")) load(begin, "begin", n), load(end, "end", n);
            y.assign(size_t(count), NAN);
            scratch.reset(std::aligned_alloc(64, scratch_bytes(s)));
            std::memset(scratch.get(), 0xff, scratch_bytes(s));
        } else {
            if (dim > 1024) throw lbb::Unsupported("heads of at most 1024 channels");
            r = {dim, p("sections"), p("adjacent") != 0, p("split")};
            load(x, "x", count);
            load(pos, "pos", int64_t(n) * 2);
            load(freq, "freq", dim / 2);
        }
    }
    void run() {
        if (attend)
            encoder_attention::attend(s, q.data(), k.data(), v.data(), begin.empty() ? nullptr : begin.data(), end.empty() ? nullptr : end.data(), y.data(),
                                      scratch.get(), 0, heads);
        else rotate(r, n, heads, pos.data(), freq.data(), x.data());
    }
    void read(const lbb_case& c) const {
        const std::vector<float>& from = attend ? y : x;
        std::memcpy(lbb::output(c, attend ? "y" : "x", int64_t(from.size())), from.data(), from.size() * sizeof(float));
    }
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
