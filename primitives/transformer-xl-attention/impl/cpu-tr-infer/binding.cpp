#include "plugin.h"
#include "transformer_xl_attention.h"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using namespace transformer_xl_attention;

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
    Shape s;
    std::vector<float> q, k, v, pos, u, v_bias, y;
    std::unique_ptr<void, Free> scratch;

    explicit State(const lbb_case& c) {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("n"), p("valid"), p("heads"), p("dim"), float(lbb::param(c, "scale"))};
        const int64_t head = int64_t(s.heads) * s.dim;
        q = load(c, "q", s.n * head), k = load(c, "k", s.n * head), v = load(c, "v", s.n * head);
        pos = load(c, "pos", (2 * int64_t(s.n) - 1) * head), u = load(c, "u", head), v_bias = load(c, "v_bias", head);
        y.assign(size_t(s.n * head), NAN);
        scratch = scratch_of(scratch_bytes(s));
    }
    void run() { attend(s, q.data(), k.data(), v.data(), pos.data(), u.data(), v_bias.data(), y.data(), scratch.get(), 0, s.heads); }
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
