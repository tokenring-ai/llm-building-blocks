#include "plugin.h"
#include "route.h"

#include <limits>
#include <vector>

namespace {
namespace moe = moe_route_avx512;

constexpr size_t GUARD = 64;  // elements behind each output that must stay as they are

struct State {
    bool table_given, norm, biased = false;
    int m, n, k, rows = 0;
    moe::Score score;
    float eps, scale;
    std::vector<float> logits, bias, weight, scratch;
    std::vector<int32_t> table, tokens, idx;

    template <class T>
    static std::vector<T> copy(const lbb_case& c, const char* name, size_t count) {
        const T* p = lbb::input<T>(c, name, int64_t(count));
        return std::vector<T>(p, p + count);
    }

    explicit State(const lbb_case& c) : table_given(!std::strcmp(c.op, "route_table")) {
        if (!table_given && std::strcmp(c.op, "route")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), n = p("n"), k = p("k"), norm = p("norm") != 0;
        eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
        const int s = p("score");
        if (s < (table_given ? 1 : 0) || s > (table_given ? 2 : 3)) throw lbb::Unsupported("another score");
        if (m < 1 || n < 1 || k < 1 || (!table_given && k > n)) throw lbb::Unsupported("k from 1 to n");
        if (!moe::available()) throw lbb::Unavailable("this CPU lacks AVX-512F");
        score = moe::Score(s);
        logits = copy<float>(c, "logits", size_t(m) * n);
        if (table_given) {
            rows = p("rows");
            table = copy<int32_t>(c, "table", size_t(rows) * k);
            tokens = copy<int32_t>(c, "tokens", m);
        } else {
            bias = copy<float>(c, "bias", n);
            for (float b : bias) biased |= b != 0;  // null where it is all zeros, as a model without one calls it
        }
        idx.assign(size_t(m) * k + GUARD, -7);
        weight.assign(size_t(m) * k + GUARD, std::numeric_limits<float>::quiet_NaN());
        scratch.assign(moe::scratch_floats(n) + GUARD, 7.f);
    }
    void run() {
        if (table_given)
            moe::route_table(logits.data(), table.data(), rows, tokens.data(), m, n, k, score, norm, eps, scale, idx.data(), weight.data());
        else
            moe::route(logits.data(), biased ? bias.data() : nullptr, m, n, k, score, norm, eps, scale, idx.data(), weight.data(), scratch.data());
    }
    void read(const lbb_case& c) {
        const size_t picks = size_t(m) * k;
        for (size_t i = 0; i < GUARD; ++i)
            if (idx[picks + i] != -7 || weight[picks + i] == weight[picks + i] || scratch[scratch.size() - GUARD + i] != 7.f)
                throw std::runtime_error("wrote behind an output or the scratch memory");
        std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(picks)), idx.data(), picks * 4);
        std::memcpy(lbb::output(c, "weight", int64_t(picks)), weight.data(), picks * 4);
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
