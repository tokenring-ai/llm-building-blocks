#include "plugin.h"
#include "sparse_index.h"

#include <limits>
#include <vector>

namespace {

struct State {
    std::string op;
    int m, n, heads = 0, dim = 0, k = 0;
    float scale = 0;
    std::vector<float> q, w, keys, scores, scratch;
    std::vector<int32_t> visible, idx;

    explicit State(const lbb_case& c) : op(c.op), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))) {
        if (!sparse_index_avx512::available()) throw lbb::Unavailable("this CPU has no AVX-512F or no BMI2");
        const auto in = [&](const char* name, int64_t count) {
            const float* p = lbb::input(c, name, count);
            return std::vector<float>(p, p + count);
        };
        const int32_t* seen = lbb::input<int32_t>(c, "visible", m);
        visible.assign(seen, seen + m);
        if (op == "select") {
            scores = in("scores", int64_t(m) * n);
        } else if (op == "score" || op == "index") {
            heads = int(lbb::param(c, "heads"));
            dim = int(lbb::param(c, "dim"));
            scale = float(lbb::param(c, "scale"));
            q = in("q", int64_t(m) * heads * dim);
            w = in("w", int64_t(m) * heads);
            keys = in("keys", int64_t(n) * dim);
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
        size_t need;
        if (op == "score") {
            scores.resize(size_t(m) * n);
            need = sparse_index_avx512::score_scratch(heads, dim);
        } else {
            k = int(lbb::param(c, "k"));
            idx.resize(size_t(m) * k);
            need = op == "select" ? sparse_index_avx512::select_scratch(n) : sparse_index_avx512::index_scratch(n, heads, dim);
        }
        scratch.assign(need, std::numeric_limits<float>::quiet_NaN());
    }

    void run() {
        if (op == "score")
            sparse_index_avx512::score(q.data(), w.data(), keys.data(), visible.data(), m, n, heads, dim, scale,
                                       scores.data(), scratch.data());
        else if (op == "select")
            sparse_index_avx512::select(scores.data(), visible.data(), m, n, k, idx.data(), scratch.data());
        else
            sparse_index_avx512::index(q.data(), w.data(), keys.data(), visible.data(), m, n, heads, dim, k, scale,
                                       idx.data(), scratch.data());
    }

    void read(const lbb_case& c) {
        if (op == "score")
            std::memcpy(lbb::output(c, "scores", int64_t(scores.size())), scores.data(), scores.size() * sizeof(float));
        else
            std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(idx.size())), idx.data(), idx.size() * sizeof(int32_t));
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
