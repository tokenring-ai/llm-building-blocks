#include "per_layer_embedding.h"
#include "plugin.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace {
namespace pe = per_layer_embedding_cpu;

// Numbers with a few more after their end that must stay as they are.
template <class T>
struct Array {
    static constexpr size_t GUARD = 32;
    std::vector<T> v;
    size_t n = 0;
    void alloc(size_t count) {
        n = count;
        v.assign(n + GUARD, T(123));
        std::fill(v.begin(), v.begin() + n, std::numeric_limits<T>::has_quiet_NaN ? std::numeric_limits<T>::quiet_NaN() : std::numeric_limits<T>::max());
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        alloc(count);
        const T* p = lbb::input<T>(c, name, int64_t(n));
        std::copy(p, p + n, v.begin());
    }
    void read(const lbb_case& c, const char* name) const {
        for (size_t i = n; i < v.size(); ++i)
            if (v[i] != T(123)) throw std::runtime_error(std::string("wrote past the end of ") + name);
        std::copy(v.begin(), v.begin() + n, lbb::output<T>(c, name, int64_t(n)));
    }
};

struct State {
    std::string op;
    int m = 0, layers = 0, dim = 0, layer = 0, hidden = 0;  // `dim` is h for add
    float eps = 0, scale = 0;
    bool table = false;
    Array<float> projected, rows, gain, in, x, out;

    explicit State(const lbb_case& c) : op(c.op) {
        if (!pe::available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m");
        if (op == "add") {
            dim = p("h"), eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
            x.load(c, "x", size_t(m) * dim);
            in.load(c, "y", size_t(m) * dim);
            gain.load(c, "norm", dim);
            return;
        }
        layers = p("layers"), dim = p("dim");
        const size_t all = size_t(m) * layers * dim;
        if (op == "gate") {
            layer = p("layer");
            x.load(c, "a", size_t(m) * dim);
            in.load(c, "inputs", all);
            out.alloc(size_t(m) * dim);  // not in place: run again and again on its own result, it would end in denormal numbers
            return;
        }
        hidden = p("hidden"), eps = float(lbb::param(c, "eps")), table = p("table");
        projected.load(c, "projected", all);
        gain.load(c, "gain", dim);
        if (table) rows.load(c, "rows", all);
        out.alloc(all);
    }

    void run() {
        if (op == "add") pe::add(x.v.data(), in.v.data(), gain.v.data(), m, dim, eps, scale);
        else if (op == "gate") pe::gate(x.v.data(), in.v.data(), m, layers, dim, layer, out.v.data());
        else pe::inputs(projected.v.data(), table ? rows.v.data() : nullptr, gain.v.data(), m, layers, dim, hidden, eps, out.v.data());
    }

    void read(const lbb_case& c) {
        if (op == "add") x.read(c, "x");
        else if (op == "gate") out.read(c, "a");
        else out.read(c, "inputs");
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
