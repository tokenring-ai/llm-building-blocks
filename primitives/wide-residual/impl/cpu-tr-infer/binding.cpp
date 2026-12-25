#include "plugin.h"
#include "wide_residual.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace {
namespace wr = wide_residual_cpu;

// Floats with a few more after their end that must stay as they are.
struct Array {
    static constexpr size_t GUARD = 32;
    std::vector<float> v;
    size_t n = 0;
    void alloc(size_t count) {
        n = count;
        v.assign(n + GUARD, 12345.f);
        std::fill(v.begin(), v.begin() + n, std::numeric_limits<float>::quiet_NaN());
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        alloc(count);
        std::memcpy(v.data(), lbb::input(c, name, int64_t(n)), n * 4);
    }
    void read(const lbb_case& c, const char* name) const {
        for (size_t i = n; i < v.size(); ++i)
            if (v[i] != 12345.f) throw std::runtime_error(std::string("wrote past the end of ") + name);
        std::memcpy(lbb::output(c, name, int64_t(n)), v.data(), n * 4);
    }
};

struct State {
    std::string op;
    int m, hc, h, n, reads = 0, adds = 0;
    float eps = 0, max_forget = 0;
    std::vector<int> rows;
    Array streams, y, write, retain, weights, norm, x;

    explicit State(const lbb_case& c) : op(c.op), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))), h(int(lbb::param(c, "h"))), n(m) {
        if (!wr::available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (hc < 1 || hc > wr::MAX_HC) throw lbb::Unsupported("1 to 8 streams");
        streams.load(c, "streams", size_t(m) * hc * h);
        if (op == "write" || op == "write_read") {
            adds = int(lbb::param(c, "adds"));
            max_forget = float(lbb::param(c, "max_forget"));
            y.load(c, "y", size_t(adds) * m * h);
            write.load(c, "write", hc);
            retain.load(c, "retain", hc);
        }
        if (op == "write") return;
        reads = int(lbb::param(c, "reads"));
        eps = float(lbb::param(c, "eps"));
        if (op == "read_rows") {
            n = int(lbb::param(c, "n"));
            const int32_t* r = lbb::input<int32_t>(c, "rows", n);
            rows.assign(r, r + n);
        }
        weights.load(c, "read", size_t(reads) * hc);
        norm.load(c, "norm", size_t(reads) * h);
        x.alloc(size_t(reads) * n * h);
    }

    void run() {
        wr::Read r[2];
        for (int i = 0; i < reads; ++i) r[i] = {weights.v.data() + i * hc, norm.v.data() + size_t(i) * h, x.v.data() + size_t(i) * n * h};
        if (!adds) return wr::read(streams.v.data(), rows.empty() ? nullptr : rows.data(), n, hc, h, r, reads, eps);
        const wr::Write w = {y.v.data(), adds == 2 ? y.v.data() + size_t(m) * h : nullptr, write.v.data(), retain.v.data(), max_forget};
        wr::write_read(streams.v.data(), w, m, hc, h, r, reads, eps);
    }

    void read(const lbb_case& c) {
        if (adds) streams.read(c, "streams");
        if (reads) x.read(c, "x");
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
