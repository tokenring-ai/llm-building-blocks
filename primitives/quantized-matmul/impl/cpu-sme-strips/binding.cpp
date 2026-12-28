#include "plugin.h"
#include "q8_0_strips.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
}

constexpr size_t PAD = 32;  // floats between two tokens' outputs, which must stay as they are

struct State {
    int digits, n, k, m;
    Array<uint8_t> W, scratch;
    Array<float> x;
    std::vector<float> y;

    explicit State(const lbb_case& c) : n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        const std::string name = c.op;
        if (name != "mul_q8x1" && name != "mul_q8x2") throw lbb::Unsupported("no operation " + name);
        digits = name == "mul_q8x2" ? 2 : 1;
        if (!q8_0_sme::available()) throw lbb::Unavailable("this CPU lacks SME2 with vectors of 64 bytes");
        if (lbb::param(c, "type") != 8) throw lbb::Unsupported("Q8_0 only");
        if (k < 1 || k % 32) throw lbb::Unsupported("k is not a whole number of blocks");
        W = array<uint8_t>(q8_0_sme::packed_bytes(n, k));
        q8_0_sme::pack(lbb::input<uint8_t>(c, "W", int64_t(n) * (k / 32) * 34), n, k, W.get());
        const size_t values = size_t(m) * k;
        x = array<float>(values);
        std::memcpy(x.get(), lbb::input(c, "x", int64_t(values)), values * 4);
        scratch = array<uint8_t>(q8_0_sme::scratch_bytes(k));
        std::memset(scratch.get(), 0xff, q8_0_sme::scratch_bytes(k));
        y.assign(size_t(m) * (n + PAD), std::numeric_limits<float>::quiet_NaN());
    }
    void run() { q8_0_sme::mul(W.get(), n, k, digits, x.get(), m, y.data(), n + PAD, scratch.get()); }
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
    return lbb::guard(err, n, [&] {
        const State& st = *static_cast<State*>(s);
        const size_t n = st.n;
        float* out = lbb::output(*c, "y", int64_t(st.m * n));
        for (size_t t = 0; t < size_t(st.m); ++t) {
            const float* row = st.y.data() + t * (n + PAD);
            std::memcpy(out + t * n, row, n * sizeof(float));
            for (size_t i = n; i < n + PAD; ++i)
                if (row[i] == row[i]) throw std::runtime_error("wrote between two tokens' outputs");
        }
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
