#include "plugin.h"
#include "q8_0_matmul.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace qm = q8_0_matmul_amx;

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
    int n, k, m;
    qm::Path path;
    Array<uint8_t> W, scratch;
    Array<float> x;
    std::vector<float> y;

    explicit State(const lbb_case& c) : n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        if (std::strcmp(c.op, "mul_q8")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!qm::available(qm::BW)) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ and VL");
        if (int(lbb::param(c, "type")) != 8) throw lbb::Unsupported("type 8 (Q8_0)");
        if (n < 1 || m < 1 || k < 1 || k % 32) throw lbb::Unsupported("k is not a whole number of blocks");
        const size_t bytes = n * qm::row_bytes(k), values = size_t(m) * k;
        W = array<uint8_t>(bytes);
        std::memcpy(W.get(), lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        x = array<float>(values);
        std::memcpy(x.get(), lbb::input(c, "x", int64_t(values)), values * 4);
        scratch = array<uint8_t>(qm::scratch_bytes(k, m));

        const qm::Path most = qm::available(qm::AMX) ? qm::AMX : qm::available(qm::VNNI) ? qm::VNNI : qm::BW;
        path = qm::choose(most, m);
        // The header promises the same bits from every path: hold it to that, with each that this CPU has.
        const std::vector<float> chosen = result(path);
        for (int p = qm::BW; p <= most; ++p) {
            const std::vector<float> other = result(qm::Path(p));
            if (std::memcmp(other.data(), chosen.data(), other.size() * 4))
                throw std::runtime_error("paths " + std::to_string(p) + " and " + std::to_string(path) + " differ");
        }
        y = blank();
    }
    std::vector<float> blank() const { return std::vector<float>(m * (n + PAD), std::numeric_limits<float>::quiet_NaN()); }
    std::vector<float> result(qm::Path p) {
        std::vector<float> to = blank();
        std::memset(scratch.get(), 0xff, qm::scratch_bytes(k, m));
        qm::mul_q8(p, W.get(), n, k, x.get(), m, to.data(), n + PAD, scratch.get());
        return to;
    }
    void run() { qm::mul_q8(path, W.get(), n, k, x.get(), m, y.data(), n + PAD, scratch.get()); }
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
