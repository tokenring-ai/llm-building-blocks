#include "plugin.h"
#include "iq_matmul.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace iq = iq_matmul_avx512;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
}

struct State {
    bool q8;
    int type, n, k, m;
    Array<uint8_t> W, scratch;
    Array<float> x;
    std::vector<float> y;

    explicit State(const lbb_case& c)
        : q8(!std::strcmp(c.op, "mul_q8")), type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))),
          k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        if (!q8 && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!iq::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ, VL, VBMI or VNNI, or GFNI");
        if (type != iq::IQ2_XXS && type != iq::IQ2_XS && type != iq::IQ2_S && type != iq::IQ3_XXS && type != iq::IQ3_S && type != iq::IQ4_XS)
            throw lbb::Unsupported("an IQ type: 16, 17, 18, 21, 22 or 23");
        if (k < 1 || k % 256) throw lbb::Unsupported("k is not a whole number of blocks");
        const size_t bytes = n * iq::row_bytes(iq::Type(type), k), values = size_t(m) * k;
        W = array<uint8_t>(bytes);
        std::memcpy(W.get(), lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        x = array<float>(values);
        std::memcpy(x.get(), lbb::input(c, "x", int64_t(values)), values * 4);
        const size_t s = iq::scratch_bytes(k, m);
        scratch = array<uint8_t>(s);
        std::memset(scratch.get(), 0xff, s);
        y.assign(size_t(m) * n, std::numeric_limits<float>::quiet_NaN());
    }
    void run() { (q8 ? iq::mul_q8 : iq::mul)(iq::Type(type), W.get(), n, k, x.get(), m, y.data(), n, scratch.get()); }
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
        const auto& y = static_cast<State*>(s)->y;
        std::memcpy(lbb::output(*c, "y", int64_t(y.size())), y.data(), y.size() * sizeof(float));
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
