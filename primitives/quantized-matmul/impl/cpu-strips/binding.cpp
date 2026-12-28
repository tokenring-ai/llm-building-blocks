#include "gguf_strips.h"
#include "plugin.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace gs = gguf_strips;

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
    gs::Rounding rounding;
    gs::Type type;
    int n, k, m;
    bool amx;
    Array<uint8_t> packed, scratch;
    Array<float> x;
    std::vector<float> y;

    explicit State(const lbb_case& c) : n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        const std::string name = c.op;
        if (name == "mul") rounding = gs::MUL;
        else if (name == "mul_q8") rounding = gs::Q8;
        else if (name == "mul_q8x1") rounding = gs::Q8X1;
        else if (name == "mul_q8x2") rounding = gs::Q8X2;
        else throw lbb::Unsupported("no operation " + name);
        if (!gs::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ, VL or VNNI");
        const int number = int(lbb::param(c, "type"));
        if (!gs::supported(number)) throw lbb::Unsupported("a type of 2, 3, 6 to 8, 10 to 14, 20 and 23");
        type = gs::Type(number);
        if (k < 1 || k % gs::block_columns(type)) throw lbb::Unsupported("k is not a whole number of blocks");
        packed = array<uint8_t>(gs::packed_bytes(type, n, k));
        gs::pack(type, lbb::input<uint8_t>(c, "W", int64_t(n * gs::row_bytes(type, k))), n, k, packed.get());
        amx = gs::amx_available();
        const size_t values = size_t(m) * k, s = gs::scratch_bytes(k, m);
        x = array<float>(values);
        std::memcpy(x.get(), lbb::input(c, "x", int64_t(values)), values * 4);
        scratch = array<uint8_t>(s);
        std::memset(scratch.get(), 0xff, s);
        y.assign(size_t(m) * n, std::numeric_limits<float>::quiet_NaN());
    }
    void run() { gs::multiply(rounding, type, packed.get(), n, k, x.get(), m, y.data(), n, scratch.get(), amx); }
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
