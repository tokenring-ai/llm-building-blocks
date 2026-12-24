#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

#include "mx_matmul.h"
#include "plugin.h"

namespace {
namespace mx = mx_matmul;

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
    enum { MUL4, MUL8, Q8X1, Q8X2 } op;
    int n, k, m;
    bool amx = false;
    Array<uint8_t> W, scale, scratch;  // MXFP4: the strips in W
    Array<float> x;
    std::vector<float> y;

    explicit State(const lbb_case& c) {
        const std::string name = c.op;
        const int format = int(lbb::param(c, "format"));
        if (format != 4 && format != 5) throw lbb::Unsupported("format 4 (MXFP4) or 5 (MXFP8)");
        if (name == "mul") op = format == 4 ? MUL4 : MUL8;
        else if (name == "mul_q8x1" && format == 4) op = Q8X1;
        else if (name == "mul_q8x2_own" && format == 4) op = Q8X2;
        else throw lbb::Unsupported("no operation " + name + " for this format");
        n = int(lbb::param(c, "n")), k = int(lbb::param(c, "k")), m = int(lbb::param(c, "m"));
        if (n < 1 || m < 1 || k < 32 || k % 32) throw lbb::Unsupported("k is not a whole number of groups of 32");
        if (!mx::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ or VL");
        const size_t groups = size_t(n) * (k / 32), bytes = size_t(n) * k;
        const uint8_t* s = lbb::input<uint8_t>(c, "scale", groups);
        if (format == 4) {
            W = array<uint8_t>(mx::Strips(n, k).bytes);
            mx::pack_mxfp4(n, k, lbb::input<uint8_t>(c, "W", bytes / 2), s, W.get());
        } else {
            W = array<uint8_t>(bytes), scale = array<uint8_t>(groups);
            std::memcpy(W.get(), lbb::input<uint8_t>(c, "W", bytes), bytes);
            std::memcpy(scale.get(), s, groups);
        }
        x = array<float>(size_t(m) * k);
        std::memcpy(x.get(), lbb::input(c, "x", int64_t(m) * k), size_t(m) * k * 4);
        const size_t room = op <= MUL8 ? mx::mul_scratch_bytes(k, m) : mx::q8_scratch_bytes(k, m);
        scratch = array<uint8_t>(room);
        std::memset(scratch.get(), 0xff, room);
        amx = op >= Q8X1 && mx::amx_available();
        y.assign(size_t(m) * n, std::numeric_limits<float>::quiet_NaN());
    }
    void run() {
        switch (op) {
            case MUL4: return mx::mul_mxfp4(n, k, W.get(), x.get(), m, y.data(), n, scratch.get());
            case MUL8: return mx::mul_mxfp8(n, k, W.get(), scale.get(), x.get(), m, y.data(), n, scratch.get());
            case Q8X1: return mx::mul_q8x1(n, k, W.get(), x.get(), m, y.data(), n, scratch.get(), amx);
            default: return mx::mul_q8x2_own(n, k, W.get(), x.get(), m, y.data(), n, scratch.get(), amx);
        }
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
    return lbb::guard(err, n, [&] {
        const auto& y = static_cast<State*>(s)->y;
        std::memcpy(lbb::output(*c, "y", int64_t(y.size())), y.data(), y.size() * sizeof(float));
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
