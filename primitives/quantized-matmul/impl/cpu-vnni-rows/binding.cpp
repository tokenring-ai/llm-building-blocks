#include "plugin.h"
#include "rows_matmul.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace rows = gguf_rows;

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
    enum { MUL, Q8, Q8X1 } op;
    rows::Type type;
    int n, k, m;
    bool amx = false;
    Array<uint8_t> W, scratch;
    Array<float> x;
    std::vector<float> y;

    explicit State(const lbb_case& c)
        : type(rows::Type(int(lbb::param(c, "type")))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        const std::string name = c.op;
        if (name == "mul") op = MUL;
        else if (name == "mul_q8") op = Q8;
        else if (name == "mul_q8x1") op = Q8X1;
        else throw lbb::Unsupported("no operation " + name);
        if (!rows::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ, VL or VNNI");
        const bool iq1 = type == rows::IQ1_S || type == rows::IQ1_M;
        if (op == Q8X1 && !iq1) throw lbb::Unsupported("mul_q8x1 is for IQ1_S and IQ1_M");
        if (!iq1 && type != rows::Q4_0 && type != rows::Q4_1 && type != rows::Q5_0 && type != rows::Q5_1 && type != rows::IQ4_NL &&
            (type < rows::Q2_K || type > rows::Q6_K))
            throw lbb::Unsupported("a type of 2, 3, 6, 7, 10 to 14, 19, 20 and 29");
        if (k < 1 || k % rows::block_columns(type)) throw lbb::Unsupported("k is not a whole number of blocks");
        const size_t bytes = n * rows::row_bytes(type, k), values = size_t(m) * k;
        const uint8_t* given = lbb::input<uint8_t>(c, "W", int64_t(bytes));
        if (op == Q8X1) {
            W = array<uint8_t>(rows::packed_bytes(type, n, k));
            rows::pack(type, given, n, k, W.get());
            amx = rows::amx_available();
        } else {
            W = array<uint8_t>(bytes);
            std::memcpy(W.get(), given, bytes);
        }
        x = array<float>(values);
        std::memcpy(x.get(), lbb::input(c, "x", int64_t(values)), values * 4);
        const size_t s = rows::scratch_bytes(k, m);
        scratch = array<uint8_t>(s);
        std::memset(scratch.get(), 0xff, s);
        y.assign(size_t(m) * n, std::numeric_limits<float>::quiet_NaN());
    }
    void run() {
        if (op == MUL) rows::mul(type, W.get(), n, k, x.get(), m, y.data(), n, scratch.get());
        else if (op == Q8) rows::mul_q8(type, W.get(), n, k, x.get(), m, y.data(), n, scratch.get());
        else rows::mul_q8x1(type, W.get(), n, k, x.get(), m, y.data(), n, scratch.get(), amx);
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
