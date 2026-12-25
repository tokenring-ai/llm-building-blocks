#include "plugin.h"
#include "gguf_matmul.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
namespace gguf = gguf_neon;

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
    enum { MUL, Q8, Q8X1, Q8X2 } op;
    gguf::Type type;
    int n, k, m;
    bool i8mm;
    Array<uint8_t> W, scratch;
    Array<float> x;
    std::vector<float> y;

    explicit State(const lbb_case& c)
        : type(gguf::Type(int(lbb::param(c, "type")))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        const std::string name = c.op;
        if (name == "mul") op = MUL;
        else if (name == "mul_q8") op = Q8;
        else if (name == "mul_q8x1") op = Q8X1;
        else if (name == "mul_q8x2") op = Q8X2;
        else throw lbb::Unsupported("no operation " + name);
        if (!gguf::available()) throw lbb::Unavailable("this CPU lacks the 8-bit dot products (FEAT_DotProd)");
        i8mm = gguf::i8mm_available();
        const bool strips = op == Q8X1 || op == Q8X2;
#if defined(__APPLE__)
        if (strips) i8mm = false;  // see gguf_matmul.h
#endif
        if (strips && !gguf::has_strips(type)) throw lbb::Unsupported("mul_q8x1 and mul_q8x2 are not for IQ1, IQ2 and IQ3");
        if (k < 1 || k % gguf::block_columns(type)) throw lbb::Unsupported("k is not a whole number of blocks");
        const size_t bytes = n * gguf::row_bytes(type, k), values = size_t(m) * k;
        const uint8_t* given = lbb::input<uint8_t>(c, "W", int64_t(bytes));
        W = array<uint8_t>(strips ? gguf::packed_bytes(type, n, k) : bytes);
        if (strips) gguf::pack(type, given, n, k, W.get());
        else std::memcpy(W.get(), given, bytes);
        x = array<float>(values);
        std::memcpy(x.get(), lbb::input(c, "x", int64_t(values)), values * 4);
        const size_t s = strips ? gguf::strips_scratch_bytes(k, m) : gguf::scratch_bytes(k, m);
        scratch = array<uint8_t>(s);
        std::memset(scratch.get(), 0xff, s);
        y.assign(size_t(m) * (n + PAD), std::numeric_limits<float>::quiet_NaN());
    }
    void run() {
        const auto f = op == MUL ? gguf::mul : op == Q8 ? gguf::mul_q8 : op == Q8X1 ? gguf::mul_q8x1 : gguf::mul_q8x2;
        f(type, W.get(), n, k, x.get(), m, y.data(), n + PAD, scratch.get(), i8mm);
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
