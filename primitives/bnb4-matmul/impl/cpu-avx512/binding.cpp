#include "plugin.h"
#include "bnb4_matmul.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace bnb = bnb4_matmul_avx512;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
}

constexpr size_t PAD = 32;  // floats after each token's outputs, which must stay as they are

struct State {
    enum { MUL, DECODE, SCALES } op;
    bnb::Matrix w{};
    int m = 1, block2 = 0;
    int64_t first = 0, width = 0;  // width: outputs of a token, or all there are
    Array<uint8_t> W, codes, scratch;
    Array<float> code, absmax, x;
    float offset = 0;
    std::vector<float> out;

    explicit State(const lbb_case& c) {
        if (!std::strcmp(c.op, "mul")) op = MUL;
        else if (!std::strcmp(c.op, "decode")) op = DECODE;
        else if (!std::strcmp(c.op, "scales")) op = SCALES;
        else throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!bnb::available()) throw lbb::Unavailable("this CPU lacks AVX-512F");
        if (op == SCALES) {
            width = int64_t(lbb::param(c, "count")), first = int64_t(lbb::param(c, "first")), block2 = int(lbb::param(c, "block2"));
            if (width < 1 || first < 0 || block2 < 1) throw lbb::Unsupported("count and block2 of at least 1");
            load(codes, lbb::input<uint8_t>(c, "codes", width), width);
            load(code, lbb::input(c, "code2", 256), 256);
            const int64_t groups = (first + width - 1) / block2 + 1;
            load(absmax, lbb::input(c, "absmax2", groups), groups);
            offset = *lbb::input(c, "offset", 1);
        } else {
            const int64_t n = int64_t(lbb::param(c, "n")), k = int64_t(lbb::param(c, "k")), block = int64_t(lbb::param(c, "block"));
            if (n < 1 || k < 1 || block < 32 || block % 32 || k % block) throw lbb::Unsupported("a block is a multiple of 32 columns, a row whole blocks");
            w = {int(n), int(k), int(block), load(code, lbb::input(c, "code", 16), 16), load(W, lbb::input<uint8_t>(c, "W", n * k / 2), n * k / 2),
                 load(absmax, lbb::input(c, "absmax", n * k / block), n * k / block)};
            width = n * k;
            if (op == MUL) {
                m = int(lbb::param(c, "m")), width = n;
                if (m < 1) throw lbb::Unsupported("at least one token");
                load(x, lbb::input(c, "x", m * k), m * k);
                const size_t s = bnb::scratch_bytes(m);
                scratch = array<uint8_t>(s);
                std::memset(scratch.get(), 0xff, s);
            }
        }
        out.assign(size_t(m) * (width + PAD), std::numeric_limits<float>::quiet_NaN());
    }
    template <class T>
    static const T* load(Array<T>& to, const T* from, size_t count) {
        to = array<T>(count);
        std::memcpy(to.get(), from, count * sizeof(T));
        return to.get();
    }
    void run() {
        if (op == MUL) bnb::mul(w, x.get(), m, out.data(), size_t(width) + PAD, scratch.get());
        else if (op == DECODE) bnb::decode(w, out.data());
        else bnb::scales(codes.get(), code.get(), absmax.get(), offset, first, width, block2, out.data());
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
        const size_t width = size_t(st.width);
        float* to = lbb::output(*c, st.op == State::MUL ? "y" : st.op == State::DECODE ? "w" : "absmax", int64_t(st.m * width));
        for (size_t t = 0; t < size_t(st.m); ++t) {
            const float* row = st.out.data() + t * (width + PAD);
            std::memcpy(to + t * width, row, width * sizeof(float));
            for (size_t i = width; i < width + PAD; ++i)
                if (row[i] == row[i]) throw std::runtime_error("wrote past a token's outputs");
        }
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
