#include "plugin.h"
#include "small_float_matmul.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace sf = small_float;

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
    enum { MUL, QUANT, MXFP8, Q8X1, Q8X2 } op;
    sf::Matrix w;
    int m;
    bool i8mm;
    float x_scale = 0;
    Array<uint8_t> W, scale8, scratch;
    Array<float> scale, x;
    std::vector<float> y;

    explicit State(const lbb_case& c) : m(int(lbb::param(c, "m"))) {
        const std::string name = c.op;
        const int format = int(lbb::param(c, "format"));
        if (format < 0 || format > 5) throw lbb::Unsupported("format 0 to 5");
        const bool mx = format >= sf::MXFP4;
        if (name == "mul") op = MUL;
        else if (name == "mul_quant" && !mx) op = QUANT;
        else if (name == "mul_mxfp8" && mx) op = MXFP8;
        else if (name == "mul_q8x1" && format == sf::MXFP4) op = Q8X1;
        else if (name == "mul_q8x2_own" && format == sf::MXFP4) op = Q8X2;
        else throw lbb::Unsupported("no operation " + name + " for this format");
        if (!sf::available()) throw lbb::Unavailable("this CPU lacks the 8-bit dot products (FEAT_DotProd)");
        i8mm = sf::i8mm_available();
        const int64_t n = int64_t(lbb::param(c, "n")), k = int64_t(lbb::param(c, "k")), unit = format == sf::NVFP4 ? 16 : mx ? 32 : 1;
        if (n < 1 || k < 1 || m < 1 || k % unit) throw lbb::Unsupported("k is not a whole number of groups");
        const int64_t bytes = format == sf::NVFP4 || format == sf::MXFP4 ? n * k / 2 : n * k;
        w = {sf::Format(format), int(n), int(k), nullptr, nullptr, 0.f, nullptr};
        w.W = load(W, lbb::input<uint8_t>(c, "W", bytes), bytes);
        if (unit > 1) {
            w.scale8 = load(scale8, lbb::input<uint8_t>(c, "scale", n * k / unit), n * k / unit);
            if (format == sf::NVFP4) w.global_scale = *lbb::input(c, "global_scale", 1);
        } else {
            const int64_t count = format == sf::FP8_TENSOR ? 1 : format == sf::FP8_ROW ? n : (n + 127) / 128 * ((k + 127) / 128);
            w.scale = load(scale, lbb::input(c, "scale", count), count);
        }
        if (op == QUANT && format <= sf::FP8_TENSOR) x_scale = *lbb::input(c, "x_scale", 1);
        load(x, lbb::input(c, "x", m * k), m * k);
        const size_t s = sf::scratch_bytes(w.k, m);
        scratch = array<uint8_t>(s);
        std::memset(scratch.get(), 0xff, s);
        y.assign(size_t(m) * (n + PAD), std::numeric_limits<float>::quiet_NaN());
    }
    template <class T>
    static const T* load(Array<T>& to, const T* from, size_t count) {
        to = array<T>(count);
        std::memcpy(to.get(), from, count * sizeof(T));
        return to.get();
    }
    void run() {
        const size_t ldy = size_t(w.n) + PAD;
        switch (op) {
            case MUL: return sf::mul(w, x.get(), m, y.data(), ldy, scratch.get());
            case QUANT: return sf::mul_quant(w, x_scale, x.get(), m, y.data(), ldy, scratch.get(), i8mm);
            case MXFP8: return sf::mul_mxfp8(w, x.get(), m, y.data(), ldy, scratch.get());
            case Q8X1: return sf::mul_q8x1(w, x.get(), m, y.data(), ldy, scratch.get(), i8mm);
            case Q8X2: return sf::mul_q8x2_own(w, x.get(), m, y.data(), ldy, scratch.get(), i8mm);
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
        const State& st = *static_cast<State*>(s);
        const size_t n = st.w.n;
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
