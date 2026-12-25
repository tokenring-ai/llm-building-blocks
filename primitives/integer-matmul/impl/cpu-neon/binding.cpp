#include "integer_matmul.h"
#include "plugin.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
namespace im = integer_matmul;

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
    enum { MUL, Q8, A8 } op;
    im::Digits digits = im::ONE;
    im::Layout l;
    int m;
    im::Rounding act = im::DYNAMIC;
    float x_scale = 0;
    int x_zero = 0;
    bool i8mm;
    Array<uint8_t> packed, scratch;
    Array<float> x;
    std::vector<float> y;

    // Scales and biases are uint16 bits, or float32.
    const void* numbers(const lbb_case& c, const char* name, int64_t count) const {
        if (l.scale_type == im::F32) return lbb::input(c, name, count);
        return lbb::input<uint16_t>(c, name, count);
    }

    explicit State(const lbb_case& c) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        const std::string name = c.op;
        if (name == "mul") op = MUL;
        else if (name == "mul_q8x1") op = Q8;
        else if (name == "mul_q8x2") op = Q8, digits = im::TWO;
        else if (name == "mul_q8x2_own") op = Q8, digits = im::TWO_OWN;
        else if (name == "mul_q8x1_offset") op = Q8, digits = im::ONE_OFFSET;
        else if (name == "mul_a8") op = A8;
        else throw lbb::Unsupported("no operation " + name);
        if (!im::available()) throw lbb::Unavailable("this CPU lacks the 8-bit dot products (FEAT_DotProd)");
        m = value("m");
        const int format = value("format");
        l = {value("n"), value("k"), value("bits"), value("group"), im::Format(format), im::Number(value("scale_type")),
             value("zeros") && format != im::MLX, value("order") != 0};
        if (!im::supported(l)) throw lbb::Unsupported("no such layout");
        const int64_t n = l.n, k = l.k, g = k / l.group;
        im::Checkpoint w{};
        if (format == im::CT_INT8) w.W = lbb::input<int8_t>(c, "W", n * k);
        else w.W = lbb::input<int32_t>(c, "W", n * k * l.bits / 32);
        w.scales = numbers(c, "scales", n * g);
        if (format == im::MLX) w.biases = numbers(c, "biases", n * g);
        if (l.zeros) {
            if (format == im::CT_INT8) w.zeros = lbb::input<int8_t>(c, "zeros", n * g);
            else w.zeros = lbb::input<int32_t>(c, "zeros", (n * l.bits + 31) / 32 * g);
        }
        if (l.order) w.g_idx = lbb::input<int32_t>(c, "g_idx", k);
        if (op == A8) {
            if (format != im::CT_INT8 || l.zeros || l.group != k || k > 65536) throw lbb::Unsupported("mul_a8 is for int8 weights with one scale a row");
            act = im::Rounding(value("act"));
            if (act >= im::STATIC) x_scale = *lbb::input(c, "x_scale", 1);
            if (act == im::STATIC_ASYMMETRIC) x_zero = *lbb::input<int8_t>(c, "x_zero", 1);
        }
        packed = array<uint8_t>(im::packed_bytes(l));
        if (!im::pack(l, w, packed.get())) throw lbb::Unsupported("a group of g_idx has not `group` columns");
        i8mm = im::i8mm_available();
#if defined(__APPLE__)
        if (op != MUL) i8mm = false;  // see integer_matmul.h
#endif
        x = array<float>(size_t(m) * k);
        std::memcpy(x.get(), lbb::input(c, "x", m * k), size_t(m) * k * 4);
        const size_t s = im::scratch_bytes(l, m);
        scratch = array<uint8_t>(s);
        std::memset(scratch.get(), 0xff, s);
        y.assign(size_t(m) * (n + PAD), std::numeric_limits<float>::quiet_NaN());
    }
    void run() {
        const size_t ldy = l.n + PAD;
        if (op == MUL) im::mul(l, packed.get(), x.get(), m, y.data(), ldy, scratch.get(), i8mm);
        else if (op == Q8) im::mul_q8(l, packed.get(), digits, x.get(), m, y.data(), ldy, scratch.get(), i8mm);
        else im::mul_a8(l, packed.get(), act, x.get(), m, x_scale, x_zero, y.data(), ldy, scratch.get(), i8mm);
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
        const size_t n = st.l.n;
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
