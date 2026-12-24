#include "integer_matmul.h"
#include "plugin.h"

#include <cstdlib>
#include <limits>
#include <memory>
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

struct State {
    enum { MUL, Q8X1, Q8X2_OWN, A8 } op;
    im::Layout l;
    int m;
    im::Rounding act = im::DYNAMIC;
    float x_scale = 0;
    int x_zero = 0;
    bool amx;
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
        else if (name == "mul_q8x1") op = Q8X1;
        else if (name == "mul_q8x2_own") op = Q8X2_OWN;
        else if (name == "mul_a8") op = A8;
        else throw lbb::Unsupported("no operation " + name);
        if (!im::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ, VL or VNNI");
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
        amx = im::amx_available();
        x = array<float>(size_t(m) * k);
        std::memcpy(x.get(), lbb::input(c, "x", m * k), size_t(m) * k * 4);
        const size_t s = im::scratch_bytes(l, m);
        scratch = array<uint8_t>(s);
        std::memset(scratch.get(), 0xff, s);
        y.assign(size_t(m) * n, std::numeric_limits<float>::quiet_NaN());
    }
    void run() {
        const size_t n = l.n;
        if (op == MUL) im::mul(l, packed.get(), x.get(), m, y.data(), n, scratch.get());
        else if (op == Q8X1) im::mul_q8x1(l, packed.get(), x.get(), m, y.data(), n, scratch.get(), amx);
        else if (op == Q8X2_OWN) im::mul_q8x2_own(l, packed.get(), x.get(), m, y.data(), n, scratch.get());
        else im::mul_a8(l, packed.get(), act, x.get(), m, x_scale, x_zero, y.data(), n, scratch.get(), amx);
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
