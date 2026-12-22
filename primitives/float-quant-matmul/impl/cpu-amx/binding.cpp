#include "plugin.h"
#include "float_quant_matmul_amx.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace fq = float_quant_matmul_amx;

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
    bool quant;
    fq::Matrix w;
    int m;
    float x_scale = 0;
    Array<uint8_t> W, scale8, scratch;
    Array<float> scale, x;
    std::vector<float> y;

    explicit State(const lbb_case& c)
        : quant(!std::strcmp(c.op, "mul_quant")), m(int(lbb::param(c, "m"))) {
        if (!quant && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!fq::available()) throw lbb::Unavailable("this CPU or system lacks AMX-BF16, AVX-512 BF16 or VBMI");
        const int format = int(lbb::param(c, "format"));
        const int64_t n = int64_t(lbb::param(c, "n")), k = int64_t(lbb::param(c, "k"));
        if (format < 0 || format > 3) throw lbb::Unsupported("format 0 (NVFP4), 1, 2 or 3 (FP8)");
        if (n < 1 || k < 1 || m < 1 || (format == fq::NVFP4 && k % 16)) throw lbb::Unsupported("k is not a whole number of groups of 16");
        w = {fq::Format(format), int(n), int(k), nullptr, nullptr, 0.f, nullptr};
        w.W = load(W, lbb::input<uint8_t>(c, "W", format == fq::NVFP4 ? n * k / 2 : n * k), format == fq::NVFP4 ? n * k / 2 : n * k);
        if (format == fq::NVFP4) {
            w.scale8 = load(scale8, lbb::input<uint8_t>(c, "scale", n * k / 16), n * k / 16);
            w.global_scale = *lbb::input(c, "global_scale", 1);
        } else {
            const int64_t count = format == fq::FP8_TENSOR ? 1 : format == fq::FP8_ROW ? n : (n + 127) / 128 * ((k + 127) / 128);
            w.scale = load(scale, lbb::input(c, "scale", count), count);
        }
        if (quant && format <= fq::FP8_TENSOR) x_scale = *lbb::input(c, "x_scale", 1);
        load(x, lbb::input(c, "x", m * k), m * k);
        const size_t s = fq::scratch_bytes();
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
        if (quant) fq::mul_quant(w, x_scale, x.get(), m, y.data(), size_t(w.n) + PAD, scratch.get());
        else fq::mul(w, x.get(), m, y.data(), size_t(w.n) + PAD, scratch.get());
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
