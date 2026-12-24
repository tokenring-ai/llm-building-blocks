#include "exl3_matmul.h"
#include "plugin.h"

#include <cstdlib>
#include <memory>
#include <vector>

namespace {

struct State {
    enum { MUL, DECODE, ROWS_FIRST } op;
    int n, k, m = 0, rate2;
    std::vector<uint16_t> trellis, tiles, suh, svh, r;
    std::vector<float> x, y;
    std::unique_ptr<float, decltype(&std::free)> scratch{nullptr, &std::free};

    explicit State(const lbb_case& c)
        : n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), rate2(int(2 * lbb::param(c, "bits"))) {
        const std::string name = c.op;
        if (name != "mul" && name != "decode" && name != "rows_first") throw lbb::Unsupported("no operation " + name);
        op = name == "mul" ? MUL : name == "decode" ? DECODE : ROWS_FIRST;
        if (!exl3_avx512::available()) throw lbb::Unavailable("this CPU has no AVX-512BW");
        if (!exl3_avx512::supported(n, k, rate2)) throw lbb::Unsupported("this size or rate");
        const size_t words = size_t(n) * k / 32 * rate2;
        const auto in = [&](const char* what, size_t count) {
            const uint16_t* p = lbb::input<uint16_t>(c, what, int64_t(count));
            return std::vector<uint16_t>(p, p + count);
        };
        trellis = in("trellis", words);
        if (op == DECODE) {
            r.assign(size_t(n) * k, 0xffff);
            return;
        }
        tiles.assign(words, 0xffff);
        if (op == ROWS_FIRST) return;
        exl3_avx512::rows_first(trellis.data(), n, k, rate2, tiles.data());
        m = int(lbb::param(c, "m"));
        suh = in("suh", k);
        svh = in("svh", n);
        const float* p = lbb::input(c, "x", int64_t(m) * k);
        x.assign(p, p + size_t(m) * k);
        y.assign(size_t(m) * n, __builtin_nanf(""));
        const size_t bytes = (exl3_avx512::scratch_floats(n, k, m) * sizeof(float) + 63) / 64 * 64;
        scratch.reset(static_cast<float*>(std::aligned_alloc(64, bytes)));
        if (!scratch) throw std::bad_alloc();
        std::memset(scratch.get(), 0xff, bytes);
    }

    void run() {
        if (op == DECODE) exl3_avx512::decode(trellis.data(), n, k, rate2, r.data());
        else if (op == ROWS_FIRST) exl3_avx512::rows_first(trellis.data(), n, k, rate2, tiles.data());
        else exl3_avx512::mul(tiles.data(), suh.data(), svh.data(), n, k, rate2, x.data(), m, y.data(), scratch.get());
    }

    void read(const lbb_case& c) {
        const auto out = [&](const char* name, const auto& v) {
            using T = std::decay_t<decltype(v[0])>;
            std::memcpy(lbb::output<T>(c, name, int64_t(v.size())), v.data(), v.size() * sizeof(T));
        };
        if (op == DECODE) out("r", r);
        else if (op == ROWS_FIRST) out("tiles", tiles);
        else out("y", y);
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
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
