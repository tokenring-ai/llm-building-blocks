#include "dense_matmul.h"
#include "plugin.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
namespace dm = dense_matmul;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
}

constexpr size_t PAD = 32;  // floats between two tokens' outputs, and bytes after the scratch memory: must stay as they are

struct State {
    decltype(&dm::mul) op;
    dm::Matrix w;
    int m;
    bool bf16 = false;
    size_t scratch_size;
    Array<uint8_t> W, scratch;
    Array<float> x, y;

    explicit State(const lbb_case& c) : m(int(lbb::param(c, "m"))) {
        const std::string name = c.op;
        op = name == "mul" ? dm::mul : name == "mul_bf16" ? dm::mul_bf16 : name == "mul_bf16x2" ? dm::mul_bf16x2 : nullptr;
        if (!op) throw lbb::Unsupported("no operation " + name);
#if !defined(__APPLE__)  // see dense_matmul.h
        bf16 = dm::bf16_available();
#endif
        const int type = int(lbb::param(c, "type"));
        const int64_t n = int64_t(lbb::param(c, "n")), k = int64_t(lbb::param(c, "k"));
        if (type != dm::BF16 && (op != dm::mul || (type != dm::F32 && type != dm::F16)))
            throw lbb::Unsupported("type 30 (bfloat16), and for mul 0 (float32) or 1 (float16)");
        if (n < 1 || k < 1 || m < 1) throw lbb::Unsupported("nothing to multiply");
        const int64_t bytes = n * k * (type == dm::F32 ? 4 : 2);
        W = array<uint8_t>(bytes);
        std::memcpy(W.get(), lbb::input<uint8_t>(c, "W", bytes), bytes);
        x = array<float>(m * k);
        std::memcpy(x.get(), lbb::input(c, "x", m * k), m * k * sizeof(float));
        w = {dm::Type(type), int(n), int(k), W.get()};
        scratch_size = dm::scratch_bytes(w.k, m);
        scratch = array<uint8_t>(scratch_size + PAD);
        std::memset(scratch.get(), 0xff, scratch_size + PAD);
        y = array<float>(m * (n + PAD));
        std::fill_n(y.get(), m * (n + PAD), std::numeric_limits<float>::quiet_NaN());
    }
    void run() { op(w, x.get(), m, y.get(), size_t(w.n) + PAD, scratch.get(), bf16); }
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
        for (size_t i = 0; i < PAD; ++i)
            if (st.scratch[st.scratch_size + i] != 0xff) throw std::runtime_error("wrote past the scratch memory");
        const size_t n = st.w.n;
        float* out = lbb::output(*c, "y", int64_t(st.m * n));
        for (size_t t = 0; t < size_t(st.m); ++t) {
            const float* row = st.y.get() + t * (n + PAD);
            std::memcpy(out + t * n, row, n * sizeof(float));
            for (size_t i = n; i < n + PAD; ++i)
                if (row[i] == row[i]) throw std::runtime_error("wrote between two tokens' outputs");
        }
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
