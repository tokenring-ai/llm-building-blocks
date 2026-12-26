#include "plugin.h"
#include "draft_fusion.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace df = draft_fusion;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
}

constexpr size_t PAD = 32;  // floats between two rows of outputs, which must stay as they are

struct State {
    df::Args a = {};
    size_t rows = 0, scratch_bytes = 0;
    Array<uint16_t> W16;
    Array<uint8_t> W8, scale, scratch;
    Array<float> enorm, hnorm, embed, hidden, gate;
    std::vector<float> y;

    explicit State(const lbb_case& c) {
        const bool gated = !std::strcmp(c.op, "gated");
        if (!gated && std::strcmp(c.op, "fuse")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!df::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, VL, DQ, VBMI or BF16");
        const auto get = [&](const char* name) { return int64_t(lbb::param(c, name)); };
        const int64_t m = get("m"), n = get("n"), k = get("k"), streams = get("streams"), separate = get("separate");
        const int64_t format = get("format"), norm = get("norm");
        if (format < 0 || format > 1 || norm < 0 || norm > 2) throw lbb::Unsupported("format 0 or 1, norm 0, 1 or 2");
        if (k < 16 || k % 16 || n < 1 || m < 1 || streams < 1 || streams > 64) throw lbb::Unsupported("these sizes");
        a.format = df::Format(format), a.norm = df::Norm(norm), a.gains = int(get("gains")), a.eps = float(lbb::param(c, "eps"));
        a.m = int(m), a.n = int(n), a.k = int(k), a.streams = int(streams);
        const int64_t count = 2 * n * k;
        a.We.stride = a.Wh.stride = separate ? k : 2 * k;
        const size_t second = separate ? n * k : k;  // weights before Wh
        if (a.format == df::BF16) {
            const uint16_t* w = load(W16, lbb::input<uint16_t>(c, "W", count), count);
            a.We.W = w, a.Wh.W = w + second;
        } else {
            const uint8_t* w = load(W8, lbb::input<uint8_t>(c, "W", count / 2), count / 2);
            const uint8_t* s = load(scale, lbb::input<uint8_t>(c, "scale", count / 16), count / 16);
            const float* global = lbb::input(c, "global_scale", separate ? 2 : 1);
            a.We.W = w, a.We.scale = s, a.We.global_scale = global[0];
            a.Wh.W = w + second / 2, a.Wh.scale = s + second / 16, a.Wh.global_scale = global[separate ? 1 : 0];
        }
        a.enorm = load(enorm, lbb::input(c, "enorm", k), k);
        a.hnorm = load(hnorm, lbb::input(c, "hnorm", a.gains * k), a.gains * k);
        a.embed = load(embed, lbb::input(c, "embed", m * k), m * k);
        a.hidden = load(hidden, lbb::input(c, "hidden", m * streams * k), m * streams * k);
        if (gated) a.gate = load(gate, lbb::input(c, "gate", n), n), a.shortcut = a.embed;
        scratch_bytes = df::scratch_bytes(a);
        scratch = array<uint8_t>(scratch_bytes + 64);  // the last must stay as they are
        std::memset(scratch.get(), 0xff, scratch_bytes + 64);
        rows = m * (a.norm == df::MEAN ? 1 : streams);
        y.assign(rows * (n + PAD), std::numeric_limits<float>::quiet_NaN());
    }
    template <class T>
    static const T* load(Array<T>& to, const T* from, size_t count) {
        to = array<T>(count);
        std::memcpy(to.get(), from, count * sizeof(T));
        return to.get();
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
        State& st = *static_cast<State*>(s);
        for (int i = 0; i < reps; ++i) df::fuse(st.a, st.y.data(), size_t(st.a.n) + PAD, st.scratch.get());
    });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        const State& st = *static_cast<State*>(s);
        for (size_t i = 0; i < 64; ++i)
            if (st.scratch[st.scratch_bytes + i] != 0xff) throw std::runtime_error("wrote past the scratch memory");
        const size_t n = st.a.n;
        float* out = lbb::output(*c, "y", int64_t(st.rows * n));
        for (size_t t = 0; t < st.rows; ++t) {
            const float* row = st.y.data() + t * (n + PAD);
            std::memcpy(out + t * n, row, n * sizeof(float));
            for (size_t i = n; i < n + PAD; ++i)
                if (row[i] == row[i]) throw std::runtime_error("wrote between two rows of outputs");
        }
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
