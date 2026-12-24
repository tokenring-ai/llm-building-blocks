#include "compressed_attention.h"
#include "plugin.h"

#include <new>
#include <vector>

namespace ca = compressed_attention;

namespace {

// Memory on a cache line: loads of 64 bytes from anywhere else touch two.
template <class T>
struct Aligned {
    using value_type = T;
    Aligned() = default;
    template <class U>
    Aligned(const Aligned<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    template <class U>
    bool operator==(const Aligned<U>&) const { return true; }
    template <class U>
    bool operator!=(const Aligned<U>&) const { return false; }
};
template <class T>
using Vector = std::vector<T, Aligned<T>>;

struct State {
    enum Op { POOL, CANDIDATES, ATTEND } op;
    int m = 0, n = 0, top = 0, size = 0, blocks = 0, ratio = 0, dim = 0, overlap = 0, before = 0, rot = 0;
    float eps = 0;
    ca::Input in{};
    Vector<float> q, sink, v, g, norm, turn, scores, y;
    Vector<int32_t> visible, span, picks, count;
    Vector<char> kv, ckv, scratch;
    Vector<uint16_t> kv_scales, ckv_scales;
    Vector<uint8_t> mask;

    template <class T, class U>
    static void take(const lbb_case& c, const std::string& name, int64_t count, Vector<U>& to) {
        const auto* p = reinterpret_cast<const U*>(lbb::input<T>(c, name.c_str(), count));
        to.assign(p, p + count * sizeof(T) / sizeof(U));
    }

    ca::Rows rows(const lbb_case& c, const std::string& name, int64_t count, Vector<char>& values, Vector<uint16_t>& scales) const {
        if (in.type == ca::Q8_0) {
            take<uint8_t>(c, name + "_codes", count, values);
            take<uint16_t>(c, name + "_scales", count / 32, scales);
        } else if (in.type == ca::F32) {
            take<float>(c, name, count, values);
        } else {
            take<uint16_t>(c, name, count, values);
        }
        return {values.data(), scales.data()};
    }

    explicit State(const lbb_case& c) {
        if (!ca::available()) throw lbb::Unavailable("this CPU has no AVX-512F, BW, DQ and VL");
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        const std::string name = c.op;
        if (name == "pool") {
            op = POOL;
            blocks = param("blocks"), ratio = param("ratio"), dim = param("dim"), overlap = param("overlap"), before = param("before");
            rot = param("rot"), eps = float(lbb::param(c, "eps"));
            const int64_t values = int64_t(before + blocks) * ratio * dim * (1 + overlap);
            take<float>(c, "v", values, v);
            take<float>(c, "g", values, g);
            take<float>(c, "norm", dim, norm);
            take<float>(c, "turn", int64_t(blocks) * (rot / 2) * 2, turn);
            y.resize(size_t(blocks) * dim);
        } else if (name == "candidates") {
            op = CANDIDATES;
            m = param("m"), n = param("n"), top = param("top"), size = param("size");
            take<float>(c, "scores", int64_t(m) * n, scores);
            take<int32_t>(c, "visible", m, visible);
            mask.resize(size_t(m) * n);
            y.resize(2 * size_t((n + size - 1) / size));  // its scratch
        } else if (name == "attend") {
            op = ATTEND;
            in.m = param("m"), in.heads = param("heads"), in.dim = param("dim"), in.cap = param("cap"), in.k = param("k");
            in.rot = param("rot"), in.type = ca::Type(param("type")), in.scale = float(lbb::param(c, "scale"));
            if (in.dim % 16 || (in.type == ca::Q8_0 && in.dim % 32)) throw lbb::Unsupported("dim must be a multiple of 16, of 32 for Q8_0");
            const int64_t values = int64_t(in.m) * in.heads * in.dim;
            take<float>(c, "q", values, q);
            take<float>(c, "sink", in.heads, sink);
            in.kv = rows(c, "kv", int64_t(in.cap) * in.dim, kv, kv_scales);
            in.ckv = rows(c, "ckv", int64_t(param("blocks")) * in.dim, ckv, ckv_scales);
            take<int32_t>(c, "span", int64_t(in.m) * 2, span);
            take<int32_t>(c, "picks", int64_t(in.m) * in.k, picks);
            take<int32_t>(c, "count", in.m, count);
            take<float>(c, "turn", int64_t(in.m) * (in.rot / 2) * 2, turn);
            in.q = q.data(), in.sink = sink.data(), in.span = span.data(), in.picks = picks.data(), in.count = count.data(), in.turn = turn.data();
            y.resize(size_t(values));
            scratch.resize(ca::attend_scratch(in.heads, in.dim, param("window"), in.k));
        } else {
            throw lbb::Unsupported("no operation " + name);
        }
    }

    void run() {
        if (op == POOL)
            ca::pool(v.data(), g.data(), norm.data(), turn.data(), blocks, ratio, dim, overlap, before, rot, eps, y.data());
        else if (op == CANDIDATES)
            ca::candidates(scores.data(), visible.data(), m, n, top, size, mask.data(), y.data());
        else
            ca::attend(in, y.data(), scratch.data());
    }

    void read(const lbb_case& c) {
        if (op == CANDIDATES)
            std::memcpy(lbb::output<uint8_t>(c, "mask", int64_t(mask.size())), mask.data(), mask.size());
        else
            std::memcpy(lbb::output(c, op == POOL ? "c" : "y", int64_t(y.size())), y.data(), y.size() * sizeof(float));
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
