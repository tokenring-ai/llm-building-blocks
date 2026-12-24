#include "pooled_latent_attention.h"
#include "plugin.h"

#include <limits>
#include <new>
#include <vector>

namespace pla = pooled_latent_attention;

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
    bool select;
    int m = 0, n = 0, ratio = 0, top = 0;
    pla::Input in{};
    Vector<float> scores, ql, qr, sink, kr, y;
    Vector<int32_t> pos, span, idx;  // idx: what `select` writes or `attend` reads
    Vector<char> rows, scales, scratch;

    template <class T, class U>
    static void take(const lbb_case& c, const char* name, int64_t count, Vector<U>& to) {
        const auto* p = reinterpret_cast<const U*>(lbb::input<T>(c, name, count));
        to.assign(p, p + count * sizeof(T) / sizeof(U));
    }

    explicit State(const lbb_case& c) {
        if (!pla::available()) throw lbb::Unavailable("this CPU has no AVX-512F, BW, DQ and VL");
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        const std::string name = c.op;
        m = param("m");
        select = name == "select";
        if (select) {
            n = param("n"), ratio = param("ratio"), top = param("top");
            take<float>(c, "scores", int64_t(m) * n, scores);
            take<int32_t>(c, "pos", m, pos);
            idx.assign(size_t(m) * (top + 1) * ratio, std::numeric_limits<int32_t>::max());
            y.resize(2 * size_t(n) + 32);  // its scratch
        } else if (name == "attend") {
            in.m = m, in.heads = param("heads"), in.latent = param("latent"), in.rope = param("rope"), in.cap = param("cap"), in.k = param("k");
            in.type = pla::Type(param("type")), in.scale = float(lbb::param(c, "scale"));
            if (in.latent % 16 || in.rope % 16 || (in.type == pla::Q8_0 && in.latent % 32))
                throw lbb::Unsupported("latent and rope must be multiples of 16, latent of 32 for Q8_0");
            const int64_t queries = int64_t(m) * in.heads, values = int64_t(in.cap) * in.latent;
            take<float>(c, "ql", queries * in.latent, ql);
            take<float>(c, "qr", queries * in.rope, qr);
            take<float>(c, "sink", in.heads, sink);
            take<float>(c, "kr", int64_t(in.cap) * in.rope, kr);
            if (in.type == pla::F32) {
                take<float>(c, "c", values, rows);
            } else if (in.type == pla::F16 || in.type == pla::BF16) {
                take<uint16_t>(c, "c", values, rows);
            } else if (in.type == pla::Q8_0) {
                take<uint8_t>(c, "c_codes", values, rows);
                take<uint16_t>(c, "c_scales", values / 32, scales);
            } else if (in.type == pla::FP8) {
                take<uint8_t>(c, "c_codes", values, rows);
                take<float>(c, "c_scales", in.cap, scales);
            } else {
                throw lbb::Unsupported("unknown type of latent rows");
            }
            if (in.k)
                take<int32_t>(c, "idx", int64_t(m) * in.k, idx);
            else
                take<int32_t>(c, "span", int64_t(m) * 2, span);
            in.ql = ql.data(), in.qr = qr.data(), in.sink = sink.data(), in.c = rows.data(), in.c_scales = scales.data(), in.kr = kr.data();
            in.span = span.data(), in.idx = idx.data();
            y.assign(size_t(queries * in.latent), std::numeric_limits<float>::quiet_NaN());
            scratch.resize(pla::attend_scratch(in.heads, in.latent, param("window"), in.k));
        } else {
            throw lbb::Unsupported("no operation " + name);
        }
    }

    void run() {
        if (select)
            pla::select(scores.data(), pos.data(), m, n, ratio, top, idx.data(), y.data());
        else
            pla::attend(in, y.data(), scratch.data());
    }

    void read(const lbb_case& c) {
        if (select)
            std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(idx.size())), idx.data(), idx.size() * 4);
        else
            std::memcpy(lbb::output(c, "y", int64_t(y.size())), y.data(), y.size() * 4);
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
