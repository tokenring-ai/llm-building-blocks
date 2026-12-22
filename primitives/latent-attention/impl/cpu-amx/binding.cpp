#include "latent_attention_amx.h"
#include "plugin.h"

#include <limits>
#include <vector>

namespace {

namespace impl = latent_attention_amx;

struct State {
    bool indexed;
    int m, n, heads, latent, rope, cache, k = 0;
    float scale;
    std::vector<float> ql, qr, y, scratch;
    std::vector<uint8_t> c, kr;
    std::vector<int32_t> idx;

    template <class T>
    static std::vector<T> in(const lbb_case& c, const char* name, int64_t count) {
        const T* p = lbb::input<T>(c, name, count);
        return std::vector<T>(p, p + count);
    }
    std::vector<uint8_t> cached(const lbb_case& c, const char* name, int64_t count) const {
        const void* p = cache ? static_cast<const void*>(lbb::input<uint16_t>(c, name, count)) : lbb::input(c, name, count);
        const uint8_t* b = static_cast<const uint8_t*>(p);
        return std::vector<uint8_t>(b, b + count * (cache ? 2 : 4));
    }

    explicit State(const lbb_case& a) {
        if (!impl::available()) throw lbb::Unavailable("this CPU or its system has no AMX with bfloat16, or no AVX-512");
        const auto param = [&](const char* name) { return int(lbb::param(a, name)); };
        const std::string op = a.op;
        if (op != "dense" && op != "indexed") throw lbb::Unsupported("no operation " + op);
        indexed = op == "indexed";
        m = param("m"), n = param("n"), heads = param("heads"), latent = param("latent"), rope = param("rope"), cache = param("cache");
        if (cache < 0 || cache > 2) throw lbb::Unsupported("cache is 0 (float32), 1 (float16) or 2 (bfloat16)");
        scale = float(lbb::param(a, "scale"));
        ql = in<float>(a, "ql", int64_t(m) * heads * latent);
        qr = in<float>(a, "qr", int64_t(m) * heads * rope);
        c = cached(a, "c", int64_t(n) * latent);
        kr = cached(a, "kr", int64_t(n) * rope);
        if (indexed) {
            k = param("k");
            idx = in<int32_t>(a, "idx", int64_t(m) * k);
        }
        y.resize(size_t(m) * heads * latent);
        scratch.assign(impl::scratch_floats(heads, latent, rope), std::numeric_limits<float>::quiet_NaN());
    }

    void run() {
        if (indexed)
            impl::indexed(ql.data(), qr.data(), c.data(), kr.data(), cache, idx.data(), m, k, heads, latent, rope, scale, y.data(), scratch.data());
        else
            impl::dense(ql.data(), qr.data(), c.data(), kr.data(), cache, m, n, heads, latent, rope, scale, y.data(), scratch.data());
    }

    void read(const lbb_case& a) { std::memcpy(lbb::output(a, "y", int64_t(y.size())), y.data(), y.size() * sizeof(float)); }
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
