#include "nvfp4_cache.h"
#include "plugin.h"

#include <cstdlib>
#include <memory>

namespace {

using namespace nvfp4_cache_avx512;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
struct Aligned {
    std::unique_ptr<T[], Free> p;
    size_t count = 0;
    void alloc(size_t n) {
        count = n;
        p.reset(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
        std::memset(p.get(), 0xff, n * sizeof(T));
    }
    void load(const lbb_case& c, const char* name, size_t n) {
        const T* from = lbb::input<T>(c, name, int64_t(n));
        alloc(n);
        std::memcpy(p.get(), from, n * sizeof(T));
    }
    void read(const lbb_case& c, const char* name) const { std::memcpy(lbb::output<T>(c, name, int64_t(count)), p.get(), count * sizeof(T)); }
    T* get() const { return p.get(); }
};

struct State {
    std::string op;
    Shape s = {};
    int64_t rows = 0;
    Aligned<float> x, q, y;
    Aligned<uint8_t> packed, k, v;
    Aligned<int32_t> idx;
    Aligned<char> scratch;

    explicit State(const lbb_case& c) : op(c.op) {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s.m = p("m"), s.heads = p("heads"), s.dim = p("dim");
        if (s.dim % 16) throw lbb::Unsupported("dim is no multiple of 16");
        rows = int64_t(s.m) * s.heads;
        const size_t bytes = size_t(s.dim) / 16 * 9;
        if (op == "encode") {
            x.load(c, "x", size_t(rows * s.dim));
            packed.alloc(size_t(rows) * bytes);
        } else if (op == "decode") {
            packed.load(c, "rows", size_t(rows) * bytes);
            x.alloc(size_t(rows * s.dim));
        } else if (op == "attend") {
            s.kv_heads = p("kv_heads"), s.k = p("k"), s.scale = float(lbb::param(c, "scale"));
            q.load(c, "q", size_t(rows * s.dim));
            k.load(c, "k", size_t(p("cap")) * s.kv_heads * bytes);
            v.load(c, "v", size_t(p("cap")) * s.kv_heads * bytes);
            idx.load(c, "idx", size_t(s.m) * s.k);
            y.alloc(size_t(rows * s.dim));
            scratch.alloc(scratch_bytes(s));
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
    }
    void run() {
        if (op == "encode") encode(x.get(), rows, s.dim, packed.get());
        else if (op == "decode") decode(packed.get(), rows, s.dim, x.get());
        else attend(s, q.get(), k.get(), v.get(), idx.get(), y.get(), scratch.get(), 0, s.kv_heads);
    }
    void read(const lbb_case& c) const {
        if (op == "encode") packed.read(c, "rows");
        else if (op == "decode") x.read(c, "x");
        else y.read(c, "y");
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c); });
}
int lbb_run(void* p, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        for (int i = 0; i < reps; ++i) static_cast<State*>(p)->run();
    });
}
int lbb_read(void* p, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(p)->read(*c); });
}
void lbb_close(void* p) { delete static_cast<State*>(p); }
}
