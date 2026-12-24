#include "plugin.h"
#include "qwen_sparse_attention.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {

namespace impl = qwen_sparse_attention;

template <class T>
struct Aligned {  // to 64 bytes, as an engine would have it
    using value_type = T;
    Aligned() = default;
    template <class U>
    Aligned(const Aligned<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))); }
    void deallocate(T* p, size_t) { std::free(p); }
    friend bool operator==(const Aligned&, const Aligned&) { return true; }
    friend bool operator!=(const Aligned&, const Aligned&) { return false; }
};
template <class T>
using Vector = std::vector<T, Aligned<T>>;

struct State {
    virtual ~State() = default;
    virtual void run() = 0;
    virtual void read(const lbb_case& c) const = 0;
};

template <class T>
Vector<T> copy(const lbb_case& c, const std::string& name, int64_t count) {
    const T* p = lbb::input<T>(c, name.c_str(), count);
    return Vector<T>(p, p + count);
}

struct Param {
    const lbb_case& c;
    int operator()(const char* name) const { return int(lbb::param(c, name)); }
};

struct Score : State {
    bool rounded;
    int m, blocks, ratio, heads, dim;
    Vector<float> q, keys, scores;
    Vector<int32_t> visible;
    Vector<char> scratch;

    explicit Score(const lbb_case& c) : rounded(std::string(c.op) == "score_bf16") {
        if (rounded && !impl::amx_available()) throw lbb::Unavailable("this CPU or its system has no AMX with bfloat16");
        const Param p{c};
        m = p("m"), blocks = p("blocks"), ratio = p("ratio"), heads = p("heads"), dim = p("dim");
        if (rounded && (dim % 32 || dim > 256)) throw lbb::Unsupported("dim must be a multiple of 32 up to 256");
        if (dim % 16) throw lbb::Unsupported("dim must be a multiple of 16");
        q = copy<float>(c, "q", int64_t(m) * heads * dim);
        keys = copy<float>(c, "keys", int64_t(blocks) * dim);
        visible = copy<int32_t>(c, "visible", m);
        scores.assign(size_t(m) * blocks, std::numeric_limits<float>::quiet_NaN());
        if (rounded) scratch.resize(impl::score_bf16_scratch_bytes(m, heads, dim), char(0xff));
    }
    void run() override {
        if (!rounded)
            return impl::score(q.data(), keys.data(), visible.data(), m, blocks, ratio, heads, dim, scores.data());
        impl::score_bf16(q.data(), keys.data(), visible.data(), m, blocks, ratio, heads, dim, scores.data(), scratch.data());
    }
    void read(const lbb_case& c) const override {
        std::memcpy(lbb::output(c, "scores", int64_t(scores.size())), scores.data(), scores.size() * 4);
    }
};

struct Select : State {
    int m, blocks, ratio, k, fill;
    Vector<float> scores, scratch;
    Vector<int32_t> visible, idx;

    explicit Select(const lbb_case& c) {
        const Param p{c};
        m = p("m"), blocks = p("blocks"), ratio = p("ratio"), k = p("k"), fill = p("fill");
        if (k < ratio || k % ratio) throw lbb::Unsupported("k must be a multiple of ratio");
        scores = copy<float>(c, "scores", int64_t(m) * blocks);
        visible = copy<int32_t>(c, "visible", m);
        idx.assign(size_t(m) * (k + ratio - 1), -2);
        scratch.resize(size_t(blocks) * 2 + 32);
    }
    void run() override {
        impl::select(scores.data(), visible.data(), m, blocks, ratio, k, fill != 0, idx.data(), scratch.data());
    }
    void read(const lbb_case& c) const override {
        std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(idx.size())), idx.data(), idx.size() * 4);
    }
};

struct Stored {
    Vector<float> f32;
    Vector<uint8_t> codes;
    Vector<uint16_t> u16;
    impl::Cache cache;

    Stored(const lbb_case& c, const std::string& name, int64_t count) {
        const int type = Param{c}((name + "_type").c_str());
        if (type == impl::F32)
            f32 = copy<float>(c, name, count);
        else if (type == impl::F16 || type == impl::BF16)
            u16 = copy<uint16_t>(c, name, count);
        else if (type == impl::Q8_0)
            codes = copy<uint8_t>(c, name + "_codes", count), u16 = copy<uint16_t>(c, name + "_scales", count / 32);
        else
            throw lbb::Unsupported(name + "_type is none of float32, float16, bfloat16 and Q8_0");
        const void* data = type == impl::F32 ? static_cast<const void*>(f32.data()) : type == impl::Q8_0 ? codes.data() : static_cast<const void*>(u16.data());
        cache = {impl::Type(type), data, type == impl::Q8_0 ? u16.data() : nullptr};
    }
};

struct Attend : State {
    int m, k, cap, heads, kv_heads, dim;
    float scale;
    Vector<float> q, y;
    Vector<int32_t> idx;
    std::unique_ptr<Stored> keys, values;
    Vector<char> scratch;

    explicit Attend(const lbb_case& c) {
        const Param p{c};
        m = p("m"), k = p("k"), cap = p("cap"), heads = p("heads"), kv_heads = p("kv_heads"), dim = p("dim");
        scale = float(lbb::param(c, "scale"));
        if (dim % 16) throw lbb::Unsupported("dim must be a multiple of 16");
        if (dim % 32 && (p("k_type") == impl::Q8_0 || p("v_type") == impl::Q8_0)) throw lbb::Unsupported("Q8_0 needs whole blocks of 32 channels");
        q = copy<float>(c, "q", int64_t(m) * heads * dim);
        idx = copy<int32_t>(c, "idx", int64_t(m) * k);
        keys = std::make_unique<Stored>(c, "k", int64_t(cap) * kv_heads * dim);
        values = std::make_unique<Stored>(c, "v", int64_t(cap) * kv_heads * dim);
        y.assign(q.size(), std::numeric_limits<float>::quiet_NaN());
        scratch.resize(impl::attend_scratch_bytes(m, k, cap, dim), char(0xff));
    }
    void run() override {
        impl::attend(q.data(), keys->cache, values->cache, idx.data(), m, k, cap, heads, kv_heads, dim, scale, y.data(), scratch.data());
    }
    void read(const lbb_case& c) const override { std::memcpy(lbb::output(c, "y", int64_t(y.size())), y.data(), y.size() * 4); }
};

State* open(const lbb_case& c) {
    if (!impl::available()) throw lbb::Unavailable("this CPU has no AVX-512 with BW and VL");
    const std::string op = c.op;
    if (op == "score" || op == "score_bf16") return new Score(c);
    if (op == "select") return new Select(c);
    if (op == "attend") return new Attend(c);
    throw lbb::Unsupported("no operation " + op);
}

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = open(*c); });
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
