#include "kv_attention.h"
#include "plugin.h"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

using namespace kv_attention_neon;

constexpr size_t PAD = 64;  // bytes after the scratch memory, and floats after the outputs: must stay as they are
constexpr float MARK = 12345.f;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Aligned = std::unique_ptr<T[], Free>;
template <class T>
Aligned<T> aligned(size_t count) {
    return Aligned<T>(static_cast<T*>(std::aligned_alloc(64, (count * sizeof(T) + 63) & ~size_t(63))));
}

struct Stored {
    Aligned<char> data;
    Aligned<uint16_t> scales;
    Cache cache;

    template <class T>
    static Aligned<char> copy(const T* from, size_t count) {
        auto p = aligned<char>(count * sizeof(T));
        std::memcpy(p.get(), from, count * sizeof(T));
        return p;
    }
    Stored(const lbb_case& c, const std::string& name, const std::string& type, int64_t count) {
        const int t = int(lbb::param(c, type.c_str()));
        if (t == Q8_0) {
            data = copy(lbb::input<uint8_t>(c, (name + "_codes").c_str(), count), size_t(count));
            const uint16_t* s = lbb::input<uint16_t>(c, (name + "_scales").c_str(), count / 32);
            scales = aligned<uint16_t>(size_t(count / 32));
            std::memcpy(scales.get(), s, size_t(count / 32) * 2);
        } else if (t == F16 || t == BF16) {
            data = copy(lbb::input<uint16_t>(c, name.c_str(), count), size_t(count));
        } else if (t == F32) {
            data = copy(lbb::input(c, name.c_str(), count), size_t(count));
        } else {
            throw lbb::Unsupported(type + " is none of float32, float16, bfloat16 and Q8_0");
        }
        cache = {Type(t), data.get(), scales.get()};
    }
};

struct State {
    Shape s;
    std::vector<float> q, y;
    std::unique_ptr<Stored> k, v;
    Aligned<char> scratch;

    explicit State(const lbb_case& c) {
        if (std::string(c.op) != "attend") throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("m"), p("n"), p("heads"), p("kv_heads"), p("dim"), p("window"), float(lbb::param(c, "scale"))};
        const int64_t count = int64_t(p("cap")) * s.kv_heads * s.dim, queries = int64_t(s.m) * s.heads * s.dim;
        if ((p("k_type") == Q8_0 || p("v_type") == Q8_0) && s.dim % 32) throw lbb::Unsupported("Q8_0 needs whole blocks of 32 channels");
        const float* in = lbb::input(c, "q", queries);
        q.assign(in, in + queries);
        y.resize(size_t(queries) + PAD, MARK);
        k = std::make_unique<Stored>(c, "k", "k_type", count);
        v = std::make_unique<Stored>(c, "v", "v_type", count);
        scratch = aligned<char>(scratch_bytes(s) + PAD);
        std::memset(scratch.get(), 0xff, scratch_bytes(s) + PAD);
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
        State& s = *static_cast<State*>(p);
        for (int i = 0; i < reps; ++i) attend(s.s, s.q.data(), s.k->cache, s.v->cache, s.y.data(), s.scratch.get(), 0, s.s.kv_heads);
    });
}
int lbb_read(void* p, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        const State& s = *static_cast<State*>(p);
        const auto& y = s.y;
        for (size_t i = 0; i < PAD; ++i)
            if (y[y.size() - PAD + i] != MARK || s.scratch[scratch_bytes(s.s) + i] != char(0xff)) throw std::runtime_error("wrote past the end of its memory");
        std::memcpy(lbb::output(*c, "y", int64_t(y.size() - PAD)), y.data(), (y.size() - PAD) * sizeof(float));
    });
}
void lbb_close(void* p) { delete static_cast<State*>(p); }
}
