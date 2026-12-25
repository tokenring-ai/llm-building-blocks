#include "plugin.h"
#include "relative_attention.h"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using namespace relative_attention;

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
    size_t count = 0;
    Cache cache;

    template <class T>
    void copy(const T* from) {
        data = aligned<char>(count * sizeof(T));
        std::memcpy(data.get(), from, count * sizeof(T));
    }
    void load(const lbb_case& c, const std::string& name, int type, int64_t n) {
        count = size_t(n);
        if (type == Q8_0) {
            copy(lbb::input<uint8_t>(c, (name + "_codes").c_str(), n));
            scales = aligned<uint16_t>(count / 32);
            std::memcpy(scales.get(), lbb::input<uint16_t>(c, (name + "_scales").c_str(), n / 32), count / 32 * 2);
        } else if (type == F16 || type == BF16) {
            copy(lbb::input<uint16_t>(c, name.c_str(), n));
        } else if (type == F32) {
            copy(lbb::input(c, name.c_str(), n));
        } else {
            throw lbb::Unsupported("a cache of float32, float16, bfloat16 or Q8_0");
        }
        cache = {Type(type), data.get(), scales.get()};
    }
    void read(const lbb_case& c, const std::string& name) const {
        const int64_t n = int64_t(count);
        if (cache.type == Q8_0) {
            std::memcpy(lbb::output<uint8_t>(c, (name + "_codes").c_str(), n), data.get(), count);
            std::memcpy(lbb::output<uint16_t>(c, (name + "_scales").c_str(), n / 32), scales.get(), count / 32 * 2);
        } else if (cache.type == F32) {
            std::memcpy(lbb::output(c, name.c_str(), n), data.get(), count * 4);
        } else {
            std::memcpy(lbb::output<uint16_t>(c, name.c_str(), n), data.get(), count * 2);
        }
    }
};

struct State {
    bool attend;
    Shape s;
    Scores a = {};
    Prologue b = {};
    std::vector<float> q, r, gate, sink, table, k_new, v_new, q_scale, r_scale, y, q_out, r_out, gate_out;
    Stored k, v;
    Aligned<char> scratch;

    explicit State(const lbb_case& c) : attend(std::string(c.op) == "attend") {
        if (!available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        if (!attend && std::string(c.op) != "prepare") throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const auto f = [&](const char* name) { return float(lbb::param(c, name)); };
        const auto load = [&](std::vector<float>& to, const char* name, int64_t count) {
            const float* in = lbb::input(c, name, count);
            to.assign(in, in + count);
        };
        s = {p("m"), p("n"), p("cap"), p("heads"), p("kv_heads"), p("dim"), p("rel")};
        if ((p("k_type") == Q8_0 || p("v_type") == Q8_0) && s.dim % 32) throw lbb::Unsupported("Q8_0 needs whole blocks of 32 channels");
        const int64_t rows = int64_t(s.m) * s.heads, count = int64_t(s.cap) * s.kv_heads * s.dim, added = int64_t(s.m) * s.kv_heads * s.dim;
        load(q, "q", rows * s.dim);
        load(r, "r", rows * s.rel);
        load(gate, "gate", rows * s.dim);
        k.load(c, "k", p("k_type"), count);
        v.load(c, "v", p("v_type"), count);
        if (attend) {
            load(sink, "sink", rows);
            load(table, "table", int64_t(s.rel) * p("extent"));
            a = {p("window"), p("extent"), f("scale"), table.data()};
            y.assign(q.size(), NAN);
            scratch = aligned<char>(scratch_bytes(s, a));
            std::memset(scratch.get(), 0xff, scratch_bytes(s, a));
        } else {
            load(k_new, "k_new", added);
            load(v_new, "v_new", added);
            load(q_scale, "q_scale", int64_t(s.heads) * s.dim);
            load(r_scale, "r_scale", int64_t(s.heads) * s.rel);
            b = {f("qk_max"), f("rel_max"), f("norm_eps"), f("log_floor"), f("log_alpha"), q_scale.data(), r_scale.data()};
            q_out.assign(q.size(), NAN);
            r_out.assign(r.size(), NAN);
            gate_out.assign(gate.size(), NAN);
        }
    }
    void run() {
        if (attend)
            relative_attention::attend(s, a, q.data(), r.data(), sink.data(), gate.data(), k.cache, v.cache, y.data(), scratch.get(), 0, s.kv_heads);
        else
            prepare(s, b, q.data(), r.data(), gate.data(), k_new.data(), v_new.data(), q_out.data(), r_out.data(), gate_out.data(), k.cache, v.cache, 0, s.kv_heads);
    }
    void read(const lbb_case& c) const {
        const auto store = [&](const std::vector<float>& from, const char* name) {
            std::memcpy(lbb::output(c, name, int64_t(from.size())), from.data(), from.size() * sizeof(float));
        };
        if (attend) return store(y, "y");
        store(q_out, "q");
        store(r_out, "r");
        store(gate_out, "gate");
        k.read(c, "k");
        v.read(c, "v");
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
