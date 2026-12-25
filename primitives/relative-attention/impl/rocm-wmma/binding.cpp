#include "relative_attention_rocm.h"
#include "rocm.h"

namespace {

using lbb::rocm::Buffer;

struct Stored {
    std::string name;
    Buffer<uint8_t> codes;
    Buffer<uint16_t> halves, scales;
    Buffer<> floats;
    RelativeAttentionCache cache = {};

    void load(const lbb_case& c, const std::string& as, int type, size_t count) {
        name = as;
        cache.type = type;
        if (type == RELATIVE_ATTENTION_Q8_0) {
            codes.load(c, (name + "_codes").c_str(), count);
            scales.load(c, (name + "_scales").c_str(), count / 32);
            cache.data = codes.p;
            cache.scales = scales.p;
        } else if (type == RELATIVE_ATTENTION_F32) {
            floats.load(c, name.c_str(), count);
            cache.data = floats.p;
        } else {
            halves.load(c, name.c_str(), count);
            cache.data = halves.p;
        }
    }
    void read(const lbb_case& c) {
        if (codes.p) codes.read(c, (name + "_codes").c_str()), scales.read(c, (name + "_scales").c_str());
        if (halves.p) halves.read(c, name.c_str());
        if (floats.p) floats.read(c, name.c_str());
    }
};

struct State {
    lbb::rocm::Device device;
    const bool attend;
    RelativeAttentionShape s;
    RelativeAttentionScores a = {};
    RelativeAttentionInputs in = {};
    Buffer<> q, r, gate, sink, table, y, k_new, v_new, q_scale, r_scale, q_out, r_out, gate_out;
    Stored k, v;
    Buffer<uint8_t> scratch;

    State(const lbb_case& c, int index) : device(index), attend(!std::strcmp(c.op, "attend")) {
        if (!attend && std::strcmp(c.op, "prepare")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const auto f = [&](const char* name) { return float(lbb::param(c, name)); };
        s = {p("m"), p("n"), p("cap"), p("heads"), p("kv_heads"), p("dim"), p("rel")};
        if (s.dim < 1 || s.dim > 256 || (attend && s.dim % 8)) throw lbb::Unsupported("heads of up to 256 channels, for attend 8, 16, ... 256");
        if (s.rel < 1 || s.rel > 32) throw lbb::Unsupported("a relative input of up to 32 channels");
        for (const char* name : {"k_type", "v_type"}) {
            const int t = p(name);
            if (t != RELATIVE_ATTENTION_F32 && t != RELATIVE_ATTENTION_F16 && t != RELATIVE_ATTENTION_BF16 && t != RELATIVE_ATTENTION_Q8_0)
                throw lbb::Unsupported("a cache of float32, float16, bfloat16 or Q8_0");
        }
        const size_t rows = size_t(s.m) * s.heads, fresh = size_t(s.m) * s.kv_heads * s.dim, count = size_t(s.cap) * s.kv_heads * s.dim;
        q.load(c, "q", rows * s.dim);
        r.load(c, "r", rows * s.rel);
        gate.load(c, "gate", rows * s.dim);
        k.load(c, "k", p("k_type"), count);
        v.load(c, "v", p("v_type"), count);
        if (attend) {
            a.window = p("window"), a.extent = p("extent"), a.scale = f("scale");
            sink.load(c, "sink", rows);
            table.load(c, "table", size_t(s.rel) * a.extent);
            a.r = r.p, a.table = table.p, a.sink = sink.p, a.gate = gate.p;
            y.alloc(rows * s.dim);
            scratch.alloc(relative_attention_rocm_scratch_bytes(s, a, k.cache, v.cache));
        } else {
            k_new.load(c, "k_new", fresh);
            v_new.load(c, "v_new", fresh);
            q_scale.load(c, "q_scale", size_t(s.heads) * s.dim);
            r_scale.load(c, "r_scale", size_t(s.heads) * s.rel);
            q_out.alloc(rows * s.dim);
            r_out.alloc(rows * s.rel);
            gate_out.alloc(rows * s.dim);
            in = {q.p, r.p, gate.p, k_new.p, v_new.p, q_scale.p, r_scale.p, f("qk_max"), f("rel_max"), f("norm_eps"), f("log_floor"), f("log_alpha")};
        }
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (attend ? relative_attention_rocm(s, a, q.p, k.cache, v.cache, y.p, scratch.p, device.stream)
                       : relative_attention_rocm_prepare(s, in, q_out.p, r_out.p, gate_out.p, k.cache, v.cache, device.stream))
                throw std::runtime_error(relative_attention_rocm_error());
        device.wait();
    }

    void read(const lbb_case& c) {
        if (attend) return y.read(c, "y");
        q_out.read(c, "q");
        r_out.read(c, "r");
        gate_out.read(c, "gate");
        k.read(c);
        v.read(c);
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
