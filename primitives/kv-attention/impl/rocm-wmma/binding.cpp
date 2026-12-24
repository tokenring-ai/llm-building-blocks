#include "kv_attention_rocm.h"
#include "rocm.h"

namespace {

struct Stored {
    lbb::rocm::Buffer<uint8_t> codes;
    lbb::rocm::Buffer<uint16_t> halves, scales;
    lbb::rocm::Buffer<> floats;
    KvAttentionCache cache = {};

    void load(const lbb_case& c, const std::string& name, int type, size_t count) {
        cache.type = type;
        if (type == KV_ATTENTION_Q8_0) {
            codes.load(c, (name + "_codes").c_str(), count);
            scales.load(c, (name + "_scales").c_str(), count / 32);
            cache.data = codes.p;
            cache.scales = scales.p;
        } else if (type == KV_ATTENTION_F32) {
            floats.load(c, name.c_str(), count);
            cache.data = floats.p;
        } else {
            halves.load(c, name.c_str(), count);
            cache.data = halves.p;
        }
    }
};

struct State {
    lbb::rocm::Device device;
    KvAttentionShape s;
    lbb::rocm::Buffer<> q, y;
    Stored k, v;
    lbb::rocm::Buffer<uint8_t> scratch;

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("m"), p("n"), p("heads"), p("kv_heads"), p("dim"), p("window"), float(lbb::param(c, "scale"))};
        if (s.dim < 8 || s.dim > 256 || s.dim % 8) throw lbb::Unsupported("heads of 8, 16, ... 256 channels");
        for (const char* name : {"k_type", "v_type"}) {
            const int t = p(name);
            if (t != KV_ATTENTION_F32 && t != KV_ATTENTION_F16 && t != KV_ATTENTION_BF16 && t != KV_ATTENTION_Q8_0)
                throw lbb::Unsupported("a cache of float32, float16, bfloat16 or Q8_0");
        }
        const size_t values = size_t(s.m) * s.heads * s.dim, count = size_t(p("cap")) * s.kv_heads * s.dim;
        q.load(c, "q", values);
        k.load(c, "k", p("k_type"), count);
        v.load(c, "v", p("v_type"), count);
        y.alloc(values);
        scratch.alloc(kv_attention_rocm_scratch_bytes(s, k.cache, v.cache));
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (kv_attention_rocm(s, q.p, k.cache, v.cache, y.p, scratch.p, device.stream))
                throw std::runtime_error(kv_attention_rocm_error());
        device.wait();
    }

    void read(const lbb_case& c) { y.read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
