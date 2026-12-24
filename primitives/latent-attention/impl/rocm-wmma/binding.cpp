#include "latent_attention_rocm.h"
#include "rocm.h"

namespace {

struct State {
    lbb::rocm::Device device;
    LatentAttentionShape s;
    lbb::rocm::Buffer<> ql, qr, y, floats[2];
    lbb::rocm::Buffer<uint16_t> halves[2];
    lbb::rocm::Buffer<int32_t> idx;
    lbb::rocm::Buffer<uint8_t> scratch;
    const void* rows[2];

    State(const lbb_case& c, int index) : device(index) {
        const std::string op = c.op;
        if (op != "dense" && op != "indexed") throw lbb::Unsupported("no operation " + op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("m"), p("n"), p("heads"), p("latent"), p("rope"), p("cache"), op == "indexed" ? p("k") : 0, float(lbb::param(c, "scale"))};
        if (s.latent < 8 || s.latent > 512 || s.latent % 8) throw lbb::Unsupported("latent must be a multiple of 8 up to 512");
        if (s.rope < 0 || s.rope > 64 || s.rope % 8) throw lbb::Unsupported("rope must be a multiple of 8 up to 64");
        if (s.cache < 0 || s.cache > 2) throw lbb::Unsupported("cache is 0 (float32), 1 (float16) or 2 (bfloat16)");
        const size_t queries = size_t(s.m) * s.heads;
        ql.load(c, "ql", queries * s.latent);
        qr.load(c, "qr", queries * s.rope);
        for (int i = 0; i < 2; ++i) {
            const char* name = i ? "kr" : "c";
            const size_t count = size_t(s.n) * (i ? s.rope : s.latent);
            if (s.cache == LATENT_ATTENTION_FLOAT32) floats[i].load(c, name, count), rows[i] = floats[i].p;
            else halves[i].load(c, name, count), rows[i] = halves[i].p;
        }
        if (s.k) idx.load(c, "idx", size_t(s.m) * s.k);
        y.alloc(queries * s.latent);
        scratch.alloc(latent_attention_rocm_scratch_bytes(s));
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (latent_attention_rocm(s, ql.p, qr.p, rows[0], rows[1], idx.p, y.p, scratch.p, device.stream))
                throw std::runtime_error(latent_attention_rocm_error());
        device.wait();
    }

    void read(const lbb_case& c) { y.read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
