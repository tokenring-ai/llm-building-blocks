#include "ngram_memory_rocm.h"
#include "rocm.h"

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    const std::string op;
    int m, hc, h;
    NgramMemoryRocmGate gate = {};
    NgramMemoryRocmNormed normed = {};
    NgramMemoryRocmConv conv = {};
    Buffer<> streams, key, value, key_norm, query_norm, key_bias, value_bias, value_gain, offset, weight, conv_norm, history, scratch;
    Buffer<uint8_t> live;

    State(const lbb_case& c, int index) : device(index), op(c.op) {
        if (op == "hash" || op == "lookup_norm") throw lbb::Unsupported("done on the host");
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), hc = p("hc"), h = p("h");
        const auto in = [&](Buffer<>& b, const char* name, size_t count) {
            b.load(c, name, count);
            return b.p;
        };
        const size_t width = size_t(hc) * h;
        in(streams, "streams", m * width);
        in(key, "key", m * width);
        in(value, "value", size_t(m) * h);
        gate = {in(key_norm, "key_norm", width), in(query_norm, "query_norm", width), float(lbb::param(c, "eps")), p("zero_sign")};
        if (op != "inject_conv") live.load(c, "live", m);
        if (op == "inject_norm")
            normed = {in(key_bias, "key_bias", width), in(value_bias, "value_bias", h), in(value_gain, "value_gain", h), in(offset, "offset", width)};
        if (op == "inject_conv") {
            conv.kernel = p("kernel"), conv.dilation = p("dilation");
            conv.weight = in(weight, "conv", width * conv.kernel);
            conv.norm = in(conv_norm, "conv_norm", width);
            conv.history = in(history, "history", size_t(conv.kernel - 1) * conv.dilation * width);
            scratch.alloc(size_t(m) * hc * 2);
        }
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) {
            const int failed = op == "inject" ? ngram_memory_rocm_inject(streams.p, key.p, value.p, live.p, m, hc, h, &gate, device.stream)
                             : op == "inject_norm" ? ngram_memory_rocm_inject_norm(streams.p, key.p, value.p, live.p, m, hc, h, &gate, &normed, device.stream)
                                                   : ngram_memory_rocm_inject_conv(streams.p, key.p, value.p, m, hc, h, &gate, &conv, scratch.p, device.stream);
            if (failed) throw std::runtime_error(ngram_memory_rocm_error());
        }
        device.wait();
    }

    void read(const lbb_case& c) {
        streams.read(c, "streams");
        if (op == "inject_conv") history.read(c, "history");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
