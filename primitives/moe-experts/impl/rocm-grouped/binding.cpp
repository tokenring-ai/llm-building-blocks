#include "moe_experts_rocm.h"
#include "rocm.h"

#include <vector>

namespace {

constexpr size_t GUARD = 4096;  // bytes behind a buffer that has to stay as it is

struct State {
    lbb::rocm::Device device;
    bool routing;
    int m, n, k, h = 0, ffn = 0, type = 0, score = 0;
    bool norm = false;
    float eps = 0, scale = 0;
    lbb::rocm::Buffer<> logits, bias, weight, x, y;
    lbb::rocm::Buffer<int32_t> idx;
    lbb::rocm::Buffer<uint8_t> gate, up, down, scratch;

    State(const lbb_case& c, int index) : device(index), routing(!std::strcmp(c.op, "route")) {
        if (!routing && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), n = p("n"), k = p("k");
        if (n > 1024) throw lbb::Unsupported("at most 1024 experts");
        const size_t picks = size_t(m) * k;
        if (routing) {
            score = p("score");
            if (score != 0 && score != 1) throw lbb::Unsupported("score 0 (softmax) or 1 (sigmoid)");
            norm = p("norm") != 0;
            eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
            logits.load(c, "logits", size_t(m) * n);
            bias.load(c, "bias", n);
            idx.alloc(picks);
            weight.alloc(picks);
            return;
        }
        h = p("h"), ffn = p("ffn"), type = p("type");
        if (type != 8 && type != 12 && type != 20) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K) or 20 (IQ4_NL)");
        const int block = type == 12 ? 256 : 32, size = type == 8 ? 34 : type == 12 ? 144 : 18;
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        const size_t bytes = size_t(n) * h * ffn / block * size;
        gate.load(c, "gate", bytes);
        up.load(c, "up", bytes);
        down.load(c, "down", bytes);
        idx.load(c, "idx", picks);
        weight.load(c, "weight", picks);
        x.load(c, "x", size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(moe_experts_rocm_scratch_bytes(type, n, k, h, ffn, m) + GUARD);
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (routing ? moe_experts_rocm_route(logits.p, bias.p, m, n, k, score, norm, eps, scale, idx.p, weight.p, device.stream)
                        : moe_experts_rocm_experts(type, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, device.stream))
                throw std::runtime_error(moe_experts_rocm_error());
        device.wait();
    }

    void read(const lbb_case& c) {
        if (routing) {
            idx.read(c, "idx");
            weight.read(c, "weight");
            return;
        }
        y.read(c, "y");
        std::vector<uint8_t> behind(GUARD);
        lbb::rocm::check(hipMemcpy(behind.data(), scratch.p + scratch.n - GUARD, GUARD, hipMemcpyDeviceToHost), "copy back");
        for (uint8_t b : behind)
            if (b != 0xff) throw std::runtime_error("wrote behind `scratch`");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
