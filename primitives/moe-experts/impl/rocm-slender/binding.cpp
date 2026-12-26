#include "moe_experts_slender.h"
#include "rocm.h"

#include <vector>

namespace {

constexpr size_t GUARD = 4096;  // bytes behind a buffer that has to stay as it is

struct State {
    lbb::rocm::Device device;
    int type, m, n, k, h, ffn;
    lbb::rocm::Buffer<uint8_t> gate, up, down, scratch;
    lbb::rocm::Buffer<int32_t> idx;
    lbb::rocm::Buffer<> weight, x, y;

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "experts_f16")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        type = p("type"), m = p("m"), n = p("n"), k = p("k"), h = p("h"), ffn = p("ffn");
        const int size = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 0, block = type == 8 ? 32 : 256;
        if (!size) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 13 (Q5_K) or 14 (Q6_K)");
        if (n > 1024) throw lbb::Unsupported("at most 1024 experts");
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        const size_t bytes = size_t(n) * h * ffn / block * size, picks = size_t(m) * k;
        gate.load(c, "gate", bytes);
        up.load(c, "up", bytes);
        down.load(c, "down", bytes);
        idx.load(c, "idx", picks);
        weight.load(c, "weight", picks);
        x.load(c, "x", size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(moe_experts_slender_scratch_bytes(n, k, h, ffn, m) + GUARD);
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (moe_experts_slender_experts_f16(type, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, device.stream))
                throw std::runtime_error(moe_experts_slender_error());
        device.wait();
    }

    void read(const lbb_case& c) {
        y.read(c, "y");
        std::vector<uint8_t> behind(GUARD);
        lbb::rocm::check(hipMemcpy(behind.data(), scratch.p + scratch.n - GUARD, GUARD, hipMemcpyDeviceToHost), "copy back");
        for (uint8_t b : behind)
            if (b != 0xff) throw std::runtime_error("wrote behind `scratch`");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
