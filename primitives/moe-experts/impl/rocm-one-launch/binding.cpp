#include "moe_experts_one_launch.h"
#include "rocm.h"

#include <vector>

namespace {

constexpr size_t GUARD = 4096;  // bytes behind the scratch memory that have to stay as they are

struct State {
    lbb::rocm::Device device;
    int n, k, h, ffn;
    lbb::rocm::Buffer<> weight, x, y;
    lbb::rocm::Buffer<int32_t> idx;
    lbb::rocm::Buffer<uint8_t> gate, up, down, scratch;

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        if (p("type") != 20) throw lbb::Unsupported("type 20 (IQ4_NL)");
        if (p("m") != 1) throw lbb::Unsupported("one token");
        n = p("n"), k = p("k"), h = p("h"), ffn = p("ffn");
        if (h < 1 || ffn < 1 || h % 32 || ffn % 32) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        const size_t bytes = size_t(n) * h * ffn / 32 * 18;
        gate.load(c, "gate", bytes);
        up.load(c, "up", bytes);
        down.load(c, "down", bytes);
        idx.load(c, "idx", k);
        weight.load(c, "weight", k);
        x.load(c, "x", h);
        y.alloc(h);
        scratch.alloc(moe_experts_one_launch_scratch_bytes(k, h, ffn) + GUARD);
        if (moe_experts_one_launch_init(scratch.p, k, device.stream)) throw std::runtime_error(moe_experts_one_launch_error());
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (moe_experts_one_launch(gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, y.p, scratch.p, device.stream))
                throw std::runtime_error(moe_experts_one_launch_error());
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
