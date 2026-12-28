#include "moe_experts_lossy.h"
#include "rocm.h"

#include <vector>

namespace {

constexpr size_t GUARD = 4096;  // bytes behind the scratch memory that have to stay as they are

struct State {
    lbb::rocm::Device device;
    int m, n, k, h, ffn, type;
    lbb::rocm::Buffer<> weight, x, y;
    lbb::rocm::Buffer<int32_t> idx;
    lbb::rocm::Buffer<uint8_t> gate, up, down, scratch;

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), n = p("n"), k = p("k"), h = p("h"), ffn = p("ffn"), type = p("type");
        if (type != 8 && type != 20 && type != 12 && type != 13) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 13 (Q5_K) or 20 (IQ4_NL)");
        if (n > 1024) throw lbb::Unsupported("at most 1024 experts");
        const int block = type == 8 || type == 20 ? 32 : 256, size = type == 8 ? 34 : type == 20 ? 18 : type == 12 ? 144 : type == 13 ? 176 : 210;
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        const size_t bytes = size_t(n) * h * ffn / block * size, picks = size_t(m) * k;
        gate.load(c, "gate", bytes);
        up.load(c, "up", bytes);
        down.load(c, "down", bytes);
        idx.load(c, "idx", picks);
        weight.load(c, "weight", picks);
        x.load(c, "x", size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(moe_experts_lossy_scratch_bytes(n, k, h, ffn, m) + GUARD);
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (moe_experts_lossy(type, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, device.stream))
                throw std::runtime_error(moe_experts_lossy_error());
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
