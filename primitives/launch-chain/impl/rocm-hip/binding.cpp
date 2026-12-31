#include "chain.h"
#include "rocm.h"

namespace {

struct State {
    lbb::rocm::Device device;
    int64_t n;
    uint32_t groups, launches;
    lbb::rocm::Buffer<int32_t> x, v[2];

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "chain")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        groups = uint32_t(lbb::param(c, "groups")), launches = uint32_t(lbb::param(c, "launches")), n = int64_t(groups) * 32;
        x.load(c, "x", n);
        for (auto& b : v) b.alloc(n);
    }

    void run(int reps) {
        device.select();
        for (int r = 0; r < reps; ++r)
            for (uint32_t l = 0; l < launches; ++l)
                lbb::rocm::check(chain_step(reinterpret_cast<uint32_t*>(l ? v[(l - 1) & 1].p : x.p), reinterpret_cast<uint32_t*>(v[l & 1].p), groups, device.stream), "launch");
        device.wait();
    }

    void read(const lbb_case& c) { v[(launches - 1) & 1].read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
