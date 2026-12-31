#include "amd_direct.h"
#include "rocm.h"

#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

namespace {

// Everything here is the launcher's own, memory too. HIP is only started because the harness may load a HIP implementation
// into this process later, and it has to come first.
struct State {
    std::unique_ptr<amd_direct::Gpu> gpu;
    amd_direct::Kernel step;
    uint32_t n = 0, groups = 0, launches = 0;
    uint32_t *x = nullptr, *v[2] = {};

    State(const lbb_case& c, int index) {
        if (std::strcmp(c.op, "chain")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        (void)hipInit(0);
        try {
            gpu.reset(new amd_direct::Gpu(index));
        } catch (const amd_direct::NoGpu& e) {
            throw lbb::Unavailable(e.what());
        }
        const std::string path = std::string(LBB_CODE_OBJECTS) + "/chain-" + std::to_string(gpu->gfx()) + ".co";
        std::ifstream f(path, std::ios::binary);
        const std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
        if (code.empty()) throw lbb::Unavailable("not built for this GPU: no " + path);
        step = gpu->load(code.data(), code.size(), "chain_step");
        groups = uint32_t(lbb::param(c, "groups")), launches = uint32_t(lbb::param(c, "launches")), n = groups * 32;
        x = static_cast<uint32_t*>(gpu->alloc(n * 4));
        std::memcpy(x, lbb::input<int32_t>(c, "x", n), n * 4);
        for (auto& p : v) p = static_cast<uint32_t*>(gpu->alloc(n * 4)), std::memset(p, 0xff, n * 4);
    }

    void run(int reps) {
        struct Arguments {
            const uint32_t* from;
            uint32_t* to;
            uint32_t n, pad;
        };
        for (int r = 0; r < reps; ++r)
            for (uint32_t l = 0; l < launches; ++l) {
                const Arguments a{l ? v[(l - 1) & 1] : x, v[l & 1], n, 0};
                gpu->launch(step, &a, step.argument_bytes, groups, 32, amd_direct::After::all);
            }
        gpu->wait();
    }

    void read(const lbb_case& c) { std::memcpy(lbb::output<int32_t>(c, "y", n), v[(launches - 1) & 1], n * 4); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
