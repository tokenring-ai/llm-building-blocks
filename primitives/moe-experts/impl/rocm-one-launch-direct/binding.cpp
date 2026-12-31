#include "moe_experts_direct.h"
#include "rocm.h"

#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

namespace {

constexpr size_t GUARD = 4096;  // bytes behind the scratch memory that have to stay as they are

// The buffers are HIP's, as in an engine that keeps ROCm for all but its launches.
struct State {
    lbb::rocm::Device device;
    std::unique_ptr<amd_direct::Gpu> gpu;
    amd_direct::Kernel kernel;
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
        scratch.alloc(moe_experts_direct_scratch_bytes(k, h, ffn) + GUARD);
        lbb::rocm::check(hipMemset(scratch.p, 0, moe_experts_direct_counter_bytes(k)), "hipMemset");
        lbb::rocm::check(hipDeviceSynchronize(), "hipDeviceSynchronize");  // HIP's queue has to be done before another one starts

        try {
            gpu.reset(new amd_direct::Gpu(index));
        } catch (const amd_direct::NoGpu& e) {
            throw lbb::Unavailable(e.what());
        }
        hipDeviceProp_t p2;
        lbb::rocm::check(hipGetDeviceProperties(&p2, index), "hipGetDeviceProperties");
        if (uint32_t(p2.pciBusID) != gpu->location() >> 8) throw lbb::Unavailable("HIP counts the GPUs in another order than the driver");
        const std::string path = std::string(LBB_CODE_OBJECTS) + "/moe_experts-" + std::to_string(gpu->gfx()) + ".co";
        std::ifstream f(path, std::ios::binary);
        const std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
        if (code.empty()) throw lbb::Unavailable("not built for this GPU: no " + path);
        kernel = gpu->load(code.data(), code.size(), MOE_EXPERTS_KERNEL);
    }

    void run(int reps) {
        for (int i = 0; i < reps; ++i)
            moe_experts_direct(*gpu, kernel, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, y.p, scratch.p);
        gpu->wait();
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
