#include "vulkan.h"

namespace {

const uint32_t read0[] =
#include "read0.spv.inc"
    ;
const uint32_t read1[] =
#include "read1.spv.inc"
    ;
const uint32_t write0[] =
#include "write0.spv.inc"
    ;
const uint32_t write1[] =
#include "write1.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

struct Push {
    uint32_t m, h;
    float max_forget, eps;
};

struct State {
    lbb::vk::Device device;
    uint32_t m, hc, h, adds = 0, reads = 0, groups[2] = {1, 1};
    Push push = {};
    Buffer streams, y, write, retain, weights, norm, x, rows;
    std::unique_ptr<Pipeline> pipeline;

    State(const lbb_case& c, int index)
        : device(index), m(uint32_t(lbb::param(c, "m"))), hc(uint32_t(lbb::param(c, "hc"))), h(uint32_t(lbb::param(c, "h"))) {
        const std::string op = c.op;
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens");
        if (size_t(m) * hc * h > 0x3fffffff) throw lbb::Unsupported("streams of 4 GiB or more");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const auto in = [&](Buffer& b, const char* name, size_t n) { b.load(device, lbb::input(c, name, int64_t(n)), n * 4); };
        push.m = m, push.h = h;
        in(streams, "streams", size_t(m) * hc * h);
        if (op == "read_rows") {
            push.m = uint32_t(lbb::param(c, "n"));
            rows.load(device, lbb::input<int32_t>(c, "rows", push.m), size_t(push.m) * 4);
        }
        if (op == "write" || op == "write_read") {
            adds = uint32_t(lbb::param(c, "adds"));
            push.max_forget = float(lbb::param(c, "max_forget"));
            in(y, "y", size_t(adds) * m * h);
            in(write, "write", hc);
            in(retain, "retain", hc);
        }
        if (op != "write") {
            reads = uint32_t(lbb::param(c, "reads"));
            push.eps = float(lbb::param(c, "eps"));
            in(weights, "read", size_t(reads) * hc);
            in(norm, "norm", size_t(reads) * h);
            x.alloc(device, size_t(reads) * push.m * h * 4);
        }
        for (Buffer* b : {&y, &write, &retain, &weights, &norm, &x, &rows})
            if (!b->buffer) b->alloc(device, 16);  // bound, not used
        const bool odd = h % 4 != 0;
        std::vector<const Buffer*> buffers = {&streams, &y, &write, &retain, &weights};
        std::vector<uint32_t> constants = {hc, adds, reads};
        if (!reads) {
            groups[0] = (h + 255) / 256, groups[1] = m;
            pipeline = std::make_unique<Pipeline>(device, odd ? write1 : write0, odd ? sizeof write1 : sizeof write0, buffers,
                                                  uint32_t(sizeof push), constants, 32);
            return;
        }
        const auto& limits = device.properties.limits;
        const uint32_t group = 256;
        if (limits.maxComputeWorkGroupInvocations < group || limits.maxComputeWorkGroupSize[0] < group || limits.maxComputeSharedMemorySize < group / 32 * 8)
            throw lbb::Unavailable("no workgroups of 256");
        const uint32_t v = (h + 4 * group - 1) / (4 * group);
        for (const Buffer* b : {&norm, &x, &rows}) buffers.push_back(b);
        for (uint32_t k : {group, v, uint32_t(v <= 8), uint32_t(op == "read_rows")}) constants.push_back(k);
        groups[0] = push.m;
        pipeline = std::make_unique<Pipeline>(device, odd ? read1 : read0, odd ? sizeof read1 : sizeof read0, buffers,
                                              uint32_t(sizeof push), constants, 32);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) { pipeline->dispatch(cb, &push, sizeof push, groups[0], groups[1]); });
    }
    void read(const lbb_case& c) {
        const auto out = [&](const Buffer& b, const char* name, size_t n) { b.read(lbb::output(c, name, int64_t(n)), n * 4); };
        if (adds) out(streams, "streams", size_t(m) * hc * h);
        if (reads) out(x, "x", size_t(reads) * push.m * h);
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c, device); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->run(reps); });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
int lbb_hardware(int device, char* text, size_t n) { return lbb::vk::hardware(device, text, n); }
}
