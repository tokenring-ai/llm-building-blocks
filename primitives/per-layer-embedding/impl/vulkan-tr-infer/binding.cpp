#include "vulkan.h"

#include <algorithm>
#include <cmath>

namespace {

const uint32_t rows0[] =
#include "rows0.spv.inc"
    ;
const uint32_t rows1[] =
#include "rows1.spv.inc"
    ;
const uint32_t gate0[] =
#include "gate0.spv.inc"
    ;
const uint32_t gate1[] =
#include "gate1.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

struct RowsPush {
    uint32_t h;
    float keep, square, eps, by;
};
struct GatePush {
    uint32_t dim, first, apart;
};

struct State {
    lbb::vk::Device device;
    const std::string op;
    uint32_t m, groups[2] = {1, 1};
    size_t count = 0;  // of the output
    RowsPush rows = {};
    GatePush gate = {};
    Buffer out, old, y, norm;
    std::unique_ptr<Pipeline> pipeline;

    State(const lbb_case& c, int index) : device(index), op(c.op), m(uint32_t(lbb::param(c, "m"))) {
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const auto in = [&](Buffer& b, const char* name, size_t n) { b.load(device, lbb::input(c, name, int64_t(n)), n * 4); };
        const auto size = [&](size_t n) {
            if (n > 0x3fffffff) throw lbb::Unsupported("tensors of 4 GiB or more");
            return n;
        };
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens");
        if (op == "gate") {
            const uint32_t dim = p("dim"), layers = p("layers");
            count = size_t(m) * dim;
            in(old, "a", count);
            in(y, "inputs", size(count * layers));
            out.alloc(device, count * 4);  // not in place: run again and again on its own result, it would end at zero
            gate = {dim, p("layer") * dim, layers * dim};
            groups[0] = (dim + 255) / 256, groups[1] = m;
            const bool odd = dim % 4;
            pipeline = std::make_unique<Pipeline>(device, odd ? gate1 : gate0, odd ? sizeof gate1 : sizeof gate0,
                                                  std::vector<const Buffer*>{&out, &old, &y}, uint32_t(sizeof gate));
            return;
        }
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        uint32_t from = 0;  // OLD of the shader
        const float eps = float(lbb::param(c, "eps"));
        if (op == "add") {
            const uint32_t h = p("h");
            const float scale = float(lbb::param(c, "scale"));
            count = size(size_t(m) * h);
            in(out, "x", count);
            in(y, "y", count);
            in(norm, "norm", h);
            rows = {h, scale, 1.f, eps, scale};
            from = 2;
        } else {
            const uint32_t dim = p("dim"), layers = p("layers");
            const float square = 1.f / float(p("hidden"));
            if (layers > 65535) throw lbb::Unsupported("at most 65,535 layers");
            count = size(size_t(m) * layers * dim);
            in(y, "projected", count);
            in(norm, "gain", dim);
            if (p("table")) in(old, "rows", count), from = 1;
            out.alloc(device, count * 4);
            rows = {dim, std::sqrt(float(dim) * 0.5f), square, eps, (from ? 0.70710678118654752f : 1.f) * std::sqrt(square)};
            groups[0] = layers;
        }
        groups[1] = m;
        if (!old.buffer) old.alloc(device, 16);  // bound, not used
        // Workgroups of up to 256, whose invocations have as few columns as that allows.
        const uint32_t h = rows.h, group = std::min((h + 127) / 128 * 32, 256u), v = (h + 4 * group - 1) / (4 * group);
        const auto& limits = device.properties.limits;
        if (limits.maxComputeWorkGroupInvocations < group || limits.maxComputeWorkGroupSize[0] < group || limits.maxComputeSharedMemorySize < group / 32 * 4)
            throw lbb::Unavailable("no workgroups of " + std::to_string(group));
        const bool odd = h % 4;
        pipeline = std::make_unique<Pipeline>(device, odd ? rows1 : rows0, odd ? sizeof rows1 : sizeof rows0, std::vector<const Buffer*>{&out, &old, &y, &norm},
                                              uint32_t(sizeof rows), std::vector<uint32_t>{group, v, v <= 8, from}, 32);
    }

    void run(int reps) {
        const bool gates = op == "gate";
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            pipeline->dispatch(cb, gates ? static_cast<const void*>(&gate) : &rows, uint32_t(gates ? sizeof gate : sizeof rows), groups[0], groups[1]);
        });
    }
    void read(const lbb_case& c) {
        out.read(lbb::output(c, op == "add" ? "x" : op == "gate" ? "a" : "inputs", int64_t(count)), count * 4);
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
