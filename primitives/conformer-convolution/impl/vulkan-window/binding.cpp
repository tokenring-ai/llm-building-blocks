#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t gate_code[] =
#include "gate.spv.inc"
    ;
const uint32_t convolve_code[] =
#include "convolve.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

constexpr uint32_t THREADS = 64;

uint32_t up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }

struct State {
    lbb::vk::Device device;
    int32_t push[3];
    size_t size;
    Buffer x, weight, bias, norm_scale, norm_shift, y;
    std::unique_ptr<Pipeline> pipeline;
    uint32_t groups_x, groups_z;

    State(const lbb_case& c, int index) : device(index) {
        const bool gate = !std::strcmp(c.op, "gate");
        if (!gate && std::strcmp(c.op, "convolve")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int32_t(lbb::param(c, name)); };
        const auto load = [&](Buffer& b, const char* name, size_t n) {
            if (n * 4 > device.properties.limits.maxStorageBufferRange) throw lbb::Unsupported("too large for a storage buffer");
            b.load(device, lbb::input(c, name, int64_t(n)), n * 4);
        };
        const int32_t n = p("n"), channels = p("channels");
        size = size_t(n) * channels;
        load(x, "x", size * (gate ? 2 : 1));
        y.alloc(device, size * 4);
        std::vector<uint32_t> constants = {channels < 4, channels % 4 == 0};
        size_t tiles = n;
        if (gate) {
            push[0] = n, push[1] = channels, push[2] = p("valid");
            pipeline = std::make_unique<Pipeline>(device, gate_code, sizeof gate_code, std::vector<const Buffer*>{&x, &y}, uint32_t(sizeof push), constants);
        } else {
            const int32_t taps = p("taps");
            const bool norm = p("norm") != 0;
            push[0] = n, push[1] = channels, push[2] = p("before");
            load(weight, "weight", size_t(channels) * taps);
            load(bias, "bias", channels);
            if (norm) {
                load(norm_scale, "norm_scale", channels);
                load(norm_shift, "norm_shift", channels);
            } else {
                norm_scale.alloc(device, 4);
                norm_shift.alloc(device, 4);
            }
            const uint32_t rows = size_t(n) * channels > 200000 || taps > 16 ? 8 : 4;  // of an invocation; little work is better spread
            constants.insert(constants.end(), {uint32_t(taps), norm, p("silu") != 0, rows});
            tiles = up(n, rows);
            pipeline = std::make_unique<Pipeline>(device, convolve_code, sizeof convolve_code,
                                                  std::vector<const Buffer*>{&x, &weight, &bias, &norm_scale, &norm_shift, &y}, uint32_t(sizeof push), constants);
        }
        const uint32_t all = up(tiles * up(channels, 4), THREADS);
        groups_x = std::min(all, 32768u), groups_z = up(all, groups_x);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) { pipeline->dispatch(cb, push, sizeof push, groups_x, 1, groups_z); });
    }
    void read(const lbb_case& c) { y.read(lbb::output(c, "y", int64_t(size)), size * 4); }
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
