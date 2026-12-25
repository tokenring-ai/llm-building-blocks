#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t each_code[] =
#include "each.spv.inc"
    ;
const uint32_t few_code[] =
#include "few.spv.inc"
    ;
const uint32_t full_code[] =
#include "full.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

constexpr uint32_t THREADS = 64;

uint32_t up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }

struct Push {  // as in conv.glsl
    int32_t out, frames, bins, valid, pad;
    int32_t to_frames, to_bins, to_valid;
};

struct State {
    lbb::vk::Device device;
    Push push{};
    Buffer x, weight, bias, y;
    std::unique_ptr<Pipeline> pipeline;
    uint32_t groups[3] = {1, 1, 1};
    size_t size = 0;

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "convolve")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int32_t(lbb::param(c, name)); };
        const int32_t in = p("in"), kernel = p("kernel"), stride = p("stride"), pad = p("pad"), ends = pad + p("pad_end");
        const bool depthwise = p("depthwise") != 0;
        const auto length = [&](int32_t n) { return n + ends < kernel ? 0 : (n + ends - kernel) / stride + 1; };
        push = {p("out"), p("frames"), p("bins"), p("valid"), pad, 0, 0, 0};
        push.to_frames = length(push.frames), push.to_bins = length(push.bins), push.to_valid = std::min(push.to_frames, length(push.valid));

        const auto& limits = device.properties.limits;
        const auto load = [&](Buffer& b, const char* name, size_t n) {
            if (n * 4 > limits.maxStorageBufferRange) throw lbb::Unsupported("too large for a storage buffer");
            b.load(device, lbb::input(c, name, int64_t(n)), n * 4);
        };
        const int32_t terms = (depthwise ? 1 : in) * kernel * kernel;
        load(x, "x", size_t(in) * push.frames * push.bins);
        load(weight, "weight", size_t(push.out) * terms);
        load(bias, "bias", push.out);
        size = size_t(push.out) * push.to_frames * push.to_bins;
        if (size * 4 > limits.maxStorageBufferRange) throw lbb::Unsupported("too large for a storage buffer");
        y.alloc(device, std::max<size_t>(size, 1) * 4);
        if (!size) return;

        const bool plain = !depthwise && kernel == 1 && stride == 1 && ends == 0;
        const int32_t line = push.to_bins * (plain ? push.to_frames : 1);
        const size_t fours = size_t(up(line, 4)) * (plain ? 1 : push.to_frames);
        std::vector<uint32_t> constants = {uint32_t(kernel), uint32_t(stride), uint32_t(terms), plain, line < 4, p("relu") != 0,
                                           line % 4 == 0, terms % 4 == 0};
        const auto make = [&](const uint32_t* code, size_t bytes) {
            pipeline = std::make_unique<Pipeline>(device, code, bytes, std::vector<const Buffer*>{&x, &weight, &bias, &y}, uint32_t(sizeof push), constants);
        };
        if (depthwise) {
            const uint32_t all = up(fours * push.out, THREADS);
            groups[0] = std::min(all, 32768u), groups[2] = up(all, groups[0]);
            make(each_code, sizeof each_code);
        } else if (terms <= 16) {
            groups[0] = up(fours, THREADS), groups[1] = up(push.out, 64);
            make(few_code, sizeof few_code);
        } else {
            groups[0] = up(fours, THREADS), groups[1] = up(push.out, 32);
            make(full_code, sizeof full_code);
        }
        for (int i = 0; i < 3; ++i)
            if (groups[i] > limits.maxComputeWorkGroupCount[i]) throw lbb::Unsupported("too many workgroups");
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (pipeline) pipeline->dispatch(cb, &push, sizeof push, groups[0], groups[1], groups[2]);
        });
    }
    void read(const lbb_case& c) {
        if (size) y.read(lbb::output(c, "y", int64_t(size)), size * 4);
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
