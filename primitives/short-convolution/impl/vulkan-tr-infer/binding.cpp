#include "vulkan.h"

namespace {

const uint32_t causal0[] =
#include "causal0.spv.inc"
    ;
const uint32_t causal1[] =
#include "causal1.spv.inc"
    ;
const uint32_t inside0[] =
#include "inside0.spv.inc"
    ;
const uint32_t inside1[] =
#include "inside1.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

constexpr uint32_t TOKENS = 8;  // as in conv.glsl

struct State {
    lbb::vk::Device device;
    const bool block;
    struct {
        uint32_t m, channels, group, sides, side;  // the first two for the forms with a history
    } push = {};
    uint32_t tokens = TOKENS;  // of an invocation
    size_t values, kept = 0;
    Buffer in, history, weight, own, segment, y;
    std::unique_ptr<Pipeline> pipeline;

    State(const lbb_case& c, int index) : device(index), block(!std::strcmp(c.op, "block")) {
        const std::string op = c.op;
        const uint32_t form = op == "silu_bf16" ? 1 : op == "gated" ? 2 : 0;
        if (!block && !form && op != "silu") throw lbb::Unsupported("no operation " + op);
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const auto load = [&](Buffer& b, const char* name, size_t n) {
            if (n > 0x3fffffff) throw lbb::Unsupported("tensors of 4 GiB or more");
            b.load(device, lbb::input(c, name, int64_t(n)), n * 4);
        };
        const uint32_t m = p("m"), channels = p("channels"), taps = p("taps");
        if (taps < (block ? 1 : 2) || taps > 8) throw lbb::Unsupported("too few or too many taps");
        if (m > 65535 * TOKENS) throw lbb::Unsupported("at most 524,280 tokens");
        push.m = m, push.channels = channels;
        values = size_t(m) * channels;
        y.alloc(device, values * 4);
        if (block) {
            push.group = p("group"), push.sides = p("sides"), push.side = p("side");
            load(in, "x", values);
            load(weight, "weight", size_t(push.sides) * taps * channels);
            load(own, "own", size_t(m) * push.sides * taps * (channels / push.group));
            segment.load(device, lbb::input<int32_t>(c, "segment", m), size_t(m) * 4);
            const bool odd = push.group % 4;
            pipeline = std::make_unique<Pipeline>(device, odd ? inside1 : inside0, odd ? sizeof inside1 : sizeof inside0,
                                                  std::vector<const Buffer*>{&in, &weight, &own, &segment, &y}, uint32_t(sizeof push), std::vector<uint32_t>{taps});
            return;
        }
        kept = size_t(taps - 1) * channels;
        load(in, form == 2 ? "bcx" : "x", (form == 2 ? 3 : 1) * values);
        load(history, "history", kept);
        load(weight, "weight", size_t(taps) * channels);
        // More turns read fewer inputs twice. But on a Radeon 8060S, once input and output outgrow its last cache of 32 MiB, it is
        // faster if the invocations that run at the same time have rows next to each other.
        const bool nvidia = device.properties.vendorID == 0x10de, large = values * 8 > size_t(32) << 20;
        const uint32_t turns = m < 128 || (large && !nvidia) ? 1 : 2;
        tokens = TOKENS * turns;
        const bool odd = channels % 4;
        pipeline = std::make_unique<Pipeline>(device, odd ? causal1 : causal0, odd ? sizeof causal1 : sizeof causal0,
                                              std::vector<const Buffer*>{&in, &history, &weight, &y}, uint32_t(sizeof push), std::vector<uint32_t>{taps, form, turns});
    }
    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            pipeline->dispatch(cb, &push, sizeof push, (push.channels + 255) / 256, (push.m + tokens - 1) / tokens);
        });
    }
    void read(const lbb_case& c) {
        y.read(lbb::output(c, "y", int64_t(values)), values * 4);
        if (!block) history.read(lbb::output(c, "history", int64_t(kept)), kept * 4);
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
