#include "vulkan.h"

namespace {

const uint32_t even_code[] =
#include "even.spv.inc"
    ;
const uint32_t odd_code[] =
#include "odd.spv.inc"
    ;

constexpr uint32_t TOKENS = 8;  // of an invocation

struct State {
    lbb::vk::Device device;
    struct {
        uint32_t m, channels, heads;
        float scale;
    } push;
    size_t values, kept;
    lbb::vk::Buffer x, history, weight, own, y;
    std::unique_ptr<lbb::vk::Pipeline> pipeline;

    State(const lbb_case& c, int index) : device(index) {
        const std::string op = c.op;
        const bool dynamic = op == "dynamic";
        if (!dynamic && op != "static") throw lbb::Unsupported("no operation " + op);
        const auto number = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const uint32_t taps = number("taps");
        push = {number("m"), number("channels"), dynamic ? number("heads") : 1, float(lbb::param(c, "scale"))};
        if (taps < 2 || taps > 8) throw lbb::Unsupported("2 to 8 taps");
        if (push.m > 65535 * TOKENS) throw lbb::Unsupported("at most 524,280 tokens");
        values = size_t(push.m) * push.channels, kept = size_t(taps - 1) * push.channels;
        const auto in = [&](lbb::vk::Buffer& b, const char* name, size_t n) { b.load(device, lbb::input(c, name, int64_t(n)), n * 4); };
        in(x, "x", values), in(history, "history", kept), in(weight, "weight", size_t(taps) * push.channels);
        if (dynamic) in(own, "own", size_t(push.m) * push.heads * taps);
        else own.alloc(device, 16);  // bound, not read
        y.alloc(device, values * 4);
        const bool odd = push.channels / push.heads % 4;
        pipeline = std::make_unique<lbb::vk::Pipeline>(device, odd ? odd_code : even_code, odd ? sizeof odd_code : sizeof even_code,
                                                       std::vector<const lbb::vk::Buffer*>{&x, &history, &weight, &weight, &own, &y}, sizeof push,
                                                       std::vector<uint32_t>{taps, dynamic, TOKENS});
    }
    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            pipeline->dispatch(cb, &push, sizeof push, (push.channels + 255) / 256, (push.m + TOKENS - 1) / TOKENS);
        });
    }
    void read(const lbb_case& c) {
        y.read(lbb::output(c, "y", int64_t(values)), values * 4);
        history.read(lbb::output(c, "history", int64_t(kept)), kept * 4);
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
