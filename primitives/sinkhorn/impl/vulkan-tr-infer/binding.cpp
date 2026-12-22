#include "vulkan.h"

namespace {

const uint32_t post_code[] =
#include "sinkhorn_post.spv.inc"
    ;

struct State {
    lbb::vk::Device device;
    uint32_t m, hc, h;
    bool src_minor;
    lbb::vk::Buffer streams, y, post, comb;
    std::unique_ptr<lbb::vk::Pipeline> pipeline;

    State(const lbb_case& c, int index) : device(index), m(uint32_t(lbb::param(c, "m"))), hc(uint32_t(lbb::param(c, "hc"))) {
        if (std::string(c.op) != "post") throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        h = uint32_t(lbb::param(c, "h"));
        src_minor = lbb::param(c, "src_minor") != 0;
        const auto in = [&](lbb::vk::Buffer& b, const char* name, size_t n) {
            b.load(device, lbb::input(c, name, int64_t(n)), n * sizeof(float));
        };
        const size_t M = m;
        in(streams, "streams", M * hc * h);
        in(y, "y", M * h);
        in(post, "post", M * hc);
        in(comb, "comb", M * hc * hc);
        pipeline = std::make_unique<lbb::vk::Pipeline>(device, post_code, sizeof post_code,
                                                       std::vector<const lbb::vk::Buffer*>{&streams, &y, &post, &comb}, 16,
                                                       std::vector<uint32_t>{hc});
    }
    void run(int reps) {
        const uint32_t push[4] = {m, h, src_minor ? hc : 1, src_minor ? 1 : hc};
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) { pipeline->dispatch(cb, push, sizeof push, (m * h + 255) / 256); });
    }
    void read(const lbb_case& c) {
        const size_t n = size_t(m) * hc * h;
        streams.read(lbb::output(c, "streams", int64_t(n)), n * sizeof(float));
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
