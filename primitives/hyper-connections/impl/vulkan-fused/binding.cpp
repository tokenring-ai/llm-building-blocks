#include "vulkan.h"

#include <algorithm>

namespace {

#define CODE(name)                  \
    const uint32_t name##_code[] =
CODE(pre0)
#include "pre0.spv.inc"
    ;
CODE(pre1)
#include "pre1.spv.inc"
    ;
CODE(norm_post0)
#include "norm_post0.spv.inc"
    ;
CODE(norm_post1)
#include "norm_post1.spv.inc"
    ;
CODE(norm0)
#include "norm0.spv.inc"
    ;
CODE(norm1)
#include "norm1.spv.inc"
    ;
CODE(norm_bf160)
#include "norm_bf160.spv.inc"
    ;
CODE(norm_bf161)
#include "norm_bf161.spv.inc"
    ;
CODE(mix0)
#include "mix0.spv.inc"
    ;
CODE(mix1)
#include "mix1.spv.inc"
    ;
CODE(mix_bf160)
#include "mix_bf160.spv.inc"
    ;
CODE(mix_bf161)
#include "mix_bf161.spv.inc"
    ;
CODE(post0)
#include "post0.spv.inc"
    ;
CODE(post1)
#include "post1.spv.inc"
    ;

struct Code {
    const uint32_t* words;
    size_t bytes;
};
// The shader for rows whose length is a multiple of 4, or the other one.
#define SHADER(name, odd) ((odd) ? Code{name##1_code, sizeof name##1_code} : Code{name##0_code, sizeof name##0_code})

using lbb::vk::Buffer;

struct State {
    lbb::vk::Device device;
    std::string op;
    uint32_t m, hc, h, groups[2] = {1, 1};
    bool rounded;
    std::vector<float> floats;  // push constants: a float, or the bits of a uint
    Buffer streams, y, post, W, scale, base, norm, norms, inject, xn, gates, x, next_post;
    std::unique_ptr<lbb::vk::Pipeline> pipeline;

    State(const lbb_case& c, int index)
        : device(index), op(c.op), m(uint32_t(lbb::param(c, "m"))), hc(uint32_t(lbb::param(c, "hc"))), h(uint32_t(lbb::param(c, "h"))) {
        open(c);
    }

    void open(const lbb_case& c) {
        const std::string tail = "_bf16";
        rounded = op.size() > tail.size() && op.compare(op.size() - tail.size(), tail.size(), tail) == 0;
        if (rounded) op.resize(op.size() - tail.size());
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (h > 16384) throw lbb::Unsupported("h at most 16384");
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (rounded && !(device.v11.storageBuffer16BitAccess && device.features.features.shaderInt16))
            throw lbb::Unavailable("no 16-bit storage");
        const auto& limits = device.properties.limits;
        const bool odd = h % 4;
        const size_t M = m, k = size_t(hc) * h;
        const auto in = [&](Buffer& b, const char* name, size_t n) { b.load(device, lbb::input(c, name, int64_t(n)), n * 4); };
        const auto in16 = [&](Buffer& b, const char* name, size_t n) {
            b.load(device, lbb::input<uint16_t>(c, name, int64_t(n)), n * 2);
        };
        const auto make = [&](Code code, const std::vector<const Buffer*>& buffers, const std::vector<uint32_t>& constants, uint32_t subgroup) {
            pipeline = std::make_unique<lbb::vk::Pipeline>(device, code.words, code.bytes, buffers, uint32_t(floats.size() * 4), constants, subgroup);
        };
        floats.push_back(bits(h));
        if (op == "mix") {
            if (rounded) in16(xn, "xn", M * k), in16(gates, "gates", M * k);
            else in(xn, "xn", M * k), in(gates, "gates", M * k);
            x.alloc(device, M * h * 4);
            groups[0] = (h + 255) / 256, groups[1] = m;
            return make(rounded ? SHADER(mix_bf16, odd) : SHADER(mix, odd), {&xn, &gates, &x}, {hc}, 0);
        }
        in(streams, "streams", M * k);
        if (op == "norm_post" || op == "post" || op == "post_norm_inject") {
            in(y, "y", M * h);
            in(post, "post", M * hc);
        }
        if (op == "post") {
            groups[0] = (h + 255) / 256, groups[1] = m;
            return make(SHADER(post, odd), {&streams, &y, &post}, {hc}, 0);
        }
        const float rms_eps = float(lbb::param(c, "rms_eps"));
        constexpr uint32_t GROUP = 256, LANES = 32;
        const uint32_t v = (h + 4 * GROUP - 1) / (4 * GROUP);
        if (limits.maxComputeWorkGroupInvocations < GROUP || limits.maxComputeWorkGroupSize[0] < GROUP)
            throw lbb::Unavailable("no workgroups of 256");
        // Of hc_norm.comp, which has the most. A driver may accept more than the device has, and hang.
        if (limits.maxComputeSharedMemorySize < (GROUP / LANES + 1) * (hc + hc * hc) * 4) throw lbb::Unavailable("not enough shared memory");
        // Measured on both cards: more than 16 vec4 an invocation are better read twice than kept. So are fewer, for many
        // tokens, on an RTX 4070, which then runs more invocations at a time.
        const bool keep = v * hc <= 16 && !(op != "pre" && m > 128 && device.properties.vendorID == 0x10de);
        if (op == "norm_post") {
            in(norm, "norm", h);
            floats.push_back(rms_eps);
            const bool all = m >= 16;  // measured on both cards
            groups[0] = all ? 1 : v, groups[1] = m;
            return make(SHADER(norm_post, odd), {&streams, &y, &post, &norm}, {hc, GROUP, LANES, all ? v : 1, all}, LANES);
        }
        if (op == "pre") {
            in(W, "W", 2 * hc * k);
            in(scale, "scale", 2);
            in(base, "base", 2 * hc);
            in(norm, "norm", h);
            x.alloc(device, M * h * 4);
            post.alloc(device, M * hc * 4);
            floats = {bits(h), float(lbb::param(c, "mix_eps")), rms_eps, float(lbb::param(c, "gate_eps")), float(lbb::param(c, "magnitude"))};
            groups[0] = m;
            return make(SHADER(pre, odd), {&streams, &W, &norm, &scale, &base, &x, &post}, {hc, GROUP, LANES, v, keep}, LANES);
        }
        const bool add = op == "post_norm_inject";
        in(norms, "norms", k);
        in(inject, "inject", hc * k);
        xn.alloc(device, M * k * (rounded ? 2 : 4));
        next_post.alloc(device, M * hc * 4);
        if (!add) y.alloc(device, 16), post.alloc(device, 16);  // bound, not read
        floats.push_back(rms_eps);
        groups[0] = m;
        make(rounded ? SHADER(norm_bf16, odd) : SHADER(norm, odd), {&streams, &norms, &inject, &next_post, &xn, &y, &post},
             {hc, GROUP, LANES, v, add, keep}, LANES);
    }

    static float bits(uint32_t u) {
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            pipeline->dispatch(cb, floats.data(), uint32_t(floats.size() * 4), groups[0], groups[1]);
        });
    }

    void read(const lbb_case& c) {
        const auto out = [&](const Buffer& b, const char* name, size_t n) { b.read(lbb::output(c, name, int64_t(n)), n * 4); };
        const size_t M = m, k = size_t(hc) * h;
        if (op == "mix" || op == "pre") out(x, "x", M * h);
        if (op == "pre") out(post, "post", M * hc);
        if (op == "norm_post" || op == "post" || op == "post_norm_inject") out(streams, "streams", M * k);
        if (op == "norm_inject" || op == "post_norm_inject") {
            out(next_post, "next_post", M * hc);
            if (rounded) xn.read(lbb::output<uint16_t>(c, "xn", int64_t(M * k)), M * k * 2);
            else out(xn, "xn", M * k);
        }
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
