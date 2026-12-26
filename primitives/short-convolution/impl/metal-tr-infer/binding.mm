#include "metal.h"
#include "short_convolution_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    const bool block;
    ConvCausal causal = {};
    ConvInside inside = {};
    size_t values, kept = 0;
    id<MTLBuffer> in, history, weight, own, segment, y;
    id<MTLComputePipelineState> pso;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB), block(!std::strcmp(c.op, "block")) {
        const std::string op = c.op;
        const uint32_t form = op == "silu_bf16" ? 1 : op == "gated" ? 2 : 0;
        if (!block && !form && op != "silu") throw lbb::Unsupported("no operation " + op);
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const auto load = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * 4); };
        const uint32_t m = p("m"), channels = p("channels"), taps = p("taps");
        if (taps < (block ? 1 : 2) || taps > 8) throw lbb::Unsupported("too few or too many taps");
        values = size_t(m) * channels;
        causal = {m, channels};
        y = device.alloc(values * 4);
        bool odd = channels % 4;
        if (block) {
            inside = {m, channels, p("group"), p("sides"), p("side")};
            odd = inside.group % 4;
            in = load("x", values);
            weight = load("weight", size_t(inside.sides) * taps * channels);
            own = load("own", size_t(m) * inside.sides * taps * (channels / inside.group));
            segment = device.load(lbb::input<int32_t>(c, "segment", m), size_t(m) * 4);
        } else {
            kept = size_t(taps - 1) * channels;
            in = load(form == 2 ? "bcx" : "x", (form == 2 ? 3 : 1) * values);
            history = load("history", kept);
            weight = load("weight", size_t(taps) * channels);
        }
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&taps type:MTLDataTypeUInt atIndex:0];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:1];
        [k setConstantValue:&form type:MTLDataTypeUInt atIndex:2];
        pso = device.pipeline(block ? "conv_inside" : "conv_causal", k);
    }
    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            if (block) [enc setBytes:&inside length:sizeof inside atIndex:0];
            else [enc setBytes:&causal length:sizeof causal atIndex:0];
            NSUInteger at = 1;
            if (block) for (id<MTLBuffer> b : {in, weight, own, segment, y}) [enc setBuffer:b offset:0 atIndex:at++];
            else for (id<MTLBuffer> b : {in, history, weight, y}) [enc setBuffer:b offset:0 atIndex:at++];
            const uint32_t wide = (causal.channels + 3) / 4, high = (causal.m + CONV_TOKENS - 1) / CONV_TOKENS;
            [enc dispatchThreads:MTLSizeMake(wide, high, 1) threadsPerThreadgroup:MTLSizeMake(std::min(wide, 32u), std::min(high, 4u), 1)];
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, "y", int64_t(values)), y.contents, values * 4);
        if (!block) std::memcpy(lbb::output(c, "history", int64_t(kept)), history.contents, kept * 4);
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
int lbb_hardware(int device, char* text, size_t n) { return lbb::mtl::hardware(device, text, n); }
}
