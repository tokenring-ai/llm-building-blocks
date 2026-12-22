#include "metal.h"
#include "gated_deltanet_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    GatedDeltaNetArgs args;
    uint32_t dk, piece;
    id<MTLBuffer> q, k, v, g, beta, state, y;
    id<MTLComputePipelineState> delta;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB) {
        if (std::string(c.op) != "delta") throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const auto param = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        args = {param("m"), param("nk"), param("nv"), param("dv"), param("periodic"), float(lbb::param(c, "eps"))};
        dk = param("dk");
        piece = param("piece") ? param("piece") : args.m;
        if (dk < 1 || dk > 256) throw lbb::Unsupported("dk is 1 to 256");
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * sizeof(float)); };
        const size_t m = args.m, keys = m * args.nk * dk, values = m * args.nv;
        q = in("q", keys);
        k = in("k", keys);
        v = in("v", values * args.dv);
        g = in("g", values);
        beta = in("beta", values);
        state = in("state", state_floats());
        y = device.alloc(values * args.dv * 4);
        const bool partial = args.dv % 32 != 0, norm = param("l2norm") != 0;
        MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
        [f setConstantValue:&dk type:MTLDataTypeUInt atIndex:0];
        [f setConstantValue:&partial type:MTLDataTypeBool atIndex:1];
        [f setConstantValue:&norm type:MTLDataTypeBool atIndex:2];
        delta = device.pipeline("gated_deltanet", f);
    }
    size_t state_floats() const { return size_t(args.nv) * dk * args.dv; }

    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:delta];
            for (uint32_t t = 0; t < args.m; t += piece) {
                GatedDeltaNetArgs a = args;
                a.m = std::min(piece, args.m - t);
                const size_t key = size_t(t) * args.nk * dk * 4, value = size_t(t) * args.nv * 4;
                [enc setBytes:&a length:sizeof a atIndex:0];
                [enc setBuffer:q offset:key atIndex:1];
                [enc setBuffer:k offset:key atIndex:2];
                [enc setBuffer:v offset:value * args.dv atIndex:3];
                [enc setBuffer:g offset:value atIndex:4];
                [enc setBuffer:beta offset:value atIndex:5];
                [enc setBuffer:state offset:0 atIndex:6];
                [enc setBuffer:y offset:value * args.dv atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((args.dv + 31) / 32, args.nv, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) {
        const size_t n = size_t(args.m) * args.nv * args.dv;
        std::memcpy(lbb::output(c, "y", int64_t(n)), y.contents, n * 4);
        std::memcpy(lbb::output(c, "state", int64_t(state_floats())), state.contents, state_floats() * 4);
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
