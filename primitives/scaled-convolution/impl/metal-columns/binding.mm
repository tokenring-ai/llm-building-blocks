#include "metal.h"
#include "scaled_convolution_metal.h"


namespace {

struct State {
    lbb::mtl::Device device;
    ScArgs args;
    size_t values, kept;
    id<MTLBuffer> x, history, weight, own, y;
    id<MTLComputePipelineState> pso;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB) {
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const std::string op = c.op;
        const bool dynamic = op == "dynamic";
        if (!dynamic && op != "static") throw lbb::Unsupported("no operation " + op);
        const auto number = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const uint32_t taps = number("taps");
        args = {number("m"), number("channels"), dynamic ? number("heads") : 1, float(lbb::param(c, "scale"))};
        if (taps < 2 || taps > 8) throw lbb::Unsupported("2 to 8 taps");
        if (args.m < 1 || args.channels < 1 || args.heads < 1 || args.channels % args.heads) throw lbb::Unsupported("heads must divide channels");
        values = size_t(args.m) * args.channels, kept = size_t(taps - 1) * args.channels;
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * sizeof(float)); };
        x = in("x", values), history = in("history", kept), weight = in("weight", size_t(taps) * args.channels);
        if (dynamic) own = in("own", size_t(args.m) * args.heads * taps);
        y = device.alloc(values * sizeof(float));
        const bool odd = args.channels % 4 != 0, split = args.channels / args.heads % 4 != 0;
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&taps type:MTLDataTypeUInt atIndex:0];
        [k setConstantValue:&dynamic type:MTLDataTypeBool atIndex:1];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:2];
        [k setConstantValue:&split type:MTLDataTypeBool atIndex:3];
        pso = device.pipeline("sc_block", k);
        if (pso.maxTotalThreadsPerThreadgroup < 128) throw lbb::Unsupported("this GPU allows no threadgroups that large");
    }
    void run(int reps) {
        const NSUInteger columns = (args.channels + 3) / 4, blocks = (args.m + SC_TOKENS - 1) / SC_TOKENS;
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {x, history, weight, own, y}) [enc setBuffer:b offset:0 atIndex:at++];
            [enc dispatchThreads:MTLSizeMake(columns, blocks, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, "y", int64_t(values)), y.contents, values * sizeof(float));
        std::memcpy(lbb::output(c, "history", int64_t(kept)), history.contents, kept * sizeof(float));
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
