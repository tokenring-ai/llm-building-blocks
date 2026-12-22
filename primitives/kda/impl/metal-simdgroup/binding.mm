#include "metal.h"
#include "kda_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    KdaArgs args;
    uint32_t dk, chunk;
    id<MTLBuffer> q, k, v, g, beta, start, state, y;
    id<MTLComputePipelineState> scan;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB) {
        if (std::string(c.op) != "scan") throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const auto param = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        args = {param("m"), param("heads"), param("dv"), float(lbb::param(c, "qk_eps"))};
        dk = param("dk");
        chunk = param("chunk");
        if (dk < 1 || dk > 256) throw lbb::Unsupported("dk is 1 to 256");
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * sizeof(float)); };
        const size_t rows = size_t(args.m) * args.heads;
        q = in("q", rows * dk);
        k = in("k", rows * dk);
        v = in("v", rows * args.dv);
        g = in("g", rows * dk);
        beta = in("beta", rows);
        state = in("state", state_floats());
        y = device.alloc(rows * args.dv * 4);
        bool partial = args.dv % 32 != 0;
        MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
        [f setConstantValue:&dk type:MTLDataTypeUInt atIndex:0];
        [f setConstantValue:&partial type:MTLDataTypeBool atIndex:1];
        scan = device.pipeline("kda_scan", f);
    }
    size_t state_floats() const { return size_t(args.heads) * dk * args.dv; }

    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:scan];
            for (uint32_t t = 0; t < args.m; t += chunk) {
                KdaArgs a = args;
                a.m = std::min(chunk, args.m - t);
                const size_t row = size_t(t) * args.heads * 4;
                [enc setBytes:&a length:sizeof a atIndex:0];
                [enc setBuffer:q offset:row * dk atIndex:1];
                [enc setBuffer:k offset:row * dk atIndex:2];
                [enc setBuffer:v offset:row * args.dv atIndex:3];
                [enc setBuffer:g offset:row * dk atIndex:4];
                [enc setBuffer:beta offset:row atIndex:5];
                [enc setBuffer:state offset:0 atIndex:6];
                [enc setBuffer:y offset:row * args.dv atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((args.dv + 31) / 32, args.heads, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) {
        const size_t n = size_t(args.m) * args.heads * args.dv;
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
