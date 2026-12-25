#include "metal.h"
#include "conformer_convolution_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    CcArgs args = {};
    int rows = 1;  // of a thread
    id<MTLBuffer> x, weight, bias, norm_scale, norm_shift, y;
    id<MTLComputePipelineState> pso;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB) {
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * 4); };
        args.n = p("n"), args.channels = p("channels");
        const size_t channels = size_t(args.channels), values = args.n * channels;
        const bool odd = args.channels % 4 != 0;
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:0];
        y = device.alloc(values * 4);
        if (!std::strcmp(c.op, "gate")) {
            args.valid = p("valid");
            x = in("x", 2 * values);
            pso = device.pipeline("cc_gate", k);
        } else if (!std::strcmp(c.op, "convolve")) {
            args.before = p("before");
            rows = cc_rows(args);
            const int taps = p("taps");
            const bool norm = p("norm") != 0, silu = p("silu") != 0;
            x = in("x", values);
            weight = in("weight", channels * taps);
            bias = in("bias", channels);
            if (norm) norm_scale = in("norm_scale", channels), norm_shift = in("norm_shift", channels);
            [k setConstantValue:&taps type:MTLDataTypeInt atIndex:1];
            [k setConstantValue:&norm type:MTLDataTypeBool atIndex:2];
            [k setConstantValue:&silu type:MTLDataTypeBool atIndex:3];
            pso = device.pipeline(("cc_convolve_" + std::to_string(rows)).c_str(), k);
        } else {
            throw lbb::Unsupported(std::string("no operation ") + c.op);
        }
    }
    void run(int reps) {
        const NSUInteger wide = NSUInteger(args.channels + 3) / 4, group = std::min<NSUInteger>(wide, 32);
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            const auto bind = [&](std::initializer_list<id<MTLBuffer>> buffers) {
                NSUInteger at = 1;
                for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:at++];
            };
            [enc setComputePipelineState:pso];
            [enc setBytes:&args length:sizeof args atIndex:0];
            if (weight) bind({x, weight, bias, norm_scale, norm_shift, y});
            else bind({x, y});
            [enc dispatchThreads:MTLSizeMake(wide, (args.n + rows - 1) / rows, 1) threadsPerThreadgroup:MTLSizeMake(group, 4, 1)];
        });
    }
    void read(const lbb_case& c) {
        const size_t values = size_t(args.n) * args.channels;
        std::memcpy(lbb::output(c, "y", int64_t(values)), y.contents, values * 4);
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
