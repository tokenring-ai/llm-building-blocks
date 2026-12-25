#include "metal.h"
#include "conv_subsampling_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    CsArgs args = {};
    id<MTLBuffer> x, weight, bias, y;
    id<MTLComputePipelineState> pso;
    MTLSize grid, group;
    bool tiles = false;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args.in = p("in"), args.out = p("out"), args.frames = p("frames"), args.bins = p("bins"), args.valid = p("valid");
        args.side = p("kernel"), args.stride = p("stride"), args.pad = p("pad"), args.pad_end = p("pad_end");
        cs_sizes(args);
        const bool depthwise = p("depthwise") != 0, relu = p("relu") != 0, odd = args.to_bins % 4 != 0;
        if (depthwise && args.in != args.out) throw lbb::Unsupported("a depthwise convolution keeps the number of channels");
        const int terms = (depthwise ? 1 : args.in) * args.side * args.side;
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * 4); };
        x = in("x", size_t(args.in) * args.frames * args.bins);
        weight = in("weight", size_t(args.out) * terms);
        bias = in("bias", args.out);
        y = device.alloc(output_size() * 4);
        if (!output_size()) return;

        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&args.side type:MTLDataTypeInt atIndex:0];
        [k setConstantValue:&args.stride type:MTLDataTypeInt atIndex:1];
        [k setConstantValue:&terms type:MTLDataTypeInt atIndex:2];
        [k setConstantValue:&relu type:MTLDataTypeBool atIndex:3];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:4];
        const auto up = [](int64_t a, int64_t b) { return NSUInteger((a + b - 1) / b); };
        const int64_t places = int64_t(args.to_frames) * args.to_bins;
        tiles = !depthwise && terms > CS_FEW;
        if (tiles) {
            const bool plain = cs_plain(args);
            pso = device.pipeline(plain ? "cs_tile_plain" : "cs_tile_gather", k);
            const int simdgroups = plain ? 1 : 4;
            grid = MTLSizeMake(up(places, CS_PLACES), up(args.out, 32 * simdgroups), 1);
            group = MTLSizeMake(32 * simdgroups, 1, 1);
        } else {
            pso = device.pipeline(depthwise ? "cs_each" : "cs_few", k);
            grid = MTLSizeMake(up(args.to_bins, 4), args.to_frames, depthwise ? args.out : up(args.out, CS_CHANNELS));
            const NSUInteger wide = std::min<NSUInteger>(grid.width, 32);
            group = MTLSizeMake(wide, std::max<NSUInteger>(1, 128 / wide), 1);
        }
    }
    size_t output_size() const { return size_t(args.out) * args.to_frames * args.to_bins; }

    void run(int reps) {
        if (!output_size()) return;
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {x, weight, bias, y}) [enc setBuffer:b offset:0 atIndex:at++];
            if (tiles) [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
            else [enc dispatchThreads:grid threadsPerThreadgroup:group];
        });
    }
    void read(const lbb_case& c) { std::memcpy(lbb::output(c, "y", int64_t(output_size())), y.contents, output_size() * 4); }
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
