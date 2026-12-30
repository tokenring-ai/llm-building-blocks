#include "metal.h"
#include "bnb4_matmul_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    BnArgs args{};
    bool rounded;  // mul_f16
    id<MTLBuffer> codes, scales, table, x, y, values, powers, parts;
    id<MTLComputePipelineState> peak, prepare, product, add;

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
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        rounded = !std::strcmp(c.op, "mul_f16");
        if (!rounded && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        args.m = value("m"), args.n = value("n"), args.k = value("k"), args.block = value("block");
        if (args.m < 1 || args.n < 1 || args.k < 1) throw lbb::Unsupported("nothing to multiply");
        if (args.block < 32 || args.block & (args.block - 1) || args.k % args.block) throw lbb::Unsupported("`block` must be a power of two from 32 on that divides k");
        bn_plan(args, rounded);
        const int64_t m = args.m, n = args.n, k = args.k;
        codes = device.load(lbb::input<uint8_t>(c, "W", n * k / 2), size_t(n * k / 2));
        scales = device.load(lbb::input(c, "absmax", n * args.blocks), size_t(n * args.blocks) * 4);
        table = device.load(lbb::input(c, "code", 16), 64);
        x = device.load(lbb::input(c, "x", m * k), size_t(m * k) * 4);
        y = device.alloc(size_t(m * n) * 4);
        values = device.alloc(args.few ? 4 : size_t(m * k) * bn_value_bytes(rounded));
        powers = device.alloc(size_t(m) * 4);
        parts = device.alloc(args.pieces > 1 ? size_t(args.pieces * m * n) * 4 : 4);

        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        [v setConstantValue:&rounded type:MTLDataTypeBool atIndex:0];
        if (rounded) peak = device.pipeline("bn_peak", v);
        if (!args.few) prepare = device.pipeline("bn_prepare", v);
        const std::string kernel = args.few ? "bn_rows_" + std::to_string(args.m) : (rounded ? "bn_tile_f16_" : "bn_tile_") + std::to_string(args.together);
        product = device.pipeline(kernel.c_str(), v);
        if (args.pieces > 1) add = device.pipeline("bn_add", v);
        if (product.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength)
            throw lbb::Unavailable("not enough threadgroup memory");
        if (product.threadExecutionWidth != 32) throw lbb::Unavailable("needs simdgroups of 32 threads");
    }

    void run(int reps) {
        const auto up = [](int a, int b) { return NSUInteger((a + b - 1) / b); };
        const size_t m = args.m, n = args.n;
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {codes, scales, table, x, y, values, powers, parts}) [enc setBuffer:b offset:0 atIndex:at++];
            if (peak) {
                [enc setComputePipelineState:peak];
                [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            if (prepare) {
                [enc setComputePipelineState:prepare];
                [enc dispatchThreads:MTLSizeMake(args.k / 4, m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc setComputePipelineState:product];
            if (add) [enc setBuffer:parts offset:0 atIndex:5];
            if (args.few)
                [enc dispatchThreadgroups:MTLSizeMake(up(args.n, 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(up(args.n, 32), up(args.m, 32 * args.together), args.pieces)
                    threadsPerThreadgroup:MTLSizeMake(32 * args.together, 1, 1)];
            if (add) {
                [enc setComputePipelineState:add];
                [enc setBuffer:y offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(m * n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, "y", int64_t(args.m) * args.n), y.contents, size_t(args.m) * args.n * 4);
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
