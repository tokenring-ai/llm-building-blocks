#include "metal.h"
#include "dense_matmul_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    int type, rounded = 0;
    DmArgs args;
    id<MTLBuffer> W, x, y, codes, parts, scales;
    id<MTLComputePipelineState> prepare, product, last, add;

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
        const std::string op = c.op;
        if (op == "mul_bf16") rounded = 1;
        else if (op == "mul_bf16x2") rounded = 2;
        else if (op != "mul") throw lbb::Unsupported("no operation " + op);
        type = int(lbb::param(c, "type"));
        if (type != 30 && (rounded || (type != 0 && type != 1)))
            throw lbb::Unsupported("type 30 (bfloat16), and for mul 0 (float32) or 1 (float16)");
        args = {int(lbb::param(c, "m")), int(lbb::param(c, "n")), int(lbb::param(c, "k"))};
        if (args.m < 1 || args.n < 1 || args.k < 1) throw lbb::Unsupported("nothing to multiply");
        dm_plan(args, type, rounded);
        const size_t m = args.m, n = args.n, k = args.k, bytes = n * k * (type == 0 ? 4 : 2);
        W = device.load(lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        x = device.load(lbb::input(c, "x", int64_t(m * k)), m * k * 4);
        y = device.alloc(m * n * 4);
        codes = device.alloc(args.digits * m * k * 2);
        parts = device.alloc(args.pieces > 1 ? args.pieces * m * n * 4 : 4);
        scales = device.alloc(args.way == DM_HALVES ? m * dm_scales(args.k) * 4 : 4);
        const std::string kind = type == 0 ? "f32" : type == 1 ? "f16" : "bf16";
        if (args.way == DM_ROWS) {
            MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&rounded type:MTLDataTypeInt atIndex:0];
            const auto rows = [&](int tokens) { return device.pipeline(("dm_rows_" + kind + "_" + std::to_string(tokens)).c_str(), constants); };
            if (args.m >= 8) product = rows(8);
            if (args.m % 8) last = rows(args.m % 8);
            if (!product) product = last;
        } else {
            const std::string name = args.way == DM_HALVES ? "dm_halves_" + kind + "_" + std::to_string(args.tokens)
                                     : args.digits ? "dm_rounded_" + std::to_string(args.digits) : "dm_tile_" + kind;
            product = device.pipeline(name.c_str());
            if (args.digits) prepare = device.pipeline(args.way == DM_HALVES ? "dm_split_halves" : "dm_split");
            if (args.pieces > 1) add = device.pipeline("dm_add");
        }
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
            for (id<MTLBuffer> b : {W, x, add ? parts : y, codes, parts}) [enc setBuffer:b offset:0 atIndex:at++];
            if (args.way == DM_HALVES) [enc setBuffer:scales offset:0 atIndex:6];
            if (prepare) {
                [enc setComputePipelineState:prepare];
                if (args.way == DM_HALVES) [enc dispatchThreadgroups:MTLSizeMake(up(args.k, 4 * DM_SUM), m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                else [enc dispatchThreads:MTLSizeMake(args.k, m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (args.way == DM_ROWS) {
                for (size_t t = 0; t < m; t += 8) {
                    [enc setComputePipelineState:m - t >= 8 ? product : last];
                    [enc setBuffer:x offset:t * args.k * 4 atIndex:2];
                    [enc setBuffer:y offset:t * n * 4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(up(args.n, type == DM_F32 ? 4 : 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                [enc setComputePipelineState:product];
                [enc dispatchThreadgroups:MTLSizeMake(up(args.n, 32), up(args.m, args.tokens), args.pieces)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            if (add) {
                [enc setComputePipelineState:add];
                [enc setBuffer:y offset:0 atIndex:3];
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
