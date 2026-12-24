#include "metal.h"
#include "float_quant_matmul_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    bool quant, few;
    uint32_t format, tokens = 32;
    FqmArgs args;
    id<MTLBuffer> W, scale, x, y, codes, scales, parts;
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

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB), quant(!std::strcmp(c.op, "mul_quant")) {
        if (!quant && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto param = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        args = {param("m"), param("n"), param("k"), 1, 1.0f, 1.0f};
        format = param("format");
        if (format > 3) throw lbb::Unsupported("format is 0 to 3");
        if (args.k < 1 || (format == 0 && args.k % 16)) throw lbb::Unsupported("k of NVFP4 is a multiple of 16");
        const size_t n = args.n, k = args.k, values = size_t(args.m) * k, bytes = n * (format == 0 ? k / 2 : k);
        const size_t pieces = (k + 127) / 128;
        W = device.load(lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        if (format == 0) {
            scale = device.load(lbb::input<uint8_t>(c, "scale", int64_t(n * (k / 16))), n * (k / 16));
            args.global_scale = *lbb::input(c, "global_scale", 1);
        } else {
            const size_t count = format == 1 ? 1 : format == 2 ? n : (n + 127) / 128 * pieces;
            scale = device.load(lbb::input(c, "scale", int64_t(count)), count * 4);
        }
        if (quant && format < 2) args.x_scale = *lbb::input(c, "x_scale", 1);
        x = device.load(lbb::input(c, "x", int64_t(values)), values * 4);
        y = device.alloc(size_t(args.m) * n * 4);
        codes = device.alloc(quant ? values * 4 : 4);
        scales = device.alloc(quant ? args.m * pieces * 4 : 4);
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        const int type = int(format);
        const bool sixteens = k % 16 == 0;
        [constants setConstantValue:&type type:MTLDataTypeInt atIndex:0];
        [constants setConstantValue:&sixteens type:MTLDataTypeBool atIndex:1];
        few = args.m <= FQM_FEW;
        if (quant && format == 2) peak = device.pipeline("fqm_peak");
        if (quant) prepare = device.pipeline(few ? "fqm_round" : "fqm_codes", constants);
        if (few) {
            product = device.pipeline("fqm_rows", constants);
        } else {
            tokens = args.m <= 16 ? 16 : 32;
            product = device.pipeline(("fqm_tile_" + std::string(c.op) + "_" + std::to_string(tokens)).c_str(), constants);
            args.splits = fqm_splits(args.m, args.n, args.k, tokens);
            if (args.splits > 1) {
                parts = device.alloc(size_t(args.splits) * args.m * n * 4);
                add = device.pipeline("fqm_add");
            }
        }
    }

    void run(int reps) {
        const MTLSize one = MTLSizeMake(32, 1, 1);
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {W, scale, x, y, codes, scales}) [enc setBuffer:b offset:0 atIndex:at++];
            if (peak) {
                [enc setComputePipelineState:peak];
                [enc dispatchThreadgroups:MTLSizeMake(args.m, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            if (prepare) {
                [enc setComputePipelineState:prepare];
                [enc dispatchThreadgroups:MTLSizeMake((args.k + 127) / 128, args.m, 1) threadsPerThreadgroup:one];
                if (few) [enc setBuffer:codes offset:0 atIndex:3];
            }
            [enc setComputePipelineState:product];
            if (add) [enc setBuffer:parts offset:0 atIndex:4];
            const uint32_t rows = few ? FQM_ROWS : 32, high = few ? args.m : (args.m + tokens - 1) / tokens;
            [enc dispatchThreadgroups:MTLSizeMake((args.n + rows - 1) / rows, high, args.splits) threadsPerThreadgroup:one];
            if (add) {
                [enc setComputePipelineState:add];
                [enc setBuffer:y offset:0 atIndex:4];
                [enc setBuffer:parts offset:0 atIndex:7];
                [enc dispatchThreads:MTLSizeMake(size_t(args.m) * args.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
