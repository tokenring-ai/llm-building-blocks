#include "metal.h"
#include "gguf_strips_metal.h"

#include <vector>

namespace {

struct State {
    lbb::mtl::Device device;
    GsArgs args;
    id<MTLBuffer> strips, x, y, split, tokens, parts;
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
        const bool rounded = !std::strcmp(c.op, "mul_f16");
        if (!rounded && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        const int type = param("type"), m = param("m"), n = param("n"), k = param("k");
        if (m < 1 || !gguf_strips::supported(type, n, k)) throw lbb::Unsupported("types 2, 3, 6 to 8, 10 to 14, 20, 23; whole blocks");
        const gguf_strips::Format f = gguf_strips::format_of(type);
        strips = device.alloc(gguf_strips::packed_bytes(type, n, k));  // aligned to a page
        gguf_strips::pack_gguf(type, lbb::input<uint8_t>(c, "W", int64_t(n) * (k / f.block_columns) * f.block_bytes), n, k,
                               static_cast<uint8_t*>(strips.contents));
        args = gs_plan(type, m, n, k, rounded);
        x = device.load(lbb::input(c, "x", int64_t(m) * k), size_t(m) * k * 4);
        y = device.alloc(size_t(m) * n * 4);
        tokens = device.alloc(size_t(m) * (sizeof(GsToken) + 4 * GS_MASKS(k)));
        parts = device.alloc(args.pieces > 1 ? size_t(args.pieces) * m * n * 4 : 4);

        const GsFormat g = gs_format(type, rounded);
        split = device.alloc(args.few ? 4 : size_t(args.digits) * m * k * 2 + (g.sums ? size_t(m) * (k / g.sums) * 4 : 0));
        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        const int ints[][2] = {{0, g.bits}, {1, g.code}, {3, g.scale}, {4, g.offset}, {6, g.step}, {7, g.sums}};
        for (const auto& i : ints) [v setConstantValue:&i[1] type:MTLDataTypeInt atIndex:i[0]];
        [v setConstantValue:&g.is_signed type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&g.two_parts type:MTLDataTypeBool atIndex:5];
        [v setConstantValue:&rounded type:MTLDataTypeBool atIndex:8];
        [v setConstantValue:&g.large_apart type:MTLDataTypeBool atIndex:9];
        if (args.few) {
            product = device.pipeline(("gs_few_" + std::to_string(m) + "_" + std::to_string(args.rows)).c_str(), v);
        } else {
            peak = device.pipeline("gs_peak", v);
            prepare = device.pipeline("gs_prepare", v);
            product = device.pipeline(("gs_tile_" + std::to_string(args.together) + "_" + std::to_string(args.tokens)).c_str(), v);
            if (args.pieces > 1) add = device.pipeline("gs_add", v);
        }
        if (product.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength)
            throw lbb::Unavailable("not enough threadgroup memory");
        if (product.threadExecutionWidth != 32) throw lbb::Unavailable("needs simdgroups of 32 threads");
    }

    void run(int reps) {
        const auto up = [](int a, int b) { return NSUInteger((a + b - 1) / b); };
        const auto size = [](size_t a, size_t b = 1, size_t c = 1) { return MTLSizeMake(a, b, c); };
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {strips, x, y, split, tokens, parts}) [enc setBuffer:b offset:0 atIndex:at++];
            if (args.few) {
                [enc setComputePipelineState:product];
                [enc dispatchThreadgroups:size(up(args.n, args.rows)) threadsPerThreadgroup:size(128)];
                return;
            }
            [enc setComputePipelineState:peak];
            [enc dispatchThreadgroups:size(args.m) threadsPerThreadgroup:size(1024)];
            [enc setComputePipelineState:prepare];
            [enc dispatchThreadgroups:size(up(args.k, 128), args.m) threadsPerThreadgroup:size(32)];
            [enc setComputePipelineState:product];
            if (add) [enc setBuffer:parts offset:0 atIndex:3];
            [enc dispatchThreadgroups:size(up(args.n, 32), up(args.m, args.tokens * args.together), args.pieces)
                threadsPerThreadgroup:size(32 * args.together)];
            if (add) {
                [enc setComputePipelineState:add];
                [enc setBuffer:y offset:0 atIndex:3];
                [enc dispatchThreads:size(size_t(args.m) * args.n) threadsPerThreadgroup:size(128)];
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
