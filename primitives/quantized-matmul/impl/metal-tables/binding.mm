#include "metal.h"
#include "iq_matmul_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    bool q8, few;
    uint32_t type, tokens = 32, share = 1;
    IqArgs args;
    id<MTLBuffer> W, x, y, codes, scales, parts;
    id<MTLComputePipelineState> prepare, product, add;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB), q8(!std::strcmp(c.op, "mul_q8")) {
        if (!q8 && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto param = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        args = {param("m"), param("n"), param("k"), 1};
        type = param("type");
        if (!iq_block_bytes(type)) throw lbb::Unsupported("types 16, 17, 18, 21, 22 and 23 (the IQ formats)");
        if (args.k < 1 || args.k % 256) throw lbb::Unsupported("k is not a whole number of blocks");
        const size_t values = size_t(args.m) * args.k, bytes = size_t(args.n) * (args.k / 256) * iq_block_bytes(type);
        W = device.load(lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        x = device.load(lbb::input(c, "x", int64_t(values)), values * 4);
        y = device.alloc(size_t(args.m) * args.n * 4);
        few = args.m <= IQ_FEW;
        codes = device.alloc(q8 ? values * 4 : 4);
        scales = device.alloc(q8 ? values / 256 * 4 : 4);
        const std::string f = "_" + std::to_string(type);
        if (few) {
            if (q8) prepare = device.pipeline("iq_round");
            product = device.pipeline(("iq_rows" + f).c_str());
        } else {
            tokens = args.m <= 16 ? 16 : 32;
            if (q8) prepare = device.pipeline("iq_codes");
            share = args.m >= IQ_SHARED ? 4 : 1;
            product = device.pipeline(("iq_tile_" + std::string(c.op) + f + "_" + std::to_string(tokens) + "_" + std::to_string(share)).c_str());
            args.splits = iq_splits(args.m, args.n, args.k, tokens);
            if (args.splits > 1) {
                parts = device.alloc(size_t(args.splits) * args.m * args.n * 4);
                add = device.pipeline("iq_add");
            }
        }
    }

    void run(int reps) {
        const MTLSize group = MTLSizeMake(128, 1, 1);
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {W, x, y, codes, scales}) [enc setBuffer:b offset:0 atIndex:at++];
            if (prepare) {
                [enc setComputePipelineState:prepare];
                [enc dispatchThreads:MTLSizeMake(args.k / 8, args.m, 1) threadsPerThreadgroup:group];
                if (few) [enc setBuffer:codes offset:0 atIndex:2];
            }
            [enc setComputePipelineState:product];
            if (add) [enc setBuffer:parts offset:0 atIndex:3];
            const uint32_t rows = few ? 4 * IQ_ROWS : 32, high = few ? args.m : (args.m + tokens * share - 1) / (tokens * share);
            [enc dispatchThreadgroups:MTLSizeMake((args.n + rows - 1) / rows, high, args.splits)
                threadsPerThreadgroup:few ? group : MTLSizeMake(32 * share, 1, 1)];
            if (add) {
                [enc setComputePipelineState:add];
                [enc setBuffer:y offset:0 atIndex:3];
                [enc setBuffer:parts offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(size_t(args.m) * args.n, 1, 1) threadsPerThreadgroup:group];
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
