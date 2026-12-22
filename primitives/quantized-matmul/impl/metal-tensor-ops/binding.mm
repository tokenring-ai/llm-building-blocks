#include "metal.h"
#include "quantized_matmul_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    bool q8, few;
    uint32_t type, tokens = 32;
    QmmArgs args;
    id<MTLBuffer> W, x, y, codes, scales, sums, parts;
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
        if (type != 8 && type != 12) throw lbb::Unsupported("type 8 (Q8_0) or 12 (Q4_K)");
        if (args.k < 1 || args.k % columns()) throw lbb::Unsupported("k is not a whole number of blocks");
        const size_t values = size_t(args.m) * args.k, bytes = size_t(args.n) * (args.k / columns()) * (type == 8 ? 34 : 144);
        W = device.load(lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        x = device.load(lbb::input(c, "x", int64_t(values)), values * 4);
        y = device.alloc(size_t(args.m) * args.n * 4);
        few = args.m <= QMM_FEW;
        codes = device.alloc(q8 ? values * (few ? 4 : 1) : 4);
        scales = device.alloc(values / 32 * 4);
        sums = device.alloc(values / 32 * 4);
        const std::string f = "_" + std::to_string(type);
        if (few) {
            if (q8) prepare = device.pipeline(("qmm_round" + f).c_str());
            product = device.pipeline(("qmm_rows" + f).c_str());
        } else {
            tokens = args.m <= 16 ? 16 : 32;
            if (q8) prepare = device.pipeline(("qmm_digits" + f).c_str());
            else if (type == 12) prepare = device.pipeline("qmm_sums");
            product = device.pipeline(("qmm_tile_" + std::string(c.op) + f + "_" + std::to_string(tokens)).c_str());
            args.splits = qmm_splits(args.m, args.n, args.k, tokens);
            if (args.splits > 1) {
                parts = device.alloc(size_t(args.splits) * args.m * args.n * 4);
                add = device.pipeline("qmm_add");
            }
        }
    }
    uint32_t columns() const { return type == 8 ? 32 : 256; }

    void run(int reps) {
        const MTLSize group = MTLSizeMake(128, 1, 1);
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {W, x, y, codes, scales, sums}) [enc setBuffer:b offset:0 atIndex:at++];
            if (prepare) {
                [enc setComputePipelineState:prepare];
                [enc dispatchThreads:MTLSizeMake(32 * (args.k / columns()), args.m, 1) threadsPerThreadgroup:group];
                if (few) [enc setBuffer:codes offset:0 atIndex:2];
            }
            [enc setComputePipelineState:product];
            if (add) [enc setBuffer:parts offset:0 atIndex:3];
            const uint32_t rows = few ? QMM_ROWS : 32, high = few ? args.m : (args.m + tokens - 1) / tokens;
            [enc dispatchThreadgroups:MTLSizeMake((args.n + rows - 1) / rows, high, args.splits)
                threadsPerThreadgroup:few ? group : MTLSizeMake(32, 1, 1)];
            if (add) {
                [enc setComputePipelineState:add];
                [enc setBuffer:y offset:0 atIndex:3];
                [enc setBuffer:parts offset:0 atIndex:7];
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
