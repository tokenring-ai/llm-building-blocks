#include "metal.h"
#include "gyro_matmul_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    bool decode, f16, few = false;
    uint32_t type, tokens = 1, lanes = 0;
    GyroArgs args;
    id<MTLBuffer> W, x, y, halves, scale, parts;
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

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB) {
        const std::string op = c.op;
        if (op != "decode" && op != "mul" && op != "mul_f16") throw lbb::Unsupported("no operation " + op);
        const auto param = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        decode = op == "decode", f16 = op == "mul_f16";
        args = {decode ? 1 : param("m"), param("n"), param("k"), 1};
        type = param("type");
        if (!gyro_block_bytes(type)) throw lbb::Unsupported("types 144 to 149 only");
        if (args.k < 1 || args.k % 128 || args.k > 1 << 20) throw lbb::Unsupported("k is a multiple of 128 up to 1,048,576");
        const size_t bytes = size_t(args.n) * (args.k / 128) * gyro_block_bytes(type), values = size_t(args.m) * args.k;
        W = device.load(lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        const std::string f = "_" + std::to_string(type);
        if (decode) {
            y = device.alloc(size_t(args.n) * args.k * 4);
            product = device.pipeline(("gyro_decode" + f).c_str());
            return;
        }
        x = device.load(lbb::input(c, "x", int64_t(values)), values * 4);
        y = device.alloc(size_t(args.m) * args.n * 4);
        const GyroPlan plan = gyro_plan(args.m, args.n, args.k);
        few = plan.tokens <= 4, tokens = plan.tokens, lanes = plan.lanes, args.splits = plan.splits;
        if (few) {
            product = device.pipeline(("gyro_rows_" + op + f + "_" + std::to_string(tokens) + "_" + std::to_string(lanes)).c_str());
            return;
        }
        halves = device.alloc(values * (f16 ? 2 : 4));
        scale = device.alloc(f16 ? 4 : values / 128 * 4);
        prepare = device.pipeline(f16 ? "gyro_half" : "gyro_two_halves");
        product = device.pipeline((tokens == 128 ? "gyro_shared_" + op + f : "gyro_direct_" + op + f + "_" + std::to_string(tokens / 16)).c_str());
        if (args.splits > 1) {
            parts = device.alloc(size_t(args.splits) * args.m * args.n * 4);
            add = device.pipeline("gyro_add");
        }
    }

    void run(int reps) {
        const MTLSize group = MTLSizeMake(128, 1, 1);
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:3];
            if (decode) {
                [enc setComputePipelineState:product];
                [enc dispatchThreads:MTLSizeMake(size_t(args.n) * (args.k / 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            [enc setBuffer:x offset:0 atIndex:2];
            if (few) {
                [enc setComputePipelineState:product];
                const uint32_t rows = 256 / lanes;
                [enc dispatchThreadgroups:MTLSizeMake((args.n + rows - 1) / rows, (args.m + tokens - 1) / tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            [enc setBuffer:halves offset:0 atIndex:4];
            [enc setBuffer:scale offset:0 atIndex:5];
            [enc setComputePipelineState:prepare];
            [enc dispatchThreads:MTLSizeMake(args.k / 4, args.m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:product];
            if (add) [enc setBuffer:parts offset:0 atIndex:3];
            const uint32_t rows = tokens == 128 ? 32 : 128;
            [enc dispatchThreadgroups:MTLSizeMake((args.n + rows - 1) / rows, (args.m + tokens - 1) / tokens, args.splits)
                threadsPerThreadgroup:group];
            if (add) {
                [enc setComputePipelineState:add];
                [enc setBuffer:y offset:0 atIndex:3];
                [enc setBuffer:parts offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(size_t(args.m) * args.n, 1, 1) threadsPerThreadgroup:group];
            }
        });
    }
    void read(const lbb_case& c) {
        const size_t count = size_t(decode ? args.k : args.m) * args.n;
        std::memcpy(lbb::output(c, decode ? "w" : "y", int64_t(count)), y.contents, count * 4);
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
