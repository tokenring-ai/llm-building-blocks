#include "metal.h"
#include "transformer_xl_attention_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    TxArgs args = {};
    size_t values;
    id<MTLBuffer> q, k, v, pos, u, v_bias, y, biased, part, head;
    id<MTLComputePipelineState> queries, tile, merge;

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
        if (std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * 4); };
        args.n = p("n"), args.valid = p("valid"), args.heads = p("heads"), args.dim = p("dim"), args.scale = float(lbb::param(c, "scale"));
        if (args.dim < 1 || args.dim > 256) throw lbb::Unsupported("heads of at most 256 channels");
        tx_plan(args);
        const size_t width = size_t(args.heads) * args.dim;
        values = args.n * width;
        q = in("q", values), k = in("k", values), v = in("v", values), pos = in("pos", (2 * size_t(args.n) - 1) * width);
        u = in("u", width), v_bias = in("v_bias", width);
        y = device.alloc(values * 4);
        biased = device.alloc(2 * values * 4);
        if (args.pieces > 1) {
            part = device.alloc(args.pieces * values * 4);
            head = device.alloc(args.pieces * size_t(args.n) * args.heads * sizeof(TxHead));
        }
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&args.dim type:MTLDataTypeInt atIndex:0];
        queries = device.pipeline("tx_queries");
        tile = device.pipeline(("tx_tile_" + std::to_string((args.dim + 31) / 32)).c_str(), constants);
        merge = device.pipeline("tx_merge");
    }
    void run(int reps) {
        const NSUInteger n = args.n, heads = args.heads, dim = args.dim;
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {q, k, v, pos, u, v_bias, y, biased, part, head}) [enc setBuffer:b offset:0 atIndex:at++];
            [enc setComputePipelineState:queries];
            [enc dispatchThreads:MTLSizeMake(heads * dim, n, 1) threadsPerThreadgroup:MTLSizeMake(MIN(heads * dim, 256u), 1, 1)];
            [enc setComputePipelineState:tile];
            [enc dispatchThreadgroups:MTLSizeMake(args.pieces, tx_divide_up(args.n, TX_TILE), heads) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (args.pieces > 1) {
                [enc setComputePipelineState:merge];
                [enc dispatchThreads:MTLSizeMake(dim, heads, n) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) { std::memcpy(lbb::output(c, "y", int64_t(values)), y.contents, values * 4); }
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
