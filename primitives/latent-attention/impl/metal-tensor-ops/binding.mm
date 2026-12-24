#include "metal.h"
#include "latent_attention_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    MlaArgs args = {};
    bool indexed;
    id<MTLBuffer> ql, qr, c, kr, idx, y, weights, shares, parts, c_rows, kr_rows;
    id<MTLComputePipelineState> gather, weigh, share, sum, add;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }
    id<MTLBuffer> cached(const lbb_case& a, const char* name, int64_t count, int type) const {
        if (type == 0) return device.load(lbb::input(a, name, count), size_t(count) * 4);
        return device.load(lbb::input<uint16_t>(a, name, count), size_t(count) * 2);
    }

    State(const lbb_case& a, int index) : device(checked(index), LBB_METALLIB) {
        const auto p = [&](const char* name) { return int(lbb::param(a, name)); };
        const std::string op = a.op;
        if (op != "dense" && op != "indexed") throw lbb::Unsupported("no operation " + op);
        indexed = op == "indexed";
        const int type = p("cache");
        if (type < 0 || type > 2) throw lbb::Unsupported("cache is 0 (float32), 1 (float16) or 2 (bfloat16)");
        const int value = type == 0 ? 4 : 2;  // bytes
        args.m = p("m"), args.n = p("n"), args.heads = p("heads"), args.latent = p("latent"), args.rope = p("rope");
        args.rows = indexed ? p("k") : args.n;
        args.scale = float(lbb::param(a, "scale"));
        mla_plan(args, indexed, value);
        const int64_t queries = int64_t(args.m) * args.heads;
        ql = device.load(lbb::input(a, "ql", queries * args.latent), size_t(queries) * args.latent * 4);
        qr = device.load(lbb::input(a, "qr", queries * args.rope), size_t(queries) * args.rope * 4);
        c = cached(a, "c", int64_t(args.n) * args.latent, type);
        kr = cached(a, "kr", int64_t(args.n) * args.rope, type);
        idx = indexed ? device.load(lbb::input<int32_t>(a, "idx", int64_t(args.m) * args.rows), size_t(args.m) * args.rows * 4) : device.alloc(4);
        y = device.alloc(size_t(queries) * args.latent * 4);
        weights = device.alloc(mla_weight_floats(args) * 4);
        shares = device.alloc(mla_share_bytes(args));
        parts = device.alloc(mla_part_floats(args) * 4);
        c_rows = device.alloc(indexed ? mla_row_values(args) * args.latent * value : 4);
        kr_rows = device.alloc(indexed ? mla_row_values(args) * args.rope * value : 4);
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&type type:MTLDataTypeInt atIndex:0];
        [constants setConstantValue:&indexed type:MTLDataTypeBool atIndex:1];
        if (indexed) gather = device.pipeline("mla_gather", constants);
        weigh = device.pipeline("mla_weigh", constants);
        share = device.pipeline("mla_share");
        sum = device.pipeline("mla_sum", constants);
        add = device.pipeline("mla_add");
    }
    void run(int reps) {
        const MTLSize one = MTLSizeMake(32, 1, 1);
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {ql, qr, c, kr, idx, y, weights, shares, parts, c_rows, kr_rows}) [enc setBuffer:b offset:0 atIndex:at++];
            for (args.token = 0; args.token < args.m; args.token += args.batch) {
                [enc setBytes:&args length:sizeof args atIndex:0];
                const int queries = mla_queries(args), tiles = mla_tiles(args, indexed);
                if (indexed) {
                    [enc setBuffer:c offset:0 atIndex:3];
                    [enc setBuffer:kr offset:0 atIndex:4];
                    [enc setComputePipelineState:gather];
                    [enc dispatchThreadgroups:MTLSizeMake(size_t(queries / args.heads) * args.rows, 1, 1) threadsPerThreadgroup:one];
                    [enc setBuffer:c_rows offset:0 atIndex:3];
                    [enc setBuffer:kr_rows offset:0 atIndex:4];
                }
                [enc setComputePipelineState:weigh];
                [enc dispatchThreadgroups:MTLSizeMake(mla_chunks(args), tiles, 1) threadsPerThreadgroup:one];
                [enc setComputePipelineState:share];
                [enc dispatchThreadgroups:MTLSizeMake(queries, 1, 1) threadsPerThreadgroup:one];
                [enc setComputePipelineState:sum];
                [enc dispatchThreadgroups:MTLSizeMake(mla_divide_up(args.latent, 32), tiles, args.splits) threadsPerThreadgroup:one];
                if (args.splits > 1) {
                    [enc setComputePipelineState:add];
                    [enc dispatchThreads:MTLSizeMake(size_t(queries) * args.latent, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        });
    }
    void read(const lbb_case& a) {
        const size_t values = size_t(args.m) * args.heads * args.latent;
        std::memcpy(lbb::output(a, "y", int64_t(values)), y.contents, values * 4);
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
