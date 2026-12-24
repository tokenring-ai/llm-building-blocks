#include "metal.h"
#include "kv_attention_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    KvaArgs args = {};
    id<MTLBuffer> q, k, k_scales, v, v_scales, y, part, head;
    id<MTLComputePipelineState> walk, merge;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }
    void load(const lbb_case& c, const std::string& name, int type, int64_t count, id<MTLBuffer> __strong& data, id<MTLBuffer> __strong& scales) {
        if (type == KVA_Q8_0) {
            data = device.load(lbb::input<uint8_t>(c, (name + "_codes").c_str(), count), size_t(count));
            scales = device.load(lbb::input<uint16_t>(c, (name + "_scales").c_str(), count / 32), size_t(count / 32) * 2);
        } else {
            scales = device.alloc(4);
            if (type == KVA_F32) data = device.load(lbb::input(c, name.c_str(), count), size_t(count) * 4);
            else data = device.load(lbb::input<uint16_t>(c, name.c_str(), count), size_t(count) * 2);
        }
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB) {
        if (std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args.m = p("m"), args.n = p("n"), args.heads = p("heads"), args.kv_heads = p("kv_heads"), args.dim = p("dim");
        args.window = p("window"), args.scale = float(lbb::param(c, "scale"));
        if (args.dim < 32 || args.dim > 256 || args.dim % 32) throw lbb::Unsupported("heads of 32, 64, ... 256 channels");
        MTLFunctionConstantValues* types = [MTLFunctionConstantValues new];
        int index_of = 0;
        for (const char* name : {"k_type", "v_type"}) {
            const int t = p(name);
            if (t != KVA_F32 && t != KVA_F16 && t != KVA_BF16 && t != KVA_Q8_0)
                throw lbb::Unsupported("a cache of float32, float16, bfloat16 or Q8_0");
            [types setConstantValue:&t type:MTLDataTypeInt atIndex:index_of++];
        }
        kva_plan(args);
        const size_t values = size_t(args.m) * args.heads * args.dim;
        const int64_t count = int64_t(p("cap")) * args.kv_heads * args.dim;
        q = device.load(lbb::input(c, "q", int64_t(values)), values * 4);
        load(c, "k", p("k_type"), count, k, k_scales);
        load(c, "v", p("v_type"), count, v, v_scales);
        y = device.alloc(values * 4);
        part = device.alloc(args.pieces > 1 ? args.pieces * values * 4 : 4);
        head = device.alloc(args.pieces > 1 ? args.pieces * size_t(args.m) * args.heads * sizeof(KvaHead) : 4);
        const std::string name = std::string(args.tile ? "kva_tile_" : "kva_scan_") + std::to_string(args.dim / 32) + "_";
        walk = device.pipeline((name + std::to_string(args.tile ? args.tile : args.rows)).c_str(), types);
        merge = device.pipeline("kva_merge");
    }
    void run(int reps) {
        const int group = args.heads / args.kv_heads;
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {q, k, k_scales, v, v_scales, y, part, head}) [enc setBuffer:b offset:0 atIndex:at++];
            [enc setComputePipelineState:walk];
            if (args.tile)
                [enc dispatchThreadgroups:MTLSizeMake(args.pieces, kva_divide_up(args.m, args.tile), args.heads)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(args.pieces, kva_divide_up(args.m * group, args.rows), args.kv_heads)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (args.pieces > 1) {
                [enc setComputePipelineState:merge];
                [enc dispatchThreads:MTLSizeMake(args.dim, args.heads, args.m) threadsPerThreadgroup:MTLSizeMake(args.dim, 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) {
        const size_t values = size_t(args.m) * args.heads * args.dim;
        std::memcpy(lbb::output(c, "y", int64_t(values)), y.contents, values * 4);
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
