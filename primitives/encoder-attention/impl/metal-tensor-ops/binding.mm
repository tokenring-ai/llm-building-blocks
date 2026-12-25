#include "metal.h"
#include "encoder_attention_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    uint32_t n, heads, dim, threads = 0;
    EaRotation rotation = {};
    EaAttend args = {};
    id<MTLBuffer> x, pos, freq, q, k, v, begin, end, y, part, head;
    id<MTLComputePipelineState> main, merge;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }
    id<MTLBuffer> in(const lbb_case& c, const char* name, size_t count) const { return device.load(lbb::input(c, name, int64_t(count)), count * 4); }
    id<MTLBuffer> integers(const lbb_case& c, const char* name, size_t count) const {
        return device.load(lbb::input<int32_t>(c, name, int64_t(count)), count * 4);
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB) {
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        n = p("n"), heads = p("heads"), dim = p("dim");
        const size_t values = size_t(n) * heads * dim;
        MTLFunctionConstantValues* k_ = [MTLFunctionConstantValues new];
        if (!std::strcmp(c.op, "rotate")) {
            const uint32_t pairs = dim / 2;
            const bool adjacent = p("adjacent") != 0;
            const uint32_t half = adjacent ? pairs : pairs / p("sections");  // sections make no difference to neighbours
            rotation.split = p("split");
            threads = half % 4 ? pairs : pairs / 4;
            x = in(c, "x", values);
            pos = integers(c, "pos", 2 * size_t(n));
            freq = in(c, "freq", pairs);
            [k_ setConstantValue:&heads type:MTLDataTypeUInt atIndex:0];
            [k_ setConstantValue:&pairs type:MTLDataTypeUInt atIndex:1];
            [k_ setConstantValue:&half type:MTLDataTypeUInt atIndex:2];
            [k_ setConstantValue:&adjacent type:MTLDataTypeBool atIndex:3];
            main = device.pipeline("ea_rotate", k_);
            return;
        }
        if (std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (dim < 1 || dim > 256) throw lbb::Unsupported("heads of at most 256 channels");
        args.n = int(n), args.heads = int(heads), args.dim = int(dim), args.scale = float(lbb::param(c, "scale"));
        args.ranges = p("ranges") != 0;
        q = in(c, "q", values), k = in(c, "k", values), v = in(c, "v", values);
        y = device.alloc(values * 4);
        ea_plan(args, int(n));
        if (args.ranges) {
            begin = integers(c, "begin", n), end = integers(c, "end", n);
            const auto *b = static_cast<const int32_t*>(begin.contents), *e = static_cast<const int32_t*>(end.contents);
            int most = 0;
            for (int r0 = 0; r0 < args.n; r0 += EA_TILE) {
                int from = args.n, to = 0;
                for (int r = r0; r < std::min(args.n, r0 + EA_TILE); ++r)
                    if (b[r] < e[r]) from = std::min(from, b[r]), to = std::max(to, e[r]);
                most = std::max(most, to - from);
            }
            ea_plan(args, most);
        }
        if (args.pieces > 1) {
            part = device.alloc(args.pieces * values * 4);
            head = device.alloc(args.pieces * size_t(n) * heads * sizeof(EaHead));
        }
        const int channels = int(dim);
        [k_ setConstantValue:&channels type:MTLDataTypeInt atIndex:4];
        main = device.pipeline(("ea_tile_" + std::to_string((dim + 31) / 32)).c_str(), k_);
        merge = device.pipeline("ea_merge");
    }
    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            const auto bind = [&](std::initializer_list<id<MTLBuffer>> buffers) {
                NSUInteger at = 1;
                for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:at++];
            };
            [enc setComputePipelineState:main];
            if (x) {
                [enc setBytes:&rotation length:sizeof rotation atIndex:0];
                bind({x, pos, freq});
                [enc dispatchThreads:MTLSizeMake(threads, n, 1) threadsPerThreadgroup:MTLSizeMake(threads, std::max(1u, 64 / threads), 1)];
                return;
            }
            [enc setBytes:&args length:sizeof args atIndex:0];
            bind({q, k, v, begin, end, y, part, head});
            [enc dispatchThreadgroups:MTLSizeMake(args.pieces, ea_divide_up(args.n, EA_TILE), heads) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (args.pieces > 1) {
                [enc setComputePipelineState:merge];
                [enc dispatchThreads:MTLSizeMake(dim, heads, n) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) {
        const size_t values = size_t(n) * heads * dim;
        std::memcpy(lbb::output(c, x ? "x" : "y", int64_t(values)), (x ? x : y).contents, values * 4);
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
