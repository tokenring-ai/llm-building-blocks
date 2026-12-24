#include "metal.h"
#include "moe_experts_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    bool routing, few = false;
    MoeRoute r = {};
    MoeArgs a = {};
    std::vector<id<MTLBuffer>> bound;  // from binding 1 on
    id<MTLComputePipelineState> route, pick_gate_up, pick_down, group, tiles, pack, gate_up, down, combine;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB), routing(!std::strcmp(c.op, "route")) {
        if (!routing && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const int m = p("m"), n = p("n"), k = p("k");
        if (n > MOE_POOL) throw lbb::Unsupported("n is at most " + std::to_string(MOE_POOL));
        const int64_t pairs = int64_t(m) * k;
        if (routing) {
            r = {m, n, k, p("score"), p("norm"), float(lbb::param(c, "eps")), float(lbb::param(c, "scale"))};
            if (r.score != 0 && r.score != 1) throw lbb::Unsupported("score is 0 (softmax) or 1 (sigmoid)");
            bound = {device.load(lbb::input(c, "logits", int64_t(m) * n), size_t(m) * n * 4), device.load(lbb::input(c, "bias", n), size_t(n) * 4),
                     device.alloc(pairs * 4), device.alloc(pairs * 4)};
            route = device.pipeline("moe_route");
            return;
        }
        a = {m, n, k, p("h"), p("ffn")};
        const int type = p("type"), columns = type == 8 ? 32 : 256;
        if (type != 8 && type != 12) throw lbb::Unsupported("type 8 (Q8_0) or 12 (Q4_K)");
        if (a.h < 1 || a.ffn < 1 || a.h % columns || a.ffn % columns) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        const auto matrices = [&](const char* name, int rows, int cols) {
            const size_t bytes = size_t(n) * rows * (cols / columns) * (type == 8 ? 34 : 144);
            return device.load(lbb::input<uint8_t>(c, name, int64_t(bytes)), bytes);
        };
        few = moe_few(a);
        const auto scratch = [&](int64_t values) { return device.alloc(few ? 4 : size_t(values) * 4); };
        bound = {matrices("gate", a.ffn, a.h), matrices("up", a.ffn, a.h), matrices("down", a.h, a.ffn),
                 device.load(lbb::input<int32_t>(c, "idx", pairs), pairs * 4), device.load(lbb::input(c, "weight", pairs), pairs * 4),
                 device.load(lbb::input(c, "x", int64_t(m) * a.h), size_t(m) * a.h * 4), device.alloc(size_t(m) * a.h * 4),
                 device.alloc(pairs * a.ffn * 4), scratch(pairs * (a.ffn / 32)), scratch(pairs * a.h), scratch(pairs * (a.h / 32)),
                 scratch(pairs * a.h), scratch(pairs), scratch(pairs), scratch(2 * n), scratch(4 * (pairs / 32 + n)), device.alloc(sizeof(MoeGrids))};
        const std::string f = "_" + std::to_string(type);
        if (few) {
            pick_gate_up = device.pipeline(("moe_pick_gate_up" + f).c_str());
            pick_down = device.pipeline(("moe_pick_down" + f).c_str());
        } else {
            group = device.pipeline("moe_group");
            tiles = device.pipeline("moe_tiles");
            pack = device.pipeline("moe_pack");
            gate_up = device.pipeline(("moe_tile_gate_up" + f).c_str());
            down = device.pipeline(("moe_tile_down" + f).c_str());
            combine = device.pipeline("moe_combine");
        }
    }

    void run(int reps) {
        const MTLSize one = MTLSizeMake(32, 1, 1), four = MTLSizeMake(128, 1, 1);
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            if (routing) [enc setBytes:&r length:sizeof r atIndex:0];
            else [enc setBytes:&a length:sizeof a atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : bound) [enc setBuffer:b offset:0 atIndex:at++];
            const auto dispatch = [&](id<MTLComputePipelineState> kernel, size_t w, size_t h, MTLSize group) {
                [enc setComputePipelineState:kernel];
                [enc dispatchThreadgroups:MTLSizeMake(w, h, 1) threadsPerThreadgroup:group];
            };
            const auto dispatch_tiles = [&](id<MTLComputePipelineState> kernel, size_t offset) {
                [enc setComputePipelineState:kernel];
                [enc dispatchThreadgroupsWithIndirectBuffer:bound.back() indirectBufferOffset:offset threadsPerThreadgroup:one];
            };
            const size_t pairs = size_t(a.m) * a.k;
            if (routing) {
                dispatch(route, r.m, 1, one);
            } else if (few) {
                dispatch(pick_gate_up, (a.ffn + MOE_ROWS_GATE_UP - 1) / MOE_ROWS_GATE_UP, pairs, one);
                dispatch(pick_down, (a.h + MOE_ROWS_DOWN - 1) / MOE_ROWS_DOWN, a.m, one);
            } else {
                dispatch(group, a.n, 1, one);
                dispatch(tiles, 1, 1, one);
                dispatch(pack, (a.h + 255) / 256, pairs, one);
                dispatch_tiles(gate_up, offsetof(MoeGrids, gate_up));
                dispatch_tiles(down, offsetof(MoeGrids, down));
                [enc setComputePipelineState:combine];
                [enc dispatchThreads:MTLSizeMake(a.h, a.m, 1) threadsPerThreadgroup:four];
            }
        });
    }
    void read(const lbb_case& c) {
        if (routing) {
            const size_t pairs = size_t(r.m) * r.k;
            std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(pairs)), bound[2].contents, pairs * 4);
            std::memcpy(lbb::output(c, "weight", int64_t(pairs)), bound[3].contents, pairs * 4);
        } else {
            std::memcpy(lbb::output(c, "y", int64_t(a.m) * a.h), bound[6].contents, size_t(a.m) * a.h * 4);
        }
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
