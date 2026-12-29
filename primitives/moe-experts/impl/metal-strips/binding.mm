#include "metal.h"
#include "moe_experts_metal.h"

#include <string>
#include <vector>

namespace {

using namespace moe_strips;

bool has(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_params; ++i)
        if (!std::strcmp(c.params[i].name, name)) return true;
    return false;
}

struct State {
    lbb::mtl::Device device;
    Weights how{};
    MoeArgs a;
    MoeFormat in, out;  // of gate and up, of down
    bool f16;
    std::vector<id<MTLBuffer>> bound;  // from binding 1 on
    id<MTLComputePipelineState> peak, split_x, split_f, gate_up[2], down[2], group, tiles, combine;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB), f16(!std::strcmp(c.op, "experts_f16")) {
        if (!f16 && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const int m = p("m"), n = p("n"), k = p("k"), h = p("h"), ffn = p("ffn");
        how.type = p("type");
        if (is_integer(how.type)) {
            how.bits = p("bits"), how.group = p("group"), how.scale_type = Number(p("scale_type"));
            how.zeros = p("zeros") && how.type != MLX;
        }
        if (!supported({how, ffn, h}) || !supported({how, h, ffn})) throw lbb::Unsupported("no such type of weights, or not for these h and ffn");
        if (f16 && how.type <= NVFP4 && how.type != Q8_0 && (how.type < Q4_K || how.type > Q6_K)) throw lbb::Unsupported("experts_f16 does not have this type");
        if (n > MOE_POOL) throw lbb::Unsupported("n is at most " + std::to_string(MOE_POOL));
        float limit = 0;
        if (has(c, "act") && lbb::param(c, "act") != 0) {
            limit = float(lbb::param(c, "limit"));
            if (how.type <= NVFP4 || p("act") != 1 || !(limit > 0)) throw lbb::Unsupported("no such activation for this type");
        }
        a = moe_plan(how, m, n, k, h, ffn, limit);
        in = moe_format({how, ffn, h}, f16), out = moe_format({how, h, ffn}, f16);

        const size_t pairs = size_t(m) * k;
        const bool splits = f16 || !a.few;
        const auto scratch = [&](bool needed, size_t bytes) { return device.alloc(needed ? bytes : 4); };
        bound = {limit > 0 ? device.alloc(4) : strips(c, "gate"),
                 strips(c, "up"),
                 strips(c, "down"),
                 device.load(lbb::input<int32_t>(c, "idx", int64_t(pairs)), pairs * 4),
                 device.load(lbb::input(c, "weight", int64_t(pairs)), pairs * 4),
                 device.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h * 4),
                 device.alloc(size_t(m) * h * 4),
                 device.alloc(pairs * ffn * 4),
                 scratch(splits, moe_split_bytes(a.few ? m : pairs, h, in, f16)),
                 scratch(splits, moe_row_bytes(a.few ? m : pairs, h)),
                 scratch(splits, moe_split_bytes(pairs, ffn, out, f16)),
                 scratch(splits, moe_row_bytes(pairs, ffn)),
                 scratch(!a.few, pairs * h * 4),
                 scratch(!a.few, pairs * 4),
                 scratch(!a.few, pairs * 4),
                 scratch(!a.few, size_t(n) * 8),
                 scratch(!a.few, moe_tiles_most(a) * 16),
                 device.alloc(sizeof(MoeGrids)),
                 scratch(!a.few, size_t(m) * sizeof(MoeRow))};  // the last one: of x by token

        const auto pipeline = [&](const std::string& name, const MoeFormat& f, bool gather = false, bool apart = true) {
            MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
            const int ints[][2] = {{0, f.bits}, {1, f.code}, {3, f.scale}, {4, f.offset}, {5, f.large}, {6, f.step}, {7, f.sums}};
            for (const auto& i : ints) [v setConstantValue:&i[1] type:MTLDataTypeInt atIndex:i[0]];
            const bool flags[] = {f16, limit > 0, gather};
            [v setConstantValue:&f.is_signed type:MTLDataTypeBool atIndex:2];
            for (int i = 0; i < 3; ++i) [v setConstantValue:&flags[i] type:MTLDataTypeBool atIndex:8 + i];
            apart = apart && f.large_apart;
            [v setConstantValue:&apart type:MTLDataTypeBool atIndex:11];
            const id<MTLComputePipelineState> made = device.pipeline(name.c_str(), v);
            if (made.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength) throw lbb::Unavailable("not enough threadgroup memory");
            if (made.threadExecutionWidth != 32) throw lbb::Unavailable("needs simdgroups of 32 threads");
            return made;
        };
        const std::string kind = a.few ? "moe_pick_" : "moe_tile_", rows = a.few ? "_" + std::to_string(a.pick_rows) : "";
        for (int i = 0; i < (!a.few && in.large_apart ? 2 : 1); ++i) {
            gate_up[i] = pipeline(kind + "gate_up" + rows, in, false, i == 1);
            down[i] = pipeline(kind + "down" + rows, out, false, i == 1);
        }
        if (splits) peak = pipeline("moe_peak", in), split_x = pipeline("moe_split", in, !a.few), split_f = pipeline("moe_split", out);
        if (!a.few) group = pipeline("moe_group", in), tiles = pipeline("moe_tiles", in), combine = pipeline("moe_combine", in);
    }

    // From a checkpoint's tensors to strips
    id<MTLBuffer> strips(const lbb_case& c, const std::string& name) const {
        const Layout l = name == "down" ? Layout(how, a.h, a.ffn) : Layout(how, a.ffn, a.h);
        const Strips s(l);
        const int type = how.type;
        const int64_t weights = int64_t(a.n) * a.h * a.ffn, rows = int64_t(a.n) * l.rows, scales = rows * s.groups;
        const std::string scale = name + "_scale", zero = name + "_zero", bias = name + "_bias";
        const auto numbers = [&](const std::string& tensor) -> const void* {
            if (how.scale_type == F32) return lbb::input(c, tensor.c_str(), scales);
            return lbb::input<uint16_t>(c, tensor.c_str(), scales);
        };
        Checkpoint from{};
        if (is_ggml(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / block_columns(type) * int64_t(block_bytes(type)));
        } else if (is_fp8(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights);
            from.scales = lbb::input(c, scale.c_str(), type == FP8_EXPERT ? a.n : type == FP8_ROW ? rows : int64_t(a.n) * ((l.rows + 127) / 128) * s.groups);
        } else if (!is_integer(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / 2);
            from.scales = lbb::input<uint8_t>(c, scale.c_str(), scales);
            if (type == NVFP4) from.global = lbb::input(c, (name + "_global").c_str(), a.n);
        } else {
            if (type == CT_INT8) from.codes = lbb::input<int8_t>(c, name.c_str(), weights);
            else from.codes = lbb::input<int32_t>(c, name.c_str(), weights * how.bits / 32);
            from.scales = numbers(scale);
            if (type == MLX) from.biases = numbers(bias);
            if (how.zeros && type == CT_INT8) from.zeros = lbb::input<int8_t>(c, zero.c_str(), scales);
            else if (how.zeros) from.zeros = lbb::input<int32_t>(c, zero.c_str(), scales * how.bits / 32);
        }
        id<MTLBuffer> to = device.alloc(packed_bytes(l, a.n));  // aligned to a page
        pack(l, a.n, from, static_cast<uint8_t*>(to.contents));
        return to;
    }

    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&a length:sizeof a atIndex:0];
            for (NSUInteger i = 0; i < 18; ++i) [enc setBuffer:bound[i] offset:0 atIndex:1 + i];
            const auto dispatch = [&](id<MTLComputePipelineState> kernel, size_t w, size_t h, size_t threads) {
                [enc setComputePipelineState:kernel];
                [enc dispatchThreadgroups:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            };
            const auto dispatch_tiles = [&](const id<MTLComputePipelineState>* kernels, int of) {
                for (int i = 0; i < 2 && kernels[i]; ++i) {
                    [enc setComputePipelineState:kernels[i]];
                    [enc dispatchThreadgroupsWithIndirectBuffer:bound[17] indirectBufferOffset:(2 * of + i) * sizeof(uint32_t[3])
                        threadsPerThreadgroup:MTLSizeMake(32 * MOE_TOGETHER, 1, 1)];
                }
            };
            // `rows` rows of float32 activations, bound at `from`, to `count` rows of float16 at `to` and MoeRow behind it
            const auto split = [&](id<MTLComputePipelineState> kernel, int from, size_t rows, int columns, int to, size_t count) {
                const MoeSplit s = {int(count), columns, from == 8};
                [enc setBytes:&s length:sizeof s atIndex:19];
                [enc setBuffer:bound[from - 1] offset:0 atIndex:20];
                [enc setBuffer:to == 9 && !a.few ? bound[18] : bound[to] offset:0 atIndex:21];
                [enc setBuffer:bound[to - 1] offset:0 atIndex:22];
                [enc setBuffer:bound[to] offset:0 atIndex:23];
                dispatch(peak, rows, 1, 1024);
                dispatch(kernel, (columns + 127) / 128, count, 32);
            };
            const size_t pairs = size_t(a.m) * a.k;
            if (a.few) {
                if (f16) split(split_x, 6, a.m, a.h, 9, a.m);
                dispatch(gate_up[0], (a.ffn + a.pick_rows - 1) / a.pick_rows, pairs, 128);
                if (f16) split(split_f, 8, pairs, a.ffn, 11, pairs);
                dispatch(down[0], (a.h + a.pick_rows - 1) / a.pick_rows, a.m, 128);
                return;
            }
            dispatch(group, a.n, 1, 32);
            dispatch(tiles, 1, 1, 32);
            split(split_x, 6, a.m, a.h, 9, pairs);
            dispatch_tiles(gate_up, 0);
            split(split_f, 8, pairs, a.ffn, 11, pairs);
            dispatch_tiles(down, 1);
            [enc setComputePipelineState:combine];
            [enc dispatchThreads:MTLSizeMake(a.h, a.m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, "y", int64_t(a.m) * a.h), bound[6].contents, size_t(a.m) * a.h * 4);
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
