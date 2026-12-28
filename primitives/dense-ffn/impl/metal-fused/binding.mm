#include "metal.h"
#include "dense_ffn_metal.h"
#include "strips.h"

namespace {

struct State {
    lbb::mtl::Device device;
    FfnArgs a{};
    bool gated;
    id<MTLBuffer> buffers[12];  // from index 1 on
    id<MTLComputePipelineState> in, down, prepare_x, prepare_f, join;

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
        const bool rounded = !std::strcmp(c.op, "ffn_bf16");
        if (!rounded && std::strcmp(c.op, "ffn")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        const int type = param("type"), act = param("act"), step = type == strips::BF16 ? 16 : 1;
        const bool norm = param("norm"), add = param("add");
        gated = param("gated");
        a.m = param("m"), a.h = param("h"), a.ffn = param("ffn");
        if (a.m < 1 || !strips::supported(type, a.ffn, a.h) || !strips::supported(type, a.h, a.ffn) || a.h % step || a.ffn % step)
            throw lbb::Unsupported("type 8, 12, 30 or 100, and whole blocks");
        if (act < 0 || act > 5) throw lbb::Unsupported("act is 0 to 5");
        if (rounded && (type != strips::BF16 || norm)) throw lbb::Unsupported("ffn_bf16 is for type 30 without a norm");
        if (norm) a.eps = float(lbb::param(c, "eps"));
        if (act >= 3) a.limit = float(lbb::param(c, "limit"));

        const char* names[3] = {"gate", "up", "down"};
        for (int i = 0; i < 3; ++i) {
            const std::string name = names[i];
            const int rows = i == 2 ? a.h : a.ffn, columns = i == 2 ? a.ffn : a.h;
            const int64_t weights = int64_t(rows) * columns;
            strips::Checkpoint from{nullptr, nullptr, 1.0f};
            if (type == strips::BF16) from.W = lbb::input<uint16_t>(c, names[i], weights);
            else from.W = lbb::input<uint8_t>(c, names[i], type == strips::Q8_0 ? weights / 32 * 34 : type == strips::Q4_K ? weights / 256 * 144 : weights / 2);
            if (type == strips::NVFP4) {
                from.scale = lbb::input<uint8_t>(c, (name + "_scale").c_str(), weights / 16);
                from.global = *lbb::input(c, (name + "_global").c_str(), 1);
            }
            const MatrixAt at = strips::layout(type, rows, columns, from.global);
            buffers[i] = device.alloc(at.bytes);  // aligned to a page
            strips::pack(type, at, from, static_cast<uint8_t*>(buffers[i].contents));
            (i == 2 ? a.down : a.in) = at;
            if (i == 0) a.gate_factor = at.factor;
            if (i == 1) a.up_factor = at.factor;
        }
        ffn_plan(a, type, norm, rounded);

        const int64_t values = int64_t(a.m) * a.h;
        const auto maybe = [&](bool there, const char* name, int64_t count) {
            return there ? device.load(lbb::input(c, name, count), size_t(count) * 4) : device.alloc(4);
        };
        buffers[3] = maybe(true, "x", values);
        buffers[4] = maybe(norm, "norm_weight", a.h);
        buffers[5] = maybe(gated, "token_gate", a.h);
        buffers[6] = maybe(add, "r", values);
        buffers[7] = device.alloc(size_t(values) * 4);
        buffers[8] = device.alloc(size_t(a.m) * a.ffn * 4);
        buffers[9] = device.alloc(ffn_split_bytes(a));
        buffers[10] = device.alloc(size_t(a.m) * 8);
        buffers[11] = device.alloc(ffn_parts(a) * 4);

        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        [v setConstantValue:&type type:MTLDataTypeInt atIndex:0];
        [v setConstantValue:&act type:MTLDataTypeInt atIndex:1];
        [v setConstantValue:&norm type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&gated type:MTLDataTypeBool atIndex:3];
        [v setConstantValue:&add type:MTLDataTypeBool atIndex:4];
        [v setConstantValue:&rounded type:MTLDataTypeBool atIndex:5];
        const bool fours = strips_in_fours(type, a.m, a.in);
        [v setConstantValue:&fours type:MTLDataTypeBool atIndex:6];
        const bool normed = a.normed;
        [v setConstantValue:&normed type:MTLDataTypeBool atIndex:7];
        const std::string kind = type == strips::BF16 ? "bf16_" : "strips_";
        if (a.few) {
            const std::string end = (type == 8 ? "rows_" : kind) + std::to_string(a.m) + "_";
            if (normed) prepare_x = device.pipeline("ffn_prepare_x", v);
            in = device.pipeline(("ffn_few_in_" + end + std::to_string(a.in_rows)).c_str(), v);
            down = device.pipeline(("ffn_few_down_" + end + std::to_string(a.down_rows)).c_str(), v);
        } else {
            const std::string end = (rounded ? "rounded_" : kind) + std::to_string(a.together) + "_" + std::to_string(a.tokens);
            prepare_x = device.pipeline("ffn_prepare_x", v);
            in = device.pipeline(("ffn_tile_in_" + end).c_str(), v);
            prepare_f = device.pipeline("ffn_prepare_f", v);
            down = device.pipeline(("ffn_tile_down_" + end).c_str(), v);
            if (a.down_pieces > 1) join = device.pipeline("ffn_join", v);
        }
        for (id<MTLComputePipelineState> p : {in, down}) {
            if (p.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength) throw lbb::Unavailable("not enough threadgroup memory");
            if (p.threadExecutionWidth != 32) throw lbb::Unavailable("needs simdgroups of 32 threads");
        }
    }

    void run(int reps) {
        const auto size = [](size_t a, size_t b = 1, size_t c = 1) { return MTLSizeMake(a, b, c); };
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&a length:sizeof a atIndex:0];
            for (int i = 0; i < 12; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i + 1];
            const auto dispatch = [&](id<MTLComputePipelineState> p, MTLSize groups, int threads) {
                [enc setComputePipelineState:p];
                [enc dispatchThreadgroups:groups threadsPerThreadgroup:size(threads)];
            };
            if (a.few) {
                if (a.normed) dispatch(prepare_x, size(a.m), 1024);
                dispatch(in, size(ffn_up(a.ffn, a.in_rows) + gated), 128);
                dispatch(down, size(ffn_up(a.h, a.down_rows)), 128);
                return;
            }
            const int high = ffn_up(a.m, a.tokens * a.together), threads = 32 * a.together;
            dispatch(prepare_x, size(a.m), 1024);
            dispatch(in, size(ffn_up(a.ffn, 32), high, 2 * a.in_pieces), threads);
            dispatch(prepare_f, size(a.m), 1024);
            dispatch(down, size(ffn_up(a.h, 32), high, a.down_pieces), threads);
            if (!join) return;
            [enc setComputePipelineState:join];
            [enc dispatchThreads:size(a.h, a.m) threadsPerThreadgroup:size(128)];
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, "y", int64_t(a.m) * a.h), buffers[7].contents, size_t(a.m) * a.h * 4);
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
