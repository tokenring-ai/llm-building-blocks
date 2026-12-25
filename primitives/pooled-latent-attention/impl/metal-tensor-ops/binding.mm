#include "metal.h"
#include "pooled_latent_attention_metal.h"

#include <algorithm>
#include <vector>

namespace {

struct State {
    lbb::mtl::Device device;
    bool select, rounded = false;
    PlaSelect choice = {};
    PlaArgs args = {};
    size_t out_count = 0;
    id<MTLBuffer> scores, pos, ql, qr, sink, c, c_scales, kr, reads, out, weights, shares, sums, q_codes, q_scales, rows, keys, row_scales;
    int type = 0;
    std::vector<int> first, count;  // of each batch of windows: the positions it reads
    id<MTLComputePipelineState> choose, quantize, gather, weigh, share, sum, add;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }
    template <class T = float>
    id<MTLBuffer> load(const lbb_case& a, const char* name, int64_t count) const {
        return device.load(lbb::input<T>(a, name, count), size_t(count) * sizeof(T));
    }

    State(const lbb_case& a, int index) : device(checked(index), LBB_METALLIB) {
        const auto p = [&](const char* name) { return int(lbb::param(a, name)); };
        const std::string op = a.op;
        select = op == "select";
        if (select) {
            choice = {p("m"), p("n"), p("ratio"), p("top")};
            scores = load(a, "scores", int64_t(choice.m) * choice.n);
            pos = load<int32_t>(a, "pos", choice.m);
            out_count = size_t(choice.m) * (choice.top + 1) * choice.ratio;
            out = device.alloc(out_count * 4);
            choose = device.pipeline("pla_select");
            if (choose.maxTotalThreadsPerThreadgroup < PLA_THREADS) throw lbb::Unavailable("select needs threadgroups of 512 threads");
            return;
        }
        rounded = op == "attend_fp8";
        if (op != "attend" && !rounded) throw lbb::Unsupported("no operation " + op);
        type = p("type");
        args.m = p("m"), args.heads = p("heads"), args.latent = p("latent"), args.rope = p("rope"), args.cap = p("cap");
        args.window = p("window"), args.k = p("k"), args.scale = float(lbb::param(a, "scale"));
        if (args.latent < 16 || args.latent % 16 || args.rope % 16) throw lbb::Unsupported("latent and rope are multiples of 16");
        if (rounded && p("parts") < 1) throw lbb::Unsupported("parts is 1 or more");
        if (rounded && type != PLA_FP8) throw lbb::Unsupported("attend_fp8 reads FP8 rows");
        pla_plan(args, type, rounded);
        const int64_t queries = int64_t(args.m) * args.heads, values = int64_t(args.cap) * args.latent;
        ql = load(a, "ql", queries * args.latent);
        qr = load(a, "qr", queries * args.rope);
        sink = load(a, "sink", args.heads);
        kr = load(a, "kr", int64_t(args.cap) * args.rope);
        c_scales = device.alloc(4);
        if (type == PLA_F32) {
            c = load(a, "c", values);
        } else if (type == PLA_F16 || type == PLA_BF16) {
            c = load<uint16_t>(a, "c", values);
        } else if (type == PLA_Q8_0) {
            if (args.latent % 32) throw lbb::Unsupported("latent of Q8_0 is a multiple of 32");
            c = load<uint8_t>(a, "c_codes", values);
            c_scales = load<uint16_t>(a, "c_scales", values / 32);
        } else if (type == PLA_FP8) {
            c = load<uint8_t>(a, "c_codes", values);
            c_scales = load(a, "c_scales", args.cap);
        } else {
            throw lbb::Unsupported("type is 0, 1, 8, 30 or 100");
        }
        reads = args.k ? load<int32_t>(a, "idx", int64_t(args.m) * args.k) : load<int32_t>(a, "span", int64_t(args.m) * 2);
        const int batches = pla_divide_up(args.m, args.batch);
        size_t most = size_t(args.batch) * args.k;
        for (int i = 0; i < batches && !args.k; ++i) {
            const int32_t* span = lbb::input<int32_t>(a, "span", int64_t(args.m) * 2);
            int low = INT32_MAX, high = -1;
            for (int t = i * args.batch; t < std::min(args.m, (i + 1) * args.batch); ++t) low = std::min(low, span[2 * t]), high = std::max(high, span[2 * t + 1]);
            first.push_back(low), count.push_back(high - low + 1);
            most = std::max(most, size_t(high - low + 1));
        }
        rows = device.alloc(most * pla_row_bytes(args, type, rounded));
        keys = device.alloc(most * args.rope * 4 + 4);
        row_scales = device.alloc(rounded ? most * 4 : 4);
        out_count = size_t(queries) * args.latent;
        out = device.alloc(out_count * 4);
        weights = device.alloc(pla_weight_floats(args) * 4);
        shares = device.alloc(pla_share_bytes(args));
        sums = device.alloc(pla_part_floats(args) * 4);
        q_codes = device.alloc(rounded ? out_count * 2 : 4);
        q_scales = device.alloc(rounded ? size_t(queries) * 4 : 4);
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&type type:MTLDataTypeInt atIndex:0];
        [constants setConstantValue:&rounded type:MTLDataTypeBool atIndex:1];
        gather = device.pipeline("pla_gather", constants);
        weigh = device.pipeline("pla_weigh", constants);
        share = device.pipeline(rounded ? "pla_share_fp8" : "pla_share");
        if (rounded) quantize = device.pipeline("pla_quantize");
        sum = device.pipeline("pla_sum", constants);
        add = device.pipeline("pla_add");
    }

    void run(int reps) {
        if (select) {
            device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:choose];
                [enc setBytes:&choice length:sizeof choice atIndex:0];
                [enc setBuffer:scores offset:0 atIndex:1];
                [enc setBuffer:pos offset:0 atIndex:2];
                [enc setBuffer:out offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(choice.m, 1, 1) threadsPerThreadgroup:MTLSizeMake(PLA_THREADS, 1, 1)];
            });
            return;
        }
        const MTLSize one = MTLSizeMake(32, 1, 1);
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            const auto dispatch = [&](id<MTLComputePipelineState> kernel, size_t x, size_t y, size_t z) {
                [enc setComputePipelineState:kernel];
                [enc dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:one];
            };
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {ql, qr, sink, c, c_scales, kr, reads, out, weights, shares, sums, q_codes, q_scales, rows, keys, row_scales}) [enc setBuffer:b offset:0 atIndex:at++];
            args.token = 0;
            [enc setBytes:&args length:sizeof args atIndex:0];
            if (rounded) dispatch(quantize, size_t(args.m) * args.heads, 1, 1);
            for (int i = 0; args.token < args.m; args.token += args.batch, ++i) {
                const size_t tokens = std::min(args.batch, args.m - args.token), tiles = tokens * args.tiles;
                args.base = args.k ? 0 : first[i];
                [enc setBytes:&args length:sizeof args atIndex:0];
                if (!args.k && pla_reads_cache(args, type, count[i])) {
                    const size_t row = args.base % args.cap;
                    [enc setBuffer:c offset:row * pla_row_bytes(args, type, false) atIndex:4];
                    [enc setBuffer:kr offset:row * args.rope * 4 atIndex:6];
                } else {
                    [enc setBuffer:c offset:0 atIndex:4];
                    [enc setBuffer:kr offset:0 atIndex:6];
                    dispatch(gather, args.k ? tokens * args.k : count[i], 1, 1);
                    [enc setBuffer:rows offset:0 atIndex:4];
                    [enc setBuffer:keys offset:0 atIndex:6];
                }
                dispatch(weigh, args.chunks, tiles, 1);
                dispatch(share, tokens * args.heads, 1, 1);
                dispatch(sum, pla_divide_up(args.latent, 32), tiles, args.splits);
                if (args.splits > 1) {
                    [enc setComputePipelineState:add];
                    [enc dispatchThreads:MTLSizeMake(tokens * args.heads * args.latent, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        });
    }
    void read(const lbb_case& a) {
        void* to = select ? static_cast<void*>(lbb::output<int32_t>(a, "idx", int64_t(out_count))) : lbb::output(a, "y", int64_t(out_count));
        std::memcpy(to, out.contents, out_count * 4);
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
