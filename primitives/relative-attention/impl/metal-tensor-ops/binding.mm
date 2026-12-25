#include "metal.h"
#include "relative_attention_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    bool prepares;
    int k_type, v_type;
    RaArgs args = {};
    RaPrepare prep = {};
    id<MTLBuffer> q, r, gate, k, k_scales, v, v_scales;
    id<MTLBuffer> table, sink, y, part, head;                          // attend
    id<MTLBuffer> q_scale, r_scale, k_new, v_new, q_out, r_out, gate_out;  // prepare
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
    static size_t bytes(int type) { return type == RA_F32 ? 4 : type == RA_Q8_0 ? 1 : 2; }
    void load(const lbb_case& c, const std::string& name, int type, int64_t count, id<MTLBuffer> __strong& data, id<MTLBuffer> __strong& scales) {
        if (type == RA_Q8_0) {
            data = device.load(lbb::input<uint8_t>(c, (name + "_codes").c_str(), count), size_t(count));
            scales = device.load(lbb::input<uint16_t>(c, (name + "_scales").c_str(), count / 32), size_t(count / 32) * 2);
        } else {
            scales = device.alloc(4);
            if (type == RA_F32) data = device.load(lbb::input(c, name.c_str(), count), size_t(count) * 4);
            else data = device.load(lbb::input<uint16_t>(c, name.c_str(), count), size_t(count) * 2);
        }
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB) {
        const std::string op = c.op;
        if (op != "attend" && op != "prepare") throw lbb::Unsupported("no operation " + op);
        prepares = op == "prepare";
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const int m = p("m"), n = p("n"), heads = p("heads"), kv_heads = p("kv_heads"), dim = p("dim"), rel = p("rel"), cap = p("cap");
        k_type = p("k_type"), v_type = p("v_type");
        for (const int t : {k_type, v_type}) {
            if (t != RA_F32 && t != RA_F16 && t != RA_BF16 && t != RA_Q8_0) throw lbb::Unsupported("a cache of float32, float16, bfloat16 or Q8_0");
            if (t == RA_Q8_0 && dim % 32) throw lbb::Unsupported("Q8_0 needs heads of 32, 64, ... channels");
        }
        if (dim < 1 || dim > 256) throw lbb::Unsupported("heads of 1 to 256 channels");
        if (rel < 1 || rel > 32) throw lbb::Unsupported("a relative input of 1 to 32 channels");
        if (m < 1 || m > n || kv_heads < 1 || heads % kv_heads) throw lbb::Unsupported("m is 1 to n, and heads a multiple of kv_heads");
        const size_t all = size_t(m) * heads;
        const auto in = [&](const char* name, size_t count) { return device.load(lbb::input(c, name, int64_t(count)), count * 4); };
        q = in("q", all * dim), r = in("r", all * rel), gate = in("gate", all * dim);
        const int64_t count = int64_t(cap) * kv_heads * dim;
        load(c, "k", k_type, count, k, k_scales);
        load(c, "v", v_type, count, v, v_scales);

        const int group = heads / kv_heads;
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        int index_of = 0;
        for (const int x : {k_type, v_type, dim, rel, group}) [constants setConstantValue:&x type:MTLDataTypeInt atIndex:index_of++];
        if (prepares) {
            if (cap < m) throw lbb::Unsupported("the cache needs a row for each new token");
            // An infinite clip as a number that no quotient of it by a length makes too small.
            prep = {m, n, heads, kv_heads, dim, rel, cap, float(std::min(lbb::param(c, "qk_max"), 1e30)), float(std::min(lbb::param(c, "rel_max"), 1e30)),
                    float(lbb::param(c, "norm_eps")), float(lbb::param(c, "log_floor")), float(lbb::param(c, "log_alpha"))};
            q_scale = in("q_scale", size_t(heads) * dim), r_scale = in("r_scale", size_t(heads) * rel);
            k_new = in("k_new", size_t(m) * kv_heads * dim), v_new = in("v_new", size_t(m) * kv_heads * dim);
            q_out = device.alloc(all * dim * 4), r_out = device.alloc(all * rel * 4), gate_out = device.alloc(all * dim * 4);
            walk = device.pipeline("ra_prepare", constants);
            return;
        }
        args.m = m, args.n = n, args.heads = heads, args.kv_heads = kv_heads, args.dim = dim, args.rel = rel, args.cap = cap;
        args.window = p("window"), args.extent = p("extent"), args.scale = float(lbb::param(c, "scale"));
        if (cap < (args.window ? std::min(n, args.window + m - 1) : n)) throw lbb::Unsupported("the cache lacks positions that a token sees");
        ra_plan(args);
        table = in("table", size_t(rel) * args.extent), sink = in("sink", all);
        y = device.alloc(all * dim * 4);
        part = device.alloc(args.pieces > 1 ? args.pieces * all * dim * 4 : 4);
        head = device.alloc(args.pieces > 1 ? args.pieces * all * sizeof(RaHead) : 4);
        const std::string name = std::string(args.tile ? "ra_tile_" : "ra_scan_") + std::to_string((dim + 31) / 32);
        walk = device.pipeline((args.tile ? name : name + "_" + std::to_string(args.rows)).c_str(), constants);
        merge = device.pipeline("ra_merge");
    }
    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            const auto bind = [&](std::initializer_list<id<MTLBuffer>> buffers) {
                NSUInteger at = 1;
                for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:at++];
            };
            [enc setComputePipelineState:walk];
            if (prepares) {
                [enc setBytes:&prep length:sizeof prep atIndex:0];
                bind({q, q_scale, r, r_scale, gate, k_new, v_new, q_out, r_out, gate_out, k, k_scales, v, v_scales});
                [enc dispatchThreadgroups:MTLSizeMake(prep.heads + prep.kv_heads, prep.m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                return;
            }
            [enc setBytes:&args length:sizeof args atIndex:0];
            bind({q, k, k_scales, v, v_scales, y, r, table, sink, gate, part, head});
            if (args.tile)
                [enc dispatchThreadgroups:MTLSizeMake(args.pieces, ra_divide_up(args.m, RA_TOKENS), args.heads)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(args.pieces, args.scans, args.kv_heads) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (args.pieces > 1) {
                [enc setComputePipelineState:merge];
                [enc dispatchThreads:MTLSizeMake(args.dim, args.heads, args.m) threadsPerThreadgroup:MTLSizeMake(args.dim, 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) {
        if (!prepares) {
            std::memcpy(lbb::output(c, "y", int64_t(y.length / 4)), y.contents, size_t(args.m) * args.heads * args.dim * 4);
            return;
        }
        const size_t all = size_t(prep.m) * prep.heads, count = size_t(prep.cap) * prep.kv_heads * prep.dim;
        std::memcpy(lbb::output(c, "q", int64_t(all * prep.dim)), q_out.contents, all * prep.dim * 4);
        std::memcpy(lbb::output(c, "r", int64_t(all * prep.rel)), r_out.contents, all * prep.rel * 4);
        std::memcpy(lbb::output(c, "gate", int64_t(all * prep.dim)), gate_out.contents, all * prep.dim * 4);
        const auto cache = [&](const std::string& name, int type, id<MTLBuffer> data, id<MTLBuffer> scales) {
            if (type == RA_F32) std::memcpy(lbb::output(c, name.c_str(), int64_t(count)), data.contents, count * 4);
            else if (type != RA_Q8_0) std::memcpy(lbb::output<uint16_t>(c, name.c_str(), int64_t(count)), data.contents, count * 2);
            else {
                std::memcpy(lbb::output<uint8_t>(c, (name + "_codes").c_str(), int64_t(count)), data.contents, count);
                std::memcpy(lbb::output<uint16_t>(c, (name + "_scales").c_str(), int64_t(count / 32)), scales.contents, count / 32 * 2);
            }
        };
        cache("k", k_type, k, k_scales);
        cache("v", v_type, v, v_scales);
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
