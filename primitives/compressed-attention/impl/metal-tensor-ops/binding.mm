#include "metal.h"
#include "compressed_attention_metal.h"

namespace {

typedef id<MTLComputeCommandEncoder> Encoder;

struct State {
    lbb::mtl::Device device;
    std::string op;
    id<MTLBuffer> out;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }
    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB), op(c.op) {}
    virtual ~State() {}
    virtual void encode(Encoder enc) = 0;
    void run(int reps) {
        device.run(reps, [&](Encoder enc) { encode(enc); });
    }
    virtual void read(const lbb_case& c) = 0;

    template <class T>
    id<MTLBuffer> load(const lbb_case& c, const std::string& name, int64_t count) {
        return device.load(lbb::input<T>(c, name.c_str(), count), size_t(count) * sizeof(T));
    }
    template <class T>
    void copy(const lbb_case& c, const char* name) const {
        std::memcpy(lbb::output<T>(c, name, int64_t(out.length / sizeof(T))), out.contents, out.length);
    }
    static int up(int a, int b) { return (a + b - 1) / b; }
    static void bind(Encoder enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
};

struct Pool : State {
    CsaPool args;
    id<MTLBuffer> v, g, norm, turn;
    id<MTLComputePipelineState> pool;

    Pool(const lbb_case& c, int index) : State(c, index) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args = {p("blocks"), p("ratio"), p("dim"), p("overlap"), p("before"), p("rot"), float(lbb::param(c, "eps"))};
        if (args.dim > 1024) throw lbb::Unsupported("up to 1024 columns");
        const int64_t values = int64_t(args.before + args.blocks) * args.ratio * args.dim * (1 + args.overlap);
        v = load<float>(c, "v", values);
        g = load<float>(c, "g", values);
        norm = load<float>(c, "norm", args.dim);
        turn = load<float>(c, "turn", int64_t(args.blocks) * args.rot);
        out = device.alloc(size_t(args.blocks) * args.dim * 4);
        pool = device.pipeline("csa_pool");
    }
    void encode(Encoder enc) override {
        [enc setComputePipelineState:pool];
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {v, g, norm, turn, out});
        [enc dispatchThreadgroups:MTLSizeMake(args.blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(CSA_POOL_THREADS, 1, 1)];
    }
    void read(const lbb_case& c) override { copy<float>(c, "c"); }
};

struct Candidates : State {
    CsaCandidates args;
    id<MTLBuffer> scores, visible, best, taken;
    id<MTLComputePipelineState> groups, choose, mask;

    Candidates(const lbb_case& c, int index) : State(c, index) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args = {p("m"), p("n"), p("top"), p("size"), up(p("n"), p("size"))};
        scores = load<float>(c, "scores", int64_t(args.m) * args.n);
        visible = load<int32_t>(c, "visible", args.m);
        best = device.alloc(size_t(args.m) * args.groups * 4);
        taken = device.alloc(size_t(args.m) * args.groups);
        out = device.alloc(size_t(args.m) * args.n);
        groups = device.pipeline("csa_groups");
        choose = device.pipeline("csa_choose");
        mask = device.pipeline("csa_mask");
        if (choose.maxTotalThreadsPerThreadgroup < 1024) throw lbb::Unavailable("needs threadgroups of 1024 threads");
    }
    void encode(Encoder enc) override {
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {scores, visible, best, taken, out});
        [enc setComputePipelineState:groups];
        [enc dispatchThreads:MTLSizeMake(args.groups, args.m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:choose];
        [enc dispatchThreadgroups:MTLSizeMake(args.m, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [enc setComputePipelineState:mask];
        [enc dispatchThreads:MTLSizeMake(up(args.n, 16), args.m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void read(const lbb_case& c) override { copy<uint8_t>(c, "mask"); }
};

struct Score : State {
    CsaScore args;
    id<MTLBuffer> q, q16, w, keys, visible;
    id<MTLComputePipelineState> round, score;

    Score(const lbb_case& c, int index) : State(c, index) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args = {p("m"), p("n"), p("heads"), p("dim"), float(lbb::param(c, "scale")), 0, 0};
        if (args.dim > 128 || args.dim % 16) throw lbb::Unsupported("index vectors of 16, 32, ... 128 channels");
        const int64_t queries = int64_t(args.m) * args.heads * args.dim;
        q = load<float>(c, "q", queries);
        q16 = device.alloc(size_t(queries) * 2);
        w = load<float>(c, "w", int64_t(args.m) * args.heads);
        keys = load<float>(c, "keys", int64_t(args.n) * args.dim);
        visible = load<int32_t>(c, "visible", args.m);
        out = device.alloc(size_t(args.m) * args.n * 4);
        args.tokens = args.heads >= 32 ? 1 : 32 / args.heads;
        args.tiles = 4;
        round = device.pipeline("csa_round");
        score = device.pipeline("csa_score");
    }
    void encode(Encoder enc) override {
        [enc setComputePipelineState:round];
        bind(enc, 0, {q, q16});
        [enc dispatchThreads:MTLSizeMake(q.length / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:score];
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {q16, w, keys, visible, out});
        [enc dispatchThreadgroups:MTLSizeMake(up(args.n, CSA_KEYS), up(args.m, args.tokens * args.tiles), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void read(const lbb_case& c) override { copy<float>(c, "scores"); }
};

struct Attend : State {
    CsaAttend args = {};
    int threads;
    id<MTLBuffer> q, sink, kv, kv_scales, ckv, ckv_scales, span, picks, count, turn, part, head;
    id<MTLBuffer> q16;
    id<MTLComputePipelineState> round, attend, combine;

    void rows(const lbb_case& c, const std::string& name, int type, int64_t values, id<MTLBuffer> __strong& data, id<MTLBuffer> __strong& scales) {
        if (type == CSA_Q8_0) {
            data = load<uint8_t>(c, name + "_codes", values);
            scales = load<uint16_t>(c, name + "_scales", values / 32);
        } else {
            data = type == CSA_F32 ? load<float>(c, name, values) : load<uint16_t>(c, name, values);
            scales = device.alloc(4);
        }
    }
    Attend(const lbb_case& c, int index) : State(c, index) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args.m = p("m"), args.heads = p("heads"), args.dim = p("dim"), args.cap = p("cap"), args.window = p("window");
        args.k = p("k"), args.rot = p("rot"), args.scale = float(lbb::param(c, "scale"));
        const int type = p("type");
        if (type != CSA_F32 && type != CSA_F16 && type != CSA_BF16 && type != CSA_Q8_0) throw lbb::Unsupported("a cache of float32, float16, bfloat16 or Q8_0");
        if (args.dim > 512 || args.dim % (type == CSA_Q8_0 ? 32 : 16)) throw lbb::Unsupported("heads of 16, 32, ... 512 channels, whole blocks of Q8_0");
        const int64_t values = int64_t(args.m) * args.heads * args.dim;
        q = load<float>(c, "q", values);
        sink = load<float>(c, "sink", args.heads);
        rows(c, "kv", type, int64_t(args.cap) * args.dim, kv, kv_scales);
        rows(c, "ckv", type, int64_t(p("blocks")) * args.dim, ckv, ckv_scales);
        span = load<int32_t>(c, "span", int64_t(args.m) * 2);
        picks = load<int32_t>(c, "picks", int64_t(args.m) * args.k);
        count = load<int32_t>(c, "count", args.m);
        turn = load<float>(c, "turn", int64_t(args.m) * args.rot);
        out = device.alloc(size_t(values) * 4);
        csa_plan(args);
        const bool rounded = op == "attend_bf16";
        const int j = up(args.dim, 32);
        if (rounded) {
            const int parts = p("parts");
            args.walk = parts == 0, args.pieces = std::max(1, parts);
            if (args.pieces > CSA_PIECES) throw lbb::Unsupported("at most 96 parts");
            round = device.pipeline("csa_round_queries");
            q16 = device.alloc(size_t(args.m) * args.heads * j * 32 * 2);
        }
        part = device.alloc(args.pieces * size_t(values) * 4);
        head = device.alloc(args.pieces * size_t(args.m) * args.heads * sizeof(CsaHead));
        MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
        const bool whole = args.dim % 32 == 0;
        [f setConstantValue:&type type:MTLDataTypeInt atIndex:0];
        [f setConstantValue:&whole type:MTLDataTypeBool atIndex:1];
        attend = device.pipeline(((rounded ? "csa_attend_bf16_" : "csa_attend_") + std::to_string(j)).c_str(), f);
        threads = rounded ? 32 * csa_simdgroups(j) : 256;
        if (attend.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength) throw lbb::Unavailable("needs more threadgroup memory");
        combine = device.pipeline("csa_combine");
    }
    void encode(Encoder enc) override {
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {q, sink, kv, kv_scales, ckv, ckv_scales, span, picks, count, turn, out, part, head});
        if (round) {
            [enc setComputePipelineState:round];
            [enc setBuffer:q16 offset:0 atIndex:14];
            [enc dispatchThreads:MTLSizeMake(up(args.dim, 32) * 32, args.m * args.heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        [enc setComputePipelineState:attend];
        [enc dispatchThreadgroups:MTLSizeMake(args.pieces, up(args.heads, CSA_HEADS), args.m) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc setComputePipelineState:combine];
        [enc dispatchThreadgroups:MTLSizeMake(up(args.dim, 32), args.heads, args.m) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void read(const lbb_case& c) override { copy<float>(c, "y"); }
};

State* open(const lbb_case& c, int device) {
    const std::string op = c.op;
    if (op == "pool") return new Pool(c, device);
    if (op == "candidates") return new Candidates(c, device);
    if (op == "score_bf16") return new Score(c, device);
    if (op == "attend" || op == "attend_bf16") return new Attend(c, device);
    throw lbb::Unsupported("no operation " + op);
}

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = open(*c, device); });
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
