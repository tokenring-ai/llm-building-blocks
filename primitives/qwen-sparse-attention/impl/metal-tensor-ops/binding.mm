#include "metal.h"
#include "qwen_sparse_attention_metal.h"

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
    static MTLFunctionConstantValues* constants(std::initializer_list<std::pair<int, int>> ints, bool round = false) {
        MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
        [f setConstantValue:&round type:MTLDataTypeBool atIndex:0];
        for (const auto& i : ints) [f setConstantValue:&i.second type:MTLDataTypeInt atIndex:NSUInteger(i.first)];
        return f;
    }
    static void bind(Encoder enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
};

struct Score : State {
    QsaScore args;
    int dim;
    id<MTLBuffer> q, keys, visible, q16, keys16;
    id<MTLComputePipelineState> score, round;

    Score(const lbb_case& c, int index) : State(c, index) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args = {p("m"), p("blocks"), p("ratio"), p("heads"), 0};
        dim = p("dim");
        if (dim < 32 || dim > 256 || dim % 32) throw lbb::Unsupported("index queries of 32, 64, ... 256 channels");
        const bool rounded = op == "score_bf16", many = args.m * args.heads > QSA_SCORE_FEW;
        const int64_t queries = int64_t(args.m) * args.heads * dim, stored = int64_t(args.blocks) * dim;
        q = load<float>(c, "q", queries);
        keys = load<float>(c, "keys", stored);
        visible = load<int32_t>(c, "visible", args.m);
        out = device.alloc(size_t(args.m) * args.blocks * 4);
        if (many) args.tokens = args.heads >= 32 ? 1 : 32 / args.heads;
        if (many && rounded) {
            round = device.pipeline("qsa_round");
            q16 = device.alloc(size_t(queries) * 2);
            keys16 = device.alloc(size_t(stored) * 2);
        }
        const std::string name = std::string(many ? rounded ? "qsa_score_many_bf16_" : "qsa_score_many_" : "qsa_score_few_") + std::to_string(dim / 32);
        score = device.pipeline(name.c_str(), constants({}, rounded && !many));
    }
    void encode(Encoder enc) override {
        if (round) {
            [enc setComputePipelineState:round];
            bind(enc, 0, {q, q16});
            [enc dispatchThreads:MTLSizeMake(q.length / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bind(enc, 0, {keys, keys16});
            [enc dispatchThreads:MTLSizeMake(keys.length / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc setComputePipelineState:score];
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {round ? q16 : q, round ? keys16 : keys, visible, out});
        if (args.tokens)
            [enc dispatchThreadgroups:MTLSizeMake(qsa_divide_up(args.blocks, 32), qsa_divide_up(args.m, args.tokens), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else
            [enc dispatchThreadgroups:MTLSizeMake(qsa_divide_up(args.blocks, 32), args.m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void read(const lbb_case& c) override {
        std::memcpy(lbb::output(c, "scores", int64_t(args.m) * args.blocks), out.contents, size_t(args.m) * args.blocks * 4);
    }
};

struct Select : State {
    QsaSelect args;
    id<MTLBuffer> scores, visible;
    id<MTLComputePipelineState> select;

    Select(const lbb_case& c, int index) : State(c, index) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args = {p("m"), p("blocks"), p("ratio"), p("k"), p("fill")};
        if (args.k < args.ratio || args.k % args.ratio) throw lbb::Unsupported("k must be a multiple of ratio");
        scores = load<float>(c, "scores", int64_t(args.m) * args.blocks);
        visible = load<int32_t>(c, "visible", args.m);
        out = device.alloc(size_t(count()) * 4);
        select = device.pipeline("qsa_select", constants({}));
        if (select.maxTotalThreadsPerThreadgroup < 1024) throw lbb::Unavailable("needs threadgroups of 1024 threads");
    }
    int64_t count() const { return int64_t(args.m) * (args.k + args.ratio - 1); }
    void encode(Encoder enc) override {
        [enc setComputePipelineState:select];
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {scores, visible, out});
        [enc dispatchThreadgroups:MTLSizeMake(args.m, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
    void read(const lbb_case& c) override { std::memcpy(lbb::output<int32_t>(c, "idx", count()), out.contents, size_t(count()) * 4); }
};

struct Attend : State {
    QsaAttend args = {};
    id<MTLBuffer> q, k, k_scales, v, v_scales, idx, part, head;
    id<MTLComputePipelineState> scan, merge;

    void cache(const lbb_case& c, const std::string& name, int type, int64_t count, id<MTLBuffer> __strong& data, id<MTLBuffer> __strong& scales) {
        if (type == QSA_Q8_0 && args.dim % 32 == 0) {
            data = load<uint8_t>(c, name + "_codes", count);
            scales = load<uint16_t>(c, name + "_scales", count / 32);
        } else {
            scales = device.alloc(4);
            if (type == QSA_F32) data = load<float>(c, name, count);
            else if (type == QSA_F16 || type == QSA_BF16) data = load<uint16_t>(c, name, count);
            else throw lbb::Unsupported("a cache is float32, float16, bfloat16, or Q8_0 with whole blocks of 32 channels");
        }
    }
    Attend(const lbb_case& c, int index) : State(c, index) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args.m = p("m"), args.heads = p("heads"), args.kv_heads = p("kv_heads"), args.dim = p("dim"), args.k = p("k");
        args.scale = float(lbb::param(c, "scale"));
        const int types[2] = {p("k_type"), p("v_type")};
        if (args.dim > 320) throw lbb::Unsupported("heads of up to 320 channels");
        const int64_t queries = int64_t(args.m) * args.heads * args.dim, count = int64_t(p("cap")) * args.kv_heads * args.dim;
        q = load<float>(c, "q", queries);
        idx = load<int32_t>(c, "idx", int64_t(args.m) * args.k);
        cache(c, "k", types[0], count, k, k_scales);
        cache(c, "v", types[1], count, v, v_scales);
        qsa_plan(args);
        const bool split = args.pieces > 1;
        const size_t rows = size_t(args.m) * args.heads;
        out = device.alloc(size_t(queries) * 4);
        part = device.alloc(split ? args.pieces * size_t(queries) * 4 : 4);
        head = device.alloc(split ? args.pieces * rows * sizeof(QsaHead) : 4);
        const std::string name = "qsa_scan_" + std::to_string(qsa_divide_up(args.dim, 32)) + "_" + std::to_string(args.rows);
        const bool whole = args.dim % 32 == 0;
        MTLFunctionConstantValues* f = constants({{1, types[0]}, {2, types[1]}});
        [f setConstantValue:&whole type:MTLDataTypeBool atIndex:3];
        scan = device.pipeline(name.c_str(), f);
        if (scan.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength) throw lbb::Unavailable("needs more threadgroup memory");
        if (split) merge = device.pipeline("qsa_merge");
    }
    void encode(Encoder enc) override {
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {q, k, k_scales, v, v_scales, idx, out, part, head});
        [enc setComputePipelineState:scan];
        [enc dispatchThreadgroups:MTLSizeMake(args.pieces, args.kv_heads * args.tiles, args.m)
            threadsPerThreadgroup:MTLSizeMake(32 * QSA_SHARE, 1, 1)];
        if (merge) {
            [enc setComputePipelineState:merge];
            [enc dispatchThreadgroups:MTLSizeMake(qsa_divide_up(args.dim, 32), size_t(args.m) * args.heads, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    void read(const lbb_case& c) override {
        const size_t values = size_t(args.m) * args.heads * args.dim;
        std::memcpy(lbb::output(c, "y", int64_t(values)), out.contents, values * 4);
    }
};

State* open(const lbb_case& c, int device) {
    const std::string op = c.op;
    if (op == "score" || op == "score_bf16") return new Score(c, device);
    if (op == "select") return new Select(c, device);
    if (op == "attend") return new Attend(c, device);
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
