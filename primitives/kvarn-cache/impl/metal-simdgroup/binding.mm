#include "metal.h"
#include "kvarn_cache_metal.h"

namespace {

typedef id<MTLComputeCommandEncoder> Encoder;

struct State {
    lbb::mtl::Device device;
    std::string op;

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
    static void copy(const lbb_case& c, const char* name, id<MTLBuffer> from) {
        std::memcpy(lbb::output<T>(c, name, int64_t(from.length / sizeof(T))), from.contents, from.length);
    }
    static void bind(Encoder enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
};

int checked_dim(const lbb_case& c) {
    const int dim = int(lbb::param(c, "dim"));
    if (dim != 32 && dim != 64 && dim != 128 && dim != 256 && dim != 512) throw lbb::Unsupported("heads of 32, 64, 128, 256 or 512 channels");
    return dim;
}
std::string kernel(const char* name, int dim) { return "kvarn_" + std::string(name) + "_" + std::to_string(dim / 32); }

struct Tiles : State {
    KvarnTiles args;
    bool encoding;
    id<MTLBuffer> k, v, records, rotated;
    id<MTLComputePipelineState> rotate, code;

    Tiles(const lbb_case& c, int index) : State(c, index), encoding(op == "encode") {
        const int dim = checked_dim(c);
        args = {int(lbb::param(c, "tiles")), int(lbb::param(c, "kv_heads")), dim, int(kvarn_record_bytes(dim))};
        const int64_t values = int64_t(args.tiles) * KVARN_T * args.heads * dim, bytes = int64_t(args.tiles) * args.heads * args.stride;
        if (encoding) {
            k = load<uint16_t>(c, "k", values);
            v = load<uint16_t>(c, "v", values);
            records = device.alloc(size_t(bytes));
            rotated = device.alloc(size_t(values) * 4);
            rotate = device.pipeline(kernel("rotate", dim).c_str());
        } else {
            records = load<uint8_t>(c, "records", bytes);
            k = device.alloc(size_t(values) * 4);
            v = device.alloc(size_t(values) * 4);
        }
        code = device.pipeline(kernel(encoding ? "encode" : "decode", dim).c_str());
        if (encoding && code.maxTotalThreadsPerThreadgroup < 1024) throw lbb::Unavailable("needs threadgroups of 1024 threads");
    }
    void encode(Encoder enc) override {
        const int planes = args.tiles * args.heads;
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {k, v, records, rotated});
        if (encoding) {
            [enc setComputePipelineState:rotate];
            [enc dispatchThreadgroups:MTLSizeMake(KVARN_T / 4, planes, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc setComputePipelineState:code];
        if (encoding) [enc dispatchThreadgroups:MTLSizeMake(1, planes, 2) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        else [enc dispatchThreadgroups:MTLSizeMake(KVARN_T / 4 / kvarn_decode_rows(args.dim), planes, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void read(const lbb_case& c) override {
        if (encoding) return copy<uint8_t>(c, "records", records);
        copy<float>(c, "k", k);
        copy<float>(c, "v", v);
    }
};

struct Attend : State {
    KvarnAttend args = {};
    KvarnGrid grid;
    id<MTLBuffer> q, k, v, records, y, part, head;
    id<MTLComputePipelineState> attend, merge;

    Attend(const lbb_case& c, int index) : State(c, index) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        args.m = p("m"), args.n = p("n"), args.heads = p("heads"), args.kv_heads = p("kv_heads"), args.dim = checked_dim(c);
        args.window = p("window"), args.ring = p("ring"), args.stride = int(kvarn_record_bytes(args.dim));
        args.scale = float(lbb::param(c, "scale"));
        grid = kvarn_plan(args);
        const int64_t values = int64_t(args.m) * args.heads * args.dim, rows = int64_t(KVARN_T + args.ring) * args.kv_heads * args.dim;
        q = load<float>(c, "q", values);
        k = load<uint16_t>(c, "k", rows);
        v = load<uint16_t>(c, "v", rows);
        records = load<uint8_t>(c, "records", int64_t(p("tiles")) * args.kv_heads * args.stride);
        y = device.alloc(size_t(values) * 4);
        const bool split = args.pieces > 1;
        part = device.alloc(split ? args.pieces * size_t(values) * 4 : 4);
        head = device.alloc(split ? args.pieces * size_t(args.m) * args.heads * sizeof(KvarnHead) : 4);
        attend = device.pipeline((kernel("attend", args.dim) + "_" + std::to_string(args.together * args.tokens)).c_str());
        if (attend.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength) throw lbb::Unavailable("needs more threadgroup memory");
        if (split) merge = device.pipeline("kvarn_merge");
    }
    void encode(Encoder enc) override {
        [enc setBytes:&args length:sizeof args atIndex:0];
        bind(enc, 1, {q, k, v, records, y, part, head});
        [enc setComputePipelineState:attend];
        [enc dispatchThreadgroups:MTLSizeMake(args.pieces, grid.heads, grid.batches) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (merge) {
            [enc setComputePipelineState:merge];
            [enc dispatchThreadgroups:MTLSizeMake(args.dim / 32, args.m * args.heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    void read(const lbb_case& c) override { copy<float>(c, "y", y); }
};

State* open(const lbb_case& c, int device) {
    const std::string op = c.op;
    if (op == "encode" || op == "decode") return new Tiles(c, device);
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
