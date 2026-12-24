#include "metal.h"
#include "exl3_matmul_metal.h"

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
    static void bind(Encoder enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
};

struct Product : State {
    Exl3Args args;
    bool few, decoding, turning;
    int halves;
    id<MTLBuffer> tiles, suh, svh, x, z, part;
    id<MTLComputePipelineState> before, product, after;

    Product(const lbb_case& c, int index) : State(c, index) {
        decoding = op == "decode", turning = op == "rows_first";
        const bool rounded = op == "mul_f16", whole = decoding || turning;
        if (!whole && !rounded && op != "mul") throw lbb::Unsupported("no operation " + op);
        const double bits = lbb::param(c, "bits");
        halves = int(2 * bits);
        if (2 * bits != halves || halves < 2 || halves > 16 || (halves > 8 && halves % 2)) throw lbb::Unsupported("1, 1.5, ... 4, 5, 6, 7 or 8 bits");
        args = {whole ? 1 : int(lbb::param(c, "m")), int(lbb::param(c, "n")), int(lbb::param(c, "k")), 1, 1, 0, 1};
        if (args.n % 128 || args.k % 128) throw lbb::Unsupported("n and k are multiples of 128");
        const int64_t values = int64_t(args.m) * args.k, rows = args.n / 16, across = args.k / 16, tile = 8 * halves;  // uint16 in a tile
        const uint16_t* trellis = lbb::input<uint16_t>(c, "trellis", rows * across * tile);
        MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
        [f setConstantValue:&halves type:MTLDataTypeInt atIndex:0];
        [f setConstantValue:&rounded type:MTLDataTypeBool atIndex:1];
        if (whole) {
            tiles = device.load(trellis, size_t(rows * across * tile) * 2);
            out = device.alloc(size_t(decoding ? int64_t(args.n) * args.k : rows * across * tile) * 2);
            product = device.pipeline(decoding ? "exl3_decode" : "exl3_rows_first", f);
            return;
        }
        std::vector<uint16_t> turned(size_t(rows * across * tile));
        for (int64_t i = 0; i < across; ++i)
            for (int64_t o = 0; o < rows; ++o) std::memcpy(&turned[size_t((o * across + i) * tile)], trellis + (i * rows + o) * tile, size_t(tile) * 2);
        tiles = device.load(turned.data(), turned.size() * 2);
        suh = load<uint16_t>(c, "suh", args.k);
        svh = load<uint16_t>(c, "svh", args.n);
        x = load<float>(c, "x", values);
        z = device.alloc(size_t(values) * 4);
        out = device.alloc(size_t(args.m) * args.n * 4);
        exl3_plan(args);
        few = args.m <= EXL3_FEW;
        part = device.alloc(size_t(args.pieces) * args.m * args.n * 4);
        before = device.pipeline("exl3_before", f);
        after = device.pipeline("exl3_after", f);
        std::string name = "exl3_few_" + std::to_string(args.tokens);
        if (!few) name = (rounded ? "exl3_many_f16_" : "exl3_many_") + std::to_string(args.groups) + "_" + std::to_string(args.tokens);
        product = device.pipeline(name.c_str(), f);
    }
    void encode(Encoder enc) override {
        [enc setBytes:&args length:sizeof args atIndex:0];
        [enc setBuffer:tiles offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:5];
        const MTLSize one = MTLSizeMake(32, 1, 1);
        [enc setComputePipelineState:product];
        if (decoding) return [enc dispatchThreadgroups:MTLSizeMake(args.n / 16, args.k / 16, 1) threadsPerThreadgroup:one];
        if (turning) return [enc dispatchThreads:MTLSizeMake(halves, args.n / 16, args.k / 16) threadsPerThreadgroup:MTLSizeMake(halves, 8, 1)];
        bind(enc, 2, {suh, svh, x, out, z, part});
        if (!few) {
            [enc setComputePipelineState:before];
            [enc dispatchThreadgroups:MTLSizeMake(args.k / 128, args.m, 1) threadsPerThreadgroup:one];
        }
        [enc setComputePipelineState:product];
        const int share = args.tokens * args.groups, high = (args.m + share - 1) / share;
        if (few) [enc dispatchThreadgroups:MTLSizeMake(args.pieces, args.n / 128, high) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        else [enc dispatchThreadgroups:MTLSizeMake(args.pieces, args.n / 32, high) threadsPerThreadgroup:MTLSizeMake(32 * args.groups, 1, 1)];
        [enc setComputePipelineState:after];
        [enc dispatchThreadgroups:MTLSizeMake(args.n / 128, args.m, 1) threadsPerThreadgroup:one];
    }
    void read(const lbb_case& c) override {
        if (decoding) copy<uint16_t>(c, "r");
        else if (turning) copy<uint16_t>(c, "tiles");
        else copy<float>(c, "y");
    }
};

State* open(const lbb_case& c, int device) { return new Product(c, device); }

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
