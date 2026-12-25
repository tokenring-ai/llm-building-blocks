#include "metal.h"
#include "attention_residuals_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    uint32_t reads, sources, dests = 1, then, tokens, group, shared, gate_memory;
    ArArgs args{};
    id<MTLBuffer> slots, q, norm, dest, down, forget, gain, out, pair, parts, z, merged;
    id<MTLComputePipelineState> read_pso, down_pso, round_pso, gate_pso, few_pso;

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
        const auto number = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const std::string op = c.op;
        if (op != "read" && op != "read_norm" && op != "merge_bf16") throw lbb::Unsupported("no operation " + op);
        then = op == "read" ? 0 : op == "read_norm" ? 1 : 2;
        args.m = number("m"), args.h = number("h"), args.slots = number("slots");
        args.scale = float(lbb::param(c, "scale")), args.eps = float(lbb::param(c, "eps"));
        reads = number("reads"), sources = number("n_src");
        if (sources < 1 || sources > 16) throw lbb::Unsupported("1 to 16 sources");
        if (reads < 1 || reads > 4) throw lbb::Unsupported("1 to 4 reads");
        if (args.m < 1 || args.h < 1) throw lbb::Unsupported("nothing to read");
        if (args.h > 32768) throw lbb::Unsupported("h is at most 32768");
        std::copy_n(lbb::input<int32_t>(c, "src", sources), sources, args.src);
        const size_t m = args.m, h = args.h, all = reads * m * h;
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * 4); };
        const auto in16 = [&](const char* name, size_t n) { return device.load(lbb::input<uint16_t>(c, name, int64_t(n)), n * 2); };
        slots = in("slots", m * args.slots * h);
        q = in("q", reads * h);
        out = device.alloc(all * 4);
        if (then == 1) norm = in("norm", reads * h);
        if (then == 2) {
            const uint32_t rank = args.rank = number("rank");
            if (rank < 1) throw lbb::Unsupported("a rank of 1 or more");
            dests = number("dests");
            dest = in("dest", dests * m * h);
            down = in16("down", reads * rank * 2 * h);
            forget = in16("forget", reads * h * rank);
            gain = in16("gain", reads * h * rank);
            // Pieces of the columns, so that few tokens fill the GPU too.
            const uint32_t k = 2 * args.h, tiles = (rank + 31) / 32 * ((args.m + 31) / 32) * reads, most = (k + AR_SUM - 1) / AR_SUM;
            const uint32_t pieces = std::min(most, std::max(1u, 512 / tiles));
            args.piece = (most + pieces - 1) / pieces * AR_SUM;
            args.pieces = (k + args.piece - 1) / args.piece;
            pair = device.alloc(all * 2 * 2);
            parts = device.alloc(reads * args.pieces * m * rank * 4);
            z = device.alloc(reads * m * rank * 2);
            merged = device.alloc(all * 4);
            down_pso = device.pipeline("ar_down");
            round_pso = device.pipeline("ar_round");
        }
        // Large threadgroups for few tokens, small ones, of which more wait side by side on a core, for many.
        const uint32_t threads = m > 128 ? 96 : m > 32 ? 192 : reads == 1 ? 512 : 256;
        group = std::min((args.h + 127) / 128 * 32, std::max(threads, (args.h + 1023) / 1024 * 32));
        const uint32_t vectors = (args.h + 4 * group - 1) / (4 * group);
        const bool odd = h % 4 != 0, keys = then == 2 || number("normalize_values");
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&sources type:MTLDataTypeUInt atIndex:0];
        [k setConstantValue:&reads type:MTLDataTypeUInt atIndex:1];
        [k setConstantValue:&vectors type:MTLDataTypeUInt atIndex:2];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:3];
        [k setConstantValue:&then type:MTLDataTypeUInt atIndex:4];
        [k setConstantValue:&keys type:MTLDataTypeBool atIndex:5];
        [k setConstantValue:&dests type:MTLDataTypeUInt atIndex:6];
        tokens = std::min(uint32_t(m), m * reads < 32 ? 2u : 4u);
        [k setConstantValue:&tokens type:MTLDataTypeUInt atIndex:7];
        read_pso = device.pipeline("ar_read", k);
        // Multiply-adds for a small gate, tiles of 32 tokens for a large one.
        gate_memory = (args.rank + 15) / 16 * 32 * tokens;
        if (then == 2 && all * args.rank <= 1 << 24 && gate_memory <= device.device.maxThreadgroupMemoryLength)
            few_pso = device.pipeline("ar_gate_few", k);
        else if (then == 2) gate_pso = device.pipeline("ar_gate", k);
        if (read_pso.maxTotalThreadsPerThreadgroup < group) throw lbb::Unsupported("this GPU allows no threadgroups that large");
        shared = group / 32 * ((sources + reads * sources + (then == 2 ? dests : 0) + 3) / 4 + 1) * 16;
        if (shared > device.device.maxThreadgroupMemoryLength) throw lbb::Unsupported("too much threadgroup memory");
    }

    static void bind(id<MTLComputeCommandEncoder> enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
    void encode(id<MTLComputeCommandEncoder> enc) {
        const auto up = [](uint32_t a, uint32_t b) { return NSUInteger((a + b - 1) / b); };
        const uint32_t m = args.m;
        [enc setBytes:&args length:sizeof args atIndex:0];
        [enc setComputePipelineState:read_pso];
        [enc setThreadgroupMemoryLength:shared atIndex:0];
        bind(enc, 1, {slots, q, norm, dest, out, pair});
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        if (then < 2) return;
        const MTLSize simdgroup = MTLSizeMake(32, 1, 1);
        [enc setComputePipelineState:down_pso];
        bind(enc, 1, {down, pair, parts});
        [enc dispatchThreadgroups:MTLSizeMake(up(args.rank, 32), up(m, 32), reads * args.pieces) threadsPerThreadgroup:simdgroup];
        if (few_pso) {
            [enc setComputePipelineState:few_pso];
            [enc setThreadgroupMemoryLength:gate_memory atIndex:0];
            bind(enc, 1, {forget, gain, parts, dest, out, merged});
            [enc dispatchThreadgroups:MTLSizeMake(up(args.h, 256), up(m, tokens), reads) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        [enc setComputePipelineState:round_pso];
        bind(enc, 1, {parts, z});
        [enc dispatchThreads:MTLSizeMake(size_t(m) * args.rank, reads, 1) threadsPerThreadgroup:simdgroup];
        [enc setComputePipelineState:gate_pso];
        bind(enc, 1, {forget, gain, z, dest, out, merged});
        [enc dispatchThreadgroups:MTLSizeMake(up(args.h, 32), up(m, 32), reads) threadsPerThreadgroup:simdgroup];
    }
    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) { encode(enc); });
    }
    void read(const lbb_case& c) {
        const size_t n = size_t(reads) * args.m * args.h;
        std::memcpy(lbb::output(c, then == 0 ? "u" : then == 1 ? "x" : "merged", int64_t(n)), (then == 2 ? merged : out).contents, n * 4);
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
