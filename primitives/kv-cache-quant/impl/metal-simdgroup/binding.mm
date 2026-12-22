#include "metal.h"
#include "kv_cache_quant_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    std::string op;
    size_t values, code_bytes, blocks;
    NSUInteger units;
    id<MTLBuffer> x, codes, scales;
    id<MTLComputePipelineState> pso;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB), op(c.op) {
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const bool hadamard = op == "hadamard", encode = op == "encode";
        if (!hadamard && !encode && op != "decode") throw lbb::Unsupported("no operation " + op);
        const size_t m = size_t(lbb::param(c, "m")), n = size_t(lbb::param(c, "n"));
        const uint32_t length = uint32_t(hadamard ? n : lbb::param(c, "rot")), bits = hadamard ? 8 : uint32_t(lbb::param(c, "bits"));
        if (length > 4096) throw lbb::Unsupported("at most 4096 values are rotated together");
        uint32_t log = 0;
        while (1u << log < length) ++log;
        values = m * n;
        if (values >= size_t(1) << 32) throw lbb::Unsupported("m * n is below 2^32");
        code_bytes = values * bits / 8;
        blocks = values / 32;
        const size_t unit = std::max(128u, length);
        units = (values + unit - 1) / unit;
        x = hadamard || encode ? device.load(lbb::input(c, "x", int64_t(values)), values * 4) : device.alloc(values * 4);
        if (encode) {
            codes = device.alloc(code_bytes);
            scales = device.alloc(blocks * 2);
        } else if (!hadamard) {
            codes = device.load(lbb::input<uint8_t>(c, "codes", int64_t(code_bytes)), code_bytes);
            scales = device.load(lbb::input<uint16_t>(c, "scales", int64_t(blocks)), blocks * 2);
        }
        MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
        [f setConstantValue:&log type:MTLDataTypeUInt atIndex:0];
        [f setConstantValue:&bits type:MTLDataTypeUInt atIndex:1];
        pso = device.pipeline(("kv_" + op + "_" + std::to_string(unit / 128)).c_str(), f);
    }

    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            const KvCacheArgs args{uint32_t(values)};
            [enc setComputePipelineState:pso];
            [enc setBytes:&args length:sizeof args atIndex:0];
            NSUInteger at = 1;
            const auto bind = [&](id<MTLBuffer> b) { [enc setBuffer:b offset:0 atIndex:at++]; };
            if (op != "decode") bind(x);
            if (op != "hadamard") bind(codes), bind(scales);
            if (op == "decode") bind(x);
            [enc dispatchThreads:MTLSizeMake(units * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
    }
    void read(const lbb_case& c) {
        if (op == "encode") {
            std::memcpy(lbb::output<uint8_t>(c, "codes", int64_t(code_bytes)), codes.contents, code_bytes);
            std::memcpy(lbb::output<uint16_t>(c, "scales", int64_t(blocks)), scales.contents, blocks * 2);
        } else {
            std::memcpy(lbb::output(c, "x", int64_t(values)), x.contents, values * 4);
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
