#include "metal.h"
#include "attention_input_metal.h"
#include "strips.h"

namespace {

struct State {
    lbb::mtl::Device device;
    QkvArgs a{};
    id<MTLBuffer> buffers[18];  // from index 1 on
    id<MTLComputePipelineState> product, prepare, heads;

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
        if (std::strcmp(c.op, "prepare")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        const int type = param("type"), adjacent = param("adjacent"), cap = param("cap");
        const bool bias = param("bias"), head_norm = param("head_norm");
        a.m = param("m"), a.h = param("h"), a.heads = param("heads"), a.kv_heads = param("kv_heads"), a.dim = param("dim"), a.rot = param("rot");
        a.eps = float(lbb::param(c, "eps")), a.head_eps = float(lbb::param(c, "head_eps"));
        const int rows[3] = {a.heads * a.dim, a.kv_heads * a.dim, a.kv_heads * a.dim};
        if (a.m < 1 || !strips::supported(type, rows[0], a.h) || !strips::supported(type, rows[1], a.h)) throw lbb::Unsupported("type 8, 12, 30 or 100, and whole blocks");
        if (a.rot < 0 || a.rot > a.dim || a.rot % 2) throw lbb::Unsupported("rot is even, 0 to dim");

        const char* names[3] = {"q", "k", "v"};
        const auto maybe = [&](bool there, const std::string& name, int64_t count) {
            return there ? device.load(lbb::input(c, name.c_str(), count), size_t(count) * 4) : device.alloc(4);
        };
        for (int i = 0; i < 3; ++i) {
            const std::string name = std::string("w") + names[i];
            const int64_t weights = int64_t(rows[i]) * a.h;
            strips::Checkpoint from{nullptr, nullptr, 1.0f};
            if (type == strips::BF16) from.W = lbb::input<uint16_t>(c, name.c_str(), weights);
            else from.W = lbb::input<uint8_t>(c, name.c_str(), type == strips::Q8_0 ? weights / 32 * 34 : type == strips::Q4_K ? weights / 256 * 144 : weights / 2);
            if (type == strips::NVFP4) {
                from.scale = lbb::input<uint8_t>(c, (name + "_scale").c_str(), weights / 16);
                from.global = *lbb::input(c, (name + "_global").c_str(), 1);
            }
            const MatrixAt at = strips::layout(type, rows[i], a.h, from.global);
            buffers[i] = device.alloc(at.bytes);  // aligned to a page
            strips::pack(type, at, from, static_cast<uint8_t*>(buffers[i].contents));
            (i == 0 ? a.q : a.kv) = at;
            a.factors[i] = at.factor;
            buffers[5 + i] = maybe(bias, std::string("b") + names[i], rows[i]);
            buffers[12 + i] = device.alloc(size_t(a.m) * rows[i] * 4);
        }
        qkv_plan(a, type, head_norm, adjacent);
        buffers[3] = maybe(true, "x", int64_t(a.m) * a.h);
        buffers[4] = maybe(true, "norm", a.h);
        buffers[8] = maybe(head_norm, "q_norm", a.dim);
        buffers[9] = maybe(head_norm, "k_norm", a.dim);
        buffers[10] = a.rot ? device.load(lbb::input<int32_t>(c, "pos", a.m), size_t(a.m) * 4) : device.alloc(4);
        buffers[11] = maybe(a.rot, "rope", int64_t(cap) * a.rot);
        buffers[15] = device.alloc(qkv_split_bytes(a));
        buffers[16] = device.alloc(size_t(a.m) * 8);
        buffers[17] = device.alloc(qkv_parts(a) * 4);

        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        const int turn = a.rot == 0 ? 0 : adjacent ? 2 : 1;
        const bool later = a.later, normed = a.normed, fours = strips_in_fours(type, a.m, a.q), odd = a.h % 2;
        [v setConstantValue:&type type:MTLDataTypeInt atIndex:0];
        [v setConstantValue:&bias type:MTLDataTypeBool atIndex:1];
        [v setConstantValue:&head_norm type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&turn type:MTLDataTypeInt atIndex:3];
        [v setConstantValue:&later type:MTLDataTypeBool atIndex:4];
        [v setConstantValue:&normed type:MTLDataTypeBool atIndex:5];
        [v setConstantValue:&fours type:MTLDataTypeBool atIndex:6];
        [v setConstantValue:&odd type:MTLDataTypeBool atIndex:7];
        const auto name = [](const char* what, const char* kind, int one, int two) {
            return std::string("qkv_") + what + "_" + kind + "_" + std::to_string(one) + "_" + std::to_string(two);
        };
        const bool bf16 = type == strips::BF16;
        if (!a.few || normed) prepare = device.pipeline("qkv_prepare", v);
        if (a.few) {
            product = device.pipeline(name("few", bf16 ? "bf16" : type == strips::Q8_0 ? "rows" : "strips", a.m, a.few_rows).c_str(), v);
        } else {
            product = device.pipeline(name("tile", bf16 ? "bf16" : "strips", a.together, a.tokens).c_str(), v);
        }
        if (later) heads = device.pipeline("qkv_heads", v);
        if (product.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength) throw lbb::Unavailable("not enough threadgroup memory");
        if (product.threadExecutionWidth != 32) throw lbb::Unavailable("needs simdgroups of 32 threads");
    }

    void run(int reps) {
        const auto size = [](size_t a, size_t b = 1, size_t c = 1) { return MTLSizeMake(a, b, c); };
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&a length:sizeof a atIndex:0];
            for (int i = 0; i < 18; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i + 1];
            const auto dispatch = [&](id<MTLComputePipelineState> p, MTLSize groups, int threads) {
                [enc setComputePipelineState:p];
                [enc dispatchThreadgroups:groups threadsPerThreadgroup:size(threads)];
            };
            if (prepare) dispatch(prepare, size(a.m), 1024);
            if (a.few) {
                dispatch(product, size(qkv_groups(a, 2 * a.few_rows)), 128);
            } else {
                dispatch(product, size(qkv_groups(a, 32), qkv_up(a.m, a.tokens * a.together), a.pieces), 32 * a.together);
            }
            if (heads) dispatch(heads, size(qkv_heads_of(a), a.m), 32);
        });
    }
    void read(const lbb_case& c) {
        const char* names[3] = {"q", "k", "v"};
        for (int i = 0; i < 3; ++i) {
            const int64_t count = int64_t(a.m) * (i ? a.kv_heads : a.heads) * a.dim;
            id<MTLBuffer> from = buffers[12 + i];
            std::memcpy(lbb::output(c, names[i], count), from.contents, size_t(count) * 4);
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
