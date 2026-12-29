#include "metal.h"
#include "attention_input_metal.h"
#include "strips.h"

namespace {

struct State {
    lbb::mtl::Device device;
    QkvPlan a{};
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
        const int m = param("m"), h = param("h"), heads_ = param("heads"), kv_heads = param("kv_heads"), dim = param("dim"), rot = param("rot");
        const float eps = float(lbb::param(c, "eps")), head_eps = float(lbb::param(c, "head_eps"));
        const int rows[3] = {heads_ * dim, kv_heads * dim, kv_heads * dim};
        if (m < 1 || !strips::supported(type, rows[0], h) || !strips::supported(type, rows[1], h)) throw lbb::Unsupported("type 8, 12, 30 or 100, and whole blocks");
        if (rot < 0 || rot > dim || rot % 2) throw lbb::Unsupported("rot is even, 0 to dim");
        a = qkv_plan(type, m, h, heads_, kv_heads, dim, rot, head_norm, adjacent);

        const char* names[3] = {"q", "k", "v"};
        const auto maybe = [&](bool there, const std::string& name, int64_t count) {
            return there ? device.load(lbb::input(c, name.c_str(), count), size_t(count) * 4) : device.alloc(4);
        };
        for (int i = 0; i < 3; ++i) {
            const std::string name = std::string("w") + names[i];
            const int64_t weights = int64_t(rows[i]) * h;
            strips::Checkpoint from{nullptr, nullptr};
            a.args.factors[i] = 1.0f;
            if (type == BF16) from.W = lbb::input<uint16_t>(c, name.c_str(), weights);
            else from.W = lbb::input<uint8_t>(c, name.c_str(), type == Q8_0 ? weights / 32 * 34 : type == Q4_K ? weights / 256 * 144 : weights / 2);
            if (type == NVFP4) {
                from.scale = lbb::input<uint8_t>(c, (name + "_scale").c_str(), weights / 16);
                a.args.factors[i] = 1.0f / *lbb::input(c, (name + "_global").c_str(), 1);
            }
            const MatrixAt at = matrix_at(type, rows[i], h);
            buffers[i] = device.alloc(at.bytes);  // aligned to a page
            strips::pack(type, at, from, static_cast<uint8_t*>(buffers[i].contents));
            buffers[5 + i] = maybe(bias, std::string("b") + names[i], rows[i]);
            buffers[12 + i] = device.alloc(size_t(a.args.m) * rows[i] * 4);
        }
        buffers[3] = maybe(true, "x", int64_t(a.args.m) * a.h);
        buffers[4] = maybe(true, "norm", a.h);
        buffers[8] = maybe(head_norm, "q_norm", a.dim);
        buffers[9] = maybe(head_norm, "k_norm", a.dim);
        buffers[10] = a.rot ? device.load(lbb::input<int32_t>(c, "pos", a.args.m), size_t(a.args.m) * 4) : device.alloc(4);
        buffers[11] = maybe(a.rot, "rope", int64_t(cap) * a.rot);
        buffers[15] = device.alloc(qkv_split_bytes(a));
        buffers[16] = device.alloc(size_t(a.args.m) * 8);
        buffers[17] = device.alloc(qkv_parts(a) * 4);

        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        const int turn = a.rot == 0 ? 0 : adjacent ? 2 : 1;
        const bool later = a.later, normed = a.normed, fours = strips_in_fours(type, m, matrix_at(type, rows[0], h)), odd = h % 2;
        [v setConstantValue:&type type:MTLDataTypeInt atIndex:0];
        [v setConstantValue:&bias type:MTLDataTypeBool atIndex:1];
        [v setConstantValue:&head_norm type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&turn type:MTLDataTypeInt atIndex:3];
        [v setConstantValue:&later type:MTLDataTypeBool atIndex:4];
        [v setConstantValue:&normed type:MTLDataTypeBool atIndex:5];
        [v setConstantValue:&fours type:MTLDataTypeBool atIndex:6];
        [v setConstantValue:&odd type:MTLDataTypeBool atIndex:7];
        [v setConstantValue:&h type:MTLDataTypeInt atIndex:8];
        [v setConstantValue:&heads_ type:MTLDataTypeInt atIndex:9];
        [v setConstantValue:&kv_heads type:MTLDataTypeInt atIndex:10];
        [v setConstantValue:&dim type:MTLDataTypeInt atIndex:11];
        [v setConstantValue:&rot type:MTLDataTypeInt atIndex:12];
        [v setConstantValue:&eps type:MTLDataTypeFloat atIndex:13];
        [v setConstantValue:&head_eps type:MTLDataTypeFloat atIndex:14];
        [v setConstantValue:&a.pieces type:MTLDataTypeInt atIndex:15];
        const auto name = [](const char* what, const char* kind, int one, int two) {
            return std::string("qkv_") + what + "_" + kind + "_" + std::to_string(one) + "_" + std::to_string(two);
        };
        const bool bf16 = type == BF16;
        if (!a.few || normed) prepare = device.pipeline("qkv_prepare", v);
        if (a.few) {
            product = device.pipeline(name("few", bf16 ? "bf16" : type == Q8_0 ? "rows" : "strips", a.args.m, a.few_rows).c_str(), v);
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
            [enc setBytes:&a.args length:sizeof a.args atIndex:0];
            for (int i = 0; i < 18; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i + 1];
            const auto dispatch = [&](id<MTLComputePipelineState> p, MTLSize groups, int threads) {
                [enc setComputePipelineState:p];
                [enc dispatchThreadgroups:groups threadsPerThreadgroup:size(threads)];
            };
            if (prepare) dispatch(prepare, size(a.args.m), 1024);
            if (a.few) {
                dispatch(product, size(qkv_groups(a, 2 * a.few_rows)), 128);
            } else {
                dispatch(product, size(qkv_groups(a, 32), qkv_up(a.args.m, a.tokens * a.together), a.pieces), 32 * a.together);
            }
            if (heads) dispatch(heads, size(qkv_heads_of(a), a.args.m), 32);
        });
    }
    void read(const lbb_case& c) {
        const char* names[3] = {"q", "k", "v"};
        for (int i = 0; i < 3; ++i) {
            const int64_t count = int64_t(a.args.m) * (i ? a.kv_heads : a.heads) * a.dim;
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
