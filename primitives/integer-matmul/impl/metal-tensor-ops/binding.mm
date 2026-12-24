#include "metal.h"
#include "integer_matmul_metal.h"
#include "integer_rows.h"

#include <vector>

namespace {
namespace im = integer_matmul;

struct State {
    lbb::mtl::Device device;
    im::Layout l;
    IgOperation op;
    IgArgs args{};
    id<MTLBuffer> packed, x, y, values, peaks, parts, sums;
    size_t sections[4];  // of `packed`, at the indices 1 to 4
    id<MTLComputePipelineState> peak, group, prepare, product, add;

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }
    // Scales and biases are uint16 bits, or float32.
    const void* numbers(const lbb_case& c, const char* name, int64_t count) const {
        if (l.scale_type == im::F32) return lbb::input(c, name, count);
        return lbb::input<uint16_t>(c, name, count);
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        const std::string name = c.op;
        if (name == "mul") op = IG_MUL;
        else if (name == "mul_f16") op = IG_MUL_F16;
        else if (name == "mul_a8") op = IG_MUL_A8;
        else throw lbb::Unsupported("no operation " + name);
        const int format = value("format");
        if (format < 0 || format > 4) throw lbb::Unsupported("format is 0 to 4");
        l = {value("n"), value("k"), value("bits"), value("group"), im::Format(format), im::Number(value("scale_type")),
             value("zeros") && format != im::MLX, value("order") != 0};
        if (!im::supported(l)) throw lbb::Unsupported("no such layout");
        args.m = value("m"), args.n = l.n, args.k = l.k, args.group = l.group;
        if (args.m < 1) throw lbb::Unsupported("nothing to multiply");
        int act = 0;
        if (op == IG_MUL_A8) {
            if (format != im::CT_INT8 || l.zeros || l.group != l.k || l.k > 65536)
                throw lbb::Unsupported("mul_a8 is for format 3 with a scale a row, no zero points and at most 65536 columns");
            act = value("act");
            if (act < 0 || act > 3) throw lbb::Unsupported("act is 0 to 3");
            if (act >= 2) args.x_scale = *lbb::input(c, "x_scale", 1);
            if (act == 3) args.x_zero = *lbb::input<int8_t>(c, "x_zero", 1);
        }

        const im::Sections s(l);
        const int64_t m = args.m, n = l.n, k = l.k, g = s.groups;
        im::Checkpoint w{};
        if (format == im::CT_INT8) w.W = lbb::input<int8_t>(c, "W", n * k);
        else w.W = lbb::input<int32_t>(c, "W", n * k * l.bits / 32);
        w.scales = numbers(c, "scales", n * g);
        if (format == im::MLX) w.biases = numbers(c, "biases", n * g);
        if (l.zeros) {
            if (format == im::CT_INT8) w.zeros = lbb::input<int8_t>(c, "zeros", n * g);
            else w.zeros = lbb::input<int32_t>(c, "zeros", (n * l.bits + 31) / 32 * g);
        }
        if (l.order) w.g_idx = lbb::input<int32_t>(c, "g_idx", k);
        std::vector<uint8_t> rows(s.bytes);
        if (!im::pack(l, w, rows.data())) throw lbb::Unsupported("a group of g_idx has not `group` columns");
        packed = device.load(rows.data(), rows.size());
        const size_t at[] = {s.codes, s.scales, op == IG_MUL_A8 ? s.sums : s.offsets, 0};
        std::copy(at, at + 4, sections);
        args.groups = s.groups, args.row_words = s.row_words, args.zero_words = s.zero_words;
        args.zero_add = format == im::GPTQ;
        ig_plan(args, op);

        x = device.load(lbb::input(c, "x", m * k), size_t(m * k) * 4);
        y = device.alloc(size_t(m * n) * 4);
        const bool prepared = !args.few || l.order, summed = format == im::MLX && op == IG_MUL && !args.few;
        values = device.alloc(prepared ? size_t(m * k) * ig_value_bytes(args, op) : 4);
        peaks = device.alloc(size_t(m) * 8);
        sums = device.alloc(summed ? size_t(m * k / 32) * 4 : 4);
        parts = device.alloc(args.pieces > 1 ? size_t(args.pieces * m * n) * 4 : 4);

        const int offset = format == im::MLX ? IG_BIASES : l.zeros ? IG_ZEROS : format == im::CT_INT8 ? IG_NONE : IG_MIDDLE;
        const int constants[] = {l.bits, l.scale_type, offset, format == im::CT_INT8, op, l.order, act};
        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        for (int i = 0; i < 7; ++i) {
            const bool flag = constants[i] != 0;
            if (i == 3 || i == 5) [v setConstantValue:&flag type:MTLDataTypeBool atIndex:i];
            else [v setConstantValue:&constants[i] type:MTLDataTypeInt atIndex:i];
        }
        if (op != IG_MUL) peak = device.pipeline("ig_peak", v);
        if (prepared) prepare = device.pipeline("ig_prepare", v);
        if (summed) group = device.pipeline("ig_sums", v);
        const std::string kernel = args.few ? "ig_rows_" + std::to_string(args.m)
                                   : op == IG_MUL_A8 ? "ig_bytes" : (op == IG_MUL ? "ig_tile_" : "ig_tile_f16_") + std::to_string(args.together);
        product = device.pipeline(kernel.c_str(), v);
        if (args.pieces > 1) add = device.pipeline("ig_add", v);
        if (product.staticThreadgroupMemoryLength > device.device.maxThreadgroupMemoryLength)
            throw lbb::Unavailable("not enough threadgroup memory");
        if (product.threadExecutionWidth != 32) throw lbb::Unavailable("needs simdgroups of 32 threads");
    }

    void run(int reps) {
        const auto up = [](int a, int b) { return NSUInteger((a + b - 1) / b); };
        const size_t m = args.m, n = args.n;
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:0];
            for (int i = 0; i < 4; ++i) [enc setBuffer:packed offset:sections[i] atIndex:1 + i];
            NSUInteger at = 5;
            for (id<MTLBuffer> b : {x, y, values, peaks, parts, sums}) [enc setBuffer:b offset:0 atIndex:at++];
            if (peak) {
                [enc setComputePipelineState:peak];
                [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            if (group) {
                [enc setComputePipelineState:group];
                [enc dispatchThreadgroups:MTLSizeMake(up(args.k, 128), m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            if (prepare) {
                [enc setComputePipelineState:prepare];
                [enc dispatchThreads:MTLSizeMake(args.k / 4, m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (args.few) [enc setBuffer:values offset:0 atIndex:5];
            }
            [enc setComputePipelineState:product];
            if (add) [enc setBuffer:parts offset:0 atIndex:6];
            if (args.few)
                [enc dispatchThreadgroups:MTLSizeMake(up(args.n, 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(up(args.n, 32), up(args.m, 32 * args.together), args.pieces)
                    threadsPerThreadgroup:MTLSizeMake(32 * args.together, 1, 1)];
            if (add) {
                [enc setComputePipelineState:add];
                [enc setBuffer:y offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(m * n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, "y", int64_t(args.m) * args.n), y.contents, size_t(args.m) * args.n * 4);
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
