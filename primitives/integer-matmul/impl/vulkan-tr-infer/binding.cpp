#include "strips.h"
#include "vulkan.h"

#include <algorithm>

namespace {

namespace im = integer_matmul;

#define SHADER(name) const uint32_t name##_code[] =
SHADER(gather)
#include "gather.spv.inc"
    ;
SHADER(range)
#include "range.spv.inc"
    ;
SHADER(prepare)
#include "prepare.spv.inc"
    ;
SHADER(few)
#include "few.spv.inc"
    ;
SHADER(tile)
#include "tile.spv.inc"
    ;
SHADER(taken)
#include "taken.spv.inc"
    ;
SHADER(add)
#include "add.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

uint32_t divide_up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }

// Whether float16 arithmetic keeps subnormal numbers and rounds to the nearest, halves to even.
bool has_halves(const lbb::vk::Device& d) {
    VkPhysicalDeviceFloatControlsProperties f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p.pNext = &f;
    vkGetPhysicalDeviceProperties2(d.physical, &p);
    return d.v12.shaderFloat16 && f.shaderDenormPreserveFloat16 && f.shaderRoundingModeRTEFloat16;
}

// Whether there are cooperative matrices of 16 x 16 by 16 x 16 in float16 with float32 sums.
bool has_matrices(const lbb::vk::Device& d) {
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel) return false;
    const auto list = PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        vkGetInstanceProcAddr(d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t n = 0;
    if (!list || list(d.physical, &n, nullptr) != VK_SUCCESS) return false;
    std::vector<VkCooperativeMatrixPropertiesKHR> all(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    list(d.physical, &n, all.data());
    return std::any_of(all.begin(), all.end(), [](const auto& p) {
        return p.MSize == 16 && p.NSize == 16 && p.KSize == 16 && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
               p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
               p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.scope == VK_SCOPE_SUBGROUP_KHR;
    });
}

enum Operation : uint32_t { MUL, Q8X1, Q8X1_OFFSET, Q8X2, Q8X2_OWN, HALF, A8 };  // as in matrix.glsl
const char* const NAMES[] = {"mul", "mul_q8x1", "mul_q8x1_offset", "mul_q8x2", "mul_q8x2_own", "mul_f16", "mul_a8"};

struct State {
    lbb::vk::Device device;
    im::Layout l;
    const uint32_t n, k, m;
    uint32_t op = 0, act = 0, high = 0, wide = 0, splits = 1;  // rows and tokens of a workgroup of the product
    uint32_t sections[4];
    float x_scale = 1, x_zero = 0;
    bool tiled = false;
    Buffer packed, x, sorted, ranges, parts, blocks, taken, part, y;
    std::unique_ptr<Pipeline> gather, range, prepare, multiply, add, rest;

    template <size_t N>
    void make(std::unique_ptr<Pipeline>& p, const uint32_t (&code)[N], const std::vector<const Buffer*>& buffers, uint32_t push,
              const std::vector<uint32_t>& constants, uint32_t shared) {
        // A driver may accept more shared memory than the device has, and hang.
        if (shared > device.properties.limits.maxComputeSharedMemorySize) throw lbb::Unavailable("not enough shared memory");
        p = std::make_unique<Pipeline>(device, code, sizeof code, buffers, push, constants, 32);
    }

    // Scales and biases are uint16 bits, or float32.
    const void* numbers(const lbb_case& c, const char* name, int64_t count) const {
        if (l.scale_type == im::F32) return lbb::input(c, name, count);
        return lbb::input<uint16_t>(c, name, count);
    }

    void pack(const lbb_case& c, const im::Strips& s) {
        const int64_t N = n, K = k, g = k / l.group;
        im::Checkpoint w{};
        if (l.format == im::CT_INT8) w.W = lbb::input<int8_t>(c, "W", N * K);
        else w.W = lbb::input<int32_t>(c, "W", N * K * l.bits / 32);
        w.scales = numbers(c, "scales", N * g);
        if (l.format == im::MLX) w.biases = numbers(c, "biases", N * g);
        if (l.zeros) {
            if (l.format == im::CT_INT8) w.zeros = lbb::input<int8_t>(c, "zeros", N * g);
            else w.zeros = lbb::input<int32_t>(c, "zeros", (N * l.bits + 31) / 32 * g);
        }
        if (l.order) w.g_idx = lbb::input<int32_t>(c, "g_idx", K);
        std::vector<uint8_t> strips(s.bytes);
        if (!im::pack(l, w, strips.data())) throw lbb::Unsupported("a group of g_idx has not `group` columns");
        packed.load(device, strips.data(), strips.size());
    }

    State(const lbb_case& c, int index)
        : device(index), n(uint32_t(lbb::param(c, "n"))), k(uint32_t(lbb::param(c, "k"))), m(uint32_t(lbb::param(c, "m"))) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        while (op <= A8 && std::strcmp(c.op, NAMES[op])) ++op;
        if (op > A8) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int format = value("format");
        l = {int(n), int(k), value("bits"), value("group"), im::Format(format), im::Number(value("scale_type")), value("zeros") && format != im::MLX,
             value("order") != 0};
        if (!im::supported(l)) throw lbb::Unsupported("no such layout");
        if (op == A8 && (format != im::CT_INT8 || l.zeros || l.group != l.k || k > 65536))
            throw lbb::Unsupported("mul_a8 takes format 3 with one scale a row, no zero points and at most 65,536 columns");
        if (m < 1 || m > 65520 || n > 1048560 || k > 16776960) throw lbb::Unsupported("at most 65,520 tokens, 1,048,560 rows and 16,776,960 columns");
        const im::Strips s(l);
        const size_t M = m;
        if (s.bytes > 0xfffffff0u || M * k > 0x3fffffffu || M * n > 0x3fffffffu) throw lbb::Unsupported("a matrix of 4 GiB");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!device.v13.shaderIntegerDotProduct) throw lbb::Unavailable("no integer dot products");
        sections[0] = uint32_t(s.scales / 4), sections[1] = uint32_t(s.offsets / 4), sections[2] = uint32_t(s.codes / 4), sections[3] = uint32_t(s.sums / 4);
        pack(c, s);
        x.load(device, lbb::input(c, "x", int64_t(M * k)), M * k * 4);
        y.alloc(device, M * n * 4);
        const Buffer* from = &x;
        if (l.order) {
            sorted.alloc(device, M * k * 4);
            make(gather, gather_code, {&packed, &x, &sorted}, 4, {}, 0);
            from = &sorted;
        }
        if (op == A8) {
            act = uint32_t(value("act"));
            if (act > 3) throw lbb::Unsupported("act is 0 to 3");
            if (act >= 2) x_scale = *lbb::input(c, "x_scale", 1);
            if (act == 3) x_zero = *lbb::input<int8_t>(c, "x_zero", 1);
        }

        // Every choice below is measured on an RTX 4070 and a Radeon 8060S.
        const bool nvidia = device.properties.vendorID == 0x10de;
        const bool matrices = has_halves(device) && has_matrices(device);
        if (op == HALF && !matrices) throw lbb::Unavailable("mul_f16 needs float16 cooperative matrices of 16 x 16 with float32 results");
        const bool pair = op == MUL || op == Q8X2 || op == Q8X2_OWN;
        const uint32_t few = op == MUL ? 8 : pair ? 16 : op == HALF ? 0 : 32;  // up to so many tokens few.comp is faster
        tiled = matrices && m > few;
        const std::vector<uint32_t> matrix{uint32_t(l.bits), uint32_t(l.scale_type), uint32_t(s.offset), uint32_t(l.group), uint32_t(s.add), s.is_signed, op};
        const auto with = [&](std::vector<uint32_t> more) {
            more.insert(more.begin(), matrix.begin(), matrix.end());
            return more;
        };
        const size_t groups16 = divide_up(M, 16);
        parts.alloc(device, tiled ? groups16 * (k / 32) * 1024 * (pair ? 2 : 1) : op == MUL ? 4 : 2 * M * k);
        blocks.alloc(device, tiled ? groups16 * (k / 32) * 256 : op == MUL ? 4 : M * (k / 32) * 16);
        ranges.alloc(device, M * 8);
        if (op == HALF || (op == A8 && act < 2)) make(range, range_code, {from, &ranges}, 4, {}, 64);
        taken.alloc(device, tiled && op == MUL ? groups16 * (k / 32) * 64 : 4);
        if (tiled || op != MUL) make(prepare, prepare_code, {from, &ranges, &parts, &blocks, &taken}, 16, {op, tiled, act}, 0);
        if (tiled && op == MUL) make(rest, taken_code, {&packed, from, &taken, &y}, 28, matrix, 32);
        if (!tiled) {
            high = 16, wide = 1;
            while (wide < 8 && wide < m) wide *= 2;
            make(multiply, few_code, {&packed, from, &parts, &blocks, &y}, 28, with({wide}), 8 * wide * 16 * 4);
            return;
        }
        struct { uint32_t lanes, across, groups, up; } t{256, 4, 2, nvidia ? 4u : 2u};
        if (m <= 16) t = {128, 1, 1, 1};
        else if (m <= 32) t = {256, 2, 1, 2};
        else if (m <= 64) t = {256, nvidia ? 2u : 4u, nvidia ? 2u : 1u, 2};
        const uint32_t pad = nvidia ? 0 : 4;
        high = t.lanes / 32 / t.across * 16 * t.up;
        const uint32_t step = std::max(2u, t.lanes / high);  // so that every invocation has a block to decode
        wide = 16 * t.groups * t.across;
        const uint32_t want = nvidia ? 128 : m <= 16 ? 32 : 64;
        splits = std::min(divide_up(want, size_t(divide_up(n, high)) * divide_up(m, wide)), divide_up(k, 256));
        if (splits > 1) {
            part.alloc(device, splits * M * n * 4);
            make(add, add_code, {&part, &y}, 12, {}, 0);
        }
        make(multiply, tile_code, {&packed, &parts, &blocks, splits > 1 ? &part : &y}, 28,
             with({t.groups, t.across, t.up, pad, step, t.lanes}), 2 * high * (step * 16 + pad) * 4 + 2 * step * high * 12 + 256 * 4);
    }

    void run(int reps) {
        using lbb::vk::barrier;
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (gather) {
                gather->dispatch(cb, &k, 4, divide_up(k, 256), m);
                barrier(cb);
            }
            if (range) {
                range->dispatch(cb, &k, 4, m);
                barrier(cb);
            }
            if (prepare) {
                const struct { uint32_t k, m; float x_scale, x_zero; } push{k, m, x_scale, x_zero};
                prepare->dispatch(cb, &push, sizeof push, divide_up(k, 256), tiled ? divide_up(m, 16) * 16 : m);
                barrier(cb);
            }
            const uint32_t push[7] = {n, k, m, sections[0], sections[1], sections[2], sections[3]};
            multiply->dispatch(cb, push, sizeof push, divide_up(n, high), divide_up(m, wide), splits);
            if (add) {
                const uint32_t sizes[3] = {n, m, splits};
                barrier(cb);
                add->dispatch(cb, sizes, sizeof sizes, divide_up(n, 256), m);
            }
            if (rest) {
                barrier(cb);
                rest->dispatch(cb, push, sizeof push, divide_up(n, 256), divide_up(m, 16));
            }
        });
    }
    void read(const lbb_case& c) { y.read(lbb::output(c, "y", int64_t(m) * n), size_t(m) * n * 4); }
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
int lbb_hardware(int device, char* text, size_t n) { return lbb::vk::hardware(device, text, n); }
}
