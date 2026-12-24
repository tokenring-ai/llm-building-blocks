#include "vulkan.h"

#include <algorithm>

namespace {

#define SHADER(name) const uint32_t name##_code[] =
SHADER(rows)
#include "rows.spv.inc"
    ;
SHADER(floats)
#include "floats.spv.inc"
    ;
SHADER(prepare1)
#include "prepare1.spv.inc"
    ;
SHADER(prepare2)
#include "prepare2.spv.inc"
    ;
SHADER(tile1)
#include "tile1.spv.inc"
    ;
SHADER(tile2)
#include "tile2.spv.inc"
    ;
SHADER(add)
#include "add.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

uint32_t divide_up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }

// Whether float16 arithmetic keeps subnormal numbers.
bool has_halves(const lbb::vk::Device& d) {
    VkPhysicalDeviceFloatControlsProperties f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p.pNext = &f;
    vkGetPhysicalDeviceProperties2(d.physical, &p);
    return d.v12.shaderFloat16 && f.shaderDenormPreserveFloat16;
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

constexpr uint32_t F32 = 0, F16 = 1, BF16 = 30;
constexpr uint32_t FEW = 16;  // fewer rows are done in float32: the matrices' sums are less exact, which shows when few outputs cancel

struct State {
    lbb::vk::Device device;
    const uint32_t type, n, k, m;
    uint32_t high = 0, wide = 0, splits = 1;  // rows and tokens of a workgroup of the product
    Buffer W, x, y, parts, scales, part;
    std::unique_ptr<Pipeline> prepare, multiply, add;

    template <size_t N>
    void make(std::unique_ptr<Pipeline>& p, const uint32_t (&code)[N], const std::vector<const Buffer*>& buffers, uint32_t push,
              const std::vector<uint32_t>& constants, uint32_t shared) {
        // A driver may accept more shared memory than the device has, and hang.
        if (shared > device.properties.limits.maxComputeSharedMemorySize) throw lbb::Unavailable("not enough shared memory");
        p = std::make_unique<Pipeline>(device, code, sizeof code, buffers, push, constants, 32);
    }

    // Splits the columns until there are about `tiles` tiles.
    void split(uint32_t tiles) {
        splits = std::min(divide_up(tiles, size_t(divide_up(n, high)) * divide_up(m, wide)), divide_up(k, 256));
        if (splits > 1) part.alloc(device, size_t(splits) * m * n * 4);
    }

    State(const lbb_case& c, int index)
        : device(index), type(uint32_t(lbb::param(c, "type"))), n(uint32_t(lbb::param(c, "n"))), k(uint32_t(lbb::param(c, "k"))),
          m(uint32_t(lbb::param(c, "m"))) {
        const std::string op = c.op;
        const bool rounded = op == "mul_bf16";
        if (!rounded && op != "mul") throw lbb::Unsupported("no operation " + op);
        if (type != BF16 && (rounded || (type != F32 && type != F16))) throw lbb::Unsupported("type 30 (bfloat16), and for mul 0 (float32) or 1 (float16)");
        if (n < 1 || k < 1 || m < 1) throw lbb::Unsupported("nothing to multiply");
        if (m > 65520 || n > 4194240 || k > 16776960) throw lbb::Unsupported("at most 65,520 tokens, 4,194,240 rows and 16,776,960 columns");
        const size_t bytes = size_t(n) * k * (type == F32 ? 4 : 2), M = m;
        if (bytes > 0xfffffff0u || M * k > 0x3ffffffcu || M * n > 0x3ffffffcu) throw lbb::Unsupported("a matrix of 4 GiB");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!has_halves(device)) throw lbb::Unavailable("no float16 arithmetic that keeps subnormal numbers");
        std::vector<uint8_t> padded((bytes + 11) / 4 * 4);
        std::memcpy(padded.data(), lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        W.load(device, padded.data(), padded.size());
        x.load(device, lbb::input(c, "x", int64_t(M * k)), M * k * 4);
        y.alloc(device, M * n * 4);

        // Every choice below is measured on an RTX 4070 and a Radeon 8060S.
        const bool nvidia = device.properties.vendorID == 0x10de;
        const bool matrices = type != F32 && n >= FEW && has_matrices(device);
        if (m <= 8) {
            wide = 1;
            while (wide < m) wide *= 2;
            const uint32_t rows = n > 1000000 ? 8 : wide == 1 && nvidia ? 2 : wide == 8 ? 4 : 8, shared = 8192;  // at most 65,535 workgroups
            high = 8 * rows;
            make(multiply, rows_code, {&W, &x, &y}, 12, {type, k & 1, k % 16 != 0, rounded, wide, rows, shared, nvidia}, shared * 4);
            return;
        }
        if (!matrices) {
            const uint32_t groups = m <= 16 ? 1 : m <= 32 ? 2 : 4, up = m > (nvidia ? 16 : 64) ? 2 : 1, depth = 32;
            high = 64 * up, wide = 16 * groups;
            split(256);
            make(multiply, floats_code, {&W, &x, splits > 1 ? &part : &y}, 12, {type, k & 1, k % depth != 0, rounded, up, groups, depth},
                 depth * (high / 4 + 1) * 16 + depth * (wide + 1) * 4);
        } else {
            struct { uint32_t lanes, across, groups, up; } t{256, 4, 2, nvidia ? 4u : 2u};
            if (m <= 16) t = {128, 1, 1, 1};
            else if (m <= 32) t = {256, 2, 1, 2};
            else if (m <= 64) t = {256, nvidia ? 2u : 4u, nvidia ? 2u : 1u, 2};
            const uint32_t pad = nvidia ? 0 : 4, step = 2;
            high = t.lanes / 32 / t.across * 16 * t.up, wide = 16 * t.groups * t.across;
            split(nvidia ? 128 : m <= 16 ? 32 : 64);
            const size_t segments = size_t(divide_up(m, 16)) * divide_up(k, 128);
            parts.alloc(device, segments * 4096 * (rounded ? 1 : 2));
            scales.alloc(device, segments * 64);
            if (rounded) make(prepare, prepare1_code, {&x, &parts, &scales}, 8, {}, 32);
            else make(prepare, prepare2_code, {&x, &parts, &scales}, 8, {}, 32);
            const std::vector<const Buffer*> buffers{&W, &parts, &scales, splits > 1 ? &part : &y};
            const std::vector<uint32_t> constants{type, k & 1, k % 32 != 0, t.groups, t.across, t.up, pad, step, t.lanes};
            const uint32_t shared = 2 * high * (step * 16 + pad) * 4 + 2 * high * 4 + 256 * 4;
            if (rounded) make(multiply, tile1_code, buffers, 12, constants, shared);
            else make(multiply, tile2_code, buffers, 12, constants, shared);
        }
        if (splits > 1) make(add, add_code, {&part, &y}, 12, {}, 0);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (prepare) {
                const uint32_t push[2] = {k, m};
                prepare->dispatch(cb, push, sizeof push, divide_up(k, 256), divide_up(m, 16) * 16);
                lbb::vk::barrier(cb);
            }
            const uint32_t push[3] = {n, k, m};
            multiply->dispatch(cb, push, sizeof push, divide_up(n, high), divide_up(m, wide), splits);
            if (add) {
                const uint32_t sizes[3] = {n, m, splits};
                lbb::vk::barrier(cb);
                add->dispatch(cb, sizes, sizeof sizes, divide_up(n, 256), m);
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
