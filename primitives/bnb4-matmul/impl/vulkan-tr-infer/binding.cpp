#include "strips.h"
#include "vulkan.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

namespace bn = bnb4_matmul;

#define SHADER(name) const uint32_t name##_code[] =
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

struct State {
    lbb::vk::Device device;
    bn::Layout l;
    const uint32_t n, k, m;
    bool rounded, tiled = false;                 // mul_f16; on cooperative matrices
    uint32_t high = 0, wide = 0, splits = 1;  // rows and tokens of a workgroup of the product
    struct { uint32_t n, k, m, scales, codes; float most, least; } push{};
    Buffer packed, x, ranges, parts, blocks, taken, part, y;
    std::unique_ptr<Pipeline> range, prepare, multiply, add, rest;

    template <size_t N>
    void make(std::unique_ptr<Pipeline>& p, const uint32_t (&code)[N], const std::vector<const Buffer*>& buffers, uint32_t push,
              const std::vector<uint32_t>& constants, uint32_t shared) {
        // A driver may accept more shared memory than the device has, and hang.
        if (shared > device.properties.limits.maxComputeSharedMemorySize) throw lbb::Unavailable("not enough shared memory");
        p = std::make_unique<Pipeline>(device, code, sizeof code, buffers, push, constants, 32);
    }

    State(const lbb_case& c, int index)
        : device(index), n(uint32_t(lbb::param(c, "n"))), k(uint32_t(lbb::param(c, "k"))), m(uint32_t(lbb::param(c, "m"))) {
        rounded = !std::strcmp(c.op, "mul_f16");
        if (!rounded && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        l = {int(n), int(k), int(lbb::param(c, "block"))};
        if (!bn::supported(l)) throw lbb::Unsupported("`block` must be a power of two from 32 on that divides k");
        if (m < 1 || m > 65520 || n > 1048560 || k > 16776960) throw lbb::Unsupported("at most 65,520 tokens, 1,048,560 rows and 16,776,960 columns");
        const bn::Strips s(l);
        const size_t N = n, M = m;
        if (s.bytes > 0xfffffff0u || M * k > 0x3fffffffu || M * n > 0x3fffffffu) throw lbb::Unsupported("a matrix of 4 GiB");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const float* table = lbb::input(c, "code", 16);
        push = {n, k, m, uint32_t(s.scales / 4), uint32_t(s.codes / 4), 0.f, 3.4e38f};
        for (int i = 0; i < 16; ++i)
            if (const float size = std::fabs(table[i]); size > 0) push.most = std::max(push.most, size), push.least = std::min(push.least, size);
        std::vector<uint8_t> strips(s.bytes);
        bn::pack(l, table, lbb::input<uint8_t>(c, "W", int64_t(N * k / 2)), lbb::input(c, "absmax", int64_t(N * (k / l.block))), strips.data());
        packed.load(device, strips.data(), strips.size());
        x.load(device, lbb::input(c, "x", int64_t(M * k)), M * k * 4);
        y.alloc(device, M * n * 4);

        const bool nvidia = device.properties.vendorID == 0x10de;
        const bool matrices = has_halves(device) && has_matrices(device);
        if (rounded && !matrices) throw lbb::Unavailable("mul_f16 needs float16 cooperative matrices of 16 x 16 with float32 results");
        const uint32_t block = uint32_t(l.block);
        tiled = matrices && (rounded || m > (nvidia ? 16 : 32));
        if (!tiled) {
            high = 16, wide = 1;
            while (wide < 8 && wide < m) wide *= 2;
            make(multiply, few_code, {&packed, &x, &y}, sizeof push, {block, rounded, wide}, 2048 + 8 * wide * 16 * 4);
            return;
        }
        const size_t groups16 = divide_up(M, 16);
        parts.alloc(device, groups16 * (k / 32) * 1024 * (rounded ? 1 : 2));
        blocks.alloc(device, groups16 * (k / 32) * 128);
        ranges.alloc(device, M * 8);
        taken.alloc(device, rounded ? 4 : groups16 * (k / 32) * 64);
        if (rounded) make(range, range_code, {&x, &ranges}, 4, {}, 64);
        else make(rest, taken_code, {&packed, &x, &taken, &y}, sizeof push, {block, rounded}, 32);
        make(prepare, prepare_code, {&x, &ranges, &parts, &blocks, &taken}, 8, {rounded}, 0);
        // Of mul a decoded step takes twice the memory, too much for 256 lanes.
        struct { uint32_t lanes, across, groups, up; } t{256, 4, 2, nvidia ? 4u : 2u};
        if (m <= 16) t = {128, 1, 1, 1};
        else if (!rounded) t = m <= 32 ? decltype(t){128, 2, 1, 2} : m <= 64 ? decltype(t){128, 2, 2, 2} : decltype(t){128, 4, 2, 4};
        else if (m <= 32) t = {256, 2, 1, 2};
        else if (m <= 64) t = {256, nvidia ? 2u : 4u, nvidia ? 2u : 1u, 2};
        const uint32_t pad = nvidia ? 0 : 4;
        high = t.lanes / 32 / t.across * 16 * t.up;
        const uint32_t step = std::max(2u, t.lanes / high);  // so that every invocation has a block to decode
        wide = 16 * t.groups * t.across;
        const uint32_t want = rounded ? 128 : 256;
        splits = std::min(divide_up(want, size_t(divide_up(n, high)) * divide_up(m, wide)), divide_up(k, 256));
        if (splits > 1) {
            part.alloc(device, splits * M * n * 4);
            make(add, add_code, {&part, &y}, 12, {}, 0);
        }
        make(multiply, tile_code, {&packed, &parts, &blocks, splits > 1 ? &part : &y}, sizeof push,
             {block, rounded, t.groups, t.across, t.up, pad, step, t.lanes},
             (rounded ? 2 : 4) * high * (step * 16 + pad) * 4 + 2 * step * high * 4 + 256 * 4);
    }

    void run(int reps) {
        using lbb::vk::barrier;
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (range) {
                range->dispatch(cb, &k, 4, m);
                barrier(cb);
            }
            if (prepare) {
                const uint32_t sizes[2] = {k, m};
                prepare->dispatch(cb, sizes, sizeof sizes, divide_up(k, 256), divide_up(m, 16) * 16);
                barrier(cb);
            }
            multiply->dispatch(cb, &push, sizeof push, divide_up(n, high), divide_up(m, wide), splits);
            if (add) {
                const uint32_t sizes[3] = {n, m, splits};
                barrier(cb);
                add->dispatch(cb, sizes, sizeof sizes, divide_up(n, 256), m);
            }
            if (rest) {
                barrier(cb);
                rest->dispatch(cb, &push, sizeof push, divide_up(n, 256), divide_up(m, 16));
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
