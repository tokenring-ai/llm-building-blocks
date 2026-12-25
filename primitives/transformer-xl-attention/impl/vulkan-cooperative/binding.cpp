#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t prepare_code[] =
#include "prepare.spv.inc"
    ;
const uint32_t attend_code[] =
#include "attend.spv.inc"
    ;
const uint32_t merge_code[] =
#include "merge.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

uint32_t divide_up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }

// Whether attend.comp can run: float16 cooperative matrices of 16 x 16 x 16 with float32 results, and float16 arithmetic
// that keeps subnormal numbers.
bool has_matrices(const lbb::vk::Device& d) {
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel || !d.v12.shaderFloat16) return false;
    VkPhysicalDeviceFloatControlsProperties f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &f;
    vkGetPhysicalDeviceProperties2(d.physical, &p2);
    if (!f.shaderDenormPreserveFloat16) return false;
    const auto list = PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        vkGetInstanceProcAddr(d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t n = 0;
    if (!list || list(d.physical, &n, nullptr) != VK_SUCCESS) return false;
    std::vector<VkCooperativeMatrixPropertiesKHR> all(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    list(d.physical, &n, all.data());
    for (const auto& p : all)
        if (p.MSize == 16 && p.NSize == 16 && p.KSize == 16 && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.scope == VK_SCOPE_SUBGROUP_KHR)
            return true;
    return false;
}

// The shared memory of attend.comp in bytes; its arrays, in their order.
uint32_t shared_bytes(uint32_t wide, uint32_t subgroups, uint32_t step) {
    return 4 * (subgroups * 16 * (step + 4) + subgroups * 16 * (step + 16) + subgroups / wide * 32 * (step / 2 + 4) + subgroups * 48 + 256);
}

struct Sizes {  // as in prepare.comp
    int32_t n, valid;
    uint32_t heads, groups, pos_groups;
};
struct Walk {  // as in attend.comp
    uint32_t n, valid, heads, piece, pieces;
    float scale;
};

struct State {
    lbb::vk::Device device;
    Sizes sizes{};
    Walk push{};
    uint32_t n, heads, dim, tiles;
    Buffer q, k, v, pos, u, v_bias, y, parts, lifts, part, head;
    std::unique_ptr<Pipeline> prepare, attend, merge;

    State(const lbb_case& c, int index) : device(index) {
        if (std::strcmp(c.op, "attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const auto& limits = device.properties.limits;
        const size_t most = limits.maxStorageBufferRange;
        const auto in = [&](Buffer& b, const char* name, size_t n) {
            if (n * 4 > most) throw lbb::Unsupported("too large for a storage buffer");
            b.load(device, lbb::input(c, name, int64_t(n)), n * 4);
        };
        n = p("n"), heads = p("heads"), dim = p("dim");
        const uint32_t valid = p("valid");
        if (dim < 1 || dim > 256) throw lbb::Unsupported("heads of 1 to 256 channels");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!has_matrices(device)) throw lbb::Unavailable("no float16 cooperative matrices of 16 x 16 with float32 results, or no subnormal float16 numbers");
        const bool nvidia = device.properties.vendorID == 0x10de;
        const uint32_t cut = divide_up(dim, 16), wide = cut <= (nvidia ? 8 : 4) ? 1 : cut <= 8 ? 2 : 4, blocks = divide_up(cut, wide), width = 16 * blocks * wide;
        const uint32_t step = 16, subgroups = wide;
        if (shared_bytes(wide, subgroups, step) > limits.maxComputeSharedMemorySize || 32 * subgroups > limits.maxComputeWorkGroupInvocations ||
            std::max(32 * subgroups, width) > limits.maxComputeWorkGroupSize[0])
            throw lbb::Unavailable("not enough shared memory, or too small workgroups");

        const uint32_t groups = divide_up(n, 16);
        sizes = {int32_t(n), int32_t(valid), heads, groups, 2 * ((n - 1) / 16) + 2};
        tiles = divide_up(groups, subgroups / wide);
        const size_t row = size_t(heads) * dim, count = n * row, all = heads * (size_t(4) * groups + sizes.pos_groups);
        if (all * 16 * width * 4 > most) throw lbb::Unsupported("too large for a storage buffer");
        in(q, "q", count);
        in(k, "k", count);
        in(v, "v", count);
        in(pos, "pos", (2 * size_t(n) - 1) * row);
        in(u, "u", row);
        in(v_bias, "v_bias", row);
        y.alloc(device, count * 4);
        parts.alloc(device, all * 16 * width * 4);
        lifts.alloc(device, all * 16 * 4);

        // The keys are cut into pieces until there is work for the whole GPU.
        const uint32_t wanted = nvidia ? 368 : 320, least = 64, most_keys = 4096;  // subgroups; keys of a piece, of which more in one sum would cost accuracy
        const uint32_t keys = std::max(valid, 1u), pieces = std::max(std::min(divide_up(wanted, size_t(groups) * heads * wide), divide_up(keys, least)), divide_up(keys, most_keys));
        const uint32_t piece = divide_up(divide_up(keys, pieces), 32) * 32;
        push = {n, valid, heads, piece, divide_up(keys, piece), float(lbb::param(c, "scale") * 1.4426950408889634)};
        const bool several = push.pieces > 1;
        if (several && push.pieces * count * 4 > most) throw lbb::Unsupported("too large for a storage buffer");
        if (several) part.alloc(device, push.pieces * count * 4);
        head.alloc(device, several ? push.pieces * size_t(n) * heads * 8 : 8);

        prepare = std::make_unique<Pipeline>(device, prepare_code, sizeof prepare_code,
                                             std::vector<const Buffer*>{&q, &k, &v, &pos, &u, &v_bias, &parts, &lifts}, uint32_t(sizeof sizes),
                                             std::vector<uint32_t>{dim, width});
        attend = std::make_unique<Pipeline>(device, attend_code, sizeof attend_code, std::vector<const Buffer*>{&parts, &lifts, several ? &part : &y, &head},
                                            uint32_t(sizeof push), std::vector<uint32_t>{dim, blocks, wide, subgroups, step, 32 * subgroups}, 32);
        if (several)
            merge = std::make_unique<Pipeline>(device, merge_code, sizeof merge_code, std::vector<const Buffer*>{&part, &head, &y}, 12);
    }

    void run(int reps) {
        // `all` workgroups, as many in a row as Vulkan allows
        const auto line = [](const Pipeline& p, VkCommandBuffer cb, const void* push, uint32_t bytes, uint32_t all) {
            const uint32_t x = std::min(all, 32768u);
            p.dispatch(cb, push, bytes, x, 1, divide_up(all, x));
        };
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            line(*prepare, cb, &sizes, sizeof sizes, heads * (4 * sizes.groups + sizes.pos_groups));
            lbb::vk::barrier(cb);
            attend->dispatch(cb, &push, sizeof push, tiles, heads, push.pieces);
            if (!merge) return;
            lbb::vk::barrier(cb);
            const uint32_t rows = n * heads, merged[3] = {rows, dim, push.pieces};
            line(*merge, cb, merged, sizeof merged, divide_up(rows, 256 / dim));
        });
    }
    void read(const lbb_case& c) {
        const size_t count = size_t(n) * heads * dim;
        y.read(lbb::output(c, "y", int64_t(count)), count * 4);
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
int lbb_hardware(int device, char* text, size_t n) { return lbb::vk::hardware(device, text, n); }
}
