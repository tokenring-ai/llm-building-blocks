#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t row8_code[] =
#include "row8.spv.inc"
    ;
const uint32_t row12_code[] =
#include "row12.spv.inc"
    ;
const uint32_t rounded8_code[] =
#include "rounded8.spv.inc"
    ;
const uint32_t rounded12_code[] =
#include "rounded12.spv.inc"
    ;
const uint32_t digits8_1_code[] =
#include "digits8_1.spv.inc"
    ;
const uint32_t digits12_1_code[] =
#include "digits12_1.spv.inc"
    ;
const uint32_t digits_3_code[] =
#include "digits_3.spv.inc"
    ;
const uint32_t tile8_1_code[] =
#include "tile8_1.spv.inc"
    ;
const uint32_t tile12_1_code[] =
#include "tile12_1.spv.inc"
    ;
const uint32_t tile8_3_code[] =
#include "tile8_3.spv.inc"
    ;
const uint32_t tile12_3_code[] =
#include "tile12_3.spv.inc"
    ;
const uint32_t add_code[] =
#include "add.spv.inc"
    ;
const uint32_t taken8_code[] =
#include "taken8.spv.inc"
    ;
const uint32_t taken12_code[] =
#include "taken12.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

struct Code {
    const uint32_t* words;
    size_t bytes;
};
#define CODE(NAME) Code{NAME##_code, sizeof NAME##_code}

uint32_t divide_up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }

// The depth of the signed 8-bit cooperative matrices of 16 x depth by depth x 16; 0 if there are none.
uint32_t matrix_depth(const lbb::vk::Device& d) {
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel || !d.v12.shaderInt8) return 0;
    const auto list = PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        vkGetInstanceProcAddr(d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t n = 0, depth = 0;
    if (!list || list(d.physical, &n, nullptr) != VK_SUCCESS) return 0;
    std::vector<VkCooperativeMatrixPropertiesKHR> all(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    list(d.physical, &n, all.data());
    for (const auto& p : all)
        if (p.MSize == 16 && p.NSize == 16 && (p.KSize == 16 || p.KSize == 32) && p.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
            p.BType == VK_COMPONENT_TYPE_SINT8_KHR && p.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
            p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR && p.scope == VK_SCOPE_SUBGROUP_KHR && !p.saturatingAccumulation)
            depth = std::max(depth, p.KSize);
    return depth;
}

constexpr uint32_t ROW_GROUPS = 32768;  // workgroups along x; more go along z
constexpr uint32_t TILE_MIN = 3;         // tokens from which tiles are faster
constexpr uint32_t TILES = 128;          // the columns are split until there are about this many tiles

struct State {
    lbb::vk::Device device;
    bool q8, tiled;
    uint32_t type, n, k, m, digits, groups = 1, across = 1, high = 2, step = 2, splits = 1;
    Buffer W, x, y, codes, scales, taken, part;
    std::unique_ptr<Pipeline> round, multiply, add, rest;

    State(const lbb_case& c, int index)
        : device(index), q8(!std::strcmp(c.op, "mul_q8")), type(uint32_t(lbb::param(c, "type"))), n(uint32_t(lbb::param(c, "n"))),
          k(uint32_t(lbb::param(c, "k"))), m(uint32_t(lbb::param(c, "m"))), digits(q8 ? 1 : 3) {
        if (!q8 && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (type != 8 && type != 12) throw lbb::Unsupported("type 8 (Q8_0) or 12 (Q4_K)");
        if (k < 1 || k % (type == 8 ? 32 : 256)) throw lbb::Unsupported("k is not a whole number of blocks");
        if (m > 65520) throw lbb::Unsupported("at most 65,520 tokens");
        const size_t bytes = size_t(n) * (type == 8 ? k / 32 * 34 : k / 256 * 144), M = m;
        if (bytes > 0xfffffff0u) throw lbb::Unsupported("a matrix of 4 GiB or more");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        std::vector<uint8_t> padded((bytes + 15) / 16 * 16);
        std::memcpy(padded.data(), lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        W.load(device, padded.data(), padded.size());
        x.load(device, lbb::input(c, "x", int64_t(M * k)), M * k * 4);
        y.alloc(device, M * n * 4);
        const auto make = [&](std::unique_ptr<Pipeline>& p, Code code, const std::vector<const Buffer*>& buffers, uint32_t push,
                              const std::vector<uint32_t>& constants, uint32_t subgroup) {
            p = std::make_unique<Pipeline>(device, code.words, code.bytes, buffers, push, constants, subgroup);
        };
        const uint32_t depth = m >= TILE_MIN ? matrix_depth(device) : 0;
        tiled = depth > 0;
        if (!tiled) {
            if (q8) {
                codes.alloc(device, M * k * 4);
                make(round, type == 8 ? CODE(rounded8) : CODE(rounded12), {&x, &codes}, 8, {}, 32);
            }
            make(multiply, type == 8 ? CODE(row8) : CODE(row12), {&W, q8 ? &codes : &x, &y}, 8, {}, 32);
            return;
        }
        // Measured. NVIDIA gains from tall tiles and long reads (Q8_0's rows leave its cache first); on AMD's GPUs
        // tiles with more shared memory do not run side by side.
        const bool nvidia = device.properties.vendorID == 0x10de;
        groups = m <= 16 ? 1 : 2;
        across = m <= 32 ? 1 : 2;
        high = nvidia && m > 32 ? 4 : 2;
        step = (nvidia ? type == 8 : m > 32) ? 4 : 2;
        const uint32_t tiles = divide_up(n, 64 * high / across) * divide_up(m, 16 * groups * across), most = divide_up(k, 256);
        splits = std::min(divide_up(TILES, tiles), most);
        while (most % splits) ++splits;  // equal shares
        const size_t blocks = size_t(divide_up(m, 16)) * (k / 32);
        codes.alloc(device, blocks * digits * 512);
        scales.alloc(device, blocks * 128);
        if (splits > 1) {
            part.alloc(device, splits * M * n * 4);
            make(add, CODE(add), {&part, &y}, 12, {}, 0);
        }
        if (q8) {
            make(round, type == 8 ? CODE(digits8_1) : CODE(digits12_1), {&x, &codes, &scales}, 8, {}, 32);
        } else {
            taken.alloc(device, size_t(divide_up(m, 16)) * (k / 32) * 64);
            make(round, CODE(digits_3), {&x, &codes, &scales, &taken}, 8, {}, 32);
            make(rest, type == 8 ? CODE(taken8) : CODE(taken12), {&W, &x, &taken, &y}, 12, {}, 32);
        }
        make(multiply, type == 8 ? q8 ? CODE(tile8_1) : CODE(tile8_3) : q8 ? CODE(tile12_1) : CODE(tile12_3),
             {&W, &codes, &scales, splits > 1 ? &part : &y}, 12, {depth, groups, across, high, step}, 32);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (round) {
                const uint32_t push[2] = {k, m};
                round->dispatch(cb, push, sizeof push, divide_up(k, 256), divide_up(m, 16) * 16);
                lbb::vk::barrier(cb);
            }
            const uint32_t push[3] = {n, k, m};
            if (!tiled) {
                const uint32_t all = divide_up(n, 8), wide = std::min(all, ROW_GROUPS);
                multiply->dispatch(cb, push, 8, wide, m, divide_up(all, wide));
                return;
            }
            multiply->dispatch(cb, push, sizeof push, divide_up(n, 64 * high / across), divide_up(m, 16 * groups * across), splits);
            if (splits > 1) {
                lbb::vk::barrier(cb);
                const uint32_t sum[3] = {n, m, splits};
                add->dispatch(cb, sum, sizeof sum, divide_up(n, 256), m);
            }
            if (rest) {
                lbb::vk::barrier(cb);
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
