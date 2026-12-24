#include "vulkan.h"

#include <algorithm>

#include "tables.h"

namespace {

const uint32_t digits1_code[] =
#include "digits1.spv.inc"
    ;
const uint32_t digits3_code[] =
#include "digits3.spv.inc"
    ;
const uint32_t halves1_code[] =
#include "halves1.spv.inc"
    ;
const uint32_t halves2_code[] =
#include "halves2.spv.inc"
    ;
const uint32_t add_code[] =
#include "add.spv.inc"
    ;
const uint32_t rows1_16_code[] =
#include "rows1_16.spv.inc"
    ;
const uint32_t rows3_16_code[] =
#include "rows3_16.spv.inc"
    ;
const uint32_t tile2_16_code[] =
#include "tile2_16.spv.inc"
    ;
const uint32_t rows1_17_code[] =
#include "rows1_17.spv.inc"
    ;
const uint32_t rows3_17_code[] =
#include "rows3_17.spv.inc"
    ;
const uint32_t tile2_17_code[] =
#include "tile2_17.spv.inc"
    ;
const uint32_t rows1_18_code[] =
#include "rows1_18.spv.inc"
    ;
const uint32_t rows3_18_code[] =
#include "rows3_18.spv.inc"
    ;
const uint32_t tile2_18_code[] =
#include "tile2_18.spv.inc"
    ;
const uint32_t rows1_21_code[] =
#include "rows1_21.spv.inc"
    ;
const uint32_t rows3_21_code[] =
#include "rows3_21.spv.inc"
    ;
const uint32_t tile2_21_code[] =
#include "tile2_21.spv.inc"
    ;
const uint32_t rows1_22_code[] =
#include "rows1_22.spv.inc"
    ;
const uint32_t rows3_22_code[] =
#include "rows3_22.spv.inc"
    ;
const uint32_t tile2_22_code[] =
#include "tile2_22.spv.inc"
    ;
const uint32_t rows1_23_code[] =
#include "rows1_23.spv.inc"
    ;
const uint32_t rows3_23_code[] =
#include "rows3_23.spv.inc"
    ;
const uint32_t tile2_23_code[] =
#include "tile2_23.spv.inc"
    ;
const uint32_t three16_code[] =
#include "three16.spv.inc"
    ;
const uint32_t bytes16_code[] =
#include "bytes16.spv.inc"
    ;
const uint32_t three17_code[] =
#include "three17.spv.inc"
    ;
const uint32_t bytes17_code[] =
#include "bytes17.spv.inc"
    ;
const uint32_t three18_code[] =
#include "three18.spv.inc"
    ;
const uint32_t bytes18_code[] =
#include "bytes18.spv.inc"
    ;
const uint32_t three21_code[] =
#include "three21.spv.inc"
    ;
const uint32_t bytes21_code[] =
#include "bytes21.spv.inc"
    ;
const uint32_t three22_code[] =
#include "three22.spv.inc"
    ;
const uint32_t bytes22_code[] =
#include "bytes22.spv.inc"
    ;
const uint32_t three23_code[] =
#include "three23.spv.inc"
    ;
const uint32_t bytes23_code[] =
#include "bytes23.spv.inc"
    ;
const uint32_t halves1_17_code[] =
#include "halves1_17.spv.inc"
    ;
const uint32_t halves1_22_code[] =
#include "halves1_22.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

struct Code {
    const uint32_t* words;
    size_t bytes;
};
#define CODE(NAME) Code{NAME##_code, sizeof NAME##_code}

uint32_t divide_up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }

// The depth of the cooperative matrices of 16 x depth by depth x 16 with 32-bit sums: signed 8-bit or float16. 0 if there are none.
uint32_t matrix_depth(const lbb::vk::Device& d, bool halves) {
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel || !(halves ? d.v12.shaderFloat16 : d.v12.shaderInt8)) return 0;
    const auto list = PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        vkGetInstanceProcAddr(d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t n = 0, depth = 0;
    if (!list || list(d.physical, &n, nullptr) != VK_SUCCESS) return 0;
    std::vector<VkCooperativeMatrixPropertiesKHR> all(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    list(d.physical, &n, all.data());
    const auto in = halves ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_SINT8_KHR;
    const auto out = halves ? VK_COMPONENT_TYPE_FLOAT32_KHR : VK_COMPONENT_TYPE_SINT32_KHR;
    for (const auto& p : all)
        if (p.MSize == 16 && p.NSize == 16 && (p.KSize == 16 || (p.KSize == 32 && !halves)) && p.AType == in && p.BType == in &&
            p.CType == out && p.ResultType == out && p.scope == VK_SCOPE_SUBGROUP_KHR && !p.saturatingAccumulation)
            depth = std::max(depth, p.KSize);
    return depth;
}

struct Format {
    uint32_t type, bytes;     // of a block of 256 columns
    bool two;                 // scales for 32 columns
    Code rows1, rows3, tile2, tile3, bytes1, halves1;
};
const Format FORMATS[] = {
    {iq_tables::IQ2_XXS, 66, false, CODE(rows1_16), CODE(rows3_16), CODE(tile2_16), CODE(three16), CODE(bytes16), {}},
    {iq_tables::IQ2_XS, 74, true, CODE(rows1_17), CODE(rows3_17), CODE(tile2_17), CODE(three17), CODE(bytes17), CODE(halves1_17)},
    {iq_tables::IQ3_XXS, 98, false, CODE(rows1_18), CODE(rows3_18), CODE(tile2_18), CODE(three18), CODE(bytes18), {}},
    {iq_tables::IQ3_S, 110, false, CODE(rows1_21), CODE(rows3_21), CODE(tile2_21), CODE(three21), CODE(bytes21), {}},
    {iq_tables::IQ2_S, 82, true, CODE(rows1_22), CODE(rows3_22), CODE(tile2_22), CODE(three22), CODE(bytes22), CODE(halves1_22)},
    {iq_tables::IQ4_XS, 136, false, CODE(rows1_23), CODE(rows3_23), CODE(tile2_23), CODE(three23), CODE(bytes23), {}},
};
const Format& format(uint32_t type) {
    for (const Format& f : FORMATS)
        if (f.type == type) return f;
    throw lbb::Unsupported("an IQ type: 16, 17, 18, 21, 22 or 23");
}

constexpr uint32_t TILE_MIN = 2;  // tokens from which tiles are faster
constexpr uint32_t TILES = 128;   // the columns are split until there are about this many tiles

// The bytes of shared memory that matmul_tile.comp declares. A driver may accept more than the device has, and hang.
uint32_t shared_bytes(uint32_t table, bool halves, uint32_t rows, uint32_t step, uint32_t pad) {
    return 4 * table + 2 * rows * (step * (halves ? 16 : 8) + pad) * 4 + 2 * step * rows * 8 + 256 * 4;
}

struct State {
    lbb::vk::Device device;
    const bool q8;
    const Format& f;
    bool tiled;
    uint32_t n, k, m, groups = 1, across = 1, high = 2, step = 2, splits = 1;
    Buffer W, table, x, y, codes, scales, part;
    std::unique_ptr<Pipeline> round, multiply, add;

    State(const lbb_case& c, int index)
        : device(index), q8(!std::strcmp(c.op, "mul_q8")), f(format(uint32_t(lbb::param(c, "type")))), n(uint32_t(lbb::param(c, "n"))),
          k(uint32_t(lbb::param(c, "k"))), m(uint32_t(lbb::param(c, "m"))) {
        if (!q8 && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (n < 1 || m < 1 || k < 1 || k % 256) throw lbb::Unsupported("k is not a whole number of blocks");
        if (m > 65520) throw lbb::Unsupported("at most 65,520 tokens");
        const size_t bytes = size_t(n) * (k / 256) * f.bytes, M = m;
        if (bytes > 0xfffffff0u) throw lbb::Unsupported("a matrix of 4 GiB or more");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        std::vector<uint8_t> padded((bytes + 7) / 4 * 4);
        std::memcpy(padded.data(), lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        W.load(device, padded.data(), padded.size());
        const std::vector<uint32_t> words = iq_tables::bytes(f.type);
        table.load(device, words.data(), words.size() * 4);
        x.load(device, lbb::input(c, "x", int64_t(M * k)), M * k * 4);
        y.alloc(device, M * n * 4);
        const auto make = [&](std::unique_ptr<Pipeline>& p, Code code, const std::vector<const Buffer*>& buffers, uint32_t push,
                              const std::vector<uint32_t>& constants, uint32_t subgroup) {
            p = std::make_unique<Pipeline>(device, code.words, code.bytes, buffers, push, constants, subgroup);
        };
        const bool nvidia = device.properties.vendorID == 0x10de;  // what depends on it is measured
        // `mul` has two float16 digits or three 8-bit ones, which take less shared memory and more products.
        // 8-bit matrices that are 32 deep cannot serve two scales.
        bool halves = !q8 && !nvidia && m > 32;
        uint32_t depth = m >= TILE_MIN ? matrix_depth(device, halves) : 0;
        if (!halves && (depth == 0 || (f.two && depth == 32))) halves = true, depth = m >= TILE_MIN ? matrix_depth(device, true) : 0;
        tiled = depth > 0;
        const size_t blocks = size_t(divide_up(m, 16)) * (k / 32);
        const uint32_t digits = q8 ? 1 : tiled && halves ? 2 : 3;
        codes.alloc(device, blocks * digits * (tiled && halves ? 1024 : 512));
        scales.alloc(device, blocks * 64);
        make(round, !tiled ? q8 ? CODE(digits1) : CODE(digits3) : !q8 ? halves ? CODE(halves2) : CODE(digits3) : halves ? CODE(halves1) : CODE(digits1),
             {&x, &codes, &scales}, 8, {}, 32);
        if (!tiled) {
            make(multiply, q8 ? f.rows1 : f.rows3, {&W, &table, &codes, &scales, &y}, 8, {}, 32);
            return;
        }
        groups = m <= 16 ? 1 : 2;
        across = m <= 32 ? 1 : 2;
        high = nvidia && m > 32 ? 4 : 2;
        step = nvidia ? 1 : 2;  // 64 * high / across * step is at least 128
        const uint32_t pad = nvidia ? 0 : 4;
        if (shared_bytes(uint32_t(words.size()), halves, 64 * high / across, step, pad) > device.properties.limits.maxComputeSharedMemorySize)
            throw lbb::Unavailable("not enough shared memory");
        const uint32_t tiles = divide_up(n, 64 * high / across) * divide_up(m, 16 * groups * across), most = k / 256;
        splits = std::min(divide_up(TILES, tiles), most);
        while (most % splits) ++splits;  // equal shares
        if (splits > 1) {
            part.alloc(device, splits * M * n * 4);
            make(add, CODE(add), {&part, &y}, 12, {}, 0);
        }
        make(multiply, !q8 ? halves ? f.tile2 : f.tile3 : halves ? f.halves1 : f.bytes1, {&W, &table, &codes, &scales, splits > 1 ? &part : &y}, 12,
             {depth, groups, across, high, step, pad}, 32);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            const uint32_t size[2] = {k, m};
            round->dispatch(cb, size, sizeof size, k / 256, tiled ? divide_up(m, 16) * 16 : m);
            lbb::vk::barrier(cb);
            const uint32_t push[3] = {n, k, m};
            if (!tiled) {
                multiply->dispatch(cb, push, 8, divide_up(n, 64), m);
                return;
            }
            multiply->dispatch(cb, push, sizeof push, divide_up(n, 64 * high / across), divide_up(m, 16 * groups * across), splits);
            if (splits > 1) {
                lbb::vk::barrier(cb);
                const uint32_t sum[3] = {n, m, splits};
                add->dispatch(cb, sum, sizeof sum, divide_up(n, 256), m);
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
