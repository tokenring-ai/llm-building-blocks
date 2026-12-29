#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t route_code[] =
#include "route.spv.inc"
    ;
const uint32_t group_code[] =
#include "group.spv.inc"
    ;
const uint32_t digits_first_code[] =
#include "digits_first.spv.inc"
    ;
const uint32_t digits_down_code[] =
#include "digits_down.spv.inc"
    ;
const uint32_t row8_code[] =
#include "row8.spv.inc"
    ;
const uint32_t row12_code[] =
#include "row12.spv.inc"
    ;
const uint32_t row20_code[] =
#include "row20.spv.inc"
    ;
const uint32_t few8_code[] =
#include "few8.spv.inc"
    ;
const uint32_t few12_code[] =
#include "few12.spv.inc"
    ;
const uint32_t few20_code[] =
#include "few20.spv.inc"
    ;
const uint32_t tile8_code[] =
#include "tile8.spv.inc"
    ;
const uint32_t tile12_code[] =
#include "tile12.spv.inc"
    ;
const uint32_t tile20_code[] =
#include "tile20.spv.inc"
    ;
const uint32_t taken_first8_code[] =
#include "taken_first8.spv.inc"
    ;
const uint32_t taken_first12_code[] =
#include "taken_first12.spv.inc"
    ;
const uint32_t taken_down8_code[] =
#include "taken_down8.spv.inc"
    ;
const uint32_t taken_down12_code[] =
#include "taken_down12.spv.inc"
    ;
const uint32_t combine_code[] =
#include "combine.spv.inc"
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

// The bytes of shared memory that expert_tile.comp declares. A driver may accept more than the device has, and hang.
uint32_t shared_bytes(uint32_t rows, uint32_t step, uint32_t groups, bool staged, bool table) {
    return rows * (step * 8 + 4) * 4 + step * rows * 8 + 256 * 4 * (table ? 2 : 1) + (staged ? step * groups * 48 * 12 * 4 : 4);
}

constexpr uint32_t TILE_MIN = 2;         // tokens of a batch from which sorting pays
constexpr uint32_t TILE = 32, FEW = 2;   // tokens of a tile, and of an expert that is faster without the matrix instructions
constexpr uint32_t MOST_EXPERTS = 1024;  // group.comp and route.comp

struct State {
    lbb::vk::Device device;
    const bool routes;
    uint32_t m, n, k, h = 0, ffn = 0, type = 0;
    // of `experts`
    bool tiled = false;
    uint32_t high = 2, step = 2;    // times 64 rows of a tile; blocks of 32 columns staged. high * step is at least 4
    uint32_t slots = 0, tiles = 0;            // that there is room for
    Buffer logits, bias, idx, weight;
    Buffer W[3], x, slot_of, token_of, tile_list, digits, scales, both, digits_f, scales_f, taken, taken_f, part, y, counts;
    std::unique_ptr<Pipeline> router, group, digits_first, digits_down, multiply[3], single[3], rest[3], combine;
    struct Route {
        uint32_t m, n, k, sigmoid, norm;
        float eps, scale;
    } route{};

    static uint32_t get(const lbb_case& c, const char* name) { return uint32_t(lbb::param(c, name)); }

    State(const lbb_case& c, int index)
        : device(index), routes(!std::strcmp(c.op, "route")), m(get(c, "m")), n(get(c, "n")), k(get(c, "k")) {
        if (!routes && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (n < 1 || n > MOST_EXPERTS) throw lbb::Unsupported("n is 1 to 1024");
        if (m < 1 || m > 65535 || k < 1 || size_t(m) * k > 0x7fffffffu) throw lbb::Unsupported("bad shape");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const size_t picks = size_t(m) * k;
        if (routes) {
            if (k > n) throw lbb::Unsupported("k is 1 to n");
            route = {m, n, k, get(c, "score"), get(c, "norm"), float(lbb::param(c, "eps")), float(lbb::param(c, "scale"))};
            if (route.sigmoid > 1) throw lbb::Unsupported("score is 0 (softmax) or 1 (sigmoid)");
            logits.load(device, lbb::input(c, "logits", int64_t(m) * n), size_t(m) * n * 4);
            bias.load(device, lbb::input(c, "bias", n), n * 4);
            idx.alloc(device, picks * 4);
            weight.alloc(device, picks * 4);
            make(router, CODE(route), {&logits, &bias, &idx, &weight}, sizeof route, {n <= 256 ? 8u : n <= 512 ? 16u : 32u});
            return;
        }
        h = get(c, "h"), ffn = get(c, "ffn"), type = get(c, "type");
        if (type != 8 && type != 12 && type != 20) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K) or 20 (IQ4_NL)");
        const uint32_t block = type == 12 ? 256 : 32, block_bytes = type == 8 ? 34 : type == 12 ? 144 : 18;
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        const char* const names[3] = {"gate", "up", "down"};
        for (int i = 0; i < 3; ++i) {
            const uint32_t rows = i < 2 ? ffn : h, cols = i < 2 ? h : ffn;
            const size_t bytes = size_t(n) * rows * (cols / block * block_bytes);
            if (bytes > 0xffffffe0u) throw lbb::Unsupported("a matrix of 4 GiB or more");
            std::vector<uint8_t> padded((bytes + 15) / 16 * 16);
            std::memcpy(padded.data(), lbb::input<uint8_t>(c, names[i], int64_t(bytes)), bytes);
            W[i].load(device, padded.data(), padded.size());
        }
        x.load(device, lbb::input(c, "x", int64_t(m) * h), size_t(m) * h * 4);
        idx.load(device, lbb::input<int32_t>(c, "idx", int64_t(picks)), picks * 4);
        weight.load(device, lbb::input(c, "weight", int64_t(picks)), picks * 4);
        y.alloc(device, size_t(m) * h * 4);

        const bool nvidia = device.properties.vendorID == 0x10de;
        high = nvidia && type == 8 ? 1 : 2, step = nvidia && type == 8 ? 4 : 2;  // measured
        const bool staged = nvidia;  // measured, as high and step
        if (shared_bytes(64 * high, step, TILE / 16, staged, type == 20) > device.properties.limits.maxComputeSharedMemorySize)
            throw lbb::Unavailable("not enough shared memory");
        const uint32_t depth = m >= TILE_MIN ? matrix_depth(device) : 0;
        tiled = depth > 0;
        size_t places = picks;
        if (tiled) {
            const size_t used = std::min<size_t>(picks, n);  // experts, at most
            places = picks + 15 * used;
            tiles = uint32_t(picks / TILE + used);
        }
        if (places > 65535 || places * 2 * ffn * 4 > 0xfffffff0u || places * h * 4 > 0xfffffff0u)
            throw lbb::Unsupported("too many picks for one call");
        slots = uint32_t(places);
        both.alloc(device, places * 2 * ffn * 4);
        part.alloc(device, places * h * 4);
        slot_of.alloc(device, tiled ? picks * 4 : 4);
        make(combine, CODE(combine), {&part, &slot_of, &idx, &weight, &y}, 12, {tiled});
        Buffer* const out[3] = {&both, &both, &part};
        if (!tiled) {
            for (uint32_t i = 0; i < 3; ++i)
                make(multiply[i], type == 8 ? CODE(row8) : type == 12 ? CODE(row12) : CODE(row20), {&W[i], i < 2 ? &x : &both, &idx, out[i]}, 24,
                     {i == 2});
            return;
        }
        token_of.alloc(device, places * 4);
        tile_list.alloc(device, size_t(tiles) * 16);
        digits.alloc(device, places / 16 * (h / 32) * 1536 + 1536 * (h / 32));
        scales.alloc(device, places / 16 * (h / 32) * 128 + 128 * (h / 32));
        digits_f.alloc(device, places / 16 * (ffn / 32) * 1536 + 1536 * (ffn / 32));
        scales_f.alloc(device, places / 16 * (ffn / 32) * 128 + 128 * (ffn / 32));
        const bool takes = type != 20;  // see expert_digits.comp
        taken.alloc(device, takes ? (places / 16 + 1) * (h / 32) * 64 : 4);
        taken_f.alloc(device, takes ? (places / 16 + 1) * (ffn / 32) * 64 : 4);
        // Products of a gate and a value differ by more than hidden states do: so before down only larger ones are taken out.
        make(digits_first, CODE(digits_first), {&x, &token_of, &digits, &scales, &taken}, 4, {takes ? 32u : 0u});
        make(digits_down, CODE(digits_down), {&both, &token_of, &digits_f, &scales_f, &taken_f}, 4, {takes ? 128u : 0u});
        for (uint32_t i = 0; takes && i < 3; ++i)
            make(rest[i], i < 2 ? type == 8 ? CODE(taken_first8) : CODE(taken_first12) : type == 8 ? CODE(taken_down8) : CODE(taken_down12),
                 {&W[i], i < 2 ? &x : &both, &token_of, i < 2 ? &taken : &taken_f, &tile_list, out[i]}, 16, {TILE / 16});
        counts.alloc(device, 8 * 12);
        make(group, CODE(group), {&idx, &slot_of, &token_of, &tile_list, &counts}, 28, {TILE, FEW});
        for (uint32_t i = 0; i < 3; ++i)
            make(single[i], type == 8 ? CODE(few8) : type == 12 ? CODE(few12) : CODE(few20),
                 {&W[i], i < 2 ? &x : &both, &tile_list, out[i], &token_of}, 24, {i == 2, FEW});
        for (uint32_t i = 0; i < 3; ++i)
            make(multiply[i], type == 8 ? CODE(tile8) : type == 12 ? CODE(tile12) : CODE(tile20),
                 {&W[i], i < 2 ? &digits : &digits_f, i < 2 ? &scales : &scales_f, &tile_list, out[i]}, 16, {depth, TILE / 16, high, step, staged});
    }

    void make(std::unique_ptr<Pipeline>& p, Code code, const std::vector<const Buffer*>& buffers, uint32_t push,
              const std::vector<uint32_t>& constants) {
        p = std::make_unique<Pipeline>(device, code.words, code.bytes, buffers, push, constants, 32);
    }

    // Matrix i of all picks or tiles
    void products(VkCommandBuffer cb, uint32_t i, bool rests = false) {
        const uint32_t rows = i < 2 ? ffn : h, cols = i < 2 ? h : ffn;
        const uint32_t push[6] = {rows, cols, i < 2 ? 2 * ffn : h, i == 1 ? ffn : 0, n, k};
        if (rests) return rest[i]->dispatch_indirect(cb, push, 16, counts, i < 2 ? 72 : 84);
        if (tiled) {
            multiply[i]->dispatch_indirect(cb, push, 16, counts, i < 2 ? 24 : 36);
            single[i]->dispatch_indirect(cb, push, 24, counts, i < 2 ? 48 : 60);
        } else multiply[i]->dispatch(cb, push, 24, divide_up(rows, 8), m * k);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (routes) {
                router->dispatch(cb, &route, sizeof route, divide_up(m, 8));
                return;
            }
            if (tiled) {
                const uint32_t push[7] = {m * k, k, n, slots, h, ffn, 64 * high};
                group->dispatch(cb, push, sizeof push, 1);
                VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
                digits_first->dispatch_indirect(cb, &h, 4, counts, 0);
                lbb::vk::barrier(cb);
            }
            products(cb, 0);
            products(cb, 1);
            lbb::vk::barrier(cb);
            if (rest[0]) {
                products(cb, 0, true);
                products(cb, 1, true);
                lbb::vk::barrier(cb);
            }
            if (tiled) {
                digits_down->dispatch_indirect(cb, &ffn, 4, counts, 12);
                lbb::vk::barrier(cb);
            }
            products(cb, 2);
            lbb::vk::barrier(cb);
            if (rest[2]) {
                products(cb, 2, true);
                lbb::vk::barrier(cb);
            }
            const uint32_t push[3] = {h, k, n};
            combine->dispatch(cb, push, sizeof push, divide_up(h, 256), m);
        });
    }
    void read(const lbb_case& c) {
        if (routes) {
            const size_t picks = size_t(m) * k;
            idx.read(lbb::output<int32_t>(c, "idx", int64_t(picks)), picks * 4);
            weight.read(lbb::output(c, "weight", int64_t(picks)), picks * 4);
        } else {
            y.read(lbb::output(c, "y", int64_t(m) * h), size_t(m) * h * 4);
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
int lbb_hardware(int device, char* text, size_t n) { return lbb::vk::hardware(device, text, n); }
}
