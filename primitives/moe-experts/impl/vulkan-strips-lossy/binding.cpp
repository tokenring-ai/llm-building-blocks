// LOSSY. `experts` with activations and weights rounded to one float16 each; on NVIDIA GPUs the sums over a row are float16 as well.
// Experts that few tokens picked, and a single token, are computed in float32: there nothing is rounded.
#include "strips.h"
#include "vulkan.h"

#include <algorithm>

namespace {

namespace ms = moe_strips;

constexpr size_t GUARD = 4096;  // bytes behind a buffer that have to stay as they are

#define SHADER(name) const uint32_t name##_code[] =
SHADER(group)
#include "group.spv.inc"
    ;
SHADER(act)
#include "act.spv.inc"
    ;
SHADER(most)
#include "most.spv.inc"
    ;
SHADER(few)
#include "few.spv.inc"
    ;
SHADER(tile)
#include "tile.spv.inc"
    ;
SHADER(tile16)
#include "tile16.spv.inc"
    ;
SHADER(combine)
#include "combine.spv.inc"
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

// Whether there are cooperative matrices of 16 x 16 by 16 x 16 in float16 with such sums.
bool has_matrices(const lbb::vk::Device& d, VkComponentTypeKHR sums) {
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel) return false;
    const auto list = PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        vkGetInstanceProcAddr(d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t n = 0;
    if (!list || list(d.physical, &n, nullptr) != VK_SUCCESS) return false;
    std::vector<VkCooperativeMatrixPropertiesKHR> all(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    list(d.physical, &n, all.data());
    return std::any_of(all.begin(), all.end(), [&](const auto& p) {
        return p.MSize == 16 && p.NSize == 16 && p.KSize == 16 && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
               p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == sums && p.ResultType == sums &&
               p.scope == VK_SCOPE_SUBGROUP_KHR;
    });
}

bool has(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_params; ++i)
        if (!std::strcmp(c.params[i].name, name)) return true;
    return false;
}

enum Kind : uint32_t { INTEGERS, FP4, NL4, FP8 };  // as in matrix.glsl
enum { GATE, UP, DOWN };
const char* const NAMES[] = {"gate", "up", "down"};

struct State {
    lbb::vk::Device device;
    const uint32_t m, n, k, h, ffn;
    float limit = 0;  // of the clamped squared ReLU; 0: SwiGLU
    ms::Weights how{};
    bool grouped = false;           // the picks are sorted
    uint32_t slots = 0, high = 64;  // places for picks; rows of a tile
    Buffer W[3], most[3], x, idx, weight, halves, power, both, f, halves_f, power_f, part, y;
    Buffer slot_of, token_of, tiles, counts;
    std::unique_ptr<Pipeline> group, first, middle, middle_few, few[3], tile[3], combine;

    struct Push {  // as in matrix.glsl
        uint32_t rows, columns, expert, scales, offsets, larges, large_minima, codes, n, k, stride, offset;
    } push[3];

    static uint32_t get(const lbb_case& c, const char* name) { return uint32_t(lbb::param(c, name)); }

    template <size_t N>
    void make(std::unique_ptr<Pipeline>& p, const uint32_t (&code)[N], const std::vector<const Buffer*>& buffers, uint32_t push_bytes,
              const std::vector<uint32_t>& constants = {}, size_t shared = 0) {
        // A driver may accept more shared memory than the device has, and hang.
        if (shared > device.properties.limits.maxComputeSharedMemorySize) throw lbb::Unavailable("not enough shared memory");
        p = std::make_unique<Pipeline>(device, code, sizeof code, buffers, push_bytes, constants, 32);
    }

    // From a checkpoint's tensors to strips on the GPU
    void load(const lbb_case& c, int which) {
        const ms::Layout l = which == DOWN ? ms::Layout(how, int(h), int(ffn)) : ms::Layout(how, int(ffn), int(h));
        const ms::Strips s(l);
        const std::string name = NAMES[which], scale = name + "_scale", zero = name + "_zero", bias = name + "_bias";
        const int type = how.type;
        const int64_t weights = int64_t(n) * h * ffn, rows = int64_t(n) * l.rows, scales = rows * s.groups;
        const auto numbers = [&](const std::string& tensor) -> const void* {
            if (how.scale_type == ms::F32) return lbb::input(c, tensor.c_str(), scales);
            return lbb::input<uint16_t>(c, tensor.c_str(), scales);
        };
        ms::Checkpoint from{};
        if (ms::is_ggml(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / ms::block_columns(type) * int64_t(ms::block_bytes(type)));
        } else if (ms::is_fp8(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights);
            from.scales = lbb::input(c, scale.c_str(), type == ms::FP8_EXPERT ? n : type == ms::FP8_ROW ? rows : int64_t(n) * ((l.rows + 127) / 128) * s.groups);
        } else if (!ms::is_integer(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / 2);
            from.scales = lbb::input<uint8_t>(c, scale.c_str(), scales);
            if (type == ms::NVFP4) from.global = lbb::input(c, (name + "_global").c_str(), n);
        } else {
            if (type == ms::CT_INT8) from.codes = lbb::input<int8_t>(c, name.c_str(), weights);
            else from.codes = lbb::input<int32_t>(c, name.c_str(), weights * how.bits / 32);
            from.scales = numbers(scale);
            if (type == ms::MLX) from.biases = numbers(bias);
            if (how.zeros && type == ms::CT_INT8) from.zeros = lbb::input<int8_t>(c, zero.c_str(), scales);
            else if (how.zeros) from.zeros = lbb::input<int32_t>(c, zero.c_str(), scales * how.bits / 32);
        }
        const size_t bytes = ms::packed_bytes(l, int(n));
        if (bytes > device.properties.limits.maxStorageBufferRange) throw lbb::Unsupported("a matrix larger than a buffer may be");
        std::vector<uint8_t> strips(bytes);
        ms::pack(l, int(n), from, strips.data());
        W[which].load(device, strips.data(), bytes);
        const auto word = [](size_t at) { return uint32_t(at / 4); };
        push[which] = {uint32_t(l.rows), uint32_t(l.columns), word(s.bytes), word(s.scales), word(s.offsets), word(s.larges), word(s.large_minima),
                       word(s.codes), n, k, which == DOWN ? h : 2 * ffn, which == UP ? ffn : 0};
    }
    // The specialization constants of matrix.glsl
    std::vector<uint32_t> constants(int which, std::vector<uint32_t> more) const {
        const ms::Strips s(which == DOWN ? ms::Layout(how, int(h), int(ffn)) : ms::Layout(how, int(ffn), int(h)));
        const int t = how.type;
        const uint32_t kind = ms::is_fp8(t) ? FP8 : t == ms::NVFP4 || t == ms::MXFP4 ? FP4 : t == ms::IQ4_NL ? NL4 : INTEGERS;
        std::vector<uint32_t> all{uint32_t(s.bits),   kind,        uint32_t(s.number), uint32_t(s.offset), uint32_t(s.large), uint32_t(s.group), uint32_t(s.groups),
                                  uint32_t(s.sharing), uint32_t(s.add), s.is_signed};
        all.insert(all.end(), more.begin(), more.end());
        return all;
    }

    State(const lbb_case& c, int index) : device(index), m(get(c, "m")), n(get(c, "n")), k(get(c, "k")), h(get(c, "h")), ffn(get(c, "ffn")) {
        if (std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        how.type = int(get(c, "type"));
        if (ms::is_integer(how.type))
            how.bits = int(get(c, "bits")), how.group = int(get(c, "group")), how.scale_type = ms::Number(get(c, "scale_type")), how.zeros = get(c, "zeros") && how.type != ms::MLX;
        if (!ms::supported(ms::Layout(how, int(ffn), int(h))) || !ms::supported(ms::Layout(how, int(h), int(ffn))))
            throw lbb::Unsupported("no such type of weights, or not for these h and ffn");
        if (n < 1 || n > 1024) throw lbb::Unsupported("n is 1 to 1024");
        if (m < 1 || m > 65535 || k < 1) throw lbb::Unsupported("bad shape");
        if (h > 16384 || ffn > 16384) throw lbb::Unsupported("h and ffn are at most 16384");
        if (has(c, "act") && lbb::param(c, "act") != 0) {
            limit = float(lbb::param(c, "limit"));
            if (how.type <= ms::NVFP4 || lbb::param(c, "act") != 1 || !(limit > 0)) throw lbb::Unsupported("no such activation for this type");
        }
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!has_halves(device)) throw lbb::Unavailable("no float16 arithmetic that keeps subnormal numbers and rounds to the nearest");
        if (!has_matrices(device, VK_COMPONENT_TYPE_FLOAT32_KHR)) throw lbb::Unavailable("no cooperative matrices in float16 with float32 sums");

        // Every choice below is measured on an RTX 4070 and a Radeon 8060S.
        const bool nvidia = device.properties.vendorID == 0x10de, sum16 = nvidia && has_matrices(device, VK_COMPONENT_TYPE_FLOAT16_KHR);
        const size_t picks = size_t(m) * k, used = std::min<size_t>(picks, n);  // experts, at most
        grouped = m > 1;
        const bool bytes = ms::Strips(ms::Layout(how, int(h), int(ffn))).bits == 8;
        // few.comp takes experts of no more picks than this, and so many tokens share the codes.
        const uint32_t few_picks = nvidia ? 2 : bytes ? 8 : 4, together = grouped ? few_picks : 1;
        const size_t mean = divide_up(picks, used);  // picks of an expert, at least
        const uint32_t wide = mean <= 32 ? 32 : 64;  // tokens of a tile
        const size_t places = grouped ? picks + 15 * used : picks;
        if (places > 65535 || std::max(places * 2 * ffn, places * h) * 4 + GUARD > device.properties.limits.maxStorageBufferRange)
            throw lbb::Unsupported("too many picks for one call");
        slots = uint32_t(places);

        for (int i = limit ? UP : GATE; i <= DOWN; ++i) load(c, i);
        x.load(device, lbb::input(c, "x", int64_t(m) * h), size_t(m) * h * 4);
        idx.load(device, lbb::input<int32_t>(c, "idx", int64_t(picks)), picks * 4);
        weight.load(device, lbb::input(c, "weight", int64_t(picks)), picks * 4);
        y.alloc(device, size_t(m) * h * 4 + GUARD);
        both.alloc(device, places * 2 * ffn * 4 + GUARD);
        f.alloc(device, places * ffn * 4 + GUARD);
        tiles.alloc(device, (grouped ? (picks / wide + 2 * used) * 16 : 16) + GUARD);
        token_of.alloc(device, (grouped ? places * 4 : 4) + GUARD);
        counts.alloc(device, 6 * 12 + GUARD);
        power.alloc(device, size_t(m) * 4 + GUARD);
        power_f.alloc(device, places * 4 + GUARD);
        if (grouped) part.alloc(device, places * h * 4 + GUARD);
        make(middle_few, act_code, {&both, &f, &power_f, &counts}, 8, {true, false, grouped});
        for (int i = limit ? UP : GATE; i <= DOWN; ++i) {
            const bool down = i == DOWN;
            make(few[i], few_code, {&W[i], down ? &f : &x, &tiles, &token_of, &idx, &weight, down ? (grouped ? &part : &y) : &both}, sizeof(Push),
                 constants(i, {together, down, !grouped, push[i].columns % 32 == 0}), 512 * together);
        }
        if (!grouped) return;

        slot_of.alloc(device, picks * 4 + GUARD);
        halves.alloc(device, size_t(m) * divide_up(h, 32) * 64 + GUARD);
        halves_f.alloc(device, places * divide_up(ffn, 32) * 64 + GUARD);
        make(group, group_code, {&idx, &slot_of, &token_of, &tiles, &counts}, 28, {wide, few_picks}, 12288);
        make(first, act_code, {&x, &halves, &power, &counts}, 8, {false, true, false}, 32);
        make(middle, act_code, {&both, &halves_f, &power_f, &counts}, 8, {true, true, true}, 32);
        make(combine, combine_code, {&part, &slot_of, &idx, &weight, &y}, 12);
        const uint32_t lanes = wide == 32 ? 128 : 256, across = wide == 64 && nvidia ? 2 : 1, along = wide / 16 / across, up = 2;
        const uint32_t pad = nvidia ? 12 : 4;
        high = lanes / 32 / across * 16 * up;
        if (high * 2 % lanes) throw std::logic_error("a tile whose lanes would not decode whole pieces");
        for (int i = limit ? UP : GATE; i <= DOWN; ++i) {
            const bool down = i == DOWN;
            const size_t rows = size_t(n) * push[i].rows;
            most[i].alloc(device, rows * 4 + GUARD);
            std::unique_ptr<Pipeline> find;
            make(find, most_code, {&W[i], &most[i]}, sizeof(Push), constants(i, {}), 512);
            device.submit([&](VkCommandBuffer cb) { find->dispatch(cb, &push[i], sizeof(Push), push[i].rows / 16, n); });
            const std::vector<const Buffer*> buffers{&W[i], down ? &halves_f : &halves, &tiles, &token_of, down ? &power_f : &power, &most[i], down ? &part : &both};
            const auto with = constants(i, {along, across, up, pad, lanes, down});
            const size_t shared = (size_t(high) * (16 + pad) + wide * (16 + pad) + 256) * 4;
            if (sum16) make(tile[i], tile16_code, buffers, sizeof(Push), with, shared);
            else make(tile[i], tile_code, buffers, sizeof(Push), with, shared);
        }
    }

    // Matrix i for all picks
    void products(VkCommandBuffer cb, int i) const {
        const uint32_t down = i == DOWN;
        if (!grouped) return few[i]->dispatch(cb, &push[i], sizeof(Push), push[i].rows / 16, down ? m : m * k);
        tile[i]->dispatch_indirect(cb, &push[i], sizeof(Push), counts, 12 * (1 + down));
        few[i]->dispatch_indirect(cb, &push[i], sizeof(Push), counts, 12 * (3 + down));
    }

    void run(int reps) {
        using lbb::vk::barrier;
        const struct { uint32_t columns; float limit; } first_push{h, 0}, middle_push{ffn, limit};
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (grouped) {
                first->dispatch(cb, &first_push, 8, m);
                const uint32_t sizes[7] = {m * k, k, n, slots, h, ffn, high};
                group->dispatch(cb, sizes, sizeof sizes, 1);
                VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
            }
            for (int i = limit ? UP : GATE; i < DOWN; ++i) products(cb, i);
            barrier(cb);
            if (grouped) {
                middle->dispatch_indirect(cb, &middle_push, 8, counts, 0);
                middle_few->dispatch_indirect(cb, &middle_push, 8, counts, 60);
            } else middle_few->dispatch(cb, &middle_push, 8, m * k);
            barrier(cb);
            products(cb, DOWN);
            if (!grouped) return;
            barrier(cb);
            const uint32_t sizes[3] = {h, k, n};
            combine->dispatch(cb, sizes, sizeof sizes, divide_up(h, 256), m);
        });
    }
    void read(const lbb_case& c) {
        for (const Buffer* b : {&y, &both, &f, &halves, &halves_f, &part, &power, &power_f, &slot_of, &token_of, &tiles, &counts, &most[0], &most[1], &most[2]}) {
            if (!b->buffer) continue;
            std::vector<uint8_t> all(b->bytes);
            b->read(all.data(), all.size());
            if (std::any_of(all.end() - GUARD, all.end(), [](uint8_t v) { return v != 0xff; })) throw std::runtime_error("wrote behind a buffer");
        }
        y.read(lbb::output(c, "y", int64_t(m) * h), size_t(m) * h * 4);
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
