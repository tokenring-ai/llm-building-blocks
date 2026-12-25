#include "vulkan.h"

#include <algorithm>

namespace {

#define SHADER(name) const uint32_t name##_code[] =
SHADER(read)
#include "read.spv.inc"
    ;
SHADER(read_odd)
#include "read_odd.spv.inc"
    ;
SHADER(merge)
#include "merge.spv.inc"
    ;
SHADER(merge_odd)
#include "merge_odd.spv.inc"
    ;
SHADER(rows)
#include "rows.spv.inc"
    ;
SHADER(tile)
#include "tile.spv.inc"
    ;
SHADER(gate_rows)
#include "gate_rows.spv.inc"
    ;
SHADER(gate_tile)
#include "gate_tile.spv.inc"
    ;
SHADER(round)
#include "round.spv.inc"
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
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel || !has_halves(d)) return false;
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
    const std::string op;
    uint32_t m, h, slots, sources, reads;
    Buffer s, q, norm, dest, down, forget, gain, out, msg, pair, parts, ones, part, z, scales;

    struct Product {
        uint32_t n, k, m, h, dests, splits;
    };
    struct Step {
        std::unique_ptr<Pipeline> pipeline;
        std::vector<uint32_t> push;
        uint32_t x, y, z;
    };
    std::vector<Step> steps;  // one after the other

    template <size_t N>
    void add(const uint32_t (&code)[N], const std::vector<const Buffer*>& buffers, const std::vector<uint32_t>& constants, uint32_t shared,
             uint32_t subgroup, const void* push, uint32_t push_bytes, uint32_t x, uint32_t y, uint32_t z) {
        const auto& l = device.properties.limits;
        // A driver may accept more shared memory than the device has, and hang.
        if (shared > l.maxComputeSharedMemorySize) throw lbb::Unavailable("not enough shared memory");
        if (std::max({x, y, z}) > 65535) throw lbb::Unsupported("more than 65,535 workgroups");
        const auto* words = static_cast<const uint32_t*>(push);
        steps.push_back({std::make_unique<Pipeline>(device, code, sizeof code, buffers, push_bytes, constants, subgroup),
                         {words, words + push_bytes / 4}, x, y, z});
    }

    State(const lbb_case& c, int index) : device(index), op(c.op) { open(c); }

    void open(const lbb_case& c) {
        const auto number = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const auto load = [&](Buffer& b, const char* name, size_t n) { b.load(device, lbb::input(c, name, int64_t(n)), n * 4); };
        const bool merging = op == "merge_bf16", odd = number("h") % 4;
        if (!merging && op != "read" && op != "read_norm") throw lbb::Unsupported("no operation " + op);
        m = number("m"), h = number("h"), slots = number("slots"), sources = number("n_src"), reads = number("reads");
        if (sources < 1 || sources > 16) throw lbb::Unsupported("1 to 16 sources");
        if (reads < 1 || reads > 4) throw lbb::Unsupported("1 to 4 reads");
        if (m < 1 || h < 1) throw lbb::Unsupported("nothing to read");
        if (m > 65535 || h > 32768) throw lbb::Unsupported("at most 65,535 tokens and 32,768 channels");
        const size_t M = m, rows = size_t(reads) * M;
        if (std::max(M * slots, rows * 2) * h > 0x3ffffffcu) throw lbb::Unsupported("a tensor of 4 GiB");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        load(s, "slots", M * slots * h);
        load(q, "q", size_t(reads) * h);
        out.alloc(device, rows * h * 4);

        struct {
            uint32_t m, h, slots, dests;
            float scale, eps;
            uint32_t src[16] = {};
        } push{m, h, slots, merging ? number("dests") : 1, float(lbb::param(c, "scale")), float(lbb::param(c, "eps"))};
        std::copy_n(lbb::input<int32_t>(c, "src", sources), sources, push.src);
        // Arrays of an invocation: where it would keep more than KEPT vec4 of the sources, they are read twice.
        constexpr uint32_t KEPT = 24, GROUP = 256, LANES = 32;
        const uint32_t v = divide_up(h, 4 * GROUP), sums = sources + reads * sources + (merging ? reads : 0);
        const std::vector<uint32_t> constants{sources, GROUP, LANES, v, reads, v * sources <= KEPT, merging || number("normalize_values") != 0, op == "read_norm"};
        const uint32_t shared = (GROUP / LANES + 1) * sums * 4;
        if (!merging) {
            if (op == "read_norm") load(norm, "norm", size_t(reads) * h);
            else norm.alloc(device, 16);  // bound, not read
            if (odd) add(read_odd_code, {&s, &q, &out, &norm}, constants, shared, LANES, &push, sizeof push, m, 1, 1);
            else add(read_code, {&s, &q, &out, &norm}, constants, shared, LANES, &push, sizeof push, m, 1, 1);
            return;
        }

        const uint32_t rank = number("rank"), k = 2 * h, sixteens = divide_up(m, 16);
        if (rank < 1) throw lbb::Unsupported("a rank of 1 or more");
        const size_t weights = size_t(reads) * rank * k;
        if (weights > 0x7ffffff0u) throw lbb::Unsupported("a tensor of 4 GiB");
        const auto matrix = [&](Buffer& b, const char* name) {  // read in words, up to 4 bytes beyond the end
            std::vector<uint8_t> padded((weights * 2 + 19) / 16 * 16 + 16);
            std::memcpy(padded.data(), lbb::input<uint16_t>(c, name, int64_t(name == std::string("down") ? weights : weights / 2)),
                        name == std::string("down") ? weights * 2 : weights);
            b.load(device, padded.data(), padded.size());
        };
        matrix(down, "down"), matrix(forget, "forget"), matrix(gain, "gain");
        load(dest, "dest", push.dests * M * h);
        msg.alloc(device, rows * h * 4);
        const size_t segments = size_t(reads) * sixteens * divide_up(k, 128), z_segments = size_t(reads) * sixteens * divide_up(rank, 128);
        // Nobody writes the columns past the end of the pairs, and ar_tile.comp multiplies them: they must be 0, not what was there.
        parts.load(device, std::vector<uint8_t>(segments * 4096).data(), segments * 4096);
        z.alloc(device, z_segments * 4096);
        scales.alloc(device, z_segments * 64);

        if (odd) {
            pair.alloc(device, rows * k * 4);
            ones.alloc(device, segments * 64);
            add(merge_odd_code, {&s, &q, &msg, &dest, &pair}, constants, shared, LANES, &push, sizeof push, m, 1, 1);
            const Product p{k, 0, m, h, push.dests, 1};
            add(round_code, {&pair, &parts, &ones}, {}, 256, 0, &p, sizeof p, divide_up(k, 128), m, reads);
        } else {
            const std::vector<float> one(segments * 16, 1.f);
            ones.load(device, one.data(), one.size() * 4);
            add(merge_code, {&s, &q, &msg, &dest, &parts}, constants, shared, LANES, &push, sizeof push, m, 1, 1);
        }

        // Every choice below is measured on an RTX 4070 and a Radeon 8060S.
        const bool nvidia = device.properties.vendorID == 0x10de, matrices = m > 8 && m * rank > 2048 && has_matrices(device);
        Product first{rank, k, m, h, push.dests, 1}, second{h, rank, m, h, push.dests, 1};
        const auto split = [&](uint32_t tiles, uint32_t high, uint32_t wide) {
            first.splits = std::min(divide_up(tiles, size_t(divide_up(rank, high)) * divide_up(m, wide) * reads), divide_up(k, 512));
            part.alloc(device, rows * first.splits * rank * 4);
        };
        const auto sum_up = [&] { add(round_code, {&part, &z, &scales}, {}, 256, 0, &first, sizeof first, divide_up(rank, 128), m, reads); };
        if (!matrices) {
            const uint32_t wide = m == 1 ? 1 : m == 2 ? 2 : m <= 4 ? 4 : 8, high = 8, floats = 8192;
            split(64, 8 * high, wide);
            add(rows_code, {&down, &down, &parts, &ones, &part}, {k & 1, k % 16 != 0, wide, high, floats}, floats * 4, 32, &first, sizeof first,
                divide_up(rank, 8 * high), divide_up(m, wide), reads * first.splits);
            sum_up();
            add(gate_rows_code, {&forget, &forget, &gain, &gain, &z, &scales, &dest, &msg, &out}, {rank & 1, rank % 8 != 0, wide}, 0, 0, &second,
                sizeof second, divide_up(h, 64), divide_up(m, wide), reads);
            return;
        }
        struct Tile {
            uint32_t lanes, across, groups, up;
        } t{256, 4, 2, nvidia ? 4u : 2u};
        if (m <= 16) t = {128, 1, 1, 2};
        else if (m <= 32) t = {256, 2, 1, 2};
        else if (m <= 64) t = {256, nvidia ? 2u : 4u, nvidia ? 2u : 1u, 2};
        const uint32_t pad = nvidia ? 0 : 4, step = 2, wide = 16 * t.groups * t.across;
        const auto high = [](const Tile& t) { return t.lanes / 32 / t.across * 16 * t.up; };
        const auto constants_of = [&](const Tile& t, uint32_t k) { return std::vector<uint32_t>{k & 1, k % 32 != 0, t.groups, t.across, t.up, pad, step, t.lanes}; };
        const auto shared_of = [&](const Tile& t) { return 2 * high(t) * (step * 16 + pad) * 4 + 2 * high(t) * 4 + 256 * 4; };
        Tile u = t;
        if (m <= 16) u.up = 1;  // 64 rows
        split(64, high(u), wide);
        add(tile_code, {&parts, &ones, &down, &part}, constants_of(u, k), shared_of(u), 32, &first, sizeof first, divide_up(rank, high(u)), divide_up(m, wide),
            reads * first.splits);
        sum_up();
        add(gate_tile_code, {&z, &scales, &forget, &gain, &dest, &msg, &out}, constants_of(t, rank), shared_of(t), 32, &second, sizeof second,
            divide_up(2 * size_t(h), high(t)), divide_up(m, wide), reads);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            for (size_t i = 0; i < steps.size(); ++i) {
                if (i) lbb::vk::barrier(cb);
                const Step& s = steps[i];
                s.pipeline->dispatch(cb, s.push.data(), uint32_t(s.push.size() * 4), s.x, s.y, s.z);
            }
        });
    }
    void read(const lbb_case& c) {
        const size_t n = size_t(reads) * m * h;
        out.read(lbb::output(c, op == "read" ? "u" : op == "read_norm" ? "x" : "merged", int64_t(n)), n * 4);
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
