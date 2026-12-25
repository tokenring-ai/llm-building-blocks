#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t attend_code[] =
#include "attend.spv.inc"
    ;
const uint32_t attend_plain_code[] =
#include "attend_plain.spv.inc"
    ;
const uint32_t distances_code[] =
#include "distances.spv.inc"
    ;
const uint32_t prepare_code[] =
#include "prepare.spv.inc"
    ;
const uint32_t attend_merge_code[] =
#include "attend_merge.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

enum : uint32_t { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };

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
uint32_t shared_bytes(uint32_t k, uint32_t v, uint32_t wide, uint32_t subgroups, uint32_t step) {
    const uint32_t key_parts = k == F32 ? 2 : 1, value_parts = v == F32 || v == Q8_0 ? 2 : 1, width = 64 * wide;
    const uint32_t keys = key_parts * step * (width / 2 + 4), weights = subgroups / wide * 32 * (step / 2 + 4);
    return 4 * (std::max(keys, weights) + value_parts * width * (step / 2 + 4) + (k == Q8_0 ? width / 32 * step : 1) + 2 * subgroups +
                subgroups * 16 * (step + 4) + subgroups / wide * 16 * (step + 4) + subgroups * 32 + subgroups * 32);
}

struct Push {
    uint32_t m, n, group, kv_heads, window, first, piece, pieces, cap, lap, rel, extent;
    float scale;
};

struct State {
    lbb::vk::Device device;
    const bool attending;
    uint32_t m, n, cap, heads, kv_heads, dim, rel, k_type, v_type;
    uint32_t tiles = 0;
    Push push{};
    struct {
        uint32_t m, n, cap, heads, kv_heads, dim, rel;
        float qk_max, rel_max, norm_eps, log_floor, log_alpha;
    } preparing{};
    Buffer q, k, k_scales, v, v_scales, y, part, head, r, sink, gate, table, halves, half_scales;
    Buffer k_new, v_new, q_scale, r_scale, q_out, r_out, gate_out;
    std::unique_ptr<Pipeline> distances, attend, merge, prepare;

    static uint32_t get(const lbb_case& c, const char* name) { return uint32_t(lbb::param(c, name)); }

    void load(const lbb_case& c, const std::string& name, uint32_t type, Buffer& data, Buffer& scales) {
        const size_t count = size_t(cap) * kv_heads * dim, bytes = count * (type == F32 ? 4 : type == Q8_0 ? 1 : 2);
        if (bytes > 0xfffffff0u) throw lbb::Unsupported("a cache of 4 GiB or more");
        const void* from;
        if (type == F32) from = lbb::input(c, name.c_str(), int64_t(count));
        else if (type == Q8_0) from = lbb::input<uint8_t>(c, (name + "_codes").c_str(), int64_t(count));
        else from = lbb::input<uint16_t>(c, name.c_str(), int64_t(count));
        std::vector<uint8_t> padded((bytes + 15) / 16 * 16);
        std::memcpy(padded.data(), from, bytes);
        data.load(device, padded.data(), padded.size());
        if (type == Q8_0) scales.load(device, lbb::input<uint16_t>(c, (name + "_scales").c_str(), int64_t(count / 32)), count / 32 * 2);
        else scales.alloc(device, 4);
    }

    State(const lbb_case& c, int index)
        : device(index), attending(!std::strcmp(c.op, "attend")), m(get(c, "m")), n(get(c, "n")), cap(get(c, "cap")), heads(get(c, "heads")),
          kv_heads(get(c, "kv_heads")), dim(get(c, "dim")), rel(get(c, "rel")), k_type(get(c, "k_type")), v_type(get(c, "v_type")) {
        open(c);
    }

    void open(const lbb_case& c) {
        if (!attending && std::strcmp(c.op, "prepare")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        for (uint32_t t : {k_type, v_type}) {
            if (t != F32 && t != F16 && t != BF16 && t != Q8_0) throw lbb::Unsupported("unknown type of cache");
            if (t == Q8_0 && dim % 32) throw lbb::Unsupported("Q8_0 needs a dim that is a multiple of 32");
        }
        if (dim < 1 || dim > 256) throw lbb::Unsupported("dim is 1 to 256");
        if (rel < 1 || rel > 32) throw lbb::Unsupported("rel is 1 to 32");
        if (m < 1 || n < m || cap < m || kv_heads < 1 || heads < 1 || heads % kv_heads) throw lbb::Unsupported("bad shape");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const size_t rows = size_t(m) * heads;
        const auto in = [&](Buffer& b, const char* name, size_t n) { b.load(device, lbb::input(c, name, int64_t(n)), n * 4); };
        in(q, "q", rows * dim);
        in(r, "r", rows * rel);
        in(gate, "gate", rows * dim);
        load(c, "k", k_type, k, k_scales);
        load(c, "v", v_type, v, v_scales);
        if (attending) return open_attend(c, rows);

        const auto f = [&](const char* name) { return float(lbb::param(c, name)); };
        if (!device.v12.storageBuffer8BitAccess || !device.v12.shaderInt8 || !device.v11.storageBuffer16BitAccess || !device.features.features.shaderInt16)
            throw lbb::Unavailable("no storage of 8-bit and 16-bit numbers");
        in(k_new, "k_new", size_t(m) * kv_heads * dim);
        in(v_new, "v_new", size_t(m) * kv_heads * dim);
        in(q_scale, "q_scale", size_t(heads) * dim);
        in(r_scale, "r_scale", size_t(heads) * rel);
        q_out.alloc(device, rows * dim * 4);
        r_out.alloc(device, rows * rel * 4);
        gate_out.alloc(device, rows * dim * 4);
        // No clip at all is a limit that nothing reaches.
        preparing = {m, n, cap, heads, kv_heads, dim, rel, std::min(f("qk_max"), 1e30f), std::min(f("rel_max"), 1e30f), f("norm_eps"), f("log_floor"), f("log_alpha")};
        tiles = divide_up(size_t(m) * (heads + kv_heads), 8);
        prepare = std::make_unique<Pipeline>(
            device, prepare_code, sizeof prepare_code,
            std::vector<const Buffer*>{&q, &r, &gate, &k_new, &v_new, &q_scale, &r_scale, &q_out, &r_out, &gate_out, &k, &k_scales, &v, &v_scales},
            uint32_t(sizeof preparing), std::vector<uint32_t>{k_type, v_type, dim}, 32);
    }

    void open_attend(const lbb_case& c, size_t rows) {
        y.alloc(device, rows * dim * 4);
        const uint32_t window = get(c, "window"), extent = get(c, "extent"), group = heads / kv_heads, queries = m * group;
        const uint32_t first = window && n - m >= window ? n - m - window + 1 : 0, span = n - first;
        if (span > cap) throw lbb::Unsupported("a cache that does not hold what the tokens see");
        push = {m, n, group, kv_heads, window, first, 0, 1, cap, (first / cap + 1) * cap, rel, extent, float(lbb::param(c, "scale") * 1.4426950408889634)};
        const bool nvidia = device.properties.vendorID == 0x10de;
        const bool few = queries <= 16;
        const auto halves_ = [](uint32_t type) { return type == F16 || type == BF16; };
        const bool plain = queries <= 8;
        const bool matrices = dim % 8 == 0 && !plain && has_matrices(device);
        const uint32_t wide = dim <= 64 ? 1 : dim <= 128 ? 2 : 4;
        uint32_t at_once = std::min(queries, 8u);  // of attend_plain.comp
        const uint32_t shared = device.properties.limits.maxComputeSharedMemorySize;
        while (at_once > 1 && 4 * at_once * (dim + 3 + rel + 256 + 33 + 3 + 4 * 256) > shared) --at_once;
        uint32_t subgroups = std::min(nvidia ? 4u : 8u, divide_up(queries, 16) * wide), step = nvidia || queries <= 64 ? 16 : 32;
        const auto fits = [&] { return shared_bytes(k_type, v_type, wide, subgroups, step) <= shared; };
        if (matrices && !fits()) step = 16;
        if (matrices && !fits()) subgroups = 4;
        if (matrices && !fits()) throw lbb::Unavailable("not enough shared memory");
        const bool across = !(nvidia && halves_(k_type) && halves_(v_type));
        tiles = matrices ? divide_up(queries, 16 * subgroups / wide) : divide_up(queries, at_once);
        // The cache is cut into pieces until there is work for the whole GPU.
        const uint32_t amd = few ? 80 : queries <= 64 ? 40 : 160;
        const uint32_t wanted = !nvidia ? amd : !matrices ? 184 : span < 2048 ? 92 : queries <= 64 ? 184 : 276, least = 64;  // measured
        const size_t blocks = size_t(tiles) * kv_heads;
        const uint32_t pieces = std::min(divide_up(wanted, blocks), divide_up(span, least));
        push.piece = divide_up(divide_up(span, pieces), 32) * 32;
        push.pieces = divide_up(span, push.piece);
        const bool cut = push.pieces > 1;
        if (cut) part.alloc(device, push.pieces * rows * dim * 4);
        head.alloc(device, push.pieces * rows * 8);
        sink.load(device, lbb::input(c, "sink", int64_t(rows)), rows * 4);
        table.load(device, lbb::input(c, "table", int64_t(rel) * extent), size_t(rel) * extent * 4);

        std::vector<const Buffer*> buffers = {&q, &k, &k_scales, &v, &v_scales, cut ? &part : &y, &head, &r, &sink, &gate};
        if (matrices) {
            const uint32_t blocks = divide_up(rel, 16);
            halves.alloc(device, size_t(blocks) * 2 * (extent + 32) * 32);
            half_scales.alloc(device, size_t(blocks) * (extent + 32) * 4);
            distances = std::make_unique<Pipeline>(device, distances_code, sizeof distances_code, std::vector<const Buffer*>{&table, &halves, &half_scales}, 8);
            buffers.push_back(&halves), buffers.push_back(&half_scales);
            attend = std::make_unique<Pipeline>(device, attend_code, sizeof attend_code, buffers, uint32_t(sizeof push),
                                                std::vector<uint32_t>{k_type, v_type, dim, wide, subgroups, step, 32 * subgroups, across, blocks}, 32);
        } else {
            const uint32_t loads = dim % 32 ? dim : dim / 4;
            uint32_t copies = 1;
            while (copies < 32 && copies * 2 * loads <= 256) copies *= 2;
            buffers.push_back(&table);
            attend = std::make_unique<Pipeline>(device, attend_plain_code, sizeof attend_plain_code, buffers, uint32_t(sizeof push),
                                                std::vector<uint32_t>{k_type, v_type, dim, at_once, copies, rel, m == 1}, 32);
        }
        if (cut)
            merge = std::make_unique<Pipeline>(device, attend_merge_code, sizeof attend_merge_code,
                                               std::vector<const Buffer*>{&part, &head, &y, &sink, &gate}, 12);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (prepare) {
                const uint32_t x = std::min(tiles, 32768u);
                return prepare->dispatch(cb, &preparing, sizeof preparing, x, divide_up(tiles, x));
            }
            if (distances) {
                const uint32_t sizes[2] = {rel, push.extent};
                distances->dispatch(cb, sizes, sizeof sizes, divide_up(push.extent + 32, 64), divide_up(rel, 16));
                lbb::vk::barrier(cb);
            }
            attend->dispatch(cb, &push, sizeof push, tiles, kv_heads, push.pieces);
            if (!merge) return;
            lbb::vk::barrier(cb);
            const uint32_t rows = m * heads, sizes[3] = {rows, dim, push.pieces};
            const uint32_t all = divide_up(rows, 256 / dim), x = std::min(all, 32768u);
            merge->dispatch(cb, sizes, sizeof sizes, x, 1, divide_up(all, x));
        });
    }

    void read_cache(const lbb_case& c, const std::string& name, uint32_t type, const Buffer& data, const Buffer& scales) {
        const size_t count = size_t(cap) * kv_heads * dim;
        if (type == F32) data.read(lbb::output(c, name.c_str(), int64_t(count)), count * 4);
        else if (type != Q8_0) data.read(lbb::output<uint16_t>(c, name.c_str(), int64_t(count)), count * 2);
        else {
            data.read(lbb::output<uint8_t>(c, (name + "_codes").c_str(), int64_t(count)), count);
            scales.read(lbb::output<uint16_t>(c, (name + "_scales").c_str(), int64_t(count / 32)), count / 32 * 2);
        }
    }
    void read(const lbb_case& c) {
        const size_t rows = size_t(m) * heads;
        if (attending) return y.read(lbb::output(c, "y", int64_t(rows * dim)), rows * dim * 4);
        q_out.read(lbb::output(c, "q", int64_t(rows * dim)), rows * dim * 4);
        r_out.read(lbb::output(c, "r", int64_t(rows * rel)), rows * rel * 4);
        gate_out.read(lbb::output(c, "gate", int64_t(rows * dim)), rows * dim * 4);
        read_cache(c, "k", k_type, k, k_scales);
        read_cache(c, "v", v_type, v, v_scales);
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
