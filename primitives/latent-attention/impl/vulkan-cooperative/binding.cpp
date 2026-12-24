#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t attend_code[] =
#include "attend.spv.inc"
    ;
const uint32_t attend_plain_code[] =
#include "attend_plain.spv.inc"
    ;
const uint32_t attend_merge_code[] =
#include "attend_merge.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

enum : uint32_t { F32 = 0, F16 = 1, BF16 = 2 };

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

// The shared memory of attend.comp and of attend_plain.comp in bytes; their arrays, in their order.
uint32_t shared_bytes(uint32_t cache, uint32_t sets, uint32_t turned_row) {
    const uint32_t parts = cache == F32 ? 2 : 1;
    return 4 * (parts * 16 * 292 + (parts == 1 ? 512 * turned_row : 1) + sets * 16 * 132 + sets * 32 * 12 + sets * 16 + sets * 128 + sets * 8);
}
uint32_t shared_bytes_plain(uint32_t width, uint32_t queries) {
    return 16 * queries * ((width + 3) / 4) + 4 * queries * (8 * 32 + 33 + 2) + 16 * queries * 256;
}

struct Push {
    uint32_t m, n, heads, k, piece, pieces;
    float scale;
};

struct State {
    lbb::vk::Device device;
    uint32_t m, n, heads, latent, rope, cache;
    bool lists;
    uint32_t tiles = 0;
    Push push{};
    Buffer ql, qr, c, kr, idx, y, part, head;
    std::unique_ptr<Pipeline> attend, merge;

    static uint32_t get(const lbb_case& c, const char* name) { return uint32_t(lbb::param(c, name)); }

    void load(const lbb_case& from, const char* name, size_t count, Buffer& to) {
        const size_t bytes = count * (cache == F32 ? 4 : 2);
        if (bytes > 0xfffffff0u) throw lbb::Unsupported("a cache of 4 GiB or more");
        std::vector<uint8_t> padded(std::max<size_t>((bytes + 15) / 16, 1) * 16);
        if (count) std::memcpy(padded.data(), cache == F32 ? static_cast<const void*>(lbb::input(from, name, int64_t(count)))
                                                           : lbb::input<uint16_t>(from, name, int64_t(count)), bytes);
        to.load(device, padded.data(), padded.size());
    }

    State(const lbb_case& from, int index)
        : device(index), m(get(from, "m")), n(get(from, "n")), heads(get(from, "heads")), latent(get(from, "latent")),
          rope(get(from, "rope")), cache(get(from, "cache")), lists(!std::strcmp(from.op, "indexed")) {
        if (!lists && std::strcmp(from.op, "dense")) throw lbb::Unsupported(std::string("no operation ") + from.op);
        if (cache > BF16) throw lbb::Unsupported("unknown type of cache");
        if (latent < 1 || latent > 640 || rope > 128) throw lbb::Unsupported("latent is 1 to 640, rope 0 to 128");
        const uint32_t k = lists ? get(from, "k") : 0;
        if (m < 1 || n < 1 || heads < 1 || (lists ? k < 1 : n < m)) throw lbb::Unsupported("bad shape");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const size_t rows = size_t(m) * heads;
        ql.load(device, lbb::input(from, "ql", int64_t(rows * latent)), rows * latent * 4);
        if (rope) qr.load(device, lbb::input(from, "qr", int64_t(rows * rope)), rows * rope * 4);
        else qr.alloc(device, 16);
        load(from, "c", size_t(n) * latent, c);
        load(from, "kr", size_t(n) * rope, kr);
        if (lists) idx.load(device, lbb::input<int32_t>(from, "idx", int64_t(m) * k), size_t(m) * k * 4);
        else idx.alloc(device, 16);
        y.alloc(device, rows * latent * 4);

        push = {m, n, heads, k, 0, 1, float(lbb::param(from, "scale") * 1.4426950408889634)};
        const uint32_t span = lists ? std::min(k, n) : n, tokens = lists ? m : 1, queries = lists ? heads : m * heads;
        const uint32_t shared = device.properties.limits.maxComputeSharedMemorySize;
        const bool matrices = latent % 8 == 0 && latent <= 512 && rope % 8 == 0 && rope <= 64 && has_matrices(device);
        const bool nvidia = device.properties.vendorID == 0x10de;
        const uint32_t shares = nvidia ? 4 : 8;  // measured, like the other numbers here
        uint32_t sets = queries > 16 ? 2 : 1, turned_row = nvidia ? 8 : 12, at_once = std::min(queries, 8u);
        if (matrices && shared_bytes(cache, sets, turned_row) > shared) sets = 1;
        if (matrices && shared_bytes(cache, sets, turned_row) > shared) throw lbb::Unavailable("not enough shared memory");
        while (at_once > 1 && shared_bytes_plain(latent + rope, at_once) > shared) --at_once;
        tiles = divide_up(queries, matrices ? 16 * sets : at_once);
        // The rows are cut into pieces until there is work for the whole GPU.
        const size_t blocks = size_t(tiles) * tokens;
        const uint32_t wanted = blocks > 32 ? 160 : nvidia ? 80 : 20, least = 64;
        const uint32_t pieces = std::min(divide_up(wanted, blocks), divide_up(span, least));
        push.piece = divide_up(divide_up(span, pieces), 32) * 32;
        push.pieces = divide_up(span, push.piece);
        const bool cut = push.pieces > 1;
        if (cut) part.alloc(device, push.pieces * rows * latent * 4);
        head.alloc(device, push.pieces * rows * 8);

        const std::vector<const Buffer*> buffers = {&ql, &qr, &c, &kr, &idx, cut ? &part : &y, &head};
        if (matrices) {
            attend = std::make_unique<Pipeline>(device, attend_code, sizeof attend_code, buffers, uint32_t(sizeof push),
                                                std::vector<uint32_t>{cache, latent, rope, lists, sets, turned_row, shares, 32 * shares * sets}, 32);
        } else {
            const uint32_t loads = latent % 4 || rope % 4 ? latent : latent / 4;
            uint32_t copies = 1;
            while (copies < 32 && copies * 2 * loads <= 256) copies *= 2;
            attend = std::make_unique<Pipeline>(device, attend_plain_code, sizeof attend_plain_code, buffers, uint32_t(sizeof push),
                                                std::vector<uint32_t>{cache, latent, rope, lists, at_once, copies}, 32);
        }
        if (cut)
            merge = std::make_unique<Pipeline>(device, attend_merge_code, sizeof attend_merge_code, std::vector<const Buffer*>{&part, &head, &y}, 12);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            attend->dispatch(cb, &push, sizeof push, tiles, push.pieces, lists ? m : 1);
            if (!merge) return;
            lbb::vk::barrier(cb);
            const uint32_t rows = m * heads, sizes[3] = {rows, latent, push.pieces};
            const uint32_t all = latent <= 256 ? divide_up(rows, 256 / latent) : rows * divide_up(latent, 256), x = std::min(all, 32768u);
            merge->dispatch(cb, sizes, sizeof sizes, x, 1, divide_up(all, x));
        });
    }
    void read(const lbb_case& to) { y.read(lbb::output(to, "y", int64_t(m) * heads * latent), size_t(m) * heads * latent * 4); }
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
