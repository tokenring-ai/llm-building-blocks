#include "vulkan.h"

#include <algorithm>

namespace {

#define SHADER(name) const uint32_t name##_code[] =
SHADER(score)
#include "score.spv.inc"
    ;
SHADER(score_many)
#include "score_many.spv.inc"
    ;
SHADER(score_prepare)
#include "score_prepare.spv.inc"
    ;
SHADER(score_matrix)
#include "score_matrix.spv.inc"
    ;
SHADER(select_staged)
#include "select_staged.spv.inc"
    ;
SHADER(select_histogram)
#include "select_histogram.spv.inc"
    ;
SHADER(select_digit)
#include "select_digit.spv.inc"
    ;
SHADER(select_mark)
#include "select_mark.spv.inc"
    ;
SHADER(select_write)
#include "select_write.spv.inc"
    ;
SHADER(attend)
#include "attend.spv.inc"
    ;
SHADER(attend_plain)
#include "attend_plain.spv.inc"
    ;
SHADER(attend_merge)
#include "attend_merge.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;
using Constants = std::vector<uint32_t>;
using Buffers = std::vector<const Buffer*>;

enum : uint32_t { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };

uint32_t divide_up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }
uint32_t get(const lbb_case& c, const char* name) { return uint32_t(lbb::param(c, name)); }

// Float16 cooperative matrices of 16 x 16 x 16 with float32 results.
bool has_matrices(const lbb::vk::Device& d) {
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel || !d.v12.shaderFloat16) return false;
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
bool keeps_subnormal_float16(const lbb::vk::Device& d) {
    VkPhysicalDeviceFloatControlsProperties f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &f;
    vkGetPhysicalDeviceProperties2(d.physical, &p2);
    return f.shaderDenormPreserveFloat16;
}

struct State {
    lbb::vk::Device device;
    const uint32_t shared, m;  // the device's limit of shared memory in bytes
    Buffer out;
    explicit State(int index, uint32_t tokens) : device(index), shared(device.properties.limits.maxComputeSharedMemorySize), m(tokens) {
        if (m < 1 || m > 65535) throw lbb::Unsupported("1 to 65,535 tokens");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
    }
    virtual ~State() = default;
    virtual void once(VkCommandBuffer cb) = 0;
    virtual void read(const lbb_case& c) = 0;
    template <class T>
    void read_as(const lbb_case& c, const char* name) {
        out.read(lbb::output<T>(c, name, int64_t(out.bytes / sizeof(T))), out.bytes);
    }

    // `needs`: the shader's shared memory. More than the device has would hang some GPUs without a word.
    template <size_t N>
    std::unique_ptr<Pipeline> make(const uint32_t (&code)[N], const Buffers& buffers, size_t push, const Constants& constants, size_t needs) const {
        if (needs > shared) throw lbb::Unavailable("not enough shared memory");
        return std::make_unique<Pipeline>(device, code, sizeof code, buffers, uint32_t(push), constants, 32);
    }
};

struct Score : State {
    uint32_t blocks, ratio, heads, dim, x, y;
    struct Push { uint32_t m, blocks, ratio, heads, dim; } push;
    Buffer q, keys, visible, q16, q_undo, keys16, keys_undo;
    std::unique_ptr<Pipeline> score, prepare_q, prepare_keys;

    Score(const lbb_case& c, int index)
        : State(index, get(c, "m")), blocks(get(c, "blocks")), ratio(get(c, "ratio")), heads(get(c, "heads")), dim(get(c, "dim")) {
        const bool rounded = !std::strcmp(c.op, "score_bf16");
        if (heads < 1 || heads > 128) throw lbb::Unsupported("1 to 128 heads");
        const size_t M = m, rows = M * heads;
        if (blocks > 65535u * 64u || M * blocks > 0xffffffffu || rows * dim > 0xffffffffu || size_t(blocks) * dim > 0xffffffffu)
            throw lbb::Unsupported("too many tokens or blocks");
        push = {m, blocks, ratio, heads, dim};
        q.load(device, lbb::input(c, "q", int64_t(rows * dim)), rows * dim * 4);
        keys.load(device, lbb::input(c, "keys", int64_t(size_t(blocks) * dim)), size_t(blocks) * dim * 4);
        visible.load(device, lbb::input<int32_t>(c, "visible", m), M * 4);
        out.alloc(device, M * blocks * 4);
        const Buffers all = {&q, &keys, &visible, &out};
        const bool tiles = m >= 8 && heads <= 16;
        if (tiles && rounded && 16 % heads == 0 && dim % 16 == 0 && dim > 16 && dim <= 256 && has_matrices(device)) {
            uint32_t subgroups = 8;
            const auto needs = [&] { return 128 * (dim + 8) + 1280 * subgroups; };
            while (subgroups > 1 && needs() > shared) subgroups /= 2;
            q16.alloc(device, (rows + 15) / 16 * 16 * dim * 2);  // the matrices take whole tiles of 16 rows
            q_undo.alloc(device, rows * 4);
            keys16.alloc(device, size_t(blocks) * dim * 2);
            keys_undo.alloc(device, size_t(blocks) * 4);
            prepare_q = make(score_prepare_code, {&q, &q16, &q_undo}, 4, {dim}, 512);
            prepare_keys = make(score_prepare_code, {&keys, &keys16, &keys_undo}, 4, {dim}, 512);
            score = make(score_matrix_code, {&q16, &q_undo, &keys16, &keys_undo, &visible, &out}, 12, {dim, heads, subgroups, 32 * subgroups}, needs());
            x = divide_up(blocks, 64), y = divide_up(rows, 16 * subgroups);
        } else if (tiles) {
            const uint32_t tokens = std::max(1u, 8 / heads);
            score = make(score_many_code, all, sizeof push, {heads, rounded, tokens}, 64 * (16 * tokens * heads + 64));
            x = divide_up(blocks, 64), y = divide_up(m, 16 * tokens);
        } else {
            const uint32_t hi = divide_up(heads, 8);
            score = make(score_code, all, sizeof push, {hi, rounded}, 512 * hi + 2048);
            x = divide_up(blocks, 128), y = m;
        }
    }
    void once(VkCommandBuffer cb) override {
        if (prepare_q) {
            for (const auto& [p, rows] : {std::pair<Pipeline*, uint32_t>{prepare_q.get(), m * heads}, {prepare_keys.get(), blocks}}) {
                const uint32_t groups = divide_up(rows, 2), across = std::min(groups, 32768u);
                p->dispatch(cb, &rows, 4, across, divide_up(groups, across));
            }
            lbb::vk::barrier(cb);
        }
        score->dispatch(cb, &push, prepare_q ? 12 : sizeof push, x, y);
    }
    void read(const lbb_case& c) override { read_as<float>(c, "scores"); }
};

struct Select : State {
    uint32_t blocks, ratio, k, fill;
    Buffer scores, visible, histogram, found, marks, counts;
    std::unique_ptr<Pipeline> staged, count, digit, mark, write;

    Select(const lbb_case& c, int index)
        : State(index, get(c, "m")), blocks(get(c, "blocks")), ratio(get(c, "ratio")), k(get(c, "k")), fill(get(c, "fill")) {
        if (ratio < 1 || k < ratio || k % ratio) throw lbb::Unsupported("k must be a multiple of ratio");
        const size_t M = m, width = k + ratio - 1;
        if (M * blocks > 0xffffffffu || size_t(blocks) * ratio > 0x7fffffffu || M * width > 0xffffffffu) throw lbb::Unsupported("too many tokens or blocks");
        scores.load(device, lbb::input(c, "scores", int64_t(M * blocks)), M * blocks * 4);
        visible.load(device, lbb::input<int32_t>(c, "visible", m), M * 4);
        out.alloc(device, M * width * 4);
        const uint32_t room = divide_up(blocks, 256) * 256;
        if (room < 65536 && 4 * room + 2080 <= shared) {
            staged = make(select_staged_code, {&scores, &visible, &out}, 20, {room}, 4 * room + 2080);
            return;
        }
        const std::vector<uint32_t> zeros(M * 2048);
        histogram.load(device, zeros.data(), zeros.size() * 4);
        found.alloc(device, M * 8);
        marks.alloc(device, M * parts() * 256 * 8);
        counts.alloc(device, M * parts() * 8);
        const Buffers all = {&scores, &visible, &out, &histogram, &found, &marks, &counts};
        count = make(select_histogram_code, all, 20, {}, 8192);
        digit = make(select_digit_code, all, 20, {}, 2176);
        mark = make(select_mark_code, all, 20, {}, 64);
        write = make(select_write_code, all, 20, {}, 2176);
    }
    uint32_t parts() const { return divide_up(blocks, 8192); }
    void once(VkCommandBuffer cb) override {
        if (staged) {
            const uint32_t push[5] = {m, blocks, ratio, k, fill};
            return staged->dispatch(cb, push, sizeof push, m);
        }
        uint32_t push[5] = {blocks, ratio, k, fill, 0};
        for (uint32_t shift : {21u, 10u, 0u}) {
            push[4] = shift;
            count->dispatch(cb, push, sizeof push, parts(), m);
            lbb::vk::barrier(cb);
            digit->dispatch(cb, push, sizeof push, m);
            lbb::vk::barrier(cb);
        }
        mark->dispatch(cb, push, sizeof push, parts(), m);
        lbb::vk::barrier(cb);
        write->dispatch(cb, push, sizeof push, parts(), m);
    }
    void read(const lbb_case& c) override { read_as<int32_t>(c, "idx"); }
};

// The shared memory of attend.comp in bytes; its arrays, in their order.
uint32_t attend_bytes(uint32_t k, uint32_t v, uint32_t wide, uint32_t subgroups, uint32_t step) {
    const uint32_t key_parts = k == F32 ? 2 : 1, value_parts = v == F32 || v == Q8_0 ? 2 : 1, width = 64 * wide;
    const uint32_t keys = key_parts * step * (width / 2 + 4), weights = subgroups / wide * 32 * (step / 2 + 4);
    return 4 * (std::max(keys, weights) + value_parts * width * (step / 2 + 4) + (k == Q8_0 ? width / 32 * step : 1) + 2 * subgroups +
                subgroups * 16 * (step + 4) + subgroups * 32 + subgroups * 32 + 256 + 32);
}

struct Attend : State {
    uint32_t cap, heads, kv_heads, dim, k_type, v_type;
    uint32_t tiles = 0;  // workgroups a token and head of the cache
    struct Push {
        uint32_t m, k, group, kv_heads, piece, pieces;
        float scale;
    } push{};
    Buffer q, k, k_scales, v, v_scales, list, part, head;
    std::unique_ptr<Pipeline> attend, merge;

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

    Attend(const lbb_case& c, int index)
        : State(index, get(c, "m")), cap(get(c, "cap")), heads(get(c, "heads")), kv_heads(get(c, "kv_heads")), dim(get(c, "dim")),
          k_type(get(c, "k_type")), v_type(get(c, "v_type")) {
        const bool rounded = !std::strcmp(c.op, "attend_f16");
        const uint32_t places = get(c, "k");
        for (uint32_t t : {k_type, v_type}) {
            if (t != F32 && t != F16 && t != BF16 && t != Q8_0) throw lbb::Unsupported("unknown type of cache");
            if (t == Q8_0 && dim % 32) throw lbb::Unsupported("Q8_0 needs a dim that is a multiple of 32");
        }
        if (dim < 1 || dim > 512 || (rounded && (dim > 256 || dim % 8))) throw lbb::Unsupported("dim is 1 to 512, for attend_f16 a multiple of 8 up to 256");
        if (rounded && (k_type != F16 || v_type != F16)) throw lbb::Unsupported("attend_f16 needs a float16 cache");
        if (places < 1 || kv_heads < 1 || heads < 1 || heads % kv_heads) throw lbb::Unsupported("bad shape");
        const bool matrix_unit = has_matrices(device) && keeps_subnormal_float16(device);
        if (rounded && !matrix_unit) throw lbb::Unavailable("no float16 cooperative matrices, or no subnormal float16 numbers");
        const size_t rows = size_t(m) * heads;
        if (rows * dim > 0xffffffffu || size_t(m) * places > 0xffffffffu) throw lbb::Unsupported("too many tokens");
        q.load(device, lbb::input(c, "q", int64_t(rows * dim)), rows * dim * 4);
        load(c, "k", k_type, k, k_scales);
        load(c, "v", v_type, v, v_scales);
        list.load(device, lbb::input<int32_t>(c, "idx", int64_t(size_t(m) * places)), size_t(m) * places * 4);
        out.alloc(device, rows * dim * 4);

        const uint32_t group = heads / kv_heads;
        const float scale = rounded ? float(lbb::param(c, "scale")) * 1.4426950408889634f : float(lbb::param(c, "scale") * 1.4426950408889634);
        push = {m, places, group, kv_heads, 0, 1, scale};
        const bool nvidia = device.properties.vendorID == 0x10de;
        const auto halves = [](uint32_t type) { return type == F16 || type == BF16; };
        const bool plain = !rounded && group <= 8 && !(nvidia && halves(k_type) && halves(v_type));
        const bool matrices = dim % 8 == 0 && dim <= 256 && !plain && matrix_unit;
        const uint32_t wide = dim <= 64 ? 1 : dim <= 128 ? 2 : 4;
        const auto plain_bytes = [&](uint32_t queries) { return 4 * queries * (dim + 3 + 256 + 33 + 2 + 4 * 256) + 256; };
        uint32_t at_once = std::min(group, 8u);  // of attend_plain.comp
        while (at_once > 1 && plain_bytes(at_once) > shared) --at_once;
        uint32_t subgroups = std::min(nvidia ? 4u : 8u, divide_up(group, 16) * wide), step = nvidia ? 16 : 32;
        const auto needs = [&] { return attend_bytes(k_type, v_type, wide, subgroups, step); };
        if (matrices && needs() > shared) step = 16;
        if (matrices && needs() > shared) subgroups = 4;
        const bool across = !(nvidia && halves(k_type) && halves(v_type));
        tiles = matrices ? divide_up(group, 16 * subgroups / wide) : divide_up(group, at_once);
        if (size_t(m) * tiles > 65535) throw lbb::Unsupported("too many tokens and heads");
        // The lists are cut into pieces until there is work for the whole GPU. A rounded weight depends on the places before
        // it, so there a list stays whole.
        const uint32_t wanted = nvidia ? (matrices ? 92 : 184) : 80, least = 64;
        const uint32_t pieces = rounded ? 1 : std::min(divide_up(wanted, size_t(m) * tiles * kv_heads), divide_up(places, least));
        push.piece = divide_up(divide_up(places, pieces), 32) * 32;
        push.pieces = divide_up(places, push.piece);
        const bool cut = push.pieces > 1;
        if (cut) part.alloc(device, push.pieces * rows * dim * 4);
        head.alloc(device, push.pieces * rows * 8);

        const Buffers buffers = {&q, &k, &k_scales, &v, &v_scales, cut ? &part : &out, &head, &list};
        if (matrices) {
            attend = make(attend_code, buffers, sizeof push, {k_type, v_type, dim, wide, subgroups, step, 32 * subgroups, across, rounded}, needs());
        } else {
            const uint32_t loads = dim % 32 ? dim : dim / 4;
            uint32_t copies = 1;
            while (copies < 32 && copies * 2 * loads <= 256) copies *= 2;
            attend = make(attend_plain_code, buffers, sizeof push, {k_type, v_type, dim, at_once, copies}, plain_bytes(at_once));
        }
        if (cut) merge = make(attend_merge_code, {&part, &head, &out}, 12, {}, 0);
    }

    void once(VkCommandBuffer cb) override {
        attend->dispatch(cb, &push, sizeof push, m * tiles, kv_heads, push.pieces);
        if (!merge) return;
        lbb::vk::barrier(cb);
        const uint32_t rows = m * heads, sizes[3] = {rows, dim, push.pieces};
        const uint32_t all = dim <= 256 ? divide_up(rows, 256 / dim) : rows * divide_up(dim, 256), x = std::min(all, 32768u);
        merge->dispatch(cb, sizes, sizeof sizes, x, 1, divide_up(all, x));
    }
    void read(const lbb_case& c) override { read_as<float>(c, "y"); }
};

State* open(const lbb_case& c, int device) {
    const std::string op = c.op;
    if (op == "score" || op == "score_bf16") return new Score(c, device);
    if (op == "select") return new Select(c, device);
    if (op == "attend" || op == "attend_f16") return new Attend(c, device);
    throw lbb::Unsupported("no operation " + op);
}

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = open(*c, device); });
}
int lbb_run(void* p, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        State* s = static_cast<State*>(p);
        lbb::vk::run(s->device, reps, [&](VkCommandBuffer cb) { s->once(cb); });
    });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
int lbb_hardware(int device, char* text, size_t n) { return lbb::vk::hardware(device, text, n); }
}
