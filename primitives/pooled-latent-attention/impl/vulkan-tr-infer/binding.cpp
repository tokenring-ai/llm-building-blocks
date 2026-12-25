#include "vulkan.h"

#include <algorithm>

namespace {

#define SHADER(name) const uint32_t name##_code[] =
SHADER(attend)
#include "attend.spv.inc"
    ;
SHADER(attend_fp8)
#include "attend_fp8.spv.inc"
    ;
SHADER(join)
#include "join.spv.inc"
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

using lbb::vk::Buffer;
using lbb::vk::Pipeline;
using Constants = std::vector<uint32_t>;
using Buffers = std::vector<const Buffer*>;

enum : uint32_t { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30, FP8 = 100 };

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

struct Select : State {
    uint32_t n, ratio, top;
    Buffer scores, pos, histogram, found, marks, counts;
    std::unique_ptr<Pipeline> staged, count, digit, mark, write;

    Select(const lbb_case& c, int index) : State(index, get(c, "m")), n(get(c, "n")), ratio(get(c, "ratio")), top(get(c, "top")) {
        const size_t M = m, width = (size_t(top) + 1) * ratio;
        if (n < 1 || ratio < 1 || top < 1) throw lbb::Unsupported("n, ratio and top are at least 1");
        if (M * n > 0xffffffffu || (size_t(n) + 1) * ratio > 0x7fffffffu || M * width > 0xffffffffu) throw lbb::Unsupported("too many tokens or groups");
        scores.load(device, lbb::input(c, "scores", int64_t(M * n)), M * n * 4);
        pos.load(device, lbb::input<int32_t>(c, "pos", m), M * 4);
        out.alloc(device, M * width * 4);
        const uint32_t room = divide_up(n, 256) * 256;
        if (room < 65536 && 4 * room + 2080 <= shared) {
            staged = make(select_staged_code, {&scores, &pos, &out}, 16, {room}, 4 * room + 2080);
            return;
        }
        const std::vector<uint32_t> zeros(M * 2048);
        histogram.load(device, zeros.data(), zeros.size() * 4);
        found.alloc(device, M * 8);
        marks.alloc(device, M * parts() * 256 * 8);
        counts.alloc(device, M * parts() * 8);
        const Buffers all = {&scores, &pos, &out, &histogram, &found, &marks, &counts};
        count = make(select_histogram_code, all, 16, {}, 8192);
        digit = make(select_digit_code, all, 16, {}, 2176);
        mark = make(select_mark_code, all, 16, {}, 64);
        write = make(select_write_code, all, 16, {}, 2176);
    }
    uint32_t parts() const { return divide_up(n, 8192); }
    void once(VkCommandBuffer cb) override {
        if (staged) {
            const uint32_t push[4] = {m, n, ratio, top};
            return staged->dispatch(cb, push, sizeof push, m);
        }
        uint32_t push[4] = {n, ratio, top, 0};
        for (uint32_t shift : {21u, 10u, 0u}) {
            push[3] = shift;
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

// The shared memory of attend.comp and attend_fp8.comp in bytes; their arrays, in their order.
uint32_t attend_bytes(uint32_t type, uint32_t sets, uint32_t turned_row, uint32_t shares) {
    const uint32_t parts = type == F32 || type == Q8_0 ? 2 : 1;
    return 4 * (parts * 16 * 292 + (parts == 1 ? 512 * turned_row : 1) + sets * 16 * (16 * shares + 4) + std::max(sets * 32 * 12, 16u * 36) +
                sets * 16 + sets * shares * 16 + 2 * sets * shares + 16);
}
uint32_t attend_fp8_bytes(uint32_t sets, uint32_t pad, uint32_t shares) {
    return 4 * (32 * (256 + pad) + sets * 16 * (32 * shares + pad) + sets * 16 * 16 + 2 * sets * 16 + sets * 16 + 32 + 4 * 32 + sets * shares * 16);
}

struct Attend : State {
    const bool rounded;
    uint32_t heads, latent, rope, type, groups = 0;  // groups: workgroups for a token's heads
    struct Push {
        uint32_t m, heads, cap, span, pieces, piece;
        float scale;
    } push{};
    Buffer ql, qr, rows, scales, kr, reads, sink, part, top;
    std::unique_ptr<Pipeline> attend, join;

    // Shaders read rows 16 bytes at a time.
    void load(Buffer& to, const void* from, size_t bytes) {
        if (bytes > 0xfffffff0u) throw lbb::Unsupported("a tensor of 4 GiB or more");
        std::vector<uint8_t> padded(std::max<size_t>((bytes + 15) / 16, 1) * 16);
        if (bytes) std::memcpy(padded.data(), from, bytes);
        to.load(device, padded.data(), padded.size());
    }

    Attend(const lbb_case& c, int index)
        : State(index, get(c, "m")), rounded(!std::strcmp(c.op, "attend_fp8")), heads(get(c, "heads")), latent(get(c, "latent")),
          rope(get(c, "rope")), type(get(c, "type")) {
        const uint32_t cap = get(c, "cap"), k = get(c, "k"), window = get(c, "window"), span = k ? k : window;
        if (latent < 64 || latent > 512 || latent % 64 || rope > 64 || rope % 16) throw lbb::Unsupported("latent must be a multiple of 64 up to 512, rope one of 16 up to 64");
        if (type != F32 && type != F16 && type != BF16 && type != Q8_0 && type != FP8) throw lbb::Unsupported("unknown type of latent rows");
        if (rounded && type != FP8) throw lbb::Unsupported("attend_fp8 reads FP8 rows");
        if (heads < 1 || heads > 32767 || cap < 1 || span < 1) throw lbb::Unsupported("1 to 32,767 heads");
        if (!has_matrices(device) || !keeps_subnormal_float16(device)) throw lbb::Unavailable("no float16 cooperative matrices, or no subnormal float16 numbers");
        const size_t queries = size_t(m) * heads, values = size_t(cap) * latent;
        load(ql, lbb::input(c, "ql", int64_t(queries * latent)), queries * latent * 4);
        load(qr, lbb::input(c, "qr", int64_t(queries * rope)), queries * rope * 4);
        load(sink, lbb::input(c, "sink", heads), heads * 4);
        if (type == F32) load(rows, lbb::input(c, "c", int64_t(values)), values * 4);
        else if (type == F16 || type == BF16) load(rows, lbb::input<uint16_t>(c, "c", int64_t(values)), values * 2);
        else load(rows, lbb::input<uint8_t>(c, "c_codes", int64_t(values)), values);
        if (type == Q8_0) load(scales, lbb::input<uint16_t>(c, "c_scales", int64_t(values / 32)), values / 16);
        else if (type == FP8) load(scales, lbb::input(c, "c_scales", cap), size_t(cap) * 4);
        else scales.alloc(device, 16);
        load(kr, lbb::input(c, "kr", int64_t(size_t(cap) * rope)), size_t(cap) * rope * 4);
        const size_t entries = size_t(m) * (k ? k : 2);
        load(reads, lbb::input<int32_t>(c, k ? "idx" : "span", int64_t(entries)), entries * 4);
        out.alloc(device, queries * latent * 4);

        push = {m, heads, cap, span, 1, span, float(lbb::param(c, "scale"))};
        const bool nvidia = device.properties.vendorID == 0x10de;  // what depends on it is measured
        const bool many = m >= 32 && !nvidia;
        const uint32_t shares = nvidia || many ? 4 : 8, turned_row = nvidia ? 8 : 12, pad = nvidia ? 0 : 4;
        uint32_t sets = many && heads > 16 ? 2 : 1;
        const auto needs = [&] { return rounded ? attend_fp8_bytes(sets, pad, shares) : attend_bytes(type, sets, turned_row, shares); };
        if (needs() > shared) sets = 1;
        groups = divide_up(heads, 16 * sets);
        if (rounded) {
            push.pieces = get(c, "parts");
            if (push.pieces < 1 || push.pieces > 65535) throw lbb::Unsupported("1 to 65,535 parts");
        } else {
            // The rows are cut into pieces until there is work for the whole GPU.
            const uint32_t wanted = nvidia ? span > 1024 ? 160 : 92 : 40;
            const uint32_t pieces = std::min(divide_up(wanted, size_t(m) * groups), divide_up(span, 64));
            push.piece = divide_up(divide_up(span, pieces), 16) * 16;
            push.pieces = divide_up(span, push.piece);
            push.scale = float(lbb::param(c, "scale") * 1.4426950408889634);
        }
        const bool cut = push.pieces > 1;
        if (cut && push.pieces * queries * latent * 4 > 0xfffffff0u) throw lbb::Unsupported("too many tokens for so many parts");
        if (cut) part.alloc(device, push.pieces * queries * latent * 4);
        top.alloc(device, push.pieces * queries * 8);
        const Buffers all = {&ql, &qr, &rows, &scales, &kr, &reads, &sink, cut ? &part : &out, &top};
        if (rounded) attend = make(attend_fp8_code, all, sizeof push, {type, latent, rope, k > 0, sets, pad, shares, 32 * shares * sets, nvidia}, needs());
        else attend = make(attend_code, all, sizeof push, {type, latent, rope, k > 0, sets, turned_row, shares, 32 * shares * sets}, needs());
        if (cut) join = make(join_code, {&part, &top, &sink, &out}, 12, {latent, !rounded}, 0);
    }

    void once(VkCommandBuffer cb) override {
        attend->dispatch(cb, &push, sizeof push, groups, push.pieces, m);
        if (!join) return;
        lbb::vk::barrier(cb);
        const uint32_t sizes[3] = {m, heads, push.pieces};
        join->dispatch(cb, sizes, sizeof sizes, heads * divide_up(latent, 256), m);
    }
    void read(const lbb_case& c) override { read_as<float>(c, "y"); }
};

State* open(const lbb_case& c, int device) {
    const std::string op = c.op;
    if (op == "select") return new Select(c, device);
    if (op == "attend" || op == "attend_fp8") return new Attend(c, device);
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
