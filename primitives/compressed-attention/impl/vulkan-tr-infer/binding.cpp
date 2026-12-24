#include "vulkan.h"

#include <algorithm>

namespace {

#define SHADER(name) const uint32_t name##_code[] =
SHADER(pool)
#include "pool.spv.inc"
    ;
SHADER(candidates_groups)
#include "candidates_groups.spv.inc"
    ;
SHADER(candidates_histogram)
#include "candidates_histogram.spv.inc"
    ;
SHADER(candidates_digit)
#include "candidates_digit.spv.inc"
    ;
SHADER(candidates_count)
#include "candidates_count.spv.inc"
    ;
SHADER(candidates_write)
#include "candidates_write.spv.inc"
    ;
SHADER(score_bf16)
#include "score_bf16.spv.inc"
    ;
SHADER(attend)
#include "attend.spv.inc"
    ;
SHADER(attend_join)
#include "attend_join.spv.inc"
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
        if (m < 1 || m > 65535) throw lbb::Unsupported("1 to 65,535 tokens or blocks");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
    }
    virtual ~State() = default;
    virtual void once(VkCommandBuffer cb) = 0;
    virtual void read(const lbb_case& c) = 0;
    // A buffer of a tensor that may have no elements.
    template <class T>
    void load(const lbb_case& c, Buffer& to, const std::string& name, size_t count) const {
        const T* from = lbb::input<T>(c, name.c_str(), int64_t(count));
        std::vector<uint8_t> padded(std::max<size_t>(16, (count * sizeof(T) + 15) / 16 * 16));  // attend.comp reads 16 bytes at a time
        if (count) std::memcpy(padded.data(), from, count * sizeof(T));
        to.load(device, padded.data(), padded.size());
    }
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

struct Pool : State {
    uint32_t dim;
    struct Push {
        uint32_t blocks, ratio, overlap, before, rot;
        float eps;
    } push;
    Buffer v, g, norm, turn;
    std::unique_ptr<Pipeline> pool;

    Pool(const lbb_case& c, int index) : State(index, get(c, "blocks")), dim(get(c, "dim")) {
        push = {m, get(c, "ratio"), get(c, "overlap"), get(c, "before"), get(c, "rot"), float(lbb::param(c, "eps"))};
        if (dim < 1 || dim > 1024) throw lbb::Unsupported("dim is 1 to 1,024");
        if (push.ratio < 1 || push.rot > dim || push.rot % 2 || (dim % 2 && push.rot) || push.before > push.overlap) throw lbb::Unsupported("bad shape");
        const size_t count = size_t(push.before + m) * push.ratio * dim * (1 + push.overlap);
        if (count > 0xffffffffu) throw lbb::Unsupported("too many blocks");
        load<float>(c, v, "v", count);
        load<float>(c, g, "g", count);
        load<float>(c, norm, "norm", dim);
        load<float>(c, turn, "turn", size_t(m) * push.rot);
        out.alloc(device, size_t(m) * dim * 4);
        pool = make(pool_code, {&v, &g, &norm, &turn, &out}, sizeof push, {dim}, 1024);
    }
    void once(VkCommandBuffer cb) override { pool->dispatch(cb, &push, sizeof push, m); }
    void read(const lbb_case& c) override { read_as<float>(c, "c"); }
};

struct Candidates : State {
    uint32_t n, top, size;
    Buffer scores, visible, histogram, found, keys, counts;
    std::unique_ptr<Pipeline> groups, histo, digit, count, write;

    Candidates(const lbb_case& c, int index) : State(index, get(c, "m")), n(get(c, "n")), top(get(c, "top")), size(get(c, "size")) {
        if (n < 1 || top < 1 || size < 1) throw lbb::Unsupported("bad shape");
        if (!device.v12.storageBuffer8BitAccess || !device.v12.shaderInt8) throw lbb::Unavailable("no storage buffers of bytes");
        const size_t M = m;
        if (M * n > 0xffffffffu) throw lbb::Unsupported("too many tokens or rows");
        load<float>(c, scores, "scores", M * n);
        load<int32_t>(c, visible, "visible", M);
        out.alloc(device, M * n);
        const std::vector<uint32_t> zeros(M * 2048);
        histogram.load(device, zeros.data(), zeros.size() * 4);
        found.alloc(device, M * 8);
        keys.alloc(device, M * divide_up(n, size) * 4);
        counts.alloc(device, M * parts() * 4);
        const Buffers all = {&scores, &visible, &out, &histogram, &found, &keys, &counts};
        groups = make(candidates_groups_code, all, 16, {}, 0);
        histo = make(candidates_histogram_code, all, 16, {}, 8192);
        digit = make(candidates_digit_code, all, 16, {}, 1088);
        count = make(candidates_count_code, all, 16, {}, 4);
        write = make(candidates_write_code, all, 16, {}, 1088);
    }
    uint32_t parts() const { return divide_up(divide_up(n, size), 8192); }
    void once(VkCommandBuffer cb) override {
        uint32_t push[4] = {n, top, size, 0};
        const auto step = [&](const Pipeline& p, uint32_t x, uint32_t y) {
            p.dispatch(cb, push, sizeof push, x, y);
            lbb::vk::barrier(cb);
        };
        step(*groups, parts(), m);
        for (uint32_t shift : {21u, 10u, 0u}) {
            push[3] = shift;
            step(*histo, parts(), m);
            step(*digit, m, 1);
        }
        step(*count, parts(), m);
        write->dispatch(cb, push, sizeof push, parts(), m);
    }
    void read(const lbb_case& c) override {
        std::vector<uint8_t> all(out.bytes);
        out.read(all.data(), all.size());
        const size_t count = size_t(m) * n;
        std::memcpy(lbb::output<uint8_t>(c, "mask", int64_t(count)), all.data(), count);
    }
};

struct Score : State {
    uint32_t x, y;
    struct Push {
        uint32_t m, n;
        float scale;
    } push;
    Buffer q, w, keys, visible;
    std::unique_ptr<Pipeline> score;

    Score(const lbb_case& c, int index) : State(index, get(c, "m")) {
        const uint32_t heads = get(c, "heads"), dim = get(c, "dim"), n = get(c, "n");
        push = {m, n, float(lbb::param(c, "scale"))};
        if (heads < 1 || heads > 128 || dim < 16 || dim % 16 || dim > 128) throw lbb::Unsupported("1 to 128 heads of a multiple of 16 up to 128 channels");
        if (!has_matrices(device)) throw lbb::Unavailable("no float16 cooperative matrices");
        const size_t M = m;
        if (n < 1 || n > 65535u * 64u || M * n > 0xffffffffu || M * heads * dim > 0xffffffffu || size_t(n) * dim > 0xffffffffu) throw lbb::Unsupported("too many tokens or rows");
        load<float>(c, q, "q", M * heads * dim);
        load<float>(c, w, "w", M * heads);
        load<float>(c, keys, "keys", size_t(n) * dim);
        load<int32_t>(c, visible, "visible", M);
        out.alloc(device, M * n * 4);
        const uint32_t per = divide_up(heads, 16);
        uint32_t tokens = std::min(m, std::max(1u, 8 / per));
        const auto needs = [&] {
            const uint32_t subgroups = tokens * per;
            return 4 * std::max(64u, 16 * subgroups) * (dim / 2 + 4) + 4 * (64 + 16 * subgroups) + 1536 * subgroups;
        };
        while (tokens > 1 && needs() > shared) --tokens;
        x = divide_up(n, 64), y = divide_up(m, tokens);
        score = make(score_bf16_code, {&q, &w, &keys, &visible, &out}, sizeof push, {dim, heads, tokens, 32 * tokens * per}, needs());
    }
    void once(VkCommandBuffer cb) override { score->dispatch(cb, &push, sizeof push, x, y); }
    void read(const lbb_case& c) override { read_as<float>(c, "scores"); }
};

struct Attend : State {
    uint32_t tiles = 0;  // workgroups a token and piece
    struct Push {
        VkDeviceAddress kv, ckv, kv_scales, ckv_scales;
        uint32_t m, k, heads, cap, piece, pieces, from_sink;
        float scale;
    } push{};
    uint32_t dim, rot;
    Buffer q, sink, span, picks, count, turn, kv, ckv, kv_scales, ckv_scales, part, head;
    std::unique_ptr<Pipeline> attend, join;

    void rows(const lbb_case& c, const std::string& name, uint32_t type, size_t n, Buffer& data, Buffer& scales) {
        const size_t values = n * dim;
        if (values > 0xffffffffu) throw lbb::Unsupported("too many rows");
        if (type == F32) load<float>(c, data, name, values);
        else if (type != Q8_0) load<uint16_t>(c, data, name, values);
        else {
            load<uint8_t>(c, data, name + "_codes", values);
            load<uint16_t>(c, scales, name + "_scales", values / 32);
        }
    }

    Attend(const lbb_case& c, int index) : State(index, get(c, "m")), dim(get(c, "dim")), rot(get(c, "rot")) {
        const bool rounded = !std::strcmp(c.op, "attend_bf16");
        const uint32_t type = get(c, "type"), heads = get(c, "heads"), k = get(c, "k"), window = get(c, "window");
        if (type != F32 && type != F16 && type != BF16 && type != Q8_0) throw lbb::Unsupported("unknown type of cache");
        if (dim < 16 || dim > 512 || dim % 16 || (type == Q8_0 && dim % 32)) throw lbb::Unsupported("dim is a multiple of 16 up to 512, for Q8_0 of 32");
        if (heads < 1 || rot > dim || rot % 2) throw lbb::Unsupported("bad shape");
        if (!has_matrices(device) || !keeps_subnormal_float16(device)) throw lbb::Unavailable("no float16 cooperative matrices, or no subnormal float16 numbers");
        if (!device.v12.bufferDeviceAddress) throw lbb::Unavailable("no buffer device addresses");
        const size_t M = m;
        if (M * heads * dim > 0xffffffffu) throw lbb::Unsupported("too many tokens");
        load<float>(c, q, "q", M * heads * dim);
        load<float>(c, sink, "sink", heads);
        load<int32_t>(c, span, "span", M * 2);
        load<int32_t>(c, picks, "picks", M * k);
        load<int32_t>(c, count, "count", M);
        load<float>(c, turn, "turn", M * rot);
        rows(c, "kv", type, get(c, "cap"), kv, kv_scales);
        rows(c, "ckv", type, get(c, "blocks"), ckv, ckv_scales);
        out.alloc(device, M * heads * dim * 4);

        const uint32_t wide = dim <= 64 ? 1 : dim <= 128 ? 2 : dim <= 256 ? 4 : 8, most = window + k;
        const uint32_t row_parts = !rounded && (type == F32 || type == Q8_0) ? 2 : 1, parts = rounded ? 1 : 2;
        const bool nvidia = device.properties.vendorID == 0x10de;
        uint32_t subgroups = std::max(wide, std::min(8u, divide_up(heads, 16) * wide)), step = nvidia ? 16 : 32;
        const auto needs = [&] {
            const uint32_t width = 64 * wide;
            return 4 * (row_parts * step * (width / 2 + 4) + subgroups / wide * parts * 16 * (step / 2 + 4) + subgroups * 16 * (step + 4) + subgroups * 32 + (rounded ? subgroups * 32 : 1) + 256);
        };
        if (needs() > shared) step = 16;
        tiles = divide_up(heads, 16 * subgroups / wide);
        if (M * tiles > 65535) throw lbb::Unsupported("too many tokens and heads");
        if (rounded) {
            const uint32_t cut = get(c, "parts");
            push.pieces = std::max(cut, 1u);
            push.from_sink = cut == 0;
        } else {  // until there is work for the whole GPU
            const uint32_t wanted = nvidia ? 92 : 80, least = 64;
            push.pieces = std::max(1u, std::min(divide_up(wanted, M * tiles), divide_up(most, least)));
            push.piece = std::max(1u, divide_up(divide_up(most, push.pieces), 32)) * 32;
            push.pieces = std::max(1u, divide_up(most, push.piece));
        }
        push.kv = kv.address, push.ckv = ckv.address, push.kv_scales = kv_scales.address, push.ckv_scales = ckv_scales.address;
        push.m = m, push.k = k, push.heads = heads, push.cap = get(c, "cap");
        push.scale = rounded ? float(lbb::param(c, "scale")) : float(lbb::param(c, "scale") * 1.4426950408889634);
        if (push.pieces * M * heads * dim > 0xffffffffu) throw lbb::Unsupported("too many tokens");
        part.alloc(device, push.pieces * M * heads * dim * 4);
        head.alloc(device, push.pieces * M * heads * 8);
        attend = make(attend_code, {&q, &sink, &span, &picks, &count, &part, &head}, sizeof push,
                      {type, dim, wide, subgroups, step, 32 * subgroups, rounded, row_parts}, needs());
        join = make(attend_join_code, {&part, &head, &sink, &turn, &out}, 20, {dim, rounded}, 0);
    }

    void once(VkCommandBuffer cb) override {
        attend->dispatch(cb, &push, sizeof push, m * tiles, 1, push.pieces);
        lbb::vk::barrier(cb);
        const uint32_t sizes[5] = {m, push.heads, push.pieces, rot, push.from_sink};
        const uint32_t all = divide_up(size_t(m) * push.heads, 512 / dim), x = std::min(all, 32768u);
        join->dispatch(cb, sizes, sizeof sizes, x, divide_up(all, x));
    }
    void read(const lbb_case& c) override { read_as<float>(c, "y"); }
};

State* open(const lbb_case& c, int device) {
    const std::string op = c.op;
    if (op == "pool") return new Pool(c, device);
    if (op == "candidates") return new Candidates(c, device);
    if (op == "score_bf16") return new Score(c, device);
    if (op == "attend" || op == "attend_bf16") return new Attend(c, device);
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
