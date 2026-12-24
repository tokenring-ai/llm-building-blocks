// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// Written for this repository; the size of a record is KVarN's, see kvarn.glsl.
#include "vulkan.h"

#include <algorithm>

namespace {

#define SHADER(name) const uint32_t name##_code[] =
SHADER(encode)
#include "encode.spv.inc"
    ;
SHADER(decode)
#include "decode.spv.inc"
    ;
SHADER(attend_plain)
#include "attend_plain.spv.inc"
    ;
SHADER(attend_codes)
#include "attend_codes.spv.inc"
    ;
SHADER(rotate)
#include "rotate.spv.inc"
    ;
SHADER(join)
#include "join.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;
using Constants = std::vector<uint32_t>;
using Buffers = std::vector<const Buffer*>;

constexpr uint32_t T = 128;  // positions of a tile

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

uint32_t record_bytes(uint32_t dim) {
    const uint32_t used = 102 * dim + 768;
    if (dim < 256) return (used + 7) / 8 * 8;
    uint32_t size = T;
    while (size < used) size *= 2;
    return size;
}

struct State {
    lbb::vk::Device device;
    const uint32_t shared, dim, kv_heads, stride;  // `shared`: the device's limit of shared memory in bytes; `stride`: words of a record
    State(const lbb_case& c, int index)
        : device(index), shared(device.properties.limits.maxComputeSharedMemorySize), dim(get(c, "dim")), kv_heads(get(c, "kv_heads")), stride(record_bytes(dim) / 4) {
        if (dim != 32 && dim != 64 && dim != 128 && dim != 256 && dim != 512) throw lbb::Unsupported("heads of 32, 64, 128, 256 or 512 channels");
        if (kv_heads < 1 || kv_heads > 65535) throw lbb::Unsupported("1 to 65,535 heads");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
    }
    virtual ~State() = default;
    virtual void once(VkCommandBuffer cb) const = 0;
    virtual void read(const lbb_case& c) const = 0;

    template <class V>
    void load(const lbb_case& c, Buffer& to, const char* name, size_t count) const {
        if (count > 0xffffffffu) throw lbb::Unsupported("too large");
        to.load(device, lbb::input<V>(c, name, int64_t(count)), count * sizeof(V));
    }
    // `needs`: the shader's shared memory. More than the device has would hang some GPUs without a word.
    template <size_t N>
    std::unique_ptr<Pipeline> make(const uint32_t (&code)[N], const Buffers& buffers, size_t push, const Constants& constants, size_t needs) const {
        if (needs > shared) throw lbb::Unavailable("not enough shared memory");
        return std::make_unique<Pipeline>(device, code, sizeof code, buffers, uint32_t(push), constants, 32);
    }
};

struct Encode : State {
    const uint32_t tiles;
    Buffer k, v, records;
    std::unique_ptr<Pipeline> encode;
    Encode(const lbb_case& c, int index) : State(c, index), tiles(get(c, "tiles")) {
        if (tiles < 1 || tiles > 65535) throw lbb::Unsupported("1 to 65,535 tiles");
        if (device.properties.limits.maxComputeWorkGroupInvocations < 1024 || device.properties.limits.maxComputeWorkGroupSize[0] < 1024)
            throw lbb::Unavailable("no workgroups of 1,024");
        load<uint16_t>(c, k, "k", size_t(tiles) * T * kv_heads * dim);
        load<uint16_t>(c, v, "v", size_t(tiles) * T * kv_heads * dim);
        if (size_t(tiles) * kv_heads * stride > 0xffffffffu) throw lbb::Unsupported("too large");
        records.alloc(device, size_t(tiles) * kv_heads * stride * 4);
        const uint32_t needs = 4 * (std::min(dim, 128u) * (T / 2 + 2) + T + dim + 128 + std::max(2 * dim + T, dim + 2 * T));
        encode = make(encode_code, {&k, &v, &records}, 12, {dim}, needs);
    }
    void once(VkCommandBuffer cb) const override {
        // 1 / sqrt(dim) rounded to float16: a power of two, or 2^-n * 0x3DA8 for the others
        const bool even = dim == 64 || dim == 256;
        const float norm = even ? 1.f / (dim == 64 ? 8 : 16) : 0.70703125f / (dim == 32 ? 4 : dim == 128 ? 8 : 16);
        struct { uint32_t kv_heads, stride; float norm; } push{kv_heads, stride, norm};
        encode->dispatch(cb, &push, sizeof push, tiles, kv_heads, 2);
    }
    void read(const lbb_case& c) const override { records.read(lbb::output<uint8_t>(c, "records", int64_t(records.bytes)), records.bytes); }
};

struct Decode : State {
    const uint32_t planes;
    Buffer records, k, v;
    std::unique_ptr<Pipeline> decode;
    Decode(const lbb_case& c, int index) : State(c, index), planes(get(c, "tiles") * kv_heads) {
        if (planes < 1 || planes > 65535) throw lbb::Unsupported("1 to 65,535 tiles times heads");
        load<uint8_t>(c, records, "records", size_t(planes) * stride * 4);
        k.alloc(device, size_t(planes) * T * dim * 4);
        v.alloc(device, size_t(planes) * T * dim * 4);
        decode = make(decode_code, {&records, &k, &v}, 8, {dim}, 0);
    }
    void once(VkCommandBuffer cb) const override {
        const uint32_t push[] = {kv_heads, stride};
        decode->dispatch(cb, push, sizeof push, planes, T / 8, 2);
    }
    void read(const lbb_case& c) const override {
        k.read(lbb::output(c, "k", int64_t(k.bytes / 4)), k.bytes);
        v.read(lbb::output(c, "v", int64_t(v.bytes / 4)), v.bytes);
    }
};

struct Attend : State {
    const uint32_t m, n, heads;
    struct Push {
        uint32_t m, n, group, kv_heads, window, ring, stride, first, piece, base, own;
        float scale;
    } push{};
    enum { TILE_0, RECORDS, OWN };  // parts of the cache; OWN: the tiles that the queries are in
    struct Walk {
        uint32_t first, piece, pieces, part;
    };
    std::vector<Walk> walks;  // over the parts that are read
    uint32_t across = 0, pieces = 0, coded = 0, coded_end = 0;  // workgroups a head of the cache; the pieces of records are coded .. coded_end - 1
    Buffer q, rotated, k, v, records, part, head, y;
    std::unique_ptr<Pipeline> rotate, plain, codes, join;

    Attend(const lbb_case& c, int index) : State(c, index), m(get(c, "m")), n(get(c, "n")), heads(get(c, "heads")) {
        const uint32_t ring = get(c, "ring"), window = get(c, "window"), tiles = get(c, "tiles");
        if (dim > 256) throw lbb::Unsupported("heads of 32, 64, 128 or 256 channels");
        if (m < 1 || n < m || heads < 1 || heads % kv_heads || n > 0x7fffffffu) throw lbb::Unsupported("bad shape");
        if (ring < 1 || ring % T || n > ring + std::max(T, (n - m) / T * T)) throw lbb::Unsupported("the ring is too short");
        if (!has_matrices(device) || !keeps_subnormal_float16(device)) throw lbb::Unavailable("no float16 cooperative matrices, or no subnormal float16 numbers");
        const size_t rows = size_t(m) * heads;
        if (rows * dim > 0xffffffffu) throw lbb::Unsupported("too large");
        load<float>(c, q, "q", rows * dim);
        load<uint16_t>(c, k, "k", size_t(T + ring) * kv_heads * dim);
        load<uint16_t>(c, v, "v", size_t(T + ring) * kv_heads * dim);
        if (tiles) load<uint8_t>(c, records, "records", size_t(tiles) * kv_heads * stride * 4);
        y.alloc(device, rows * dim * 4);
        rotated.alloc(device, rows * dim * 4);

        const bool nvidia = device.properties.vendorID == 0x10de;
        const uint32_t queries = m * (heads / kv_heads), wide = dim <= 64 ? 1 : dim / 64;
        uint32_t subgroups = std::min(nvidia ? 4u : 8u, divide_up(queries, 16) * wide), step = 32;
        // The shared memory of attend_plain.comp and attend_codes.comp in bytes; their arrays, in their order
        const auto needs = [&](bool coded) {
            const uint32_t width = 64 * wide, by_channel = width * (step / 2 + 4), by_position = step * (width / 2 + 4);
            return 4 * (std::max(by_position, subgroups / wide * 32 * (step / 2 + 4)) + by_channel + subgroups * 16 * std::max(step + 4, coded ? 36u : 0u) +
                        subgroups * 32 + subgroups * 32 + (coded ? dim : 256));
        };
        if (std::max(needs(false), needs(true)) > shared) step = 16;
        across = divide_up(queries, 16 * subgroups / wide);
        if (across > 65535) throw lbb::Unsupported("too many queries");

        // The cache is cut into pieces until there is work for the whole GPU.
        const uint32_t start = n - m, seen = window && start >= window ? start - window + 1 : 0, last = (n - 1) / T * T;
        const size_t wanted = nvidia ? 184 : 80;
        const uint32_t length = uint32_t(std::max<size_t>(64, divide_up(size_t(n - seen) * across * kv_heads, wanted)));
        const auto walk = [&](uint32_t first, uint32_t end, uint32_t unit, uint32_t of) {
            if (first >= end) return;
            const uint32_t count = divide_up(end - first, std::max(length, unit)), piece = divide_up(divide_up(end - first, count), unit) * unit;
            walks.push_back({first, piece, divide_up(end - first, piece), of});
            pieces += walks.back().pieces;
        };
        walk(seen, std::min(n, T), 32, TILE_0);
        coded = pieces;
        walk(std::max(seen, T) / T * T, last, T, RECORDS);
        coded_end = pieces;
        walk(std::max({seen, T, start / T * T}), n, 32, OWN);
        if (pieces * rows * dim > 0x3fffffffu) throw lbb::Unsupported("too many queries");
        part.alloc(device, pieces * rows * dim * 4);
        head.alloc(device, pieces * rows * 8);

        push = {m, n, heads / kv_heads, kv_heads, window, ring, stride, 0, 0, 0, 0, float(lbb::param(c, "scale") * 1.4426950408889634)};
        const Constants constants = {dim, wide, subgroups, step, 32 * subgroups};
        plain = make(attend_plain_code, {&q, &k, &v, &part, &head}, sizeof push, constants, needs(false));
        if (coded_end > coded) {
            rotate = make(rotate_code, {&q, &rotated}, 16, {dim}, 0);
            codes = make(attend_codes_code, {&rotated, &records, &records, &part, &head}, sizeof push, constants, needs(true));
        }
        join = make(join_code, {&part, &head, &y}, 16, {dim}, 0);
    }

    void ends(VkCommandBuffer cb, const Pipeline& p) const {
        const uint32_t rows = m * heads, sizes[] = {rows, pieces, coded, coded_end}, all = divide_up(rows, 8), x = std::min(all, 65535u);
        p.dispatch(cb, sizes, sizeof sizes, x, divide_up(all, x));
    }
    void once(VkCommandBuffer cb) const override {
        const auto walk = [&](const Walk& w, uint32_t base) {
            Push p = push;
            p.first = w.first, p.piece = w.piece, p.base = base, p.own = w.part == OWN;
            (w.part == RECORDS ? codes : plain)->dispatch(cb, &p, sizeof p, across, kv_heads, w.pieces);
        };
        if (rotate) ends(cb, *rotate);
        uint32_t base = 0;
        for (const Walk& w : walks) {  // the plain ones need not wait for the rotated queries
            if (w.part != RECORDS) walk(w, base);
            base += w.pieces;
        }
        if (codes) {
            lbb::vk::barrier(cb);
            for (const Walk& w : walks)
                if (w.part == RECORDS) walk(w, coded);
        }
        lbb::vk::barrier(cb);
        ends(cb, *join);
    }
    void read(const lbb_case& c) const override { y.read(lbb::output(c, "y", int64_t(y.bytes / 4)), y.bytes); }
};

State* open(const lbb_case& c, int device) {
    const std::string op = c.op;
    if (op == "encode") return new Encode(c, device);
    if (op == "decode") return new Decode(c, device);
    if (op == "attend") return new Attend(c, device);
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
