#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t pairs_code[] =
#include "pairs.spv.inc"
    ;
const uint32_t rounded_code[] =
#include "rounded.spv.inc"
    ;
const uint32_t floats_code[] =
#include "floats.spv.inc"
    ;
const uint32_t peaks_code[] =
#include "peaks.spv.inc"
    ;
const uint32_t rows0_code[] =
#include "rows0.spv.inc"
    ;
const uint32_t rows8_code[] =
#include "rows8.spv.inc"
    ;
const uint32_t tile0_1_code[] =
#include "tile0_1.spv.inc"
    ;
const uint32_t tile0_2_code[] =
#include "tile0_2.spv.inc"
    ;
const uint32_t tile8_1_code[] =
#include "tile8_1.spv.inc"
    ;
const uint32_t tile8_2_code[] =
#include "tile8_2.spv.inc"
    ;
const uint32_t pairs_mx_code[] =
#include "pairs_mx.spv.inc"
    ;
const uint32_t rounded_mx_code[] =
#include "rounded_mx.spv.inc"
    ;
const uint32_t floats_mx_code[] =
#include "floats_mx.spv.inc"
    ;
const uint32_t rows4_mx_code[] =
#include "rows4_mx.spv.inc"
    ;
const uint32_t rows8_mx_code[] =
#include "rows8_mx.spv.inc"
    ;
const uint32_t tile4_mx_1_code[] =
#include "tile4_mx_1.spv.inc"
    ;
const uint32_t tile4_mx_2_code[] =
#include "tile4_mx_2.spv.inc"
    ;
const uint32_t tile8_mx_1_code[] =
#include "tile8_mx_1.spv.inc"
    ;
const uint32_t tile8_mx_2_code[] =
#include "tile8_mx_2.spv.inc"
    ;
const uint32_t add_mx_code[] =
#include "add_mx.spv.inc"
    ;
const uint32_t taken0_code[] =
#include "taken0.spv.inc"
    ;
const uint32_t taken8_code[] =
#include "taken8.spv.inc"
    ;
const uint32_t taken4_mx_code[] =
#include "taken4_mx.spv.inc"
    ;
const uint32_t taken8_mx_code[] =
#include "taken8_mx.spv.inc"
    ;
const uint32_t add_code[] =
#include "add.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

struct Code {
    const uint32_t* words;
    size_t bytes;
};
#define CODE(NAME) Code{NAME##_code, sizeof NAME##_code}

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
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel) return false;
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

// The bytes of shared memory that tile.comp declares. A driver may accept more than the device has, and hang.
uint32_t shared_bytes(uint32_t rows, uint32_t step, uint32_t pad, bool mx) {
    return 2 * rows * (step * 16 + pad) * 4 + 256 * 4 + rows * 4 + 256 * 4 + (mx ? 2 * rows * step * 4 : 0);
}

constexpr uint32_t NVFP4 = 0, FP8_TENSOR = 1, FP8_ROW = 2, FP8_BLOCK = 3, MXFP4 = 4, MXFP8 = 5;
constexpr uint32_t TILE_MIN = 2;  // tokens from which tiles are faster
constexpr uint32_t FEW = 8;       // up to so many rows are done in float32: the matrices' sums are less exact, which shows when few outputs cancel
constexpr uint32_t TILES = 128;   // the columns are split until there are about this many tiles

struct State {
    lbb::vk::Device device;
    const bool quant, mx;  // quant: the operation rounds the activations
    uint32_t format, n, k, m, groups = 1, across = 1, high = 2, splits = 1;
    float x_scale = 1, last = 1;
    bool tiled = false;
    Buffer W, scale, x, y, parts, scales, peak, taken, part;
    std::unique_ptr<Pipeline> peaks, prepare, multiply, add, rest;

    State(const lbb_case& c, int index)
        : device(index), quant(std::strcmp(c.op, "mul")), mx(lbb::param(c, "format") >= MXFP4), format(uint32_t(lbb::param(c, "format"))), n(uint32_t(lbb::param(c, "n"))),
          k(uint32_t(lbb::param(c, "k"))), m(uint32_t(lbb::param(c, "m"))) {
        if (format > MXFP8) throw lbb::Unsupported("format 0 (NVFP4), 1, 2 or 3 (FP8), 4 (MXFP4) or 5 (MXFP8)");
        if (quant && std::strcmp(c.op, mx ? "mul_mxfp8" : "mul_quant")) throw lbb::Unsupported(std::string("no operation ") + c.op + " for this format");
        if (n < 1 || m < 1 || k < 1 || (format == NVFP4 && k % 16) || (mx && k % 32)) throw lbb::Unsupported("k is not a whole number of groups");
        if (m > 65520) throw lbb::Unsupported("at most 65,520 tokens");
        const bool fp4 = format == NVFP4 || format == MXFP4, whole = k % 32 == 0;
        const size_t bytes = size_t(n) * k / (fp4 ? 2 : 1), M = m;
        if (size_t(n) * k > 0xffffff00u) throw lbb::Unsupported("a matrix of 4 Gi weights or more");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!has_halves(device)) throw lbb::Unavailable("no float16 arithmetic that keeps subnormal numbers");
        load(W, lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        if (format == NVFP4) {
            load(scale, lbb::input<uint8_t>(c, "scale", int64_t(bytes / 8)), bytes / 8);
        } else if (mx) {
            load(scale, lbb::input<uint8_t>(c, "scale", int64_t(size_t(n) * k / 32)), size_t(n) * k / 32);
        } else {
            const size_t count = format == FP8_TENSOR ? 1 : format == FP8_ROW ? n : size_t(divide_up(n, 128)) * divide_up(k, 128);
            load(scale, lbb::input(c, "scale", int64_t(count)), count * 4);
        }
        if (quant && format <= FP8_TENSOR) x_scale = lbb::input(c, "x_scale", 1)[0];
        if (format == NVFP4) last = 1 / lbb::input(c, "global_scale", 1)[0];
        x.load(device, lbb::input(c, "x", int64_t(M * k)), M * k * 4);
        y.alloc(device, M * n * 4);
        peak.alloc(device, M * 4);
        tiled = m >= TILE_MIN && n > FEW && has_matrices(device);
        if (mx ? quant || tiled : quant && format == FP8_ROW) make(peaks, CODE(peaks), {&x, &peak}, 4, {});
        if (!tiled) {
            parts.alloc(device, quant ? M * k * 4 : 4);
            scales.alloc(device, quant && mx ? M * k / 8 : 4);
            if (quant) make(prepare, mx ? CODE(floats_mx) : CODE(floats), {&x, &parts, &scales, &peak}, 12, {format});
            if (mx) make(multiply, fp4 ? CODE(rows4_mx) : CODE(rows8_mx), {&W, &scale, quant ? &parts : &x, &y, &scales, &peak}, 12, {format, whole, quant});
            else make(multiply, fp4 ? CODE(rows0) : CODE(rows8), {&W, &scale, quant ? &parts : &x, &y}, 12, {format, whole});
            return;
        }
        const bool nvidia = device.properties.vendorID == 0x10de;  // measured
        groups = m <= 16 ? 1 : 2;
        across = m <= 32 ? 1 : 2;
        high = nvidia && m > 32 ? 4 : 2;
        const uint32_t pad = nvidia ? 0 : 4, step = nvidia ? 1 : 2;  // 64 * high / across * step is at least 128
        if (shared_bytes(64 * high / across, step, pad, mx) > device.properties.limits.maxComputeSharedMemorySize) throw lbb::Unavailable("not enough shared memory");
        if (quant && format == NVFP4) last /= x_scale;
        const size_t segments = size_t(divide_up(m, 16)) * divide_up(k, 128);
        parts.alloc(device, segments * 4096 * (quant ? 1 : 2));
        scales.alloc(device, segments * (mx ? 256 : 64));
        std::vector<const Buffer*> split = {&x, &parts, &scales, &peak};
        if (!quant) {
            taken.alloc(device, size_t(divide_up(m, 16)) * divide_up(k, 32) * 64);
            split.push_back(&taken);
            std::vector<const Buffer*> some = {&W, &scale, &x, &taken, &y};
            if (mx) some.push_back(&peak);
            make(rest, mx ? fp4 ? CODE(taken4_mx) : CODE(taken8_mx) : fp4 ? CODE(taken0) : CODE(taken8), some, 16, {format, whole});
        }
        make(prepare, mx ? quant ? CODE(rounded_mx) : CODE(pairs_mx) : quant ? CODE(rounded) : CODE(pairs), split, 12, {format});
        const uint32_t tiles = divide_up(n, 64 * high / across) * divide_up(m, 16 * groups * across);
        splits = std::min(divide_up(nvidia && m > 32 ? 2 * TILES : TILES, tiles), divide_up(k, 256));
        if (splits > 1) {
            part.alloc(device, splits * M * n * 4);
            if (mx) make(add, CODE(add_mx), {&part, &y, &peak}, 12, {});
            else make(add, CODE(add), {&part, &y}, 12, {});
        }
        const Code tile = mx ? fp4 ? quant ? CODE(tile4_mx_1) : CODE(tile4_mx_2) : quant ? CODE(tile8_mx_1) : CODE(tile8_mx_2)
                             : fp4 ? quant ? CODE(tile0_1) : CODE(tile0_2) : quant ? CODE(tile8_1) : CODE(tile8_2);
        std::vector<const Buffer*> all = {&W, &scale, &parts, &scales, splits > 1 ? &part : &y};
        if (mx) all.push_back(&peak);
        make(multiply, tile, all, 16, {format, whole, groups, across, high, pad, step});
    }

    // The shaders read W and the scales by whole groups: up to 36 bytes from any place in the matrix.
    void load(Buffer& b, const void* data, size_t bytes) {
        std::vector<uint8_t> padded((bytes + 43) / 4 * 4);
        std::memcpy(padded.data(), data, bytes);
        b.load(device, padded.data(), padded.size());
    }
    void make(std::unique_ptr<Pipeline>& p, Code code, const std::vector<const Buffer*>& buffers, uint32_t push,
              const std::vector<uint32_t>& constants) {
        p = std::make_unique<Pipeline>(device, code.words, code.bytes, buffers, push, constants, 32);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (peaks) {
                peaks->dispatch(cb, &k, 4, m);
                if (!mx || tiled) lbb::vk::barrier(cb);  // else prepare does not need them
            }
            if (prepare) {
                const struct { uint32_t k, m; float x_scale; } push{k, m, x_scale};
                prepare->dispatch(cb, &push, sizeof push, divide_up(k, 256), tiled ? divide_up(m, 16) * 16 : m);
                lbb::vk::barrier(cb);
            }
            if (!tiled) {
                const struct { uint32_t n, k; float last; } push{n, k, last};
                multiply->dispatch(cb, &push, sizeof push, divide_up(n, 64), m);
                return;
            }
            const struct { uint32_t n, k, m; float last; } push{n, k, m, last};
            multiply->dispatch(cb, &push, sizeof push, divide_up(n, 64 * high / across), divide_up(m, 16 * groups * across), splits);
            if (add) {
                const uint32_t sizes[3] = {n, m, splits};
                lbb::vk::barrier(cb);
                add->dispatch(cb, sizes, sizeof sizes, divide_up(n, 256), m);
            }
            if (rest) {
                lbb::vk::barrier(cb);
                rest->dispatch(cb, &push, sizeof push, divide_up(n, 256), divide_up(m, 16));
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
