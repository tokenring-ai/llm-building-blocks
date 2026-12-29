// Products of a batch with one or more matrices of k columns each: the pipelines and buffers of split.glsl and tile_*.comp. Used by binding.cpp.
#pragma once
#include "vulkan.h"

#include <algorithm>

namespace products {

using lbb::vk::Buffer;
using lbb::vk::Device;
using lbb::vk::Pipeline;

enum : uint32_t { Q8_0 = 8, Q4_K = 12, BF16 = 30, NVFP4 = 100 };

inline uint32_t divide_up(size_t a, size_t b) { return uint32_t((a + b - 1) / b); }

struct Code {
    const uint32_t* words;
    size_t bytes;
};

struct Matrix {
    Buffer W, scale;
    float last = 1;  // what its products are multiplied by
    uint32_t rows = 0;
};

// Whether float16 arithmetic keeps subnormal numbers.
inline bool has_halves(const Device& d) {
    VkPhysicalDeviceFloatControlsProperties f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p.pNext = &f;
    vkGetPhysicalDeviceProperties2(d.physical, &p);
    return d.v12.shaderFloat16 && f.shaderDenormPreserveFloat16;
}

// The depth of the cooperative matrices of 16 x depth by depth x 16 that the type's tiles need; 0 if there are none.
inline uint32_t matrix_depth(const Device& d, uint32_t type) {
    const bool codes = type == Q8_0 || type == Q4_K;
    if (!d.coopmat.cooperativeMatrix || !d.v12.vulkanMemoryModel || !(codes ? d.v12.shaderInt8 : has_halves(d))) return 0;
    const auto list = PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        vkGetInstanceProcAddr(d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t n = 0, depth = 0;
    if (!list || list(d.physical, &n, nullptr) != VK_SUCCESS) return 0;
    std::vector<VkCooperativeMatrixPropertiesKHR> all(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    list(d.physical, &n, all.data());
    const auto in = codes ? VK_COMPONENT_TYPE_SINT8_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR, out = codes ? VK_COMPONENT_TYPE_SINT32_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR;
    for (const auto& p : all)
        if (p.MSize == 16 && p.NSize == 16 && (p.KSize == 16 || (codes && p.KSize == 32)) && p.AType == in && p.BType == in && p.CType == out &&
            p.ResultType == out && p.scope == VK_SCOPE_SUBGROUP_KHR && !p.saturatingAccumulation)
            depth = std::max(depth, p.KSize);
    return depth;
}

inline std::unique_ptr<Pipeline> pipeline(const Device& d, Code code, uint32_t push, const std::vector<uint32_t>& constants, uint32_t shared,
                                          const std::vector<const Buffer*>& buffers = {}) {
    // A driver may accept more shared memory than the device has, and hang.
    if (shared > d.properties.limits.maxComputeSharedMemorySize) throw lbb::Unavailable("not enough shared memory");
    return std::make_unique<Pipeline>(d, code.words, code.bytes, buffers, push, constants, 32);
}

// Up to so many tokens float32 rows (rows.glsl) are faster than tiles. This and the next are measured on the same two GPUs. `bytes`: of the weights;
// tiles are faster on an RTX 4070 while they fit into its cache of 48 MB.
inline uint32_t few(const Device& d, uint32_t type, size_t bytes) {
    return type == BF16 ? 8 : type != NVFP4 && d.properties.vendorID == 0x10de && bytes < 40000000 ? 2 : 4;
}
// The rows of a subgroup there: more read the activations less often, until the registers run out. `turns`: subgroups take turns with two matrices.
inline uint32_t few_rows(const Device& d, uint32_t type, uint32_t tokens, bool turns) {
    if (tokens > 4) return 4;
    if (d.properties.vendorID != 0x10de) return type == BF16 || (type == NVFP4 && tokens > 1) ? 8 : 4;
    if (tokens == 1) return type == BF16 ? 2 : (type == Q8_0 ? 16 : 8) / (turns ? 2 : 1);
    return type == Q8_0 || (type != BF16 && tokens == 2) ? 8 : 4;
}
// Whether rows.glsl reads four words of bfloat16 and NVFP4 at once.
inline uint32_t by_four(const Device& d) { return d.properties.vendorID == 0x10de; }

struct Tiles {
    uint32_t k, m, high, wide, splits;  // high, wide: rows and tokens of a workgroup
    Buffer parts, scales, taken;        // what split.glsl writes
    std::vector<std::unique_ptr<Buffer>> sums;  // of each matrix [splits + 1][m][rows], the last of taken.comp
    std::unique_ptr<Pipeline> rest;
    std::vector<const Matrix*> matrices;
    std::vector<std::unique_ptr<Pipeline>> tile;  // for each matrix

    // `depth`: matrix_depth(). The choices are measured on an RTX 4070 and a Radeon 8060S: NVIDIA gains from tall tiles, and on AMD's GPUs tiles
    // with more shared memory do not run side by side.
    Tiles(const Device& d, uint32_t type, uint32_t depth, Code code, Code taken_code, std::vector<const Matrix*> w, uint32_t k_, uint32_t m_, bool rounded) : k(k_), m(m_), matrices(std::move(w)) {
        const bool nvidia = d.properties.vendorID == 0x10de, codes = type == Q8_0 || type == Q4_K;
        uint32_t groups = m <= 16 ? 1 : 2, across = m <= 32 ? 1 : 2, up = nvidia && m > 32 ? 4 : 2, most = 128, shared;
        std::vector<uint32_t> constants;
        const size_t blocks = divide_up(m, 16);
        if (codes) {
            const uint32_t step = (nvidia ? type == Q8_0 : m > 32) ? 4 : 2;
            high = 64 * up / across;
            shared = 2 * high * (step * 8 + 4) * 4 + 2 * step * high * 8 + 256 * 4;
            constants = {depth, groups, across, up, step};
            parts.alloc(d, blocks * (k / 32) * 3 * 512), scales.alloc(d, blocks * (k / 32) * 128);
        } else {
            const uint32_t pad = nvidia ? 0 : 4;
            if (type == NVFP4) {
                const uint32_t step = nvidia ? 1 : 2;
                if (nvidia && m > 32) most = 256;
                high = 64 * up / across;
                shared = 2 * high * (step * 16 + pad) * 4 + 256 * 4;
                constants = {k % 32 == 0, groups, across, up, pad, step};
            } else {
                uint32_t lanes = 256, step = 2;
                across = 4, groups = 2, up = nvidia ? 4 : 2, most = nvidia ? 128 : m <= 16 ? 32 : 64;
                if (m <= 16) lanes = 128, across = 1, groups = 1, up = 1;
                else if (m <= 32) across = 2, groups = 1, up = 2;
                else if (m <= 64) across = nvidia ? 2 : 4, groups = nvidia ? 2 : 1, up = 2;
                high = lanes / 32 / across * 16 * up;
                shared = 2 * high * (step * 16 + pad) * 4 + 2 * high * 4 + 256 * 4;
                // NVIDIA's matrices add up less exactly than float32 does; short sums are also faster there, but not on AMD's.
                const uint32_t long_ = !nvidia ? 4 : m > 32 && m <= 64 ? 2 : 1;
                constants = {k & 1, k % 32 != 0, groups, across, up, pad, step, lanes, long_};
            }
            parts.alloc(d, blocks * divide_up(k, 128) * 4096 * (rounded ? 1 : 2)), scales.alloc(d, blocks * divide_up(k, 128) * 64);
        }
        const size_t chunks = divide_up(k, 256);
        taken.alloc(d, (blocks * (1 + chunks) + 16 + blocks * chunks * (128 + 4096)) * 4);
        rest = pipeline(d, taken_code, 48, {}, 0);
        wide = 16 * groups * across;
        uint32_t tiles = 0;
        for (const Matrix* w : matrices) tiles += divide_up(w->rows, high) * divide_up(m, wide);
        // The columns are split until there are enough tiles to fill the GPU.
        splits = std::min(divide_up(most, tiles), divide_up(k, 256));
        if (codes)
            while (divide_up(k, 256) % splits) ++splits;  // equal shares
        for (const Matrix* w : matrices) {
            sums.push_back(std::make_unique<Buffer>());
            sums.back()->alloc(d, size_t(splits + 1) * m * w->rows * 4);
            tile.push_back(pipeline(d, code, 12, constants, shared, {&w->W, w->scale.buffer ? &w->scale : &w->W, &parts, &scales, sums.back().get()}));
        }
    }
    // The products with all matrices, which need no barrier between them. `call`: what split.glsl got, another number each time, not 0xffffffff.
    void record(VkCommandBuffer cb, uint32_t call) const {
        for (size_t i = 0; i < matrices.size(); ++i) {
            const uint32_t push[3] = {matrices[i]->rows, k, m};
            tile[i]->dispatch(cb, push, sizeof push, divide_up(push[0], high), divide_up(m, wide), splits);
        }
        // Last: before the tiles it made some of them up to 20% slower, though it had nothing to do.
        for (size_t i = 0; i < matrices.size(); ++i) {
            const Matrix& w = *matrices[i];
            const struct { VkDeviceAddress W, S, taken, y; uint32_t n, k, m, call; } push{w.W.address, w.scale.address, taken.address, sums[i]->address + size_t(splits) * m * w.rows * 4, w.rows, k, m, call};
            rest->dispatch(cb, &push, 48, divide_up(w.rows, 256), divide_up(m, 16));
        }
    }
};

}  // namespace products
