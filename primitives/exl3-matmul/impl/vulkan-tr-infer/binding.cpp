#include "vulkan.h"

#include <algorithm>

namespace {

#define SHADER(name) const uint32_t name##_code[] =
SHADER(rotate_in)
#include "rotate_in.spv.inc"
    ;
SHADER(rotate_out)
#include "rotate_out.spv.inc"
    ;
SHADER(product)
#include "product.spv.inc"
    ;
SHADER(product_matrix)
#include "product_matrix.spv.inc"
    ;
SHADER(copy)
#include "copy.spv.inc"
    ;
SHADER(decode)
#include "decode.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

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

struct State {
    lbb::vk::Device device;
    enum { PLAIN, PAIRS, ROUNDED, ROUNDED_PLAIN } form = PLAIN;  // as rotate.comp numbers them
    const uint32_t n, k, rate2;
    uint32_t m = 0, tokens = 1, parts = 1, chunk = 0;  // tokens of a workgroup of the product, parts of the inputs
    Buffer trellis, tiles, suh, svh, x, z, down, sums, y, r;
    std::unique_ptr<Pipeline> copy, decode, in, product, out;

    template <size_t N>
    std::unique_ptr<Pipeline> make(const uint32_t (&code)[N], const std::vector<const Buffer*>& buffers, uint32_t push,
                                   const std::vector<uint32_t>& constants, uint32_t needs = 0) const {
        if (needs > device.properties.limits.maxComputeSharedMemorySize) throw lbb::Unavailable("not enough shared memory");
        return std::make_unique<Pipeline>(device, code, sizeof code, buffers, push, constants, 32);
    }

    State(const lbb_case& c, int index) : device(index), n(get(c, "n")), k(get(c, "k")), rate2(uint32_t(2 * lbb::param(c, "bits"))) {
        const std::string op = c.op;
        const bool f16 = op == "mul_f16", rows_first = op == "rows_first";
        if (op != "mul" && !f16 && op != "decode" && !rows_first) throw lbb::Unsupported("no operation " + op);
        if (!n || !k || n % 128 || k % 128) throw lbb::Unsupported("n and k are multiples of 128");
        if (n > 4194176 || k > 1048448) throw lbb::Unsupported("at most 4,194,176 outputs and 1,048,448 inputs");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!device.v13.shaderIntegerDotProduct) throw lbb::Unavailable("no integer dot products");
        const size_t bytes = size_t(n) * k / 16 * rate2;
        if (bytes / 4 > 0xffffffffu) throw lbb::Unsupported("the matrix is too large");
        trellis.load(device, lbb::input<uint16_t>(c, "trellis", int64_t(bytes / 2)), bytes);
        if (op == "decode") {
            r.alloc(device, size_t(n) * k * 2);
            decode = make(decode_code, {&trellis, &r}, 8, {rate2}, 2048);
            return;
        }
        tiles.alloc(device, bytes);
        copy = make(copy_code, {&trellis, &tiles}, 8, {rate2});
        if (rows_first) return;
        device.submit([&](VkCommandBuffer cb) { copy_tiles(cb); });

        m = get(c, "m");
        if (m < 1 || m > 65535 || size_t(m) * (n + k) > 0x3fffffffu) throw lbb::Unsupported("too many tokens");
        suh.load(device, lbb::input<uint16_t>(c, "suh", k), size_t(k) * 2);
        svh.load(device, lbb::input<uint16_t>(c, "svh", n), size_t(n) * 2);
        x.load(device, lbb::input(c, "x", int64_t(m) * k), size_t(m) * k * 4);
        y.alloc(device, size_t(m) * n * 4);
        const bool matrices = has_matrices(device) && m > 4;  // below, decoding costs more than the products
        const uint32_t rows = divide_up(m, 16) * 16;
        form = matrices ? f16 ? ROUNDED : PAIRS : f16 ? ROUNDED_PLAIN : PLAIN;
        if (matrices) while (tokens < (f16 ? 8u : 4u) && tokens * 16 < m) tokens *= 2;
        else while (tokens < 4 && tokens < m) tokens *= 2;
        const uint32_t unit = matrices ? 8 : 1, most = std::min(k / 16 / unit, 64u);  // tiles that stay together
        const uint32_t walks = n / 16 * divide_up(m, matrices ? 16 * tokens : tokens);  // subgroups, without parts
        while (parts < most && walks * parts < 3000) ++parts;
        chunk = divide_up(k / 16, parts * unit) * unit;
        parts = divide_up(k / 16, chunk);
        if (size_t(parts) * m * n > 0x7fffffffu) throw lbb::Unsupported("too many tokens");
        z.alloc(device, matrices ? size_t(rows) * k * (f16 ? 2 : 4) : size_t(m) * k * 4);
        down.alloc(device, size_t(m) * (k / 128) * 4);
        sums.alloc(device, size_t(parts) * m * n * 4);
        in = make(rotate_in_code, {&suh, &x, &z, &down}, 16, {uint32_t(form)});
        if (matrices) product = make(product_matrix_code, {&tiles, &z, &sums, &down}, 20, {rate2, tokens, f16 ? 1u : 2u}, 8192);
        else product = make(product_code, {&tiles, &z, &sums}, 16, {rate2, tokens});
        out = make(rotate_out_code, {&svh, &sums, &y}, 16, {});
    }

    void copy_tiles(VkCommandBuffer cb) const {
        const uint32_t push[] = {n, k};
        copy->dispatch(cb, push, sizeof push, n / 128, k / 16);
    }
    void rotate(VkCommandBuffer cb, const Pipeline& p, uint32_t channels) const {
        const uint32_t push[] = {m, channels, parts, divide_up(m, 16) * 16};
        const uint32_t groups = divide_up(size_t(m) * (channels / 128), 8), across = std::min(groups, 65535u);
        p.dispatch(cb, push, sizeof push, across, divide_up(groups, across));
    }
    void once(VkCommandBuffer cb) const {
        if (decode) {
            const uint32_t push[] = {n, k};
            decode->dispatch(cb, push, sizeof push, n / 64, k / 16);
        } else if (!product) {
            copy_tiles(cb);
        } else {
            const bool matrices = form == PAIRS || form == ROUNDED;
            rotate(cb, *in, k);
            lbb::vk::barrier(cb);
            const uint32_t push[] = {n, k, m, chunk, divide_up(m, 16) * 16};
            product->dispatch(cb, push, matrices ? 20 : 16, n / 128, divide_up(m, matrices ? 16 * tokens : tokens), parts);
            lbb::vk::barrier(cb);
            rotate(cb, *out, n);
        }
    }
    void read(const lbb_case& c) const {
        if (decode) r.read(lbb::output<uint16_t>(c, "r", int64_t(n) * k), r.bytes);
        else if (!product) tiles.read(lbb::output<uint16_t>(c, "tiles", int64_t(tiles.bytes / 2)), tiles.bytes);
        else y.read(lbb::output(c, "y", int64_t(m) * n), y.bytes);
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c, device); });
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
