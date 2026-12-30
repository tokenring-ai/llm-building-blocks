#include "vulkan.h"

#include <cstring>

namespace {

const uint32_t low_code[] =
#include "low.spv.inc"
    ;
const uint32_t high_code[] =
#include "high.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

constexpr uint32_t BATCH = 1024;  // numbers of t from which low.comp takes 4 tokens at a time

uint32_t divide_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

struct State {
    lbb::vk::Device device;
    const uint32_t n, k, m, r;
    uint32_t together = 1, wide = 1;  // tokens of a workgroup of low and of high
    Buffer a, b, scale, x, y0, t, y;
    std::unique_ptr<Pipeline> low, high;

    State(const lbb_case& c, int index)
        : device(index), n(uint32_t(lbb::param(c, "n"))), k(uint32_t(lbb::param(c, "k"))), m(uint32_t(lbb::param(c, "m"))), r(uint32_t(lbb::param(c, "r"))) {
        if (std::strcmp(c.op, "add")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const uint32_t type = uint32_t(lbb::param(c, "lora_type"));
        if (type != 0 && type != 1 && type != 30) throw lbb::Unsupported("lora_type 0 (float32), 1 (float16) or 30 (bfloat16)");
        if (!m || !n || !r || !k || k % 8) throw lbb::Unsupported("k must be a multiple of 8");
        const size_t M = m, R = r, size = type ? 2 : 4;
        if (R * k > 0x3fffffffu || R * n > 0x3fffffffu || M * k > 0x3fffffffu || M * n > 0x3fffffffu || M * (R + 3) > 0x3fffffffu || m > 65535 || n > 65535 * 256 || r > 65535 * 4)
            throw lbb::Unsupported("a matrix of 2^30 numbers");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        padded(a, lbb::input<uint8_t>(c, "a", int64_t(size * R * k)), size * R * k);
        padded(b, lbb::input<uint8_t>(c, "b", int64_t(size * R * n)), size * R * n);
        scale.load(device, lbb::input(c, "scale", r), R * 4);
        x.load(device, lbb::input(c, "x", int64_t(M * k)), M * k * 4);
        y0.load(device, lbb::input(c, "y0", int64_t(M * n)), M * n * 4);
        t.alloc(device, M * ((R + 3) & ~size_t(3)) * 4);
        y.alloc(device, M * n * 4);
        if (m >= 4 && M * R >= BATCH) together = 4;
        if (m > 1) wide = 8;
        const std::vector<const Buffer*> first{&a, &scale, &x, &t}, second{&b, &t, &y0, &y};
        low = std::make_unique<Pipeline>(device, low_code, sizeof low_code, first, 16, std::vector<uint32_t>{type, together}, 32);
        high = std::make_unique<Pipeline>(device, high_code, sizeof high_code, second, 16, std::vector<uint32_t>{type, wide}, 32);
    }
    // The shaders read up to 16 bytes behind a matrix.
    void padded(Buffer& to, const uint8_t* from, size_t bytes) {
        std::vector<uint8_t> all(((bytes + 3) & ~size_t(3)) + 16);
        std::memcpy(all.data(), from, bytes);
        to.load(device, all.data(), all.size());
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            const uint32_t push[4] = {n, k, m, r};
            low->dispatch(cb, push, sizeof push, divide_up(r, 4), divide_up(m, together));
            lbb::vk::barrier(cb);
            high->dispatch(cb, push, sizeof push, divide_up(n, 256), divide_up(m, wide));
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
