#include "vulkan.h"

#include <cmath>

namespace {

const uint32_t hadamard_code[] =
#include "kv_hadamard.spv.inc"
    ;
const uint32_t encode_code[] =
#include "kv_encode.spv.inc"
    ;
const uint32_t decode_code[] =
#include "kv_decode.spv.inc"
    ;

struct State {
    lbb::vk::Device device;
    std::string op;
    size_t m, n;
    uint32_t bits = 8, rot;
    lbb::vk::Buffer x, codes, scales;
    std::unique_ptr<lbb::vk::Pipeline> pipeline;

    State(const lbb_case& c, int index) : device(index), op(c.op), m(size_t(lbb::param(c, "m"))), n(size_t(lbb::param(c, "n"))) {
        const auto power = [](uint32_t v) { return v && !(v & (v - 1)); };
        if (op != "hadamard" && op != "encode" && op != "decode") throw lbb::Unsupported("no operation " + op);
        if (op == "hadamard") {
            rot = uint32_t(n);
            if (!power(rot) || rot < 2 || rot > 4096) throw lbb::Unsupported("transforms of 2 to 4,096 values, a power of two");
        } else {
            bits = uint32_t(lbb::param(c, "bits")), rot = uint32_t(lbb::param(c, "rot"));
            if (n % 32 || (bits != 8 && bits != 4)) throw lbb::Unsupported("whole blocks of 32 values, in 8 or 4 bits");
            if (rot && (!power(rot) || rot < 32 || rot > 4096 || n % rot)) throw lbb::Unsupported("rot is 0 or a power of two from 32 to 4,096");
        }
        if (m * n > 0xffff0000u) throw lbb::Unsupported("at most 2^32 - 2^16 values");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!device.v11.storageBuffer16BitAccess) throw lbb::Unavailable("no 16-bit storage buffers");
        const size_t bytes = m * n * bits / 8;
        const auto make = [&](const uint32_t* code, size_t size, std::vector<const lbb::vk::Buffer*> buffers) {
            pipeline = std::make_unique<lbb::vk::Pipeline>(device, code, size, buffers, 8, std::vector<uint32_t>{rot, bits}, 32);
        };
        if (op == "decode") {
            codes.load(device, lbb::input<uint8_t>(c, "codes", int64_t(bytes)), bytes);
            scales.load(device, lbb::input<uint16_t>(c, "scales", int64_t(m * n / 32)), m * n / 16);
            x.alloc(device, m * n * 4);
            make(decode_code, sizeof decode_code, {&x, &codes, &scales});
            return;
        }
        x.load(device, lbb::input(c, "x", int64_t(m * n)), m * n * 4);
        if (op == "hadamard") {
            make(hadamard_code, sizeof hadamard_code, {&x});
            return;
        }
        codes.alloc(device, bytes);
        scales.alloc(device, m * n / 16);
        make(encode_code, sizeof encode_code, {&x, &codes, &scales});
    }
    void run(int reps) {
        const struct {
            uint32_t count;
            float factor;
        } push{uint32_t(m * n), rot ? 1.f / std::sqrt(float(rot)) : 1.f};
        const uint32_t groups = uint32_t((m * n + 4095) / 4096), width = groups < 32768 ? groups : 32768;
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) { pipeline->dispatch(cb, &push, sizeof push, width, (groups + width - 1) / width); });
    }
    void read(const lbb_case& c) {
        if (op != "encode") return x.read(lbb::output(c, "x", int64_t(m * n)), m * n * 4);
        codes.read(lbb::output<uint8_t>(c, "codes", int64_t(m * n * bits / 8)), m * n * bits / 8);
        scales.read(lbb::output<uint16_t>(c, "scales", int64_t(m * n / 32)), m * n / 16);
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
