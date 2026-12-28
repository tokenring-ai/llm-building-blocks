#include "vulkan.h"

namespace {

const uint32_t sort_code[] =
#include "route_sort.spv.inc"
    ;
const uint32_t route_code[] =
#include "route.spv.inc"
    ;
const uint32_t table_code[] =
#include "route_table.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

constexpr size_t GUARD = 64;  // words behind an output that have to stay as they are

// route_sort.comp has a workgroup for each token: the faster form on NVIDIA's GPUs, while they all fit on the GPU at once.
// On AMD's its shuffles are slow in Vulkan.
constexpr uint32_t SORT_N = 512, SORT_K = 16, SORT_M = 128, NVIDIA = 0x10de;

struct State {
    lbb::vk::Device device;
    const bool table_given;
    uint32_t m, n, k, workgroups = 0;
    Buffer logits, second, idx, weight, tokens;  // second: the bias, or the table
    std::unique_ptr<Pipeline> pipeline;
    struct Push {
        uint32_t m, n, k, norm;
        float eps, scale;
        uint32_t rows;
    } push{};

    State(const lbb_case& c, int index) : device(index), table_given(!std::strcmp(c.op, "route_table")) {
        if (!table_given && std::strcmp(c.op, "route")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int64_t(lbb::param(c, name)); };
        const int64_t score = p("score"), experts = p("n"), picks = p("m") * p("k");
        if (score < (table_given ? 1 : 0) || score > (table_given ? 2 : 3)) throw lbb::Unsupported("another score");
        if (experts < 1 || experts > 1024 || p("k") < 1 || p("k") > 1024 || (!table_given && p("k") > experts))
            throw lbb::Unsupported("n from 1 to 1024, k from 1 to n");
        if (p("m") < 1 || p("m") > 65535) throw lbb::Unsupported("m from 1 to 65535");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        m = uint32_t(p("m")), n = uint32_t(experts), k = uint32_t(p("k"));
        push = {m, n, k, uint32_t(p("norm") != 0), float(lbb::param(c, "eps")), float(lbb::param(c, "scale")), 0};
        logits.load(device, lbb::input(c, "logits", int64_t(m) * n), size_t(m) * n * 4);
        idx.alloc(device, (picks + GUARD) * 4);
        weight.alloc(device, (picks + GUARD) * 4);
        const auto make = [&](const uint32_t* code, size_t bytes, std::vector<const Buffer*> bound, std::vector<uint32_t> constants, uint32_t shared) {
            // A driver may accept more shared memory than the device has, and hang.
            if (shared > device.properties.limits.maxComputeSharedMemorySize) throw lbb::Unavailable("too little shared memory");
            pipeline.reset(new Pipeline(device, code, bytes, bound, table_given ? 28 : 24, constants, 32));
        };
        if (table_given) {
            push.rows = uint32_t(p("rows"));
            second.load(device, lbb::input<int32_t>(c, "table", int64_t(push.rows) * k), size_t(push.rows) * k * 4);
            tokens.load(device, lbb::input<int32_t>(c, "tokens", m), size_t(m) * 4);
            workgroups = (m + 7) / 8;
            make(table_code, sizeof table_code, {&logits, &second, &idx, &weight, &tokens}, {uint32_t(score)}, 0);
            return;
        }
        const float* bias = lbb::input(c, "bias", n);
        second.load(device, bias, size_t(n) * 4);
        bool biased = false;
        for (uint32_t i = 0; i < n; ++i) biased |= bias[i] != 0;
        const bool of_picks = score == 0 && push.norm && !biased && push.eps * float(n) < 1e-9f;
        const uint32_t kind = of_picks ? 4 : uint32_t(score);  // SCORE of the shaders
        const bool sorts = n <= SORT_N && k <= SORT_K && m <= SORT_M && device.properties.vendorID == NVIDIA && kind != 0;
        if (sorts) {
            const uint32_t groups = (n + 63) / 64;
            workgroups = m;
            make(sort_code, sizeof sort_code, {&logits, &second, &idx, &weight}, {32 * groups, groups, kind, biased},
                 groups * (16 * 8 + 64 * 4) + 16 * 4);
        } else {
            const uint32_t each = n <= 128 ? 4 : n <= 256 ? 8 : n <= 384 ? 12 : n <= 512 ? 16 : 32;
            workgroups = (m + 7) / 8;
            make(route_code, sizeof route_code, {&logits, &second, &idx, &weight}, {each, kind, biased}, 8 * each * 32 * 4);
        }
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) { pipeline->dispatch(cb, &push, table_given ? 28 : 24, workgroups); });
    }

    void read(const lbb_case& c) const {
        const size_t picks = size_t(m) * k;
        std::vector<uint32_t> all(picks + GUARD);
        const auto take = [&](const Buffer& b, void* to) {
            b.read(all.data(), all.size() * 4);
            for (size_t i = picks; i < all.size(); ++i)
                if (all[i] != 0xffffffffu) throw std::runtime_error("wrote behind an output");
            std::memcpy(to, all.data(), picks * 4);
        };
        take(idx, lbb::output<int32_t>(c, "idx", int64_t(picks)));
        take(weight, lbb::output(c, "weight", int64_t(picks)));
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
