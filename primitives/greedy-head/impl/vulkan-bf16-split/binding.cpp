#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t base_code[] =
#include "BASE.spv.inc"
    ;
const uint32_t pack_code[] =
#include "PACK.spv.inc"
    ;
const uint32_t rows_code[] =
#include "ROWS.spv.inc"
    ;
const uint32_t norm_code[] =
#include "NORM.spv.inc"
    ;
const uint32_t estimate_code[] =
#include "ESTIMATE.spv.inc"
    ;
const uint32_t bar_code[] =
#include "BAR.spv.inc"
    ;
const uint32_t filter_code[] =
#include "FILTER.spv.inc"
    ;
const uint32_t refine_code[] =
#include "REFINE.spv.inc"
    ;
const uint32_t finish_code[] =
#include "FINISH.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

constexpr uint32_t TOKENS = 4;  // that share a pass: with more the registers run out

struct Push {
    uint32_t n, k, first, blocks;
};

struct State {
    lbb::vk::Device device;
    uint32_t m, n, k;
    Buffer W, x, base, rest, state, y, list, values, rows, row, copy;
    std::unique_ptr<Pipeline> norm, estimate, estimate_last, bar, filter, refine, finish;

    template <size_t N>
    std::unique_ptr<Pipeline> make(const uint32_t (&code)[N], uint32_t tokens = 1) {
        return std::make_unique<Pipeline>(device, code, sizeof code,
                                          std::vector<const Buffer*>{&W, &x, &base, &rest, &state, &y, &list, &values, &rows, &row, &copy},
                                          sizeof(Push), std::vector<uint32_t>{tokens}, 32);
    }

    State(const lbb_case& c, int index)
        : device(index), m(uint32_t(lbb::param(c, "m"))), n(uint32_t(lbb::param(c, "n"))), k(uint32_t(lbb::param(c, "k"))) {
        if (std::strcmp(c.op, "argmax_f32")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (int(lbb::param(c, "type")) != 30) throw lbb::Unsupported("only BF16 (type 30)");
        if (m < 1 || n < 1 || k < 128 || k % 128) throw lbb::Unsupported("k must be a multiple of 128");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const auto& limits = device.properties.limits;
        if (limits.maxComputeSharedMemorySize < 20480) throw lbb::Unavailable("needs 20 KB of shared memory");
        const size_t line = size_t(k) * 2, size = n * line, most = std::min(m, TOKENS);
        if (size > limits.maxStorageBufferRange || size_t(n) * k > 0xffffffffu) throw lbb::Unsupported("the matrix is larger than a storage buffer");
        const uint8_t* given = lbb::input<uint8_t>(c, "W", int64_t(size));
        W.load(device, given, size), x.load(device, lbb::input<float>(c, "x", int64_t(m) * k), size_t(m) * k * 4);
        std::vector<int32_t> which;  // rows to unpack for a look at the layout, the last tile's among them
        for (int r = std::max(0, int(n) - 70); r < int(n); ++r) which.push_back(r);
        for (int i = 0; i < 64; ++i) which.push_back(int(int64_t(n) * i / 64));
        const uint32_t tiles = (n + 63) / 64, chunk = std::min(tiles, std::max(1u, uint32_t((8 << 20) / (64 * line)))) * 64;
        const std::vector<uint32_t> zeros(TOKENS * 4);
        base.alloc(device, tiles * 4), rest.alloc(device, size_t(n) * 4), state.load(device, zeros.data(), zeros.size() * 4);
        std::vector<int32_t> ids(std::max(most * n, which.size()));
        std::copy(which.begin(), which.end(), ids.begin());
        y.alloc(device, std::max(most * n, which.size() * k) * 4), list.load(device, ids.data(), ids.size() * 4);
        values.alloc(device, TOKENS * 1024 * 4), rows.alloc(device, TOKENS * 1024 * 4), row.alloc(device, m * 4), copy.alloc(device, chunk * line);

        const auto find = make(base_code), pack = make(pack_code), unpack = make(rows_code);
        device.submit([&](VkCommandBuffer cb) {
            const Push p{n, k, 0, 0};
            find->dispatch(cb, &p, sizeof p, tiles);
            lbb::vk::barrier(cb);
        });
        uint32_t bad[4];
        state.read(bad, sizeof bad);
        if (bad[3]) throw std::runtime_error("64 rows have exponents more than 37 apart, or a weight is subnormal or not finite");
        for (uint32_t at = 0; at < n; at += chunk) {
            device.submit([&](VkCommandBuffer cb) {
                const Push p{n, k, at, 0};
                const uint32_t count = std::min(chunk, n - at);
                pack->dispatch(cb, &p, sizeof p, count);
                lbb::vk::barrier(cb);
                const VkBufferCopy region{0, at * line, count * line};
                vkCmdCopyBuffer(cb, copy.buffer, W.buffer, 1, &region);
                lbb::vk::barrier(cb);
            });
        }
        device.submit([&](VkCommandBuffer cb) {
            const Push p{n, k, 0, 0};
            unpack->dispatch(cb, &p, sizeof p, uint32_t(which.size()));
            lbb::vk::barrier(cb);
        });
        std::vector<uint32_t> got(which.size() * k);
        y.read(got.data(), got.size() * 4);
        for (size_t i = 0; i < which.size(); ++i)
            for (uint32_t j = 0; j < k; ++j) {
                const uint8_t* b = given + which[i] * line + size_t(j) * 2;
                if (got[i * k + j] != uint32_t(b[0] | b[1] << 8) << 16) throw std::runtime_error("row " + std::to_string(which[i]) + " does not unpack to what it was");
            }

        norm = make(norm_code), bar = make(bar_code), filter = make(filter_code), refine = make(refine_code), finish = make(finish_code);
        if (m >= TOKENS) estimate = make(estimate_code, TOKENS);
        if (m % TOKENS) estimate_last = make(estimate_code, m % TOKENS);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            for (uint32_t t = 0; t < m; t += TOKENS) {
                const uint32_t now = std::min(TOKENS, m - t), blocks = std::min(1024u, now == 1 ? (n + 31) / 32 : (n + 15) / 16);
                const Push p{n, k, t, blocks};
                const auto step = [&](const Pipeline& pipeline, uint32_t groups, uint32_t tokens = 1) {
                    pipeline.dispatch(cb, &p, sizeof p, groups, tokens);
                    lbb::vk::barrier(cb);
                };
                step(*norm, now);
                step(now == TOKENS ? *estimate : *estimate_last, blocks);
                step(*bar, now);
                step(*filter, (n + 255) / 256, now);
                step(*refine, std::min(256u, (n + 7) / 8), now);
                step(*finish, now);
            }
        });
    }
    void read(const lbb_case& c) { row.read(lbb::output<int32_t>(c, "row", m), size_t(m) * 4); }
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
