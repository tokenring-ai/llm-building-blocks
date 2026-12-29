#include "products.h"

namespace {

const uint32_t few8_code[] =
#include "few8.spv.inc"
    ;
const uint32_t few12_code[] =
#include "few12.spv.inc"
    ;
const uint32_t few30_code[] =
#include "few30.spv.inc"
    ;
const uint32_t few100_code[] =
#include "few100.spv.inc"
    ;
const uint32_t split_x8_code[] =
#include "split_x8.spv.inc"
    ;
const uint32_t split_x12_code[] =
#include "split_x12.spv.inc"
    ;
const uint32_t split_x30_code[] =
#include "split_x30.spv.inc"
    ;
const uint32_t split_x100_code[] =
#include "split_x100.spv.inc"
    ;
const uint32_t tile8_code[] =
#include "tile8.spv.inc"
    ;
const uint32_t tile12_code[] =
#include "tile12.spv.inc"
    ;
const uint32_t tile30_code[] =
#include "tile30.spv.inc"
    ;
const uint32_t tile100_code[] =
#include "tile100.spv.inc"
    ;
const uint32_t taken8_code[] =
#include "taken8.spv.inc"
    ;
const uint32_t taken12_code[] =
#include "taken12.spv.inc"
    ;
const uint32_t taken30_code[] =
#include "taken30.spv.inc"
    ;
const uint32_t taken100_code[] =
#include "taken100.spv.inc"
    ;
const uint32_t finish_code[] =
#include "finish.spv.inc"
    ;

using namespace products;

#define CODE(NAME) Code{NAME##_code, sizeof NAME##_code}
#define OF_TYPE(NAME) (type == Q8_0 ? CODE(NAME##8) : type == Q4_K ? CODE(NAME##12) : type == BF16 ? CODE(NAME##30) : CODE(NAME##100))

constexpr size_t GUARD = 64;       // bytes behind the outputs, which must stay as they are
constexpr uint32_t SHARED = 8192;  // floats of x that rows.glsl keeps in shared memory
constexpr uint32_t VALUES = 2048;  // and products, at most

struct State {
    lbb::vk::Device device;
    const uint32_t type, m, h, dim, rot, adjacent;
    float eps, head_eps;
    Matrix w[3];  // of q, k and v
    Buffer bias[3], head_norm[2], x, norm, pos, rope, out[3], products[3], squares;
    uint32_t calls = 0;  // so far
    uint32_t tokens = 0, row_count = 8, heads_each = 1;  // of a workgroup, for a few tokens
    bool plain = false;
    std::unique_ptr<Pipeline> whole, split, finish;
    std::unique_ptr<Tiles> tiles;

    State(const lbb_case& c, int index)
        : device(index), type(param(c, "type")), m(param(c, "m")), h(param(c, "h")), dim(param(c, "dim")), rot(param(c, "rot")), adjacent(param(c, "adjacent")),
          eps(float(lbb::param(c, "eps"))), head_eps(float(lbb::param(c, "head_eps"))) {
        if (std::strcmp(c.op, "prepare")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const uint32_t group = type == Q8_0 ? 32 : type == Q4_K ? 256 : type == NVFP4 ? 16 : type == BF16 ? 1 : 0;
        if (!group) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 30 (bfloat16) or 100 (NVFP4)");
        const uint32_t heads[3] = {param(c, "heads"), param(c, "kv_heads"), param(c, "kv_heads")};
        if (!h || !m || !dim || !heads[0] || !heads[1] || h % group) throw lbb::Unsupported("h is not a whole number of blocks");
        const size_t most = size_t(std::max(heads[0], heads[1])) * dim, M = m;
        if (m > 65520 || most > 2097120 || M * std::max(size_t(h), most) > 0x3ffffffcu || most * h * 2 > 0xffffff00u) throw lbb::Unsupported("65,520 tokens, or tensors of 4 GiB");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!device.v12.bufferDeviceAddress || !device.features.features.shaderInt64) throw lbb::Unavailable("no buffer device addresses and 64-bit integers");
        if (type == NVFP4 && !has_halves(device)) throw lbb::Unavailable("no float16 arithmetic that keeps subnormal numbers");
        for (int i = 0; i < 3; ++i) {
            const std::string letter(1, "qkv"[i]), name = "w" + letter;
            const size_t n = size_t(heads[i]) * dim, weights = n * h, bytes = type == Q8_0 ? weights / 32 * 34 : type == Q4_K ? weights / 256 * 144 : type == BF16 ? weights * 2 : weights / 2;
            w[i].rows = uint32_t(n);
            if (type == BF16) padded(w[i].W, lbb::input<uint16_t>(c, name.c_str(), int64_t(weights)), bytes);
            else padded(w[i].W, lbb::input<uint8_t>(c, name.c_str(), int64_t(bytes)), bytes);
            if (type == NVFP4) {
                padded(w[i].scale, lbb::input<uint8_t>(c, (name + "_scale").c_str(), int64_t(weights / 16)), weights / 16);
                w[i].last = 1 / *lbb::input(c, (name + "_global").c_str(), 1);
            }
            if (param(c, "bias")) bias[i].load(device, lbb::input(c, ("b" + letter).c_str(), int64_t(n)), n * 4);
            out[i].alloc(device, M * n * 4 + GUARD);
        }
        norm.load(device, lbb::input(c, "norm", h), h * 4);
        if (param(c, "head_norm")) head_norm[0].load(device, lbb::input(c, "q_norm", dim), dim * 4), head_norm[1].load(device, lbb::input(c, "k_norm", dim), dim * 4);
        x.load(device, lbb::input(c, "x", int64_t(M * h)), M * h * 4);
        if (rot) {
            const size_t numbers = size_t(param(c, "cap")) * rot;
            pos.load(device, lbb::input<int32_t>(c, "pos", m), M * 4), rope.load(device, lbb::input(c, "rope", int64_t(numbers)), numbers * 4);
        }

        const uint32_t depth = dim < 16 ? 0 : matrix_depth(device, type);  // the tiles' sums are less exact, which shows when few channels cancel
        // As in `ffn`, but smaller matrices are faster with tiles a little earlier.
        const size_t bytes = w[0].W.bytes + w[1].W.bytes + w[2].W.bytes;
        const bool early = type == Q8_0 || (type == NVFP4 && device.properties.vendorID == 0x10de && bytes > 10000000);
        if (m <= (early ? 2 : few(device, type, bytes)) || !depth) {
            tokens = 1;
            while (tokens < std::min(m, 8u)) tokens *= 2;
            row_count = few_rows(device, type, tokens, false);
            const uint32_t rows = 8 * row_count;
            heads_each = std::max(1u, rows / dim);
            plain = tokens * std::max(heads_each * dim, rows) > VALUES;
            const uint32_t passes = plain ? 1 : divide_up(heads_each * dim, rows), values = tokens * (plain ? rows : std::max(heads_each * dim, rows));
            whole = pipeline(device, OF_TYPE(few), 108, {tokens, row_count, SHARED, h % 32 == 0, heads_each, passes, values, plain, by_four(device)}, SHARED * 4 + 8 * tokens * 4 + values * 4);
            if (!plain) return;
            for (int i = 0; i < 3; ++i) products[i].alloc(device, M * w[i].rows * 4);
        } else {
            tiles = std::make_unique<Tiles>(device, type, depth, OF_TYPE(tile), OF_TYPE(taken), std::vector<const Matrix*>{&w[0], &w[1], &w[2]}, h, m, false);
            squares.alloc(device, M * divide_up(h, 256) * 4);
            split = pipeline(device, OF_TYPE(split_x), 76, {}, 96);
        }
        finish = pipeline(device, CODE(finish), 108, {}, 0);
    }

    static uint32_t param(const lbb_case& c, const char* name) { return uint32_t(lbb::param(c, name)); }
    void padded(Buffer& b, const void* data, size_t bytes) {
        std::vector<uint8_t> all((bytes + 63) / 16 * 16);
        std::memcpy(all.data(), data, bytes);
        b.load(device, all.data(), all.size());
    }

    void record(VkCommandBuffer cb, uint32_t call) const {
        if (whole) {
            for (int i = 0; i < 3; ++i) {
                const struct { VkDeviceAddress W, S, x, weight, bias, norm, pos, rope, to; float last, eps, head_eps; uint32_t h, m, heads, dim, rot, adjacent; } push{
                    w[i].W.address, w[i].scale.address, x.address, norm.address, bias[i].address, i < 2 ? head_norm[i].address : 0, pos.address, rope.address,
                    plain ? products[i].address : out[i].address, w[i].last, eps, head_eps, h, m, w[i].rows / dim, dim, i < 2 ? rot : 0, adjacent};
                whole->dispatch(cb, &push, 108, plain ? divide_up(w[i].rows, 8 * row_count) : divide_up(w[i].rows / dim, heads_each), divide_up(m, tokens));
            }
            if (!plain) return;
        } else {
            const struct { VkDeviceAddress x, weight, gate, parts, scales, squares, dots, taken; uint32_t k, m, call; } first{
                x.address, norm.address, 0, tiles->parts.address, tiles->scales.address, squares.address, 0, tiles->taken.address, h, m, call};
            split->dispatch(cb, &first, 76, divide_up(h, 256), divide_up(m, 16) * 16);
            lbb::vk::barrier(cb);
            tiles->record(cb, call);
        }
        lbb::vk::barrier(cb);
        for (int i = 0; i < 3; ++i) {
            const struct { VkDeviceAddress sums, squares, bias, norm, pos, rope, to, taken; float last, eps, head_eps; uint32_t h, m, heads, dim, rot, adjacent, splits, call; } push{
                plain ? products[i].address : tiles->sums[i]->address, squares.address, bias[i].address, i < 2 ? head_norm[i].address : 0, pos.address, rope.address, out[i].address, plain ? 0 : tiles->taken.address,
                plain ? 1.f : w[i].last, eps, head_eps, h, m, w[i].rows / dim, dim, i < 2 ? rot : 0, adjacent, plain ? 1 : tiles->splits, call};
            finish->dispatch(cb, &push, 108, divide_up(w[i].rows / dim, 8), m);
        }
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) { record(cb, calls = (calls + 1) & 0x7fffffff); });
    }
    void read(const lbb_case& c) {
        for (int i = 0; i < 3; ++i) {
            const size_t numbers = size_t(m) * w[i].rows;
            std::vector<uint8_t> all(numbers * 4 + GUARD);
            out[i].read(all.data(), all.size());
            for (size_t b = numbers * 4; b < all.size(); ++b)
                if (all[b] != 0xff) throw std::runtime_error("wrote past the end of an output");
            std::memcpy(lbb::output(c, std::string(1, "qkv"[i]).c_str(), int64_t(numbers)), all.data(), numbers * 4);
        }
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
