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
const uint32_t middle8_code[] =
#include "middle8.spv.inc"
    ;
const uint32_t middle12_code[] =
#include "middle12.spv.inc"
    ;
const uint32_t middle30_code[] =
#include "middle30.spv.inc"
    ;
const uint32_t middle100_code[] =
#include "middle100.spv.inc"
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
const uint32_t few_rounded_code[] =
#include "few_rounded.spv.inc"
    ;
const uint32_t split_x_rounded_code[] =
#include "split_x_rounded.spv.inc"
    ;
const uint32_t middle_rounded_code[] =
#include "middle_rounded.spv.inc"
    ;
const uint32_t tile_rounded_code[] =
#include "tile_rounded.spv.inc"
    ;
const uint32_t finish_rounded_code[] =
#include "finish_rounded.spv.inc"
    ;

using namespace products;

#define CODE(NAME) Code{NAME##_code, sizeof NAME##_code}
#define OF_TYPE(NAME) (rounded ? CODE(NAME##_rounded) : type == Q8_0 ? CODE(NAME##8) : type == Q4_K ? CODE(NAME##12) : type == BF16 ? CODE(NAME##30) : CODE(NAME##100))

constexpr size_t GUARD = 64;      // bytes behind the output, which must stay as they are
constexpr uint32_t SHARED = 8192;  // floats of x that rows.glsl keeps in shared memory

struct State {
    lbb::vk::Device device;
    const uint32_t type, m, h, ffn, act;
    const bool rounded;
    float eps = 0, limit = 0;
    Matrix gate, up, down;
    Buffer x, r, norm, token_gate, y, c, a, squares, dots;
    uint32_t calls = 0;                  // so far
    uint32_t tokens = 0, row_count = 0;  // of a workgroup and of a subgroup, for a few tokens
    std::unique_ptr<Pipeline> front, back;
    std::unique_ptr<Tiles> gate_up, last;
    std::unique_ptr<Pipeline> split, middle, finish;

    State(const lbb_case& k, int index)
        : device(index), type(param(k, "type")), m(param(k, "m")), h(param(k, "h")), ffn(param(k, "ffn")), act(param(k, "act")), rounded(!std::strcmp(k.op, "ffn_bf16")) {
        if (!rounded && std::strcmp(k.op, "ffn")) throw lbb::Unsupported(std::string("no operation ") + k.op);
        const uint32_t group = type == Q8_0 ? 32 : type == Q4_K ? 256 : type == BF16 || type == NVFP4 ? 16 : 0;
        if (!group || (rounded && type != BF16)) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 30 (bfloat16) or 100 (NVFP4); ffn_bf16: 30");
        if (!h || !ffn || !m || h % group || ffn % group) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        if (rounded && param(k, "norm")) throw lbb::Unsupported("ffn_bf16 has no norm");
        if (m > 65520 || size_t(m) * std::max(h, ffn) > 0x3ffffffcu || size_t(h) * ffn * 2 > 0xffffff00u) throw lbb::Unsupported("65,520 tokens, or tensors of 4 GiB");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        if (!device.v12.bufferDeviceAddress || !device.features.features.shaderInt64) throw lbb::Unavailable("no buffer device addresses and 64-bit integers");
        if (type == NVFP4 && !has_halves(device)) throw lbb::Unavailable("no float16 arithmetic that keeps subnormal numbers");
        if (act >= 3) limit = float(lbb::param(k, "limit"));
        load(k, gate, "gate", ffn), load(k, up, "up", ffn), load(k, down, "down", h);
        const size_t numbers = size_t(m) * h;
        x.load(device, lbb::input(k, "x", int64_t(numbers)), numbers * 4);
        if (param(k, "add")) r.load(device, lbb::input(k, "r", int64_t(numbers)), numbers * 4);
        if (param(k, "norm")) norm.load(device, lbb::input(k, "norm_weight", h), h * 4), eps = float(lbb::param(k, "eps"));
        if (param(k, "gated")) token_gate.load(device, lbb::input(k, "token_gate", h), h * 4), c.alloc(device, size_t(m) * 4);
        y.alloc(device, numbers * 4 + GUARD);

        const uint32_t depth = matrix_depth(device, type);
        if (m <= few(device, type, gate.W.bytes + up.W.bytes + down.W.bytes) || !depth) {
            tokens = 1;
            while (tokens < std::min(m, 8u)) tokens *= 2;
            row_count = few_rows(device, type, tokens, true);
            const uint32_t shared = SHARED * 4 + 8 * tokens * 4 + 8 * row_count * tokens * 4;
            front = pipeline(device, OF_TYPE(few), 112, {tokens, row_count, SHARED, h % 32 == 0, 0, 0, 0, 0, by_four(device)}, shared);
            back = pipeline(device, OF_TYPE(few), 112, {tokens, row_count, SHARED, ffn % 32 == 0, 1, 0, 0, 0, by_four(device)}, shared);
            if (divide_up(ffn, 4 * row_count) + 1 > 65535 || divide_up(h, 8 * row_count) > 65535) throw lbb::Unsupported("that many rows");
            a.alloc(device, size_t(m) * ffn * 4);
            return;
        }
        gate_up = std::make_unique<Tiles>(device, type, depth, OF_TYPE(tile), taken_code(), std::vector<const Matrix*>{&gate, &up}, h, m, rounded);
        last = std::make_unique<Tiles>(device, type, depth, OF_TYPE(tile), taken_code(), std::vector<const Matrix*>{&down}, ffn, m, rounded);
        if (norm.buffer) squares.alloc(device, size_t(m) * divide_up(h, 256) * 4);
        if (token_gate.buffer) dots.alloc(device, size_t(m) * divide_up(h, 256) * 4);
        split = pipeline(device, OF_TYPE(split_x), 76, {}, 96);
        middle = pipeline(device, OF_TYPE(middle), 112, {}, 96);
        finish = pipeline(device, rounded ? CODE(finish_rounded) : CODE(finish), 64, {}, 0);
    }

    Code taken_code() const { return type == Q8_0 ? CODE(taken8) : type == Q4_K ? CODE(taken12) : type == BF16 ? CODE(taken30) : CODE(taken100); }
    static uint32_t param(const lbb_case& k, const char* name) { return uint32_t(lbb::param(k, name)); }

    void load(const lbb_case& k, Matrix& w, const char* name, uint32_t rows) {
        const size_t weights = size_t(h) * ffn, bytes = type == Q8_0 ? weights / 32 * 34 : type == Q4_K ? weights / 256 * 144 : type == BF16 ? weights * 2 : weights / 2;
        w.rows = rows;
        if (type == BF16) padded(w.W, lbb::input<uint16_t>(k, name, int64_t(weights)), bytes);
        else padded(w.W, lbb::input<uint8_t>(k, name, int64_t(bytes)), bytes);
        if (type != NVFP4) return;
        padded(w.scale, lbb::input<uint8_t>(k, (std::string(name) + "_scale").c_str(), int64_t(weights / 16)), weights / 16);
        w.last = 1 / *lbb::input(k, (std::string(name) + "_global").c_str(), 1);
    }
    void padded(Buffer& b, const void* data, size_t bytes) {
        std::vector<uint8_t> all((bytes + 63) / 16 * 16);
        std::memcpy(all.data(), data, bytes);
        b.load(device, all.data(), all.size());
    }

    void record_few(VkCommandBuffer cb) const {
        struct { VkDeviceAddress W[2], S[2], x, norm, token_gate, c, r, y; float last[2], eps, limit; uint32_t h, ffn, m, act; } push{
            {gate.W.address, up.W.address}, {gate.scale.address, up.scale.address}, x.address, norm.address, token_gate.address, c.address, 0, a.address,
            {gate.last, up.last}, eps, limit, h, ffn, m, act};
        front->dispatch(cb, &push, sizeof push, divide_up(ffn, 4 * row_count) + (token_gate.buffer ? 1 : 0), divide_up(m, tokens));
        lbb::vk::barrier(cb);
        push = {{down.W.address, 0}, {down.scale.address, 0}, a.address, 0, 0, c.address, r.address, y.address, {down.last, 1}, 0, 0, h, ffn, m, act};
        back->dispatch(cb, &push, sizeof push, divide_up(h, 8 * row_count), divide_up(m, tokens));
    }
    void record_batch(VkCommandBuffer cb, uint32_t call) const {
        const uint32_t padded_m = divide_up(m, 16) * 16;
        const struct { VkDeviceAddress x, weight, gate, parts, scales, squares, dots, taken; uint32_t k, m, call; } first{
            x.address, norm.address, token_gate.address, gate_up->parts.address, gate_up->scales.address, squares.address, dots.address, gate_up->taken.address, h, m, call};
        split->dispatch(cb, &first, 76, divide_up(h, 256), padded_m);
        lbb::vk::barrier(cb);
        gate_up->record(cb, call);
        lbb::vk::barrier(cb);
        const struct { VkDeviceAddress gate, up, squares, dots, c, parts, scales, taken, taken_x; float last[2], eps, limit; uint32_t h, ffn, m, act, splits, call; } second{
            gate_up->sums[0]->address, gate_up->sums[1]->address, squares.address, dots.address, c.address, last->parts.address, last->scales.address, last->taken.address, gate_up->taken.address,
            {gate.last, up.last}, eps, limit, h, ffn, m, act, gate_up->splits, call};
        middle->dispatch(cb, &second, 112, divide_up(ffn, 256), padded_m);
        lbb::vk::barrier(cb);
        last->record(cb, call);
        lbb::vk::barrier(cb);
        const struct { VkDeviceAddress sums, c, r, y, taken; float last; uint32_t h, m, splits, ffn, call; } third{
            last->sums[0]->address, c.address, r.address, y.address, last->taken.address, down.last, h, m, last->splits, ffn, call};
        finish->dispatch(cb, &third, 64, divide_up(h, 256), m);
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) { front ? record_few(cb) : record_batch(cb, calls = (calls + 1) & 0x7fffffff); });
    }
    void read(const lbb_case& k) {
        const size_t bytes = size_t(m) * h * 4;
        std::vector<uint8_t> all(bytes + GUARD);
        y.read(all.data(), all.size());
        for (size_t i = bytes; i < all.size(); ++i)
            if (all[i] != 0xff) throw std::runtime_error("wrote past the end of y");
        std::memcpy(lbb::output(k, "y", int64_t(m) * h), all.data(), bytes);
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
