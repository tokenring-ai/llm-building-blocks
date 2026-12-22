#include "vulkan.h"

namespace {

const uint32_t score_code[] =
#include "index_score.spv.inc"
    ;
const uint32_t histogram_code[] =
#include "select_histogram.spv.inc"
    ;
const uint32_t digit_code[] =
#include "select_digit.spv.inc"
    ;
const uint32_t mark_code[] =
#include "select_mark.spv.inc"
    ;
const uint32_t write_code[] =
#include "select_write.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

struct State {
    lbb::vk::Device device;
    std::string op;
    uint32_t m, n, k = 0;
    struct {
        uint32_t n, heads, dim, skip;
        float scale;
    } score{};
    Buffer q, w, keys, visible, scores, idx, histogram, found, marks, counts;
    std::unique_ptr<Pipeline> scoring, count, digit, mark, write;

    State(const lbb_case& c, int index) : device(index), op(c.op), m(uint32_t(lbb::param(c, "m"))), n(uint32_t(lbb::param(c, "n"))) {
        if (op != "score" && op != "select" && op != "index") throw lbb::Unsupported("no operation " + op);
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens");
        if (size_t(n) > 65535u * 128u || size_t(m) * n > 0xffffffffu) throw lbb::Unsupported("too many positions");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const size_t M = m, N = n;
        visible.load(device, lbb::input<int32_t>(c, "visible", m), M * 4);
        if (op == "select") {
            scores.load(device, lbb::input(c, "scores", int64_t(M * N)), M * N * 4);
        } else {
            const uint32_t heads = uint32_t(lbb::param(c, "heads")), dim = uint32_t(lbb::param(c, "dim"));
            if (heads < 1 || heads > 128) throw lbb::Unsupported("1 to 128 heads");
            const auto in = [&](Buffer& b, const char* name, size_t count) { b.load(device, lbb::input(c, name, int64_t(count)), count * 4); };
            in(q, "q", M * heads * dim);
            in(w, "w", M * heads);
            in(keys, "keys", N * dim);
            scores.alloc(device, M * N * 4);
            score = {n, heads, dim, op == "index" ? uint32_t(lbb::param(c, "k")) : ~0u, float(lbb::param(c, "scale"))};
            scoring = std::make_unique<Pipeline>(device, score_code, sizeof score_code,
                                                 std::vector<const Buffer*>{&q, &w, &keys, &visible, &scores}, sizeof score,
                                                 std::vector<uint32_t>{(heads + 7) / 8}, 32);
            if (op == "score") return;
        }
        k = uint32_t(lbb::param(c, "k"));
        if (k < 1) throw lbb::Unsupported("k starts at 1");
        const std::vector<uint32_t> zeros(M * 2048);
        idx.alloc(device, M * k * 4);
        histogram.load(device, zeros.data(), zeros.size() * 4);
        found.alloc(device, M * 8);
        marks.alloc(device, M * parts() * 256 * 8);
        counts.alloc(device, M * parts() * 8);
        const std::vector<const Buffer*> all{&scores, &visible, &idx, &histogram, &found, &marks, &counts};
        const auto make = [&](std::unique_ptr<Pipeline>& p, const uint32_t* code, size_t bytes, uint32_t subgroup) {
            p = std::make_unique<Pipeline>(device, code, bytes, all, 16, std::vector<uint32_t>{}, subgroup);
        };
        make(count, histogram_code, sizeof histogram_code, 0);
        make(digit, digit_code, sizeof digit_code, 0);
        make(mark, mark_code, sizeof mark_code, 32);
        make(write, write_code, sizeof write_code, 0);
    }
    uint32_t parts() const { return (n + 8191) / 8192; }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (op == "score" || (op == "index" && n > k)) {
                scoring->dispatch(cb, &score, sizeof score, (n + 127) / 128, m);
                lbb::vk::barrier(cb);
            }
            if (op == "score") return;
            uint32_t push[4] = {n, k, op == "index", 0};
            for (uint32_t shift : {21u, 10u, 0u}) {
                push[3] = shift;
                count->dispatch(cb, push, sizeof push, parts(), m);
                lbb::vk::barrier(cb);
                digit->dispatch(cb, push, sizeof push, m);
                lbb::vk::barrier(cb);
            }
            mark->dispatch(cb, push, sizeof push, parts(), m);
            lbb::vk::barrier(cb);
            write->dispatch(cb, push, sizeof push, parts(), m);
        });
    }
    void read(const lbb_case& c) {
        if (op == "score") return scores.read(lbb::output(c, "scores", int64_t(size_t(m) * n)), size_t(m) * n * 4);
        idx.read(lbb::output<int32_t>(c, "idx", int64_t(size_t(m) * k)), size_t(m) * k * 4);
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
