#include "lora_experts.h"
#include "plugin.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace lora = lora_avx512;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
}
template <class T>
Array<T> copy(const lbb_case& c, const char* name, size_t n) {
    Array<T> a = array<T>(n);
    std::memcpy(a.get(), lbb::input<T>(c, name, int64_t(n)), n * sizeof(T));
    return a;
}

struct State {
    int m, n, k, h, ffn;
    lora::Type type;
    lora::Adapter adapter = {};
    Array<float> x, weight, scale;
    Array<int32_t> idx;
    Array<uint8_t> gate, up, down, factors[6], scratch;
    std::vector<float> y;
    bool one;  // the operation is `add`
    Array<float> y0;
    const uint8_t* guard;  // 64 bytes behind the scratch memory asked for

    explicit State(const lbb_case& c) : m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), one(!std::strcmp(c.op, "add")) {
        if (!one && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!lora::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ and VL");
        const int number = int(lbb::param(c, "lora_type")), r = int(lbb::param(c, "r"));
        if (number != lora::F32 && number != lora::F16 && number != lora::BF16) throw lbb::Unsupported("lora_type 0 (float32), 1 (float16) or 30 (bfloat16)");
        if (m < 1 || n < 1 || k < 1 || r < 1) throw lbb::Unsupported("nothing to multiply");
        adapter.type = lora::Number(number), adapter.r = r;
        scale = copy<float>(c, "scale", r);
        adapter.scale = scale.get();
        if (one) {
            if (n % 32 || k % 16) throw lbb::Unsupported("n must be a multiple of 32 and k of 16");
            const size_t size = lora::number_bytes(adapter.type) * r;
            x = copy<float>(c, "x", size_t(m) * k);
            y0 = copy<float>(c, "y0", size_t(m) * n);
            load(c, 0, "a", size * k);
            load_b(c, 1, "b", 1, n);
            finish(n, lora::ADD_GROUP * size_t(r) * 4);
            return;
        }
        h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn"));
        const int base = int(lbb::param(c, "type")), parts = int(lbb::param(c, "parts"));
        if (base != lora::Q8_0 && base != lora::Q4_K) throw lbb::Unsupported("type 8 (Q8_0) or 12 (Q4_K)");
        const int block = base == lora::Q8_0 ? 32 : 256;
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        type = lora::Type(base);
        const size_t in = size_t(n) * ffn * lora::row_bytes(type, h), picks = size_t(m) * k;
        gate = copy<uint8_t>(c, "gate", in);
        up = copy<uint8_t>(c, "up", in);
        down = copy<uint8_t>(c, "down", size_t(n) * h * lora::row_bytes(type, ffn));
        idx = copy<int32_t>(c, "idx", picks);
        weight = copy<float>(c, "weight", picks);
        x = copy<float>(c, "x", size_t(m) * h);
        lora::Factors* to[3] = {&adapter.gate, &adapter.up, &adapter.down};
        const char* names[3][2] = {{"gate_a", "gate_b"}, {"up_a", "up_b"}, {"down_a", "down_b"}};
        for (int i = 0; i < 3; ++i) {
            if (!(parts >> i & 1)) continue;
            const int rows = i == 2 ? h : ffn, cols = i == 2 ? ffn : h;
            load(c, 2 * i, names[i][0], lora::number_bytes(adapter.type) * n * r * cols);
            load_b(c, 2 * i + 1, names[i][1], n, rows);
            *to[i] = {factors[2 * i].get(), factors[2 * i + 1].get()};
        }
        finish(h, lora::scratch_bytes(m, n, k, h, ffn, r));
    }
    void load(const lbb_case& c, int i, const char* name, size_t bytes) { factors[i] = copy<uint8_t>(c, name, bytes); }
    void load_b(const lbb_case& c, int i, const char* name, int experts, int rows) {
        const size_t bytes = lora::number_bytes(adapter.type) * experts * rows * adapter.r;
        const Array<uint8_t> b = copy<uint8_t>(c, name, bytes);
        factors[i] = array<uint8_t>(bytes);
        lora::pack_b(adapter.type, experts, rows, adapter.r, b.get(), factors[i].get());
    }
    void finish(int width, size_t bytes) {
        y.assign(size_t(m) * width, std::numeric_limits<float>::quiet_NaN());
        scratch = array<uint8_t>(bytes + 64);
        std::memset(scratch.get(), 0xff, bytes + 64);
        guard = scratch.get() + bytes;
    }
    void run() {
        if (one)
            return lora::add(adapter.type, factors[0].get(), factors[1].get(), scale.get(), adapter.r, n, k, x.get(), m, y0.get(), y.data(), reinterpret_cast<float*>(scratch.get()));
        lora::experts(type, gate.get(), up.get(), down.get(), adapter, n, h, ffn, idx.get(), weight.get(), k, x.get(), m, y.data(), scratch.get());
    }
    void read(const lbb_case& c) {
        for (int i = 0; i < 64; ++i)
            if (guard[i] != 0xff) throw std::runtime_error("wrote behind the scratch memory");
        std::memcpy(lbb::output(c, "y", int64_t(y.size())), y.data(), y.size() * 4);
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        for (int i = 0; i < reps; ++i) static_cast<State*>(s)->run();
    });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
