// SPDX-License-Identifier: MIT
#include <string>

#include "metal.h"
#include "sk_args.h"

namespace {

typedef id<MTLComputeCommandEncoder> Encoder;

int block_bytes(int c) { return c == 0 ? 48 : c == 1 ? 58 : c >= 2 && c <= 6 ? 6 + 32 * c : c == 7 ? 70 : c == 8 ? 262 : 0; }

struct State {
    static constexpr int kGroupFrom = 8, kFew = 4, kTilesFrom = 5, kMaxExperts = 2048;  // entries of a tile of sk_few; tokens from which sk_tile runs
    static constexpr int kResults = 65536;                               // of one matrix, up to which sk_few runs
    static constexpr int kPrivate = 32;                                  // rows that sk_tile may read past the end

    lbb::mtl::Device device;
    SkArgs a{};
    bool a8, tiled, scaled = false;
    int m, entries_as = SK_ONE;
    id<MTLBuffer> W, at, codes, s, idx, weight, x, y;
    id<MTLBuffer> prepared, x_scale, gu, middle, middle_scale, parts, start, from, to, expert, tiles, groups;
    id<MTLComputePipelineState> prepare, between, combine, group, product[2];  // the products of gate and up and of down, or the first the only one

    // The library needs macOS 26.2, so look at the machine before loading it.
    static int checked(int index) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw lbb::Unavailable("no Metal device " + std::to_string(index));
        const NSOperatingSystemVersion needed = {26, 2, 0};
        if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:needed]) throw lbb::Unavailable("needs macOS 26.2 or later");
        if (![all[index] supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs an Apple M5 or later");  // Apple10
        return index;
    }
    static const lbb_tensor& tensor(const lbb_case& c, const char* name) {
        for (int i = 0; i < c.n_inputs; ++i)
            if (!std::strcmp(c.inputs[i].name, name)) return c.inputs[i];
        throw std::runtime_error(std::string("missing tensor ") + name);
    }
    template <class T>
    id<MTLBuffer> load(const lbb_case& c, const char* name, int64_t count) const {
        return device.load(lbb::input<T>(c, name, count), size_t(count) * sizeof(T));
    }
    id<MTLComputePipelineState> pipeline(const char* name, int format, int form, bool rotate, bool long_rows = false) const {
        MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
        [f setConstantValue:&format type:MTLDataTypeInt atIndex:0];
        [f setConstantValue:&entries_as type:MTLDataTypeInt atIndex:1];
        [f setConstantValue:&form type:MTLDataTypeInt atIndex:2];
        [f setConstantValue:&rotate type:MTLDataTypeBool atIndex:3];
        [f setConstantValue:&scaled type:MTLDataTypeBool atIndex:4];
        const bool gather = entries_as == SK_GROUPED && tiled;
        [f setConstantValue:&gather type:MTLDataTypeBool atIndex:5];
        [f setConstantValue:&long_rows type:MTLDataTypeBool atIndex:6];
        return device.pipeline(name, f);
    }

    State(const lbb_case& c, int index) : device(checked(index), LBB_METALLIB), m(int(lbb::param(c, "m"))) {
        const std::string op = c.op;
        const bool single = op == "mul" || op == "mul_a8";
        a8 = op == "mul_a8" || op == "experts_a8";
        if (!single && op != "experts" && op != "experts_a8") throw lbb::Unsupported("no operation " + op);
        const int n = int(lbb::param(c, "n")), k = int(lbb::param(c, "k"));
        int h = 0, ffn = 0, format[2] = {-1, -1};
        if (single) {
            format[0] = int(lbb::param(c, "code"));
            if (!block_bytes(format[0])) throw lbb::Unsupported("a code of 0 to 8");
            if (k < 1 || k % 128 || int64_t(n) * k % 256) throw lbb::Unsupported("k is a multiple of 128, the matrix of 256 weights");
            W = load<uint8_t>(c, "W", int64_t(n) * k / 256 * block_bytes(format[0]));
            x = load<float>(c, "x", int64_t(m) * k);
            y = device.alloc(size_t(m) * n * 4);
            a.rows = n, a.k = k, a.entries = m, a.n = 1, a.top = 1;
        } else {
            h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn")), scaled = lbb::param(c, "scaled") != 0;
            if (h < 1 || h % 128 || ffn < 1 || ffn % 128 || int64_t(h) * ffn % 256) throw lbb::Unsupported("h and ffn are multiples of 128");
            if (n > kMaxExperts) throw lbb::Unsupported("at most 2048 experts");
            const int64_t bytes = tensor(c, "W").count, places = int64_t(m) * k;
            const int64_t* host_at = lbb::input<int64_t>(c, "at", 2 * int64_t(n));
            const int32_t* host_codes = lbb::input<int32_t>(c, "codes", 2 * int64_t(n));
            for (int i = 0; i < 2 * n; ++i) {
                const int64_t size = int64_t(h) * ffn / 256 * (2 - i % 2) * block_bytes(host_codes[i]);
                if (!size) throw lbb::Unsupported("a code of 0 to 8");
                if (host_at[i] < 0 || host_at[i] % 2 || host_at[i] + size > bytes) throw std::runtime_error("an expert lies outside W");
            }
            const int32_t* host_idx = lbb::input<int32_t>(c, "idx", places);
            for (int64_t i = 0; i < places; ++i)
                if (host_idx[i] < 0 || host_idx[i] >= n) throw std::runtime_error("no such expert");
            W = load<uint8_t>(c, "W", bytes);
            at = load<int64_t>(c, "at", 2 * int64_t(n)), codes = load<int32_t>(c, "codes", 2 * int64_t(n));
            idx = load<int32_t>(c, "idx", places), weight = load<float>(c, "weight", places);
            s = scaled ? load<uint16_t>(c, "s", int64_t(n) * ffn) : device.alloc(4);
            x = load<float>(c, "x", int64_t(m) * h), y = device.alloc(size_t(m) * h * 4);
            for (int side = 0; side < 2; ++side) {
                format[side] = host_codes[side];
                for (int e = 1; e < n; ++e)
                    if (host_codes[2 * e + side] != format[side]) format[side] = -1;
            }
            a.entries = int(places), a.n = n, a.top = k;
        }
        if (!single) entries_as = m > 1 && a.entries > a.n * kGroupFrom / 8 ? SK_GROUPED : SK_SINGLE;  // or few entries would share an expert
        const int share = a.entries / std::min(a.entries, a.n);
        // One matrix has few threadgroups of sk_tile, which take as long as a full GPU of them: below kResults sk_few is faster.
        tiled = single ? m >= kTilesFrom && int64_t(m) * n > kResults : share >= kTilesFrom && entries_as != SK_SINGLE;
        const int subtiles = share > (single ? 512 : 32) ? 2 : 1;
        a.tile = tiled ? 16 * subtiles : kFew;
        a.pitch = a.entries + kPrivate;
        const int form = a8 ? (tiled ? SK_CODES : SK_ROUNDED) : tiled ? SK_SPLIT : SK_FLOAT;
        const auto room = [&](int64_t width) {
            const size_t rows = tiled ? size_t(a.entries + kPrivate) * (form == SK_SPLIT ? 2 : 1) : a.entries;
            return device.alloc(rows * width * (tiled ? 2 : 4) + 4096);
        };
        const auto scales = [&](int64_t width) { return device.alloc(size_t(a.entries) * width / 64 * 4); };
        prepared = single && form == SK_FLOAT ? x : room(single ? k : h);
        x_scale = scales(single ? k : h);
        prepare = pipeline("sk_prepare", 0, form, !single);
        const std::string name = tiled ? "sk_tile_" + std::to_string(subtiles) : "sk_few";
        for (int side = 0; side < (single ? 1 : 2); ++side) product[side] = pipeline(name.c_str(), format[side], form, false, (single ? k : side ? ffn : h) > 4096);
        if (single) return;
        a.up_groups = across(2 * ffn), a.down_groups = across(h);
        gu = device.alloc(size_t(a.entries) * 2 * ffn * 4), parts = device.alloc(size_t(a.entries) * h * 4);
        middle = room(ffn), middle_scale = scales(ffn);
        start = device.alloc(size_t(n + 1) * 4), tiles = device.alloc((size_t(a.entries) / a.tile + std::min(a.entries, a.n)) * 8);
        from = device.alloc(size_t(a.entries) * 4), to = device.alloc(size_t(a.entries) * 4), expert = device.alloc(size_t(a.entries) * 4);
        groups = device.alloc(2 * 12);
        if (entries_as == SK_SINGLE) expert = idx;
        between = pipeline("sk_between", 0, form, true), combine = pipeline("sk_combine", 0, form, false), group = pipeline("sk_group", 0, form, false);
        a.rows = h, a.k = ffn;
    }

    // Threadgroups of a product across its outputs.
    int across(int rows) const { return (rows + (tiled ? 128 : 4) - 1) / (tiled ? 128 : 4); }
    static void bind(Encoder enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
    void multiply(Encoder enc, SkArgs j, id<MTLBuffer> in, id<MTLBuffer> scale, id<MTLBuffer> out) {
        const MTLSize threads = MTLSizeMake(128, 1, 1);
        [enc setBytes:&j length:sizeof j atIndex:0];
        if (entries_as == SK_ONE) bind(enc, 1, {W, W, W, W, W, W, in, scale, W, out, W});
        else bind(enc, 1, {W, at, codes, start, tiles, expert, in, scale, to, out, from});
        [enc setComputePipelineState:product[j.side]];
        if (entries_as == SK_GROUPED) [enc dispatchThreadgroupsWithIndirectBuffer:groups indirectBufferOffset:size_t(j.side) * 12 threadsPerThreadgroup:threads];
        else [enc dispatchThreadgroups:MTLSizeMake(across(j.rows), entries_as == SK_ONE ? (j.entries + j.tile - 1) / j.tile : j.entries, 1) threadsPerThreadgroup:threads];
    }
    void encode(Encoder enc) {
        const MTLSize threads = MTLSizeMake(128, 1, 1);
        if (entries_as == SK_ONE) {
            if (prepared != x) {
                [enc setBytes:&a length:sizeof a atIndex:0];
                bind(enc, 1, {x, x, prepared, x_scale});
                [enc setComputePipelineState:prepare];
                [enc dispatchThreadgroups:MTLSizeMake((a.k + 511) / 512, a.entries, 1) threadsPerThreadgroup:threads];
            }
            return multiply(enc, a, prepared, x_scale, y);
        }
        SkArgs j = a;
        const int h = a.rows, ffn = a.k;
        if (entries_as == SK_GROUPED) {
            [enc setBytes:&j length:sizeof j atIndex:0];
            bind(enc, 1, {idx, start, from, to, expert, tiles, groups});
            for (int i = 0; i < 4; ++i) [enc setThreadgroupMemoryLength:(size_t(a.n) * 4 + 15) & ~size_t(15) atIndex:i];
            [enc setComputePipelineState:group];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        j.rows = 2 * ffn, j.k = h, j.side = 0;
        [enc setBytes:&j length:sizeof j atIndex:0];
        bind(enc, 1, {x, from, prepared, x_scale});
        [enc setComputePipelineState:prepare];
        [enc dispatchThreadgroups:MTLSizeMake((h + 511) / 512, tiled ? a.entries : m, 1) threadsPerThreadgroup:threads];
        multiply(enc, j, prepared, x_scale, gu);

        j.rows = h, j.k = ffn, j.side = 1;
        [enc setBytes:&j length:sizeof j atIndex:0];
        bind(enc, 1, {gu, expert, middle, middle_scale, s});
        [enc setComputePipelineState:between];
        [enc dispatchThreadgroups:MTLSizeMake((ffn + 511) / 512, a.entries, 1) threadsPerThreadgroup:threads];
        multiply(enc, j, middle, middle_scale, parts);

        [enc setBytes:&j length:sizeof j atIndex:0];
        bind(enc, 1, {parts, weight, y});
        [enc setComputePipelineState:combine];
        [enc dispatchThreads:MTLSizeMake(h / 4, m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void run(int reps) {
        device.run(reps, [&](Encoder enc) { encode(enc); });
    }
    void read(const lbb_case& c) const {
        std::memcpy(lbb::output(c, "y", int64_t(y.length / 4)), y.contents, y.length);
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
int lbb_hardware(int device, char* text, size_t n) { return lbb::mtl::hardware(device, text, n); }
}
