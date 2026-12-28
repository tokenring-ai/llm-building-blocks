// Mixture-of-experts from strips of 16 rows, with activations rounded to 8 bits, on NVIDIA's integer tensor cores.
// LOSSY: not the operation `experts` of SPEC.md but an approximation of it; experts_strips_q8.h says what is rounded, and how.
//
// From tr-infer: ig_tile_i8_grouped and fp_q8_quantize in crates/tr-model/src/cuda/projection_fp.cu, q8_store_block in q8_act.cuh.
//
// 1. x is rounded, and the picks are sorted by expert and cut into items of at most 64 (picks.cuh).
// 2. Tiles multiply 128 or 64 rows of gate or up with an item's tokens (strip_tiles.cuh).
// 3. SwiGLU of the two sums, rounded again.
// 4. The same tiles for down, and the sum over each token's picks.
//
// MIT License. Copyright (c) 2026 Mark Dierolf
// Block layouts follow ggml: Copyright (c) 2023-2026 The ggml authors. Full texts: LICENSE.
#include "experts_strips_q8.h"

#include <algorithm>
#include <type_traits>

#include "strip_tiles.cuh"

namespace strips_q8 {

using namespace strip_tiles;

// ---- Rounding

// Eight lanes round 32 activations that begin at column `first` of the whole array, four a lane. FINE: their sum is that of a second
// digit too, 256 times finer. It is for weights of 8 bits; with fewer the sum has to be that of what the codes are multiplied with.
template <bool FINE>
DEVICE void round_32(const float (&v)[4], bool here, size_t first, int lane, const Rounded& out) {
    // A NaN counts as an infinity: the scale becomes infinite, the codes 0, and the results NaN.
    float most = 0.f;
    UNROLL for (int i = 0; i < 4; ++i) most = fmaxf(most, isnan(v[i]) ? INFINITY : fabsf(v[i]));
    UNROLL for (int off = 1; off < 8; off <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, off));
    const float scale = most / 127.f;
    const float lift = most < 0x1p-100f ? 0x1p64f : 1.f;  // 127 / most would overflow below 4e-37
    const float inverse = most > 0.f ? 127.f / (most * lift) : 0.f;
    int code[4], sum = 0;  // sum: of 256 * activation / scale
    UNROLL for (int i = 0; i < 4; ++i) {
        code[i] = here ? max(-127, min(127, __float2int_rn(v[i] * lift * inverse))) : 0;  // halves to even
        const float rest = fmaf(-float(code[i]), scale * lift, v[i] * lift);
        sum += code[i] * 256 + (FINE && here ? max(-128, min(127, __float2int_rn(rest * (256.f * inverse)))) : 0);
    }
    UNROLL for (int off = 1; off < 4; off <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const float half = scale * (float(sum) * (1.f / 256.f)), whole = half + __shfl_xor_sync(0xffffffffu, half, 4);
    if (!here) return;
    *reinterpret_cast<uint32_t*>(out.code + (first & ~size_t(31)) + 4 * place_of(first >> 2 & 7)) =
        uint32_t(uint8_t(code[0])) | uint32_t(uint8_t(code[1])) << 8 | uint32_t(uint8_t(code[2])) << 16 | uint32_t(uint8_t(code[3])) << 24;
    if ((lane & 7) == 0) out.scale[first >> 5] = scale, out.sum[first >> 5] = whole;
}

// All rows of x one behind the other: `values` is a multiple of 32.
template <bool FINE>
__global__ void __launch_bounds__(256) round_x(const float* __restrict__ x, size_t values, Rounded out) {
    WAIT_FOR_PREVIOUS();
    const size_t first = (size_t(blockIdx.x) * 256 + threadIdx.x) * 4;
    const bool here = first < values;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (here) {
        const float4 a = *reinterpret_cast<const float4*>(x + first);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    }
    round_32<FINE>(v, here, first, threadIdx.x & 31, out);
}

DEVICE float gated(float g, float u) { return g * (1.f / (1.f + expf(-g))) * u; }

// silu(gate x) * (up x), rounded. A pick that is no expert's has no sums: what comes of it is not read either.
template <bool FINE>
__global__ void __launch_bounds__(256) gate_and_round(const float* __restrict__ gate, const float* __restrict__ up, size_t values, Rounded out) {
    WAIT_FOR_PREVIOUS();
    const size_t first = (size_t(blockIdx.x) * 256 + threadIdx.x) * 4;
    const bool here = first < values;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (here) {
        const float4 g = *reinterpret_cast<const float4*>(gate + first), u = *reinterpret_cast<const float4*>(up + first);
        v[0] = gated(g.x, u.x), v[1] = gated(g.y, u.y), v[2] = gated(g.z, u.z), v[3] = gated(g.w, u.w);
    }
    round_32<FINE>(v, here, first, threadIdx.x & 31, out);
}

// ---- Launching

struct Scratch {
    int most;  // the most items there can be
    int *sorted, *total;
    Item* items;
    Rounded x, f;
    float *gate, *up, *out;
    size_t bytes;
    Scratch(void* base, int n, int k, int h, int ffn, int m) {
        Pieces s{reinterpret_cast<uintptr_t>(base)};
        const size_t picks = size_t(m) * k;
        const auto rounded = [&](size_t values) { return Rounded{s.take<int8_t>(values), 0, s.take<float>(values / 32), s.take<float>(values / 32)}; };
        most = int(std::min<size_t>(n, picks) + picks / ITEM);
        sorted = s.take<int>(picks), total = s.take<int>(1), items = s.take<Item>(most);
        x = rounded(size_t(m) * h), f = rounded(picks * ffn);
        gate = s.take<float>(picks * ffn), up = s.take<float>(picks * ffn), out = s.take<float>(picks * h);
        bytes = s.used;
    }
};

void experts(const Stack& gate, const Stack& up, const Stack& down, int n, const int* idx, const float* weight, int k, const float* x, int m,
             float* y, void* scratch, cudaStream_t stream) {
    const Card c = card();
    if (c.major < 8) throw std::runtime_error("needs compute capability 8.0");
    if (n < 1 || n > MAX_EXPERTS) throw std::runtime_error("1 to 512 experts");
    if (m < 1 || k < 1 || m > 65535 || size_t(m) * k > 4000000) throw std::runtime_error("1 to 65,535 tokens and 4,000,000 picks");
    const int h = gate.columns, ffn = gate.rows, picks = m * k;
    const Scratch z(scratch, n, k, h, ffn, m);
    const size_t xs = size_t(m) * h, fs = size_t(picks) * ffn;
    const auto grid = [](size_t values) { return dim3(unsigned((values + 1023) / 1024)); };
    const auto product = [&](auto code, const Product& p) {
        constexpr int CODE = decltype(code)::value;
        multiply<CODE, 1>(c, p, z.most, stream);
    };
    const auto run = [&](auto code) {
        constexpr bool FINE = decltype(code)::value == 8;
        launch(c, round_x<FINE>, grid(xs), 256, 0, stream, x, xs, z.x);
        launch(c, make_plan, dim3(1), 512, 0, stream, idx, picks, n, z.sorted, z.items, z.total);
        product(code, Product{gate, up.data, z.gate, z.up, z.x, k, z.sorted, z.total, z.items});
        launch(c, gate_and_round<FINE>, grid(fs), 256, 0, stream, z.gate, z.up, fs, z.f);
        product(code, Product{down, nullptr, z.out, nullptr, z.f, 1, z.sorted, z.total, z.items});
        launch(c, combine, dim3(m, (h + 255) / 256), 256, 0, stream, z.out, idx, weight, n, k, y, h);
    };
    switch (gate.code) {
        case 2: run(std::integral_constant<int, 2>()); break;
        case 3: run(std::integral_constant<int, 3>()); break;
        case 4: run(std::integral_constant<int, 4>()); break;
        case 5: run(std::integral_constant<int, 5>()); break;
        case 6: run(std::integral_constant<int, 6>()); break;
        case 8: run(std::integral_constant<int, 8>()); break;
        case TABLE: run(std::integral_constant<int, TABLE>()); break;
        case SIXTEENS: run(std::integral_constant<int, SIXTEENS>()); break;
        default: throw std::runtime_error("no such code");
    }
}

}  // namespace strips_q8

const char* moe_strips_lossy_error() { return moe_tr::error_text; }

size_t moe_strips_lossy_scratch(int n, int k, int h, int ffn, int m) { return strips_q8::Scratch(nullptr, n, k, h, ffn, m).bytes; }

int moe_strips_lossy_gguf(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                          const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return moe_tr::guarded([&] {
        const int block = gguf_strips::block_columns(type);
        if (!gguf_strips::block_bytes(type)) throw std::runtime_error("type 2, 3, 6, 7, 8, 12, 13, 14 or 20");
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw std::runtime_error("h and ffn must be multiples of a block's columns, 32 or 256");
        const gguf_strips::Layout wide(type, ffn, h), narrow(type, h, ffn);
        strips_q8::experts(strip_tiles::stack_of(wide, gate), strip_tiles::stack_of(wide, up), strip_tiles::stack_of(narrow, down), n, idx, weight, k, x, m, y,
                           scratch, stream);
    });
}

int moe_strips_lossy_integers(const moe_strips::Weights* w, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
                              const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return moe_tr::guarded([&] {
        const moe_strips::Layout wide(*w, ffn, h), narrow(*w, h, ffn);
        if (!moe_strips::is_integer(w->type) || !supported(wide) || !supported(narrow)) throw std::runtime_error("no such weights");
        strips_q8::experts(strip_tiles::stack_of(wide, gate), strip_tiles::stack_of(wide, up), strip_tiles::stack_of(narrow, down), n, idx, weight, k, x, m, y,
                           scratch, stream);
    });
}
