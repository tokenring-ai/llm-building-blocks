// See experts_strips.h.
//
// Few picks: every pick by itself, a block for each strip of 16 rows, in float32 (strip_few.cuh).
// More: a plan on the card sorts the picks by expert and cuts each expert's picks into items of at most 64 (picks.cuh). They go to the
// integer tensor cores (strip_tiles.cuh), with every 32 activations as integers of 24 bits times a power of two, each three digits
// of 8 bits. The sums of their products over 32 columns are exact. Activations beside which the others of the 32 would lose digits are
// taken out (take_large), and their products added in float32.
#include "experts_strips.h"

#include <algorithm>
#include <type_traits>

#include "strip_few.cuh"

using namespace strip_tiles;

namespace {

// Up to so many picks each is taken by itself: more of them if no offsets have to be read. Measured on an RTX PRO 6000 with 8, 32
// and 128 experts.
int single_at_most(int n, bool offsets) { return 32 + n / (offsets ? 4 : 2); }

// ---- Activations as integers

// What eight lanes have.
template <class T, class Op>
DEVICE T of_eight(T v, const Op& op) {
    UNROLL for (int off = 1; off < 8; off <<= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
DEVICE float largest(const float (&v)[4]) {
    return of_eight(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), [](float a, float b) { return fmaxf(a, b); });
}

// The few activations of 32 beside which the others would lose digits, all of them if the difference is large enough (it shows where a huge
// activation meets only zeros): they are 0 in `v` then, and the tiles add their products in float32. While the largest is more than 32 times
// as large as more than half of those that are not 0, it is taken out with what is close to it, and after that 16 times is enough: they cost
// their time already. More than 4 of about the same size are no outliers. Returns which ones, one bit each, and `most`, the largest of
// those that stay.
//
// Before down half of the numbers can be nearly nothing, wherever a gate is far below zero, and in a token with few gates above zero nearly all:
// then a few ordinary ones are no outliers. So there it is instead: in no more than 4 of 8 groups of 32 may a number reach a 32nd of the largest.
// beside(g, u): the lane's four in the g-th of the other groups. By a warp, for four times 32 activations at once.
template <class Beside>
DEVICE uint32_t take_large(float (&v)[4], float& most, const Beside& beside, bool has_beside) {
    const auto add = [](int a, int b) { return a + b; };
    int half = 0;
    UNROLL for (int i = 0; i < 4; ++i) half += v[i] != 0.f;
    half = of_eight(half, add) / 2;
    bool go = most <= 3.4e38f;
    uint32_t taken = 0;
    for (bool first = true;; first = false) {
        int small = 0;
        uint32_t these = 0;
        UNROLL for (int i = 0; i < 4; ++i) {
            small += v[i] != 0.f && fabsf(v[i]) < most * (first ? 0x1p-5f : 0x1p-4f);
            these |= uint32_t(fabsf(v[i]) >= most * 0.125f) << ((threadIdx.x & 7) * 4 + i);
        }
        small = of_eight(small, add), these = of_eight(these, [](uint32_t a, uint32_t b) { return a | b; });
        go = go && small > half && (has_beside || __popc(these) <= 4);
        if (!__any_sync(0xffffffffu, go)) return taken;
        if (has_beside) {
            int near = 1;
            _Pragma("unroll 1") for (int g = 1; g < 8; ++g) {
                float u[4];
                beside(g, u);
                int n = 0;
                UNROLL for (int i = 0; i < 4; ++i) n |= fabsf(u[i]) >= most * 0x1p-5f;
                near += of_eight(n, [](int a, int b) { return a | b; });
                if (!__any_sync(0xffffffffu, go && near <= 4)) return taken;
            }
            go = go && near <= 4;
        }
        if (go) {
            taken |= these;
            UNROLL for (int i = 0; i < 4; ++i) if (these >> ((threadIdx.x & 7) * 4 + i) & 1) v[i] = 0.f;
        }
        most = go ? 0.f : most;
        const float now = largest(v);
        if (go) most = now;
    }
}

// Eight lanes take 32 activations that begin at column `first` of the whole array, four a lane: x = X * scale, scale a power of two
// and the largest |X| at least 2^22. X = d0 * 65536 + d1 * 256 + d2, d0 signed, the others not. Only the rounding of X is not exact.
template <class Beside>
DEVICE void digits_32(float (&v)[4], const Beside& beside, bool here, size_t first, int lane, const Rounded& out) {
    float most = 0.f;
    UNROLL for (int i = 0; i < 4; ++i) most = fmaxf(most, isfinite(v[i]) ? fabsf(v[i]) : INFINITY);
    UNROLL for (int off = 1; off < 8; off <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, off));
    const bool finite = isfinite(most);
    const uint32_t taken = take_large(v, most, beside, out.by != nullptr);
    const int e = min(126, finite && most > 0.f ? 22 - ilogbf(most) : 0);
    uint32_t digit[3] = {};
    int sum = 0;
    UNROLL for (int i = 0; i < 4; ++i) {
        const int X = finite ? min((1 << 23) - 1, __float2int_rn(scalbnf(v[i], e))) : 0;
        sum += X;
        UNROLL for (int d = 0; d < 3; ++d) digit[d] |= (uint32_t(X) >> (16 - 8 * d) & 255u) << (8 * i);
    }
    UNROLL for (int off = 1; off < 8; off <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (!here) return;
    int8_t* to = out.code + (first & ~size_t(31)) + 4 * place_of(first >> 2 & 7);
    UNROLL for (int d = 0; d < 3; ++d) *reinterpret_cast<uint32_t*>(to + d * out.digit) = digit[d];
    const float scale = finite ? scalbnf(1.f, -e) : NAN;
    if ((lane & 7) == 0) out.scale[first >> 5] = scale, out.sum[first >> 5] = scale * float(sum), out.taken[first >> 5] = taken;
}

// The digits of a, or with b of silu(a) * b, which are out.all and out.by, all rows one behind the other: `values` is a multiple of 32,
// and so is `columns`, of a row. A pick that is no expert's
// has no sums: what comes of it is not read either.
__global__ void __launch_bounds__(256) digits(size_t values, int columns, Rounded out) {
    WAIT_FOR_PREVIOUS();
    const float *a = out.all, *b = out.by;
    const size_t first = (size_t(blockIdx.x) * 256 + threadIdx.x) * 4;
    const bool here = first < values;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (here) {
        const float4 g = *reinterpret_cast<const float4*>(a + first);
        v[0] = g.x, v[1] = g.y, v[2] = g.z, v[3] = g.w;
        if (b) {
            const float4 u = *reinterpret_cast<const float4*>(b + first);
            v[0] = gated(g.x, u.x), v[1] = gated(g.y, u.y), v[2] = gated(g.z, u.z), v[3] = gated(g.w, u.w);
        }
    }
    const auto beside = [&](int g, float (&u)[4]) {
        const int c = int(first % size_t(columns)), other = c ^ 32 * g;
        UNROLL for (int i = 0; i < 4; ++i) u[i] = here && other < columns ? out.value(first - c + other + i) : 0.f;
    };
    digits_32(v, beside, here, first, threadIdx.x & 31, out);
}

// ---- Launching

struct Scratch {
    int most;  // the most items there can be
    int *sorted, *total;
    Item* items;
    float *act, *up, *out;
    Rounded x, f;
    size_t bytes;
    Scratch(void* base, int n, int k, int h, int ffn, int m) {
        const size_t picks = size_t(m) * k;
        most = int(std::min<size_t>(n, picks) + picks / ITEM);
        Pieces p{reinterpret_cast<uintptr_t>(base)};
        const auto rounded = [&](size_t values) {
            const size_t digit = (values + 255) / 256 * 256;
            Rounded r{p.take<int8_t>(3 * digit), digit, p.take<float>(values / 32), p.take<float>(values / 32)};
            r.taken = p.take<uint32_t>(values / 32);
            return r;
        };
        sorted = p.take<int>(picks), total = p.take<int>(1), items = p.take<Item>(most);
        act = p.take<float>(picks * ffn), up = p.take<float>(picks * ffn), out = p.take<float>(picks * h);
        const bool planned = picks > size_t(single_at_most(n, true));
        x = rounded(planned ? size_t(m) * h : 0), f = rounded(planned ? picks * ffn : 0);
        bytes = p.used;
    }
};

// Products of single picks. Warps a block: enough blocks times warps to keep the card's loads in flight.
template <int CODE, bool PAIR>
void single(const Card& c, const Stack& w, const uint8_t* second, const float* x, int per, const int* idx, int n, int picks, float* y, cudaStream_t stream) {
    const dim3 grid(w.rows / gguf_strips::ROWS, picks);
    const long blocks = long(grid.x) * grid.y * (PAIR ? 2 : 1);
    const auto go = [&](auto gguf, auto adds, auto warps) {
        constexpr int W = decltype(warps)::value;
        launch(c, one_pick<CODE, decltype(gguf)::value, decltype(adds)::value, PAIR, W, BITS<CODE> <= 4 ? 2 : 4>, grid, (PAIR ? 2 : 1) * W * 32, 0, stream, w, second, x, per, idx, n, y);
    };
    const auto by_size = [&](auto gguf, auto adds) {
        if (blocks >= 4L * c.sms) go(gguf, adds, std::integral_constant<int, 4>());
        else if (blocks >= 2L * c.sms) go(gguf, adds, std::integral_constant<int, 8>());
        else go(gguf, adds, std::integral_constant<int, 16>());
    };
    const auto by_offset = [&](auto gguf) {
        if (w.offset == Offset::NUMBERS || w.offset == Offset::SIX) by_size(gguf, std::integral_constant<Adds, Adds::OFFSETS>());
        else if (CODE < 8 || w.offset == Offset::ZEROS) by_size(gguf, std::integral_constant<Adds, Adds::ZEROS>());
        else by_size(gguf, std::integral_constant<Adds, Adds::NOTHING>());
    };
    if constexpr (CODE == TABLE) by_size(std::true_type(), std::integral_constant<Adds, Adds::NOTHING>());
    else if constexpr (CODE == SIXTEENS) by_size(std::true_type(), std::integral_constant<Adds, Adds::ZEROS>());
    else if (w.gguf) by_offset(std::true_type());
    else by_offset(std::false_type());
}

void experts(const Stack& gate, const Stack& up, const Stack& down, int n, const int* idx, const float* weight, int k, const float* x, int m,
             float* y, void* scratch, cudaStream_t stream) {
    if (n < 1 || n > MAX_EXPERTS || k < 1 || m < 1) throw std::runtime_error("n to 512");
    const Card c = card();
    if (c.major < 8) throw std::runtime_error("needs compute capability 8.0");
    const int h = gate.columns, ffn = gate.rows, picks = m * k;
    Scratch s(scratch, n, k, h, ffn, m);
    s.x.all = x, s.f.all = s.act, s.f.by = s.up;
    const bool planned = picks > single_at_most(n, gate.offset != Offset::NONE);
    if (planned && s.most > 65535) throw std::runtime_error("too many picks for one call: split the batch");
    const auto as_digits = [&](size_t values, int columns, const Rounded& to) {
        launch(c, digits, dim3(unsigned((values + 1023) / 1024)), 256, 0, stream, values, columns, to);
    };
    const auto run = [&](auto code) {
        constexpr int CODE = decltype(code)::value;
        if (!planned) {
            single<CODE, true>(c, gate, up.data, x, k, idx, n, picks, s.act, stream);
            single<CODE, false>(c, down, nullptr, s.act, 1, idx, n, picks, s.out, stream);
        } else {
            launch(c, make_plan, 1, 512, 0, stream, idx, picks, n, s.sorted, s.items, s.total);
            as_digits(size_t(m) * h, h, s.x);
            multiply<CODE, 3>(c, Product{gate, up.data, s.act, s.up, s.x, k, s.sorted, s.total, s.items}, s.most, stream);
            as_digits(size_t(picks) * ffn, ffn, s.f);
            multiply<CODE, 3>(c, Product{down, nullptr, s.out, nullptr, s.f, 1, s.sorted, s.total, s.items}, s.most, stream);
        }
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
    launch(c, combine, dim3(m, (h + 255) / 256), 256, 0, stream, s.out, idx, weight, n, k, y, h);
}

}  // namespace

const char* moe_strips_error() { return error_text; }

size_t moe_strips_scratch(int n, int k, int h, int ffn, int m) { return Scratch(nullptr, n, k, h, ffn, m).bytes; }

int moe_strips_gguf(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                    const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const int block = gguf_strips::block_columns(type);
        if (!gguf_strips::block_bytes(type)) throw std::runtime_error("type 2, 3, 6, 7, 8, 12, 13, 14 or 20");
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw std::runtime_error("h and ffn must be multiples of a block's columns, 32 or 256");
        const gguf_strips::Layout wide(type, ffn, h), narrow(type, h, ffn);
        experts(stack_of(wide, gate), stack_of(wide, up), stack_of(narrow, down), n, idx, weight, k, x, m, y, scratch, stream);
    });
}

int moe_strips_integers(const moe_strips::Weights* w, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
                        const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const moe_strips::Layout wide(*w, ffn, h), narrow(*w, h, ffn);
        if (!moe_strips::is_integer(w->type) || !supported(wide) || !supported(narrow)) throw std::runtime_error("no such weights");
        experts(stack_of(wide, gate), stack_of(wide, up), stack_of(narrow, down), n, idx, weight, k, x, m, y, scratch, stream);
    });
}
