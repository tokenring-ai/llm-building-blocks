// The masks and the ReLU are part of the convolutions.
//
// Depthwise: 64 bins of a frame at a time, their sums in registers, straight from the input.
//
// All others are products of the weights with the numbers that lie under the kernel. For 64 places at a time (bins of the output, frame after
// frame) those are copied together, a line of 64 for each term, zeros where the kernel hangs over the edge or lies on frames that do not count.
// Then 6 output channels by 64 places are computed at a time. Several such copies are made and used in turn, so that input and output are
// walked through in longer pieces.
#include "conv_subsampling.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <type_traits>

#define AVX512 __attribute__((target("avx512f")))
#define INLINE AVX512 __attribute__((always_inline)) inline

namespace conv_subsampling {
namespace {

constexpr int PANEL = 64;    // places
constexpr int TILE = 6;      // output channels
constexpr int TERMS = 96;    // at a time, so that their copy stays in the first-level cache
constexpr int PANELS = 8;    // copies made together; more if there are few terms

INLINE __mmask16 first_of(int n) { return n >= 16 ? __mmask16(0xffff) : n <= 0 ? __mmask16(0) : __mmask16((1u << n) - 1); }

int length(int size, const Convolution& c) {
    const int room = size + c.pad + c.pad_end - c.kernel;
    return room < 0 ? 0 : room / c.stride + 1;
}

// to[i] = from[i * stride] for i < count
INLINE void take(const float* from, int stride, int count, float* to) {
    int i = 0;
    if (stride == 1) {
        for (; i < count; i += 16) _mm512_mask_storeu_ps(to + i, first_of(count - i), _mm512_maskz_loadu_ps(first_of(count - i), from + i));
        return;
    }
    if (stride == 2) {
        const __m512i even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        for (; i + 16 < count; i += 16) _mm512_storeu_ps(to + i, _mm512_permutex2var_ps(_mm512_loadu_ps(from + 2 * i), even, _mm512_loadu_ps(from + 2 * i + 16)));
        const int left = 2 * (count - i) - 1;  // numbers up to the last one wanted
        _mm512_mask_storeu_ps(to + i, first_of(count - i),
                              _mm512_permutex2var_ps(_mm512_maskz_loadu_ps(first_of(left), from + 2 * i), even, _mm512_maskz_loadu_ps(first_of(left - 16), from + 2 * i + 16)));
        return;
    }
    for (; i < count; ++i) to[i] = from[i * ptrdiff_t(stride)];
}

// For the terms term0 .. term0 + terms - 1 of the kernel over x [in][frames][bins]: what lies under them at `count` places from `place0` on,
// as [panel][term][64], zeros past the end.
AVX512 void gather(const Convolution& c, const Size& to, const float* x, int term0, int terms, size_t place0, int count, float* out) {
    const int squares = c.kernel * c.kernel;
    for (int t = 0; t < terms; ++t, out += PANEL) {
        const int square = (term0 + t) % squares, down = square / c.kernel, across = square % c.kernel;
        const float* plane = x + size_t((term0 + t) / squares) * c.frames * c.bins;
        // Bins whose column c.stride * bin + across - c.pad lies inside.
        const int over = c.pad - across, inside = c.bins - 1 + over;
        const int first = over > 0 ? (over + c.stride - 1) / c.stride : 0, end = inside < 0 ? 0 : std::min(to.bins, inside / c.stride + 1);
        int frame = int(place0 / to.bins), bin = int(place0 % to.bins);
        for (int i = 0; i < count;) {
            float* const line = out + size_t(i / PANEL) * terms * PANEL + i % PANEL;
            const int run = std::min({count - i, to.bins - bin, PANEL - i % PANEL});
            const int row = c.stride * frame + down - c.pad;
            const int lo = std::clamp(first - bin, 0, run), hi = std::clamp(end - bin, lo, run);
            if (lo > 0 || hi < run || row < 0 || row >= c.valid)
                for (int j = 0; j < run; j += 16) _mm512_mask_storeu_ps(line + j, first_of(run - j), _mm512_setzero_ps());
            if (row >= 0 && row < c.valid && lo < hi)
                take(plane + size_t(row) * c.bins + (c.stride * ptrdiff_t(bin + lo) - over), c.stride, hi - lo, line + lo);
            i += run, bin += run;
            if (bin == to.bins) bin = 0, ++frame;
        }
        if (count % PANEL) std::fill_n(out + size_t(count / PANEL) * terms * PANEL + count % PANEL, PANEL - count % PANEL, 0.f);
    }
}

// sum[r][0 .. 63] += w[r] . seen, for R output channels whose weights are `apart` numbers from each other.
template <int R>
AVX512 void product(const float* w, size_t apart, const float* seen, int terms, float* sum) {
    __m512 a[R][4];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) a[r][i] = _mm512_load_ps(sum + r * PANEL + 16 * i);
    for (int t = 0; t < terms; ++t) {
        __m512 x[4];
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) x[i] = _mm512_load_ps(seen + size_t(t) * PANEL + 16 * i);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m512 by = _mm512_set1_ps(w[r * apart + t]);
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) a[r][i] = _mm512_fmadd_ps(by, x[i], a[r][i]);
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) _mm512_store_ps(sum + r * PANEL + 16 * i, a[r][i]);
}
AVX512 void product(int rows, const float* w, size_t apart, const float* seen, int terms, float* sum) {
    switch (rows) {
        case 1: return product<1>(w, apart, seen, terms, sum);
        case 2: return product<2>(w, apart, seen, terms, sum);
        case 3: return product<3>(w, apart, seen, terms, sum);
        case 4: return product<4>(w, apart, seen, terms, sum);
        case 5: return product<5>(w, apart, seen, terms, sum);
        case 6: return product<6>(w, apart, seen, terms, sum);
    }
}

AVX512 void finish(const float* sum, bool relu, int count, float* y) {
    for (int i = 0; i < count; i += 16) {
        const __m512 v = _mm512_load_ps(sum + i);
        _mm512_mask_storeu_ps(y + i, first_of(count - i), relu ? _mm512_max_ps(v, _mm512_setzero_ps()) : v);
    }
}

// ---- Depthwise ----

// Which of the numbers that a vector of bins looks at lie inside of their row. Two masks, because strides of 2 need two vectors of input.
struct Inside {
    __mmask16 low, high;
};
AVX512 Inside inside(int column, int stride, int bins) {
    const auto columns = [&](int at) __attribute__((target("avx512f"), always_inline)) { return __mmask16(first_of(bins - at) & ~first_of(-at)); };
    if (stride <= 2) return {columns(column), columns(column + 16)};
    __mmask16 mask = 0;
    for (int i = 0; i < 16; ++i) mask |= __mmask16((column + i * stride >= 0 && column + i * stride < bins) << i);
    return {mask, 0};
}
// from[0], from[stride], .. , from[15 * stride]; zeros for those that lie outside, which are not read.
template <int STRIDE>
INLINE __m512 look(const float* from, int stride, Inside in) {
    if (STRIDE == 1) return _mm512_maskz_loadu_ps(in.low, from);
    if (STRIDE == 2) {
        const __m512i even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        return _mm512_permutex2var_ps(_mm512_maskz_loadu_ps(in.low, from), even, _mm512_maskz_loadu_ps(in.high, from + 16));
    }
    const __m512i step = _mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_epi32(stride));
    return _mm512_mask_i32gather_ps(_mm512_setzero_ps(), in.low, step, from, 4);
}

// One channel: x [frames][bins], w [kernel][kernel], y [frames'][bins'], of which the first to.valid frames are computed, and the `count` bins
// from `bin` on, V vectors. `masks` is scratch memory.
template <int V, int STRIDE>
AVX512 void strip(const Convolution& c, const Size& to, const float* x, const float* w, float bias, int bin, int count, float* y, Inside* masks) {
    const int stride = STRIDE ? STRIDE : c.stride, column = stride * bin - c.pad;
    for (int across = 0; across < c.kernel; ++across)
        for (int i = 0; i < V; ++i) masks[across * V + i] = inside(column + across + 16 * i * stride, stride, c.bins);
    const __mmask16 last = first_of(count - 16 * (V - 1));
    for (int frame = 0; frame < to.valid; ++frame) {
        __m512 sum[V];
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i) sum[i] = _mm512_set1_ps(bias);
        const int row0 = stride * frame - c.pad, end = std::min(c.kernel, c.valid - row0);
        for (int down = std::max(0, -row0); down < end; ++down) {
            const float* from = x + ptrdiff_t(row0 + down) * c.bins + column;
            for (int across = 0; across < c.kernel; ++across) {
                const __m512 by = _mm512_set1_ps(w[down * c.kernel + across]);
#pragma GCC unroll 4
                for (int i = 0; i < V; ++i) sum[i] = _mm512_fmadd_ps(by, look<STRIDE>(from + across + 16 * i * stride, stride, masks[across * V + i]), sum[i]);
            }
        }
#pragma GCC unroll 4
        for (int i = 0; i < V; ++i)
            _mm512_mask_storeu_ps(y + size_t(frame) * to.bins + bin + 16 * i, i == V - 1 ? last : __mmask16(0xffff),
                                  c.relu ? _mm512_max_ps(sum[i], _mm512_setzero_ps()) : sum[i]);
    }
}
template <int STRIDE>
AVX512 void channel(const Convolution& c, const Size& to, const float* x, const float* w, float bias, float* y, Inside* masks) {
    for (int bin = 0; bin < to.bins; bin += PANEL) {
        const int count = std::min(PANEL, to.bins - bin);
        if (count > 48) strip<4, STRIDE>(c, to, x, w, bias, bin, count, y, masks);
        else if (count > 32) strip<3, STRIDE>(c, to, x, w, bias, bin, count, y, masks);
        else if (count > 16) strip<2, STRIDE>(c, to, x, w, bias, bin, count, y, masks);
        else strip<1, STRIDE>(c, to, x, w, bias, bin, count, y, masks);
    }
}

// How many copies of 64 places are made together, and how many of the terms at a time.
struct Pieces {
    int terms, panels;
    explicit Pieces(const Convolution& c) {
        const size_t all = size_t(c.in) * c.kernel * c.kernel;
        terms = int(std::min(all, size_t(TERMS)));
        panels = all <= TERMS ? std::max(PANELS, TERMS / terms) : PANELS;
    }
};

}  // namespace

bool available() { return __builtin_cpu_supports("avx512f"); }

Size size(const Convolution& c) {
    const int frames = length(c.frames, c);
    return {frames, length(c.bins, c), std::min(frames, length(c.valid, c))};
}

size_t scratch_bytes(const Convolution& c) {
    if (c.depthwise) return size_t(c.kernel) * (PANEL / 16) * sizeof(Inside);
    const Pieces pieces(c);
    return (size_t(pieces.terms) * pieces.panels + size_t(c.out) * PANELS + TILE) * PANEL * sizeof(float);
}

AVX512 void convolve(const Convolution& c, const float* x, const float* weight, const float* bias, float* y, void* scratch, int first, int count) {
    const Size to = size(c);
    const size_t all = size_t(to.frames) * to.bins, places = size_t(to.valid) * to.bins;
    const int end = first + count;
    for (int o = first; o < end; ++o) std::memset(y + o * all + places, 0, (all - places) * sizeof(float));
    if (c.depthwise) {
        const auto each = c.stride == 1 ? channel<1> : c.stride == 2 ? channel<2> : channel<0>;
        for (int o = first; o < end; ++o) each(c, to, x + size_t(o) * c.frames * c.bins, weight + size_t(o) * c.kernel * c.kernel, bias[o], y + o * all, static_cast<Inside*>(scratch));
        return;
    }
    const Pieces pieces(c);
    const int terms = c.in * c.kernel * c.kernel;
    float* const seen = static_cast<float*>(scratch);
    float* const sum = seen + size_t(pieces.terms) * pieces.panels * PANEL;
    for (size_t p = 0; p < places; p += size_t(pieces.panels) * PANEL) {
        const int have = int(std::min(places - p, size_t(pieces.panels) * PANEL)), panels = (have + PANEL - 1) / PANEL;
        const auto places_of = [&](int panel) { return std::min(PANEL, have - panel * PANEL); };
        if (terms <= TERMS) {
            gather(c, to, x, 0, terms, p, have, seen);
            for (int o = first; o < end; o += TILE) {
                const int rows = std::min(TILE, end - o);
                for (int panel = 0; panel < panels; ++panel) {
                    for (int r = 0; r < rows; ++r) std::fill_n(sum + r * PANEL, PANEL, bias[o + r]);
                    product(rows, weight + size_t(o) * terms, size_t(terms), seen + size_t(panel) * terms * PANEL, terms, sum);
                    for (int r = 0; r < rows; ++r) finish(sum + r * PANEL, c.relu, places_of(panel), y + (o + r) * all + p + panel * PANEL);
                }
            }
            continue;
        }
        const auto sums = [&](int panel, int o) { return sum + (size_t(panel) * count + (o - first)) * PANEL; };
        for (int panel = 0; panel < panels; ++panel)
            for (int o = first; o < end; ++o) std::fill_n(sums(panel, o), PANEL, bias[o]);
        for (int t = 0; t < terms; t += TERMS) {
            const int now = std::min(TERMS, terms - t);
            gather(c, to, x, t, now, p, have, seen);
            for (int panel = 0; panel < panels; ++panel)
                for (int o = first; o < end; o += TILE)
                    product(std::min(TILE, end - o), weight + size_t(o) * terms + t, size_t(terms), seen + size_t(panel) * now * PANEL, now, sums(panel, o));
        }
        for (int o = first; o < end; ++o)
            for (int panel = 0; panel < panels; ++panel) finish(sums(panel, o), c.relu, places_of(panel), y + o * all + p + panel * PANEL);
    }
}

}  // namespace conv_subsampling
