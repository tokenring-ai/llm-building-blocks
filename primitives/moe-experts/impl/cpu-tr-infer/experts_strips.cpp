// `experts` for grouped integers: one expert at a time, as in experts.cpp, but the matrices are strips (strips.h). One token goes
// two strips at a time straight from the codes; for more, 16 rows by 128 columns are decoded to float32 once and multiplied
// with all of an expert's tokens, 24 at a time.
#include "picks.h"
#include "strips.h"

namespace moe_strips {
namespace {

using moe_tr_infer::least;

constexpr int BLOCK = 32;         // columns decoded at a time
constexpr int FLOAT_TOKENS = 24;  // at once
constexpr int PANEL = 128;        // columns of float32 weights at once

// Where the strips of one expert's matrix lie.
struct Matrix {
    const uint8_t *scales, *offsets, *codes;
    size_t scale_bytes, offset_bytes, step_bytes;
    int k, group, groups, strips, zero_bits, add;
    Matrix(const Layout& l, const Strips& s, const uint8_t* packed)
        : scales(packed + s.scales), offsets(packed + s.offsets), codes(packed + s.codes), scale_bytes(s.scale_bytes),
          offset_bytes(s.offset_bytes), step_bytes(s.step_bytes), k(l.columns), group(s.group), groups(s.groups), strips(l.rows / ROWS),
          zero_bits(s.zero_bits), add(s.add) {}
    const uint8_t* scale(int strip, int g) const { return scales + (size_t(strip) * groups + g) * scale_bytes; }
    const uint8_t* offset(int strip, int g) const { return offsets + (size_t(strip) * groups + g) * offset_bytes; }
    const uint8_t* step(int strip, int column) const { return codes + (size_t(strip) * (k / STEP) + column / STEP) * step_bytes; }
};

// ---- Scales, offsets and codes of 16 rows

AVX512 INLINE __m512 numbers(Number type, const uint8_t* p) {
    if (type == F32) return _mm512_loadu_ps(p);
    const __m256i half = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return type == F16 ? _mm512_cvtph_ps(half) : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16));
}

// 16 zero points of `bits` bits, lowest first.
AVX512 INLINE __m512 zero_points(const uint8_t* p, int bits) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    if (bits == 8) return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(raw));
    if (bits == 4) {
        const __m128i low = _mm_set1_epi8(15);
        return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(raw, low), _mm_and_si128(_mm_srli_epi16(raw, 4), low))));
    }
    const __m512i bit = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(bits));
    const __m512i word = _mm512_permutexvar_epi32(_mm512_srli_epi32(bit, 5), _mm512_castsi128_si512(raw));
    const __m512i next = _mm512_permutexvar_epi32(_mm512_add_epi32(_mm512_srli_epi32(bit, 5), _mm512_set1_epi32(1)), _mm512_castsi128_si512(raw));
    const __m512i shift = _mm512_and_si512(bit, _mm512_set1_epi32(31));
    const __m512i v = _mm512_or_si512(_mm512_srlv_epi32(word, shift), _mm512_sllv_epi32(next, _mm512_sub_epi32(_mm512_set1_epi32(32), shift)));
    return _mm512_cvtepi32_ps(_mm512_and_si512(v, _mm512_set1_epi32((1 << bits) - 1)));
}

// The codes of 16 columns, a register for each four: row r, columns 0 .. 3 in bytes 4 r + 0 .. 3.
struct Codes {
    __m512i q[4];
};
template <int BITS>
AVX512 INLINE Codes unpack(const uint8_t* p) {
    const __m512i a = _mm512_loadu_si512(p);
    if constexpr (BITS == 8) {
        return {{a, _mm512_loadu_si512(p + 64), _mm512_loadu_si512(p + 128), _mm512_loadu_si512(p + 192)}};
    } else if constexpr (BITS >= 4) {
        const __m512i low = _mm512_set1_epi8(15), b = _mm512_loadu_si512(p + 64);
        Codes c{{_mm512_and_si512(a, low), _mm512_and_si512(_mm512_srli_epi16(a, 4), low), _mm512_and_si512(b, low),
                 _mm512_and_si512(_mm512_srli_epi16(b, 4), low)}};
        if constexpr (BITS == 5) {
            const __m512i high = _mm512_set1_epi8(16);
            const auto* mask = reinterpret_cast<const __mmask64*>(p + 128);
            UNROLL for (int i = 0; i < 4; ++i) c.q[i] = _mm512_mask_add_epi8(c.q[i], mask[i], c.q[i], high);
        }
        if constexpr (BITS == 6) {
            const __m512i high = _mm512_set1_epi8(48), h = _mm512_loadu_si512(p + 128);
            c.q[0] = _mm512_or_si512(c.q[0], _mm512_and_si512(_mm512_slli_epi16(h, 4), high));
            c.q[1] = _mm512_or_si512(c.q[1], _mm512_and_si512(_mm512_slli_epi16(h, 2), high));
            c.q[2] = _mm512_or_si512(c.q[2], _mm512_and_si512(h, high));
            c.q[3] = _mm512_or_si512(c.q[3], _mm512_and_si512(_mm512_srli_epi16(h, 2), high));
        }
        return c;
    } else {
        const __m512i low = _mm512_set1_epi8(3);
        Codes c{{_mm512_and_si512(a, low), _mm512_and_si512(_mm512_srli_epi16(a, 2), low), _mm512_and_si512(_mm512_srli_epi16(a, 4), low),
                 _mm512_and_si512(_mm512_srli_epi16(a, 6), low)}};
        if constexpr (BITS == 3) {
            const __m512i high = _mm512_set1_epi8(4);
            const auto* mask = reinterpret_cast<const __mmask64*>(p + 64);
            UNROLL for (int i = 0; i < 4; ++i) c.q[i] = _mm512_mask_add_epi8(c.q[i], mask[i], c.q[i], high);
        }
        return c;
    }
}

// Column i of the four in a register of codes, as float32.
template <int BITS, bool SIGNED>
AVX512 INLINE __m512 column(__m512i q, int i) {
    if constexpr (SIGNED) return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(q, 24 - 8 * i), 24));
    else return _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(q, 8 * i), _mm512_set1_epi32(255)));
}

// Calls f(column of the step, codes less the zero point as float32) for 16 columns.
template <int BITS, bool SIGNED, Offset KIND, class F>
AVX512 INLINE void each_column(const uint8_t* p, __m512 zero, __m512 table, F f) {
    if constexpr (BITS == 4) {  // vpermps looks at the lowest four bits only; the table holds a constant zero point
        UNROLL for (int h = 0; h < 2; ++h) {
            const __m512i a = _mm512_loadu_si512(p + 64 * h);
            UNROLL for (int i = 0; i < 8; ++i) {
                __m512 v = _mm512_permutexvar_ps(_mm512_srli_epi32(a, 4 * i), table);
                if constexpr (KIND == ZEROS) v = _mm512_sub_ps(v, zero);
                f(8 * h + 4 * (i & 1) + i / 2, v);
            }
        }
    } else {
        const Codes c = unpack<BITS>(p);
        UNROLL for (int q = 0; q < 4; ++q) {
            UNROLL for (int i = 0; i < 4; ++i) {
                __m512 v = column<BITS, SIGNED>(c.q[q], i);
                if constexpr (KIND == ZEROS || KIND == CONSTANT) v = _mm512_sub_ps(v, zero);
                f(4 * q + i, v);
            }
        }
    }
}

AVX512 INLINE __m512 code_table(Offset kind, int add) {
    const __m512i i = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    return _mm512_cvtepi32_ps(_mm512_sub_epi32(i, _mm512_set1_epi32(kind == CONSTANT ? add : 0)));
}
AVX512 INLINE __m512 group_zero(const Matrix& w, Offset kind, int strip, int g) {
    const __m512 add = _mm512_set1_ps(float(w.add));
    return kind == ZEROS ? _mm512_add_ps(zero_points(w.offset(strip, g), w.zero_bits), add) : add;
}

template <int BITS, bool SIGNED, Number TYPE, Offset KIND, int N>
AVX512 INLINE void float_token_strips(const Matrix& w, int strip, __m512 table, const float* x, float* y) {
    const uint8_t* p[N];
    __m512 total[N];
    UNROLL for (int s = 0; s < N; ++s) p[s] = w.step(strip + s, 0), total[s] = _mm512_setzero_ps();
    for (int g = 0; g < w.groups; ++g) {
        __m512 scale[N], offset[N], group[N];
        UNROLL for (int s = 0; s < N; ++s) {
            scale[s] = numbers(TYPE, w.scale(strip + s, g));
            offset[s] = KIND == BIASES ? numbers(TYPE, w.offset(strip + s, g)) : group_zero(w, KIND, strip + s, g);
            group[s] = _mm512_setzero_ps();
        }
        for (int c = 0; c < w.group; c += PANEL) {  // one long float32 sum would lose digits
            __m512 part[N][4];
            UNROLL for (int s = 0; s < N; ++s)
                UNROLL for (int i = 0; i < 4; ++i) part[s][i] = _mm512_setzero_ps();
            for (const float* end = x + least(PANEL, w.group - c); x < end; x += STEP) {
                UNROLL for (int s = 0; s < N; ++s) {
                    UNROLL for (int line = 0; line < 32 * BITS; line += 64) _mm_prefetch(p[s] + 768 + line, _MM_HINT_T0);
                    each_column<BITS, SIGNED, KIND>(p[s], offset[s], table, [&](int j, __m512 v) AVX512 INLINE_LAMBDA {
                        if constexpr (KIND == BIASES) v = _mm512_fmadd_ps(v, scale[s], offset[s]);
                        part[s][j % 4] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[j]), part[s][j % 4]);
                    });
                    p[s] += 32 * BITS;
                }
            }
            UNROLL for (int s = 0; s < N; ++s)
                group[s] = _mm512_add_ps(group[s], _mm512_add_ps(_mm512_add_ps(part[s][0], part[s][1]), _mm512_add_ps(part[s][2], part[s][3])));
        }
        UNROLL for (int s = 0; s < N; ++s) total[s] = KIND == BIASES ? _mm512_add_ps(total[s], group[s]) : _mm512_fmadd_ps(scale[s], group[s], total[s]);
    }
    UNROLL for (int s = 0; s < N; ++s) _mm512_store_ps(y + s * ROWS, total[s]);
}

// y += columns of weights [columns][16] times T tokens.
template <int T>
AVX512 void panel_product(const float* w, int columns, const float* x, size_t k, __m512* total) {
    constexpr int A = T <= 2 ? 4 : T <= 4 ? 2 : 1;  // sums a token, so that enough products are in flight
    __m512 v[T][A];
    UNROLL for (int t = 0; t < T; ++t)
        UNROLL for (int a = 0; a < A; ++a) v[t][a] = _mm512_setzero_ps();
    for (int j = 0; j < columns; j += A)
        UNROLL for (int a = 0; a < A; ++a) {
            const __m512 c = _mm512_load_ps(w + ROWS * (j + a));
            UNROLL for (int t = 0; t < T; ++t) v[t][a] = _mm512_fmadd_ps(c, _mm512_set1_ps(x[t * k + j + a]), v[t][a]);
        }
    UNROLL for (int t = 0; t < T; ++t) {
        UNROLL for (int a = A / 2; a; a /= 2)
            UNROLL for (int i = 0; i < a; ++i) v[t][i] = _mm512_add_ps(v[t][i], v[t][i + a]);
        total[t] = _mm512_add_ps(total[t], v[t][0]);
    }
}
using PanelProduct = void (*)(const float*, int, const float*, size_t, __m512*);
constexpr PanelProduct PANEL_PRODUCT[FLOAT_TOKENS + 1] = {
    nullptr, panel_product<1>, panel_product<2>, panel_product<3>, panel_product<4>, panel_product<5>, panel_product<6>, panel_product<7>, panel_product<8>,
    panel_product<9>, panel_product<10>, panel_product<11>, panel_product<12>, panel_product<13>, panel_product<14>, panel_product<15>, panel_product<16>,
    panel_product<17>, panel_product<18>, panel_product<19>, panel_product<20>, panel_product<21>, panel_product<22>, panel_product<23>, panel_product<24>};

// With several tokens, x lies as `in_panels` leaves it.
struct Floats {
    template <int BITS, bool SIGNED, Number TYPE, Offset KIND>
    AVX512 static void run(const Matrix& w, const float* x, int m, float* y, size_t ldy, __m512* total) {
        const __m512 table = code_table(KIND, w.add);
        int strip = 0;
        if (m == 1) {
            for (; strip + 2 <= w.strips; strip += 2) float_token_strips<BITS, SIGNED, TYPE, KIND, 2>(w, strip, table, x, y + strip * ROWS);
            if (strip < w.strips) float_token_strips<BITS, SIGNED, TYPE, KIND, 1>(w, strip, table, x, y + strip * ROWS);
            return;
        }
        for (; strip < w.strips; ++strip) {
            for (int t = 0; t < m; ++t) total[t] = _mm512_setzero_ps();
            for (int first = 0; first < w.k; first += PANEL) {
                const int columns = least(PANEL, w.k - first);
                alignas(64) float panel[PANEL][ROWS];
                for (int c = 0; c < columns; c += BLOCK) {
                    const int g = (first + c) / w.group;
                    const __m512 scale = numbers(TYPE, w.scale(strip, g));
                    const __m512 offset = KIND == BIASES ? numbers(TYPE, w.offset(strip, g)) : group_zero(w, KIND, strip, g);
                    UNROLL for (int e = 0; e < BLOCK; e += STEP)
                        each_column<BITS, SIGNED, KIND>(w.step(strip, first + c + e), offset, table, [&](int j, __m512 v) AVX512 INLINE_LAMBDA {
                            _mm512_store_ps(panel[c + e + j], KIND == BIASES ? _mm512_fmadd_ps(v, scale, offset) : _mm512_mul_ps(v, scale));
                        });
                }
                for (int t = 0; t < m; t += FLOAT_TOKENS)
                    PANEL_PRODUCT[least(FLOAT_TOKENS, m - t)](panel[0], columns, x + size_t(first) * m + size_t(t) * columns, columns, total + t);
            }
            for (int t = 0; t < m; ++t) _mm512_store_ps(y + t * ldy + strip * ROWS, total[t]);
        }
    }
};

// ---- Which kernel

template <class F, int BITS, bool SIGNED, Number TYPE, class... Args>
void with_offset(Offset kind, const Args&... args) {
    if constexpr (SIGNED) return F::template run<BITS, SIGNED, TYPE, NONE>(args...);
    else if (kind == CONSTANT) F::template run<BITS, SIGNED, TYPE, CONSTANT>(args...);
    else if (kind == ZEROS) F::template run<BITS, SIGNED, TYPE, ZEROS>(args...);
    else F::template run<BITS, SIGNED, TYPE, BIASES>(args...);
}
template <class F>
struct ByNumbers {
    template <int BITS, bool SIGNED, class... Args>
    static void run(Number type, Offset kind, const Args&... args) {
        if (type == F16) with_offset<F, BITS, SIGNED, F16>(kind, args...);
        else if (type == BF16) with_offset<F, BITS, SIGNED, BF16>(kind, args...);
        else with_offset<F, BITS, SIGNED, F32>(kind, args...);
    }
};
template <class F, class... Args>
void with_bits(const Layout& l, const Strips& s, const Args&... args) {
    if (s.is_signed) return F::template run<8, true>(args...);
    switch (l.bits) {
        case 2: return F::template run<2, false>(args...);
        case 3: return F::template run<3, false>(args...);
        case 4: return F::template run<4, false>(args...);
        case 5: return F::template run<5, false>(args...);
        case 6: return F::template run<6, false>(args...);
        default: return F::template run<8, false>(args...);
    }
}

// The tokens' first PANEL columns one after the other, then their next ones: rows of 4096 columns would share cache sets.
void in_panels(const float* x, int m, int k, float* out) {
    for (int first = 0; first < k; first += PANEL) {
        const int columns = least(PANEL, k - first);
        for (int t = 0; t < m; ++t, out += columns) std::memcpy(out, x + size_t(t) * k + first, size_t(columns) * 4);
    }
}

// y [m][rows] = x times an expert's matrix. With several tokens, x lies as `in_panels` leaves it.
void mul(const Layout& l, const Strips& s, const uint8_t* packed, const float* x, int m, float* y, __m512* total) {
    with_bits<ByNumbers<Floats>>(l, s, l.scale_type, s.offset, Matrix(l, s, packed), x, m, y, size_t(l.rows), total);
}

struct More {  // of the scratch memory
    __m512* total;
    float* panels;
};
More carve_more(void* p, size_t used, size_t group) {
    auto* at = static_cast<char*>(p) + used;
    return {reinterpret_cast<__m512*>(at), reinterpret_cast<float*>(at + group * sizeof(__m512))};
}

AVX512 void gate_values(float* g, const float* u, size_t count, float limit) {
    if (limit > 0) {
        for (size_t i = 0; i < count; i += 16) _mm512_store_ps(g + i, moe_tr_infer::clamped_relu2(_mm512_load_ps(u + i), limit));
        return;
    }
    for (size_t i = 0; i < count; i += 16) _mm512_store_ps(g + i, moe_tr_infer::gated(_mm512_load_ps(g + i), _mm512_load_ps(u + i)));
}

size_t group_of(int m, int k) { return size_t(m) * k < moe_tr_infer::GROUP ? size_t(m) * k : moe_tr_infer::GROUP; }

}  // namespace

size_t scratch_bytes(int m, int n, int k, int h, int ffn) {
    return moe_tr_infer::scratch_bytes(m, n, k, h, ffn) + group_of(m, k) * (sizeof(__m512) + size_t(h > ffn ? h : ffn) * 4);
}

void experts(const Weights& w, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int32_t* idx,
             const float* weight, int k, const float* x, int m, float limit, float* y, void* scratch) {
    const Layout wide(w, ffn, h), narrow(w, h, ffn);
    const Strips by_h(wide), by_ffn(narrow);
    const moe_tr_infer::Scratch s = moe_tr_infer::carve(scratch, m, n, k, h, ffn);
    const More more = carve_more(scratch, s.bytes, group_of(m, k));
    std::memset(y, 0, size_t(m) * h * 4);
    moe_tr_infer::by_expert<moe_tr_infer::GROUP>(s, idx, m, n, k, [&](int e, const int32_t* pick, int c) {
        for (int i = 0; i < c; ++i) std::memcpy(s.x + size_t(i) * h, x + size_t(pick[i] / k) * h, size_t(h) * 4);
        const auto laid_out = [&](const float* from, int columns) -> const float* {
            if (c == 1) return from;
            in_panels(from, c, columns, more.panels);
            return more.panels;
        };
        const float* in = laid_out(s.x, h);
        if (limit == 0) mul(wide, by_h, gate + by_h.bytes * e, in, c, s.g, more.total);
        mul(wide, by_h, up + by_h.bytes * e, in, c, s.u, more.total);
        gate_values(s.g, s.u, size_t(c) * ffn, limit);
        mul(narrow, by_ffn, down + by_ffn.bytes * e, laid_out(s.g, ffn), c, s.d, more.total);
        for (int i = 0; i < c; ++i) moe_tr_infer::add(y + size_t(pick[i] / k) * h, weight[pick[i]], s.d + size_t(i) * h, h);
    });
}

}  // namespace moe_strips
