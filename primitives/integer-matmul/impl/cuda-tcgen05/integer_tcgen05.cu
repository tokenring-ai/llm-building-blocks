// See integer_tcgen05.h; the tiles are in strip_tiles.cuh.
#include "integer_tcgen05.h"
#include "strip_tiles.cuh"

#include <cuda_bf16.h>

namespace integer_matmul {
namespace {
using namespace strip_tiles;

struct Matrix {
    const uint8_t *codes, *scales, *offsets;
    int groups, group;
    int shift;  // group = 1 << shift, or 31 for a single group; -1 if it is no power of two
    int zero_bits, add;
    Offset offset;
    bool is_signed;
};

// `BIAS`: a number to add to each group's weights, and no zero points.
template <int B, Number TYPE, bool BIAS>
struct Grouped {
    static constexpr int BITS = B, BYTES = TYPE == F32 ? 16 : 8;  // of 4 scales
    using Matrix = integer_matmul::Matrix;
    // Scales, and biases or zero points, of 4 rows. Of 16 bits: two a word.
    struct Numbers {
        uint4 scale, bias;
        uint32_t zeros;
    };

    // Where those of a strip's 4 rows lie.
    struct Place {
        const uint8_t *scales, *offsets;
        int zeros;
        __device__ __forceinline__ Place(const Matrix& w, int strip, int quad) : zeros(quad) {
            const size_t group = size_t(strip) * w.groups;
            scales = w.scales + group * (4 * BYTES) + BYTES * quad;
            offsets = w.offsets + group * (BIAS ? 4 * BYTES : 2 * BITS) + (BIAS ? BYTES * quad : 0);
        }
        __device__ __forceinline__ static uint4 four(const uint8_t* p) {
            if constexpr (TYPE == F32) return load<uint4>(p);
            const uint2 v = load<uint2>(p);
            return make_uint4(v.x, v.y, 0, 0);
        }
        __device__ __forceinline__ static size_t group_of(const Matrix& w, int c) { return w.shift >= 0 ? uint32_t(c) >> w.shift : uint32_t(c) / uint32_t(w.group); }
        // The numbers for column c.
        __device__ __forceinline__ void read(const Matrix& w, int c, Numbers& v) const {
            const size_t group = group_of(w, c);
            v.scale = four(scales + group * (4 * BYTES));
            if constexpr (BIAS) {
                v.bias = four(offsets + group * (4 * BYTES));
            } else if (w.offset == ZEROS) {
                v.zeros = packed_rows<BITS>(offsets + group * (2 * BITS), zeros);
            }
        }
    };

    // Row i of 4 as float32.
    __device__ __forceinline__ static float number(const uint4& v, int i) {
        if constexpr (TYPE == F32) return __uint_as_float(word(v, i));
        const uint32_t half = (i < 2 ? v.x : v.y) >> 16 * (i & 1) & 0xffffu;
        return TYPE == BF16 ? __uint_as_float(half << 16) : __half2float(__ushort_as_half(static_cast<unsigned short>(half)));
    }
    // Two bfloat16 numbers to float16. `fits` loses one of its two bits where that may round: float16 has zero, and all that
    // is from 2^-17 to 65280 in magnitude.
    __device__ __forceinline__ static uint32_t to_f16(uint32_t v, uint32_t& fits) {
        const uint32_t size = v & 0x7fff7fffu;
        fits &= (((size | 0x80008000u) - 0x37003700u) | (0x80008000u - size)) & (0xc77fc77fu - size);
        return bits(__floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)));
    }

    // The weights of row i of 4 go to put(i, 8 float16 numbers); get(i, a, b) brings its codes, 4 bytes for columns 0 to 3 and 4 to 7.
    template <class Get, class Put>
    __device__ __forceinline__ static void decode(const Matrix& w, const Numbers& v, Get get, Put put) {
        const auto zero = [&](int i) { return BIAS ? 0u : w.is_signed ? 128u : uint32_t(w.add) + (w.offset == ZEROS ? v.zeros >> BITS * i & ((1u << BITS) - 1) : 0u); };
        const auto codes = [&](int i, uint32_t& a, uint32_t& b) {
            get(i, a, b);
            if (BITS == 8 && !BIAS && w.is_signed) a ^= 0x80808080u, b ^= 0x80808080u;
        };
        // In float16 where that rounds once: the scale and the bias are float16 numbers, and so is a code less its zero point.
        uint32_t fits = TYPE == F32 ? 0u : 0x80008000u;
        uint2 s = make_uint2(v.scale.x, v.scale.y), o = make_uint2(0, 0);
        if constexpr (BIAS) o = make_uint2(v.bias.x, v.bias.y);
        if constexpr (TYPE == BF16) {
            s.x = to_f16(s.x, fits), s.y = to_f16(s.y, fits);
            if constexpr (BIAS) o.x = to_f16(o.x, fits), o.y = to_f16(o.y, fits);
        }
        if (TYPE == F16 || (TYPE == BF16 && (fits & 0x80008000u) == 0x80008000u)) {
            UNROLL for (int i = 0; i < 4; ++i) {
                const __half2 base = from_1024(zero(i)), by = twice(s.x, s.y, i), and_add = twice(o.x, o.y, i);
                uint32_t a, b;
                uint4 out;
                codes(i, a, b);
                widen<BIAS>(a, base, by, and_add, out.x, out.y);
                widen<BIAS>(b, base, by, and_add, out.z, out.w);
                put(i, out);
            }
        } else if constexpr (TYPE != F16) {
            UNROLL for (int i = 0; i < 4; ++i) {
                const float scale = number(v.scale, i), bias = BIAS ? number(v.bias, i) : 0.f;
                const __half2 base = from_1024(zero(i));
                const auto pair = [&](uint32_t bytes) {
                    const __half2 code = __hsub2(as_half2(bytes), base);
                    const float a = __low2float(code), b = __high2float(code);
                    return bits(BIAS ? __floats2half2_rn(fmaf(scale, a, bias), fmaf(scale, b, bias)) : __floats2half2_rn(a * scale, b * scale));
                };
                uint32_t a, b;
                codes(i, a, b);
                put(i, make_uint4(pair(__byte_perm(a, 0x64646464u, 0x4140)), pair(__byte_perm(a, 0x64646464u, 0x4342)),
                                  pair(__byte_perm(b, 0x64646464u, 0x4140)), pair(__byte_perm(b, 0x64646464u, 0x4342))));
            }
        }
    }
};

thread_local std::string message;

template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        message = e.what();
        return 1;
    }
}
void check_sizes(const Layout& l, int m) {
    if (!supported(l)) throw std::runtime_error("no such layout");
    if (m < 1) throw std::runtime_error("nothing to multiply");
}

template <class F>
void with_bits(int bits, F run) {
    switch (bits) {
        case 2: return run(std::integral_constant<int, 2>{});
        case 3: return run(std::integral_constant<int, 3>{});
        case 4: return run(std::integral_constant<int, 4>{});
        case 5: return run(std::integral_constant<int, 5>{});
        case 6: return run(std::integral_constant<int, 6>{});
        default: return run(std::integral_constant<int, 8>{});
    }
}

}  // namespace

const char* integer_tcgen05_error() { return message.c_str(); }
bool integer_tcgen05_available() { return available<Grouped<4, F16, false>>(); }

size_t integer_tcgen05_scratch_bytes(const Layout& l, int m) {
    size_t bytes = 0;
    guarded([&] {
        check_sizes(l, m);
        bytes = scratch_bytes(l.n, l.k, m);
    });
    return bytes;
}

int integer_tcgen05_mul_f16(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        check_sizes(l, m);
        if (ldy < size_t(l.n)) throw std::runtime_error("ldy is less than n");
        if ((reinterpret_cast<uintptr_t>(packed) & 63) || ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15))
            throw std::runtime_error("packed must be aligned to 64 bytes, x and scratch to 16");
        const Strips s(l);
        Matrix w = {packed + s.codes, packed + s.scales, packed + s.offsets, s.groups, l.group, -1, s.zero_bits, s.add, s.offset, s.is_signed};
        for (int i = 5; i < 31; ++i)
            if (l.group == 1 << i) w.shift = i;
        if (s.groups == 1) w.shift = 31;
        with_bits(l.bits, [&](auto b) {
            constexpr int B = decltype(b)::value;
            const auto run = [&](auto format) {
                launch_product<decltype(format)>(w, l.n, l.k, l.order ? reinterpret_cast<const int*>(packed) : nullptr, x, m, y, ldy, scratch, stream);
            };
            const auto with_type = [&](auto type) {
                constexpr Number TYPE = decltype(type)::value;
                if (s.offset == BIASES) run(Grouped<B, TYPE, true>{});
                else run(Grouped<B, TYPE, false>{});
            };
            if (l.scale_type == F16) with_type(std::integral_constant<Number, F16>{});
            else if (l.scale_type == BF16) with_type(std::integral_constant<Number, BF16>{});
            else with_type(std::integral_constant<Number, F32>{});
        });
    });
}

}  // namespace integer_matmul
