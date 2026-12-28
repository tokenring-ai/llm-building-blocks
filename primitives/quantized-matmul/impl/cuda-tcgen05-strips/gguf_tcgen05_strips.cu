// See gguf_tcgen05_strips.h; the tiles are in strip_tiles.cuh.
#include "gguf_tcgen05_strips.h"
#include "strip_tiles.cuh"

namespace {
using namespace gguf_strips;
using namespace strip_tiles;

struct Matrix {
    const uint8_t *codes, *scales, *large, *offsets, *large_offsets;
    int k;
};

// The 16 values of IQ4, plus 128, a byte each: -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113.
constexpr uint32_t IQ4_VALUES[4] = {0x3f2d1801u, 0x766a5d4fu, 0xa6998d81u, 0xf1d9c5b5u};

// 8 codes of 4 bits to 8 of these values, looked up in registers: first in a word of the table for the code's low 2
// bits by its upper ones, all as byte permutations. `low`: the 4 codes in the low halves of q's bytes; `high`: the others.
__device__ __forceinline__ void look_up(uint32_t q, uint32_t& low, uint32_t& high) {
    const uint32_t upper = 0x32103210u | (q & 0x88888888u) >> 1;
    const uint32_t a = __byte_perm(__byte_perm(IQ4_VALUES[0], IQ4_VALUES[1], q), __byte_perm(IQ4_VALUES[2], IQ4_VALUES[3], q), upper);
    const uint32_t b = __byte_perm(__byte_perm(IQ4_VALUES[0], IQ4_VALUES[1], q >> 16), __byte_perm(IQ4_VALUES[2], IQ4_VALUES[3], q >> 16), upper >> 16);
    low = __byte_perm(a, b, 0x6420), high = __byte_perm(a, b, 0x7531);
}

template <int TYPE>
struct Gguf {
    static constexpr gguf_strips::Format F = format_of(TYPE);
    static constexpr int BITS = F.bits;
    static constexpr bool OFFSET = F.offset_bits > 0;
    using Matrix = ::Matrix;
    // Of 4 rows: their float16 scales and offsets, two a word; with scales of two parts, those are of 256 columns, and the
    // small ones of the group are packed in a word.
    struct Numbers {
        uint2 d, o;
        uint32_t scale, offset;
    };

    // Where those of a strip's 4 rows lie.
    struct Place {
        const uint8_t *scales, *offsets, *large, *large_offsets;
        int quad;
        __device__ __forceinline__ Place(const Matrix& w, int strip, int quad) : quad(quad) {
            const size_t groups = size_t(strip) * (w.k / F.group), blocks = size_t(strip) * (w.k / 256);
            scales = w.scales + groups * (2 * F.scale_bits) + (F.two_parts ? 0 : 8 * quad);
            offsets = w.offsets + groups * (2 * F.offset_bits) + (F.two_parts ? 0 : 8 * quad);
            large = w.large + blocks * 32 + 8 * quad, large_offsets = w.large_offsets + blocks * 32 + 8 * quad;
        }
        // The numbers for column c.
        __device__ __forceinline__ void read(const Matrix&, int c, Numbers& v) const {
            const size_t group = uint32_t(c) / F.group, block = uint32_t(c) / 256 * 32;
            if constexpr (F.two_parts) {
                v.d = load<uint2>(large + block);
                v.scale = packed_rows<F.scale_bits>(scales + group * (2 * F.scale_bits), quad);
                if constexpr (OFFSET) {
                    v.o = load<uint2>(large_offsets + block);
                    v.offset = packed_rows<F.offset_bits>(offsets + group * (2 * F.offset_bits), quad);
                }
            } else {
                v.d = load<uint2>(scales + group * 32);
                if constexpr (OFFSET) v.o = load<uint2>(offsets + group * 32);
            }
        }
    };

    // Two small scales or offsets, for rows `first` and the next, less `centre`, as float16.
    template <int N>
    __device__ __forceinline__ static __half2 small(uint32_t v, int first, uint32_t centre) {
        const uint32_t mask = (1u << N) - 1;
        return __hsub2(as_half2(0x64006400u | (v >> N * first & mask) | (v >> N * (first + 1) & mask) << 16), from_1024(centre));
    }

    // The weights of row i of 4 go to put(i, 8 float16 numbers); get(i, a, b) brings its codes, 4 bytes for columns 0 to 3 and 4 to 7.
    template <class Get, class Put>
    __device__ __forceinline__ static void decode(const Matrix&, const Numbers& v, Get get, Put put) {
        uint2 s = v.d, o = OFFSET ? v.o : make_uint2(0, 0);
        if constexpr (F.two_parts) {  // rounded once: the small ones are integers, which float16 holds
            constexpr uint32_t CENTRE = TYPE == Q6_K ? 128 : TYPE == Q3_K || TYPE == IQ4_XS ? 32 : 0;
            const uint32_t scale = TYPE == Q6_K ? v.scale ^ 0x80808080u : v.scale;
            s.x = bits(__hmul2(as_half2(s.x), small<F.scale_bits>(scale, 0, CENTRE))), s.y = bits(__hmul2(as_half2(s.y), small<F.scale_bits>(scale, 2, CENTRE)));
            if constexpr (OFFSET) {
                o.x = bits(__hmul2(as_half2(o.x), __hneg2(small<F.offset_bits>(v.offset, 0, 0)))), o.y = bits(__hmul2(as_half2(o.y), __hneg2(small<F.offset_bits>(v.offset, 2, 0))));
            }
        }
        constexpr uint32_t ZERO = TYPE == Q8_0 || TYPE == IQ4_NL || TYPE == IQ4_XS ? 128 : TYPE == Q6_K ? 32 : TYPE == Q5_0 ? 16 : TYPE == Q4_0 ? 8 : TYPE == Q3_K ? 4 : 0;
        const __half2 base = from_1024(ZERO);
        UNROLL for (int i = 0; i < 4; ++i) {
            uint32_t a, b;
            uint4 out;
            get(i, a, b);
            if constexpr (TYPE == Q8_0) a ^= 0x80808080u, b ^= 0x80808080u;
            if constexpr (TYPE == IQ4_NL || TYPE == IQ4_XS) look_up(a | b << 4, a, b);
            const __half2 by = twice(s.x, s.y, i), and_add = twice(o.x, o.y, i);
            widen<OFFSET>(a, base, by, and_add, out.x, out.y);
            widen<OFFSET>(b, base, by, and_add, out.z, out.w);
            put(i, out);
        }
    }
};

thread_local std::string g_err;

template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
void check_sizes(int type, int n, int k, int m) {
    if (!format_of(type).bits) throw std::runtime_error("a type that is not supported");
    if (n < 1 || k < 1 || m < 1) throw std::runtime_error("nothing to multiply");
    if (!supported(type, n, k)) throw std::runtime_error("k is not a whole number of blocks");
}

template <class F>
void with_type(int type, F run) {
    switch (type) {
        case Q4_0: return run(Gguf<Q4_0>{});
        case Q4_1: return run(Gguf<Q4_1>{});
        case Q5_0: return run(Gguf<Q5_0>{});
        case Q5_1: return run(Gguf<Q5_1>{});
        case Q8_0: return run(Gguf<Q8_0>{});
        case Q2_K: return run(Gguf<Q2_K>{});
        case Q3_K: return run(Gguf<Q3_K>{});
        case Q4_K: return run(Gguf<Q4_K>{});
        case Q5_K: return run(Gguf<Q5_K>{});
        case Q6_K: return run(Gguf<Q6_K>{});
        case IQ4_NL: return run(Gguf<IQ4_NL>{});
        case IQ4_XS: return run(Gguf<IQ4_XS>{});
    }
}

}  // namespace

extern "C" {
const char* gguf_tcgen05_strips_error() { return g_err.c_str(); }
bool gguf_tcgen05_strips_available() { return available<Gguf<Q8_0>>(); }

size_t gguf_tcgen05_strips_scratch_bytes(int type, int n, int k, int m) {
    size_t bytes = 0;
    guarded([&] {
        check_sizes(type, n, k, m);
        bytes = scratch_bytes(n, k, m);
    });
    return bytes;
}

int gguf_tcgen05_strips_mul_f16(int type, const uint8_t* packed, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        check_sizes(type, n, k, m);
        if (ldy < size_t(n)) throw std::runtime_error("ldy is less than n");
        if ((reinterpret_cast<uintptr_t>(packed) & 63) || ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15))
            throw std::runtime_error("packed must be aligned to 64 bytes, x and scratch to 16");
        const Strips s(format_of(type), n, k);
        const Matrix w = {packed + s.codes, packed + s.scales, packed + s.large, packed + s.offsets, packed + s.large_offsets, k};
        with_type(type, [&](auto format) { launch_product<decltype(format)>(w, n, k, nullptr, x, m, y, ldy, scratch, stream); });
    });
}
}
