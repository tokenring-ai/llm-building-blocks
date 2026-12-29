// Products of an expert's strips (gguf_strips.h, strips.h) with up to 64 rows of activations on the integer tensor cores.
//
// Activations are integers of 8 bits: one a number, or three that make up a number of 24 bits. Every 32 of a row share a scale.
// A tile of 64 or 128 rows takes 64 or 128 columns a step. The strips' words are copied to shared memory as they are, a step ahead, and a
// lane unpacks the codes that it multiplies in registers. The scales are loaded a step ahead too, four rows a lane, and unpacked by
// each warp for its rows into a table; those of wide groups are loaded once a group.
//
// Copying the packed codes to shared memory as they are and unpacking them in registers is a technique of SlenderEngine:
// Copyright (c) 2026 Niko1221 and the Strata contributors, 2026 Rafid Ahsan. MIT, full text: LICENSE.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "gguf_strips.h"
#include "picks.cuh"
#include "strips.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "The integer products with columns of 32 and cp.async need compute capability 8.0"
#endif

#define DEVICE __device__ __forceinline__
#define UNROLL _Pragma("unroll")

namespace strip_tiles {

using namespace moe_tr;

// How a weight is coded: an integer of 2 to 6 or 8 bits, or
enum Code { TABLE = 10, SIXTEENS = 16 };  // IQ4_NL's codes of 4 bits; 6 bits with a scale for every 16 columns (Q6_K)
template <int CODE>
constexpr int BITS = CODE == TABLE ? 4 : CODE == SIXTEENS ? 6 : CODE;

enum class Scale { HALF, BFLOAT, FLOAT, SIX, BYTE };  // the last two times a float16 for every 256 columns
// Of a weight, scale * code + offset: a number stored as the scales are, or -scale * (zero point). Zero points of codes of 2 to 6
// bits are taken off the codes.
enum class Offset { NONE, ZEROS, NUMBERS, SIX };

// One projection of all experts, of either kind of strips.
struct Stack {
    const uint8_t* data;
    size_t expert, codes, offsets, large_scales, large_offsets;  // bytes of an expert, and where its parts begin
    int rows, columns, group;
    int code, step_bytes;
    Scale scale;
    Offset offset;
    int zero_bits, zero_add;  // a zero point is what is stored + zero_add
    int less;                 // is taken off a code of 2 to 6 bits
    uint32_t flip;            // for 8 bits: turns the codes into signed ones less 128
    bool gguf;
    int groups = columns / group;                            // of a row
    int shift = group & (group - 1) ? -1 : __builtin_ctz(group);  // group = 1 << shift; a division takes a GPU long
    DEVICE int group_of(int c) const { return groups == 1 ? 0 : shift >= 0 ? c >> shift : c / group; }
};

inline __host__ Stack stack_of(const gguf_strips::Layout& l, const uint8_t* data) {
    using namespace gguf_strips;
    const bool six = l.scale == gguf_strips::SIX;
    return {data, l.bytes, l.codes, l.least, l.large_scales, l.large_least, l.rows, l.columns, l.group,
            l.type == IQ4_NL ? int(TABLE) : l.type == Q6_K ? int(SIXTEENS) : l.bits, int(l.step_bytes),
            six ? Scale::SIX : l.scale == gguf_strips::BYTE ? Scale::BYTE : Scale::HALF, !l.minima ? Offset::NONE : six ? Offset::SIX : Offset::NUMBERS,
            0, 0, l.middle, 0u, true};
}
inline __host__ Stack stack_of(const moe_strips::Layout& l, const uint8_t* data) {
    const moe_strips::Strips s(l);
    const bool bytes = s.bits == 8 && !s.is_signed;
    const Offset offset = s.offset == moe_strips::ZEROS ? Offset::ZEROS : s.offset == moe_strips::BIASES ? Offset::NUMBERS : Offset::NONE;
    // Codes of 8 bits are always 128 less here, and a zero point too. The other codes stay as they are if there is an offset.
    return {data, s.bytes, s.codes, s.offsets, 0, 0, l.rows, l.columns, s.group, s.bits, int(s.step_bytes),
            s.number == moe_strips::F16 ? Scale::HALF : s.number == moe_strips::BF16 ? Scale::BFLOAT : Scale::FLOAT, offset,
            s.zero_bits, s.offset == moe_strips::ZEROS ? s.add - (bytes ? 128 : 0) : 0, s.offset == moe_strips::CONSTANT && !bytes ? s.add : 0,
            bytes ? 0x80808080u : 0u, false};
}

DEVICE float gated(float g, float u) { return g / (1.f + expf(-g)) * u; }

// Rows of activations: codes [digits][rows][columns], and for every 32 columns the scale and the sum of the activations as the
// product has them. In 32 columns the codes lie as the strips' words hold theirs: 0-3, 8-11, 16-19, 24-27, then 4-7, 12-15, ...
struct Rounded {
    int8_t* code;
    size_t digit;  // from one digit's codes to the next's
    float *scale, *sum;
    uint32_t* taken = nullptr;  // for every 32 columns: which activations are not in the codes, one bit each. Null: all are
    // The activations, or with `by` silu(all) * by: for those that were taken out.
    const float *all = nullptr, *by = nullptr;
    DEVICE float value(size_t i) const { return by ? gated(all[i], by[i]) : all[i]; }
};
// Where columns 4 i to 4 i + 3 lie among the 32, in fours.
DEVICE int place_of(int i) { return i >> 1 | (i & 1) << 2; }

// ---- Codes

DEVICE uint32_t spread4(uint32_t b) { return (b & 15u) * 0x00204081u & 0x01010101u; }  // the low bit of each byte from four bits
// IQ4_NL's 16 values for four nibbles in a byte each, by byte permutes: first with the lower three bits, then with the fourth.
DEVICE uint32_t values_4(uint32_t v) {
    constexpr uint32_t V0 = 0xbfad9881u, V1 = 0xf6eaddcfu, V2 = 0x26190d01u, V3 = 0x71594535u;  // -127 -104 -83 -65 -49 .. 113
    const uint32_t pairs = (v | v >> 4) & 0x00ff00ffu, q = pairs | pairs >> 8;
    return __byte_perm(__byte_perm(V0, V1, q), __byte_perm(V2, V3, q), 0x3210u | (q & 0x8888u) >> 1);
}

// In shared memory a step's words lie a little apart, so that the lanes of a warp meet no bank twice.
template <int CODE>
constexpr int LINE = CODE == 8 ? 24 : 16;  // from one register's 16 words to the next's
template <int CODE>
constexpr int STEP_WORDS = CODE == 8 ? 104 : BITS<CODE> == 6 ? 56 : BITS<CODE> == 5 ? 40 : BITS<CODE> == 4 ? 40 : 8 * BITS<CODE>;

// Of a row of a step, signed bytes: columns 8 half to 8 half + 3 and the next four. `less` is taken off each code.
template <int CODE>
DEVICE void eight_codes(const uint32_t* step, int row, int half, uint32_t less, uint32_t flip, uint32_t (&b)[2]) {
    constexpr int B = BITS<CODE>;
    if constexpr (B == 8) {
        b[0] = step[half * 2 * LINE<CODE> + row] ^ flip, b[1] = step[(half * 2 + 1) * LINE<CODE> + row] ^ flip;
    } else {
        if constexpr (B <= 3) {
            const uint32_t v = step[row] >> (4 * half);
            b[0] = v & 0x03030303u, b[1] = v >> 2 & 0x03030303u;
        } else {
            const uint32_t v = step[half * 16 + row];
            b[0] = v & 0x0f0f0f0fu, b[1] = v >> 4 & 0x0f0f0f0fu;
        }
        if constexpr (B == 3 || B == 5) {  // a bit mask for each four columns
            constexpr int LOW = B - 1;
            const uint32_t* top = step + 8 * LOW + 4 * half + (row >> 3);
            b[0] |= spread4(top[0] >> (4 * (row & 7))) << LOW, b[1] |= spread4(top[2] >> (4 * (row & 7))) << LOW;
        }
        if constexpr (B == 6) {
            const uint32_t v = step[32 + row] >> (4 * half);
            b[0] |= (v & 0x03030303u) << 4, b[1] |= (v >> 2 & 0x03030303u) << 4;
        }
        UNROLL for (int i = 0; i < 2; ++i) {
            if constexpr (CODE == TABLE) {
                b[i] = values_4(b[i]);
            } else {
                b[i] = ((b[i] | 0x80808080u) - less) ^ 0x80808080u;  // by bytes: they are below 128
            }
        }
    }
}

// ---- Tiles of 64 picks

constexpr int TOKENS = ITEM, THREADS = 128, WARPS = THREADS / 32;

// The shape of a tile: J times 8 rows a warp, COLS columns a step.
template <int J_, int COLS>
struct Shape {
    static constexpr int J = J_, WARP_ROWS = 8 * J, ROWS = WARPS * WARP_ROWS, STRIPS = ROWS / 16;
    static constexpr int COLUMNS = COLS, PARTS = COLUMNS / 32;
    static constexpr int PITCH = COLUMNS + 16;  // bytes a row of codes in shared memory: ldmatrix then meets no bank twice
};

DEVICE uint32_t address(const void* shared) { return static_cast<uint32_t>(__cvta_generic_to_shared(shared)); }
DEVICE void copy16(void* shared, const void* global, bool want) {  // zeros if not wanted
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address(shared)), "l"(global), "r"(want ? 16 : 0) : "memory");
}
DEVICE void copy4(void* shared, const void* global, bool want) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(address(shared)), "l"(global), "r"(want ? 4 : 0) : "memory");
}
DEVICE void load_4(uint32_t (&r)[4], const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address(shared)));
}
// c = a (16 tokens, 32 columns) . b (32 columns, 8 rows). The sums start at the bits of 1.5 * 2^23: read as float32 they are that
// number more, for they are below 2^22.
constexpr float BIAS = 12582912.f;
template <bool SIGNED>
DEVICE void multiply(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    UNROLL for (int i = 0; i < 4; ++i) c[i] = 0x4b400000u;
    if constexpr (SIGNED) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

enum class Adds { NOTHING, OFFSETS, ZEROS };  // to a product; or what is taken off the codes differs by rows

// The scales of a warp's rows in a step, [part][row]. For wide groups only the first part is filled.
template <class S, int CODE, Adds ADDS>
struct Table {
    static constexpr int SCALES = CODE == SIXTEENS ? 2 : 1;
    __align__(16) float scale[S::PARTS * SCALES][S::WARP_ROWS];
    __align__(16) float offset[ADDS == Adds::OFFSETS ? S::PARTS : 1][S::WARP_ROWS];
    __align__(16) uint32_t less[ADDS == Adds::ZEROS ? S::PARTS : 1][S::WARP_ROWS];
};

DEVICE float number_of(uint32_t bits, Scale kind) {
    if (kind == Scale::BFLOAT) return __uint_as_float(bits << 16);
    __half h;
    const uint16_t low = uint16_t(bits);
    h = *reinterpret_cast<const __half*>(&low);
    return __half2float(h);
}

// Lane l loads the scales of rows 4 (l / 4) to 4 (l / 4) + 3 of its warp in part l % 4 of the step.
template <class S, int CODE, Adds ADDS>
struct Loaded {
    uint32_t scale[4], offset[4];
    uint32_t large_scale[2], large_offset[2];
    float by[4], least[4];

    // 32 bits from any bit on
    DEVICE static void load_bits(const uint8_t* p, size_t byte, uint32_t (&two)[4]) {
        const auto* words = reinterpret_cast<const uint32_t*>(p) + (byte >> 2);
        two[0] = __ldg(words), two[1] = __ldg(words + 1);
    }
    DEVICE static uint32_t bits_of(const uint32_t (&two)[4], size_t bit) { return __funnelshift_r(two[0], two[1], uint32_t(bit & 31)); }
    DEVICE static void load_halves(const uint8_t* p, size_t i, uint32_t (&two)[2]) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(p + i * 2));
        two[0] = v.x, two[1] = v.y;
    }
    DEVICE static void load_numbers(const Stack& w, const uint8_t* p, size_t i, uint32_t (&v)[4]) {
        if (w.scale == Scale::FLOAT) {
            const uint4 a = __ldg(reinterpret_cast<const uint4*>(p) + (i >> 2));
            v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
        } else {
            const uint2 a = __ldg(reinterpret_cast<const uint2*>(p + i * 2));
            v[0] = a.x, v[1] = a.y;
        }
    }
    DEVICE static float number(const Stack& w, const uint32_t (&v)[4], int i) {
        return w.scale == Scale::FLOAT ? __uint_as_float(v[i]) : number_of(v[i >> 1] >> (16 * (i & 1)) & 0xffffu, w.scale);
    }

    static DEVICE bool wide(const Stack& w) { return CODE != SIXTEENS && w.group % S::COLUMNS == 0; }
    // Whether the lane has something to load for the step that begins at `first`.
    DEVICE static bool any(const Stack& w, int first, int lane) {
        if (lane >= S::WARP_ROWS) return false;
        return wide(w) ? first % w.group == 0 && (lane & 3) == 0 : (lane & 3) < S::PARTS && first + (lane & 3) * 32 < w.columns;
    }
    DEVICE void load(const Stack& w, const uint8_t* expert, int r, int first, int lane) {
        if (r >= w.rows || !any(w, first, lane)) return;
        const int c = first + (lane & 3) * 32, row = r & 15;  // r: the first of the four rows
        const size_t strip = r >> 4;
        if ((CODE == SIXTEENS || w.scale == Scale::SIX) && (first & 255) == 0) {
            const size_t i = (strip * (w.columns >> 8) + (c >> 8)) * 16 + row;
            load_halves(expert + w.large_scales, i, large_scale);
            if (w.offset == Offset::SIX) load_halves(expert + w.large_offsets, i, large_offset);
        }
        if constexpr (CODE == SIXTEENS) {
            const uint8_t* p = expert + (strip * (w.columns >> 4) + (c >> 4)) * 16 + row;
            scale[0] = __ldg(reinterpret_cast<const uint32_t*>(p)), scale[1] = __ldg(reinterpret_cast<const uint32_t*>(p + 16));
        } else {
            const size_t group = strip * w.groups + w.group_of(c);
            if (w.scale == Scale::SIX) {
                const size_t at = group * 12 + row / 4 * 3;
                load_bits(expert, at, scale);
                load_bits(expert + w.offsets, at, offset);
                return;
            }
            load_numbers(w, expert, group * 16 + row, scale);
            if (w.offset == Offset::NUMBERS) load_numbers(w, expert + w.offsets, group * 16 + row, offset);
            if (w.offset == Offset::ZEROS) load_bits(expert + w.offsets, (group * (16 * w.zero_bits) + row * w.zero_bits) >> 3 & ~size_t(3), offset);
        }
    }
    // What was loaded for this step, into the warp's table.
    DEVICE void store(const Stack& w, int r, int first, int lane, Table<S, CODE, ADDS>& to) {
        if (!any(w, first, lane)) return;
        const bool there = r < w.rows;
        const int part = lane & 3, at = lane & 28, row = r & 15;
        float a[4] = {}, b[4] = {}, o[4] = {};
        uint32_t less[4] = {};
        if (there) {
            if ((CODE == SIXTEENS || w.scale == Scale::SIX) && (first & 255) == 0) {
                UNROLL for (int i = 0; i < 4; ++i) {
                    by[i] = number_of(large_scale[i >> 1] >> (16 * (i & 1)) & 0xffffu, Scale::HALF);
                    if (w.offset == Offset::SIX) least[i] = number_of(large_offset[i >> 1] >> (16 * (i & 1)) & 0xffffu, Scale::HALF);
                }
            }
            if constexpr (CODE == SIXTEENS) {
                UNROLL for (int i = 0; i < 4; ++i) a[i] = by[i] * float(int8_t(scale[0] >> (8 * i))), b[i] = by[i] * float(int8_t(scale[1] >> (8 * i)));
            } else if (w.scale == Scale::SIX) {
                const size_t group = size_t(r >> 4) * (w.columns >> 5) + (first >> 5) + part;
                const uint32_t shift = (group * 12 + row / 4 * 3) * 8 & 31, s = bits_of(scale, shift), z = bits_of(offset, shift);
                UNROLL for (int i = 0; i < 4; ++i) a[i] = by[i] * float(s >> (6 * i) & 63), o[i] = -(least[i] * float(z >> (6 * i) & 63));
            } else {
                UNROLL for (int i = 0; i < 4; ++i) a[i] = number(w, scale, i);
                if (w.offset == Offset::NUMBERS) {
                    UNROLL for (int i = 0; i < 4; ++i) o[i] = CODE == 8 ? fmaf(128.f, a[i], number(w, offset, i)) : number(w, offset, i);
                } else if (w.offset == Offset::ZEROS) {
                    const size_t group = size_t(r >> 4) * w.groups + w.group_of(first + part * 32);
                    const uint32_t z = bits_of(offset, group * (16 * w.zero_bits) + row * w.zero_bits);
                    UNROLL for (int i = 0; i < 4; ++i) {
                        const int zero = int(z >> (w.zero_bits * i) & ((1 << w.zero_bits) - 1)) + w.zero_add;
                        if constexpr (ADDS == Adds::ZEROS) less[i] = uint32_t(zero) * 0x01010101u;
                        else o[i] = -a[i] * float(zero);
                    }
                }
            }
        }
        *reinterpret_cast<float4*>(&to.scale[part * Table<S, CODE, ADDS>::SCALES][at]) = make_float4(a[0], a[1], a[2], a[3]);
        if constexpr (CODE == SIXTEENS) { *reinterpret_cast<float4*>(&to.scale[part * 2 + 1][at]) = make_float4(b[0], b[1], b[2], b[3]); }
        if constexpr (ADDS == Adds::OFFSETS) { *reinterpret_cast<float4*>(&to.offset[part][at]) = make_float4(o[0], o[1], o[2], o[3]); }
        if constexpr (ADDS == Adds::ZEROS) { *reinterpret_cast<uint4*>(&to.less[part][at]) = make_uint4(less[0], less[1], less[2], less[3]); }
    }
};

template <class S, int CODE, Adds ADDS, int DIGITS>
struct Shared {
    __align__(16) int8_t x[2][DIGITS][TOKENS][S::PITCH];
    __align__(16) uint32_t codes[2][S::STRIPS][S::COLUMNS / 16][STEP_WORDS<CODE>];
    __align__(16) float x_scale[2][TOKENS][S::PARTS], x_sum[ADDS == Adds::OFFSETS ? 2 : 1][ADDS == Adds::OFFSETS ? TOKENS : 1][S::PARTS];
    Table<S, CODE, ADDS> table[WARPS];
    int pick[TOKENS];
};

// What both products need. `per_row`: the picks that share a row of activations, k for x and 1 for what comes out of gate and up.
struct Product {
    Stack w;                // the first matrix; the second is coded as it is
    const uint8_t* second;  // null without one
    float *out, *out_second;
    Rounded in;
    int per_row;
    const int *sorted, *total;
    const Item* items;
};

// The steps of BLOCKS times 32 columns, one bit each, in which activations of any of an item's tokens were taken out. By a loop of its own: a
// look at each number's mask in the loop over the steps can make that much slower. part: shared memory for a word a warp.
template <int BLOCKS>
DEVICE uint32_t steps_taken(const Product& p, const int* pick, int count, int blocks, uint32_t* part) {
    const int me = threadIdx.x, token = me % 64;
    uint32_t steps = 0;
    if (token < count) {
        const uint32_t* taken = p.in.taken + size_t(pick[token] / p.per_row) * blocks;
        _Pragma("unroll 4") for (int b = me / 64; b < blocks; b += THREADS / 64) steps |= uint32_t(taken[b] != 0) << b / BLOCKS % 32;
    }
    if (!__syncthreads_or(steps)) return 0;
    UNROLL for (int off = 16; off; off >>= 1) steps |= __shfl_xor_sync(0xffffffffu, steps, off);
    if ((me & 31) == 0) part[me >> 5] = steps;
    __syncthreads();
    return part[0] | part[1] | part[2] | part[3];
}

// 16 MT tokens of an item, all columns.
template <class S, int CODE, Adds ADDS, int DIGITS, int MT>
DEVICE void tile(Shared<S, CODE, ADDS, DIGITS>& sm, const Product& p, const uint8_t* expert, int count, float* __restrict__ out) {
    constexpr int J = S::J, COLUMNS = S::COLUMNS, PARTS = S::PARTS, SCALES = Table<S, CODE, ADDS>::SCALES;
    constexpr int BYTES = 32 * BITS<CODE>;  // 16 columns of a strip
    const Stack& w = p.w;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, q = lane & 3, warp = tid >> 5;
    const int row0 = blockIdx.x * S::ROWS, steps = (w.columns + COLUMNS - 1) / COLUMNS, blocks = w.columns >> 5;
    Table<S, CODE, ADDS>& table = sm.table[warp];
    Loaded<S, CODE, ADDS> scales;
    const int four_rows = row0 + warp * S::WARP_ROWS + (lane & 28);
    const bool wide = scales.wide(w);

    const auto copy = [&](int step) {
        const int to = step & 1, first = step * COLUMNS;
        UNROLL for (int i = tid; i < DIGITS * MT * COLUMNS; i += THREADS) {
            const int d = i / (MT * COLUMNS), piece = i % (MT * COLUMNS), t = piece / PARTS / 2, c = piece % (PARTS * 2) * 16;
            const bool want = t < count && first + c < w.columns;
            const size_t row = want ? size_t(sm.pick[t] / p.per_row) : 0;
            copy16(&sm.x[to][d][t][c], p.in.code + (want ? d * p.in.digit + row * w.columns + first + c : 0), want);
        }
        UNROLL for (int i = tid; i < S::STRIPS * COLUMNS * BITS<CODE> / 8; i += THREADS) {
            constexpr int CHUNKS = BYTES / 16;
            const int chunk = i % CHUNKS, at = i / CHUNKS % (COLUMNS / 16), strip = i / CHUNKS / (COLUMNS / 16);
            const bool want = row0 + strip * 16 < w.rows && first + at * 16 < w.columns;
            const size_t from = want ? (size_t((row0 >> 4) + strip) * (w.columns >> 4) + first / 16 + at) * BYTES + chunk * 16 : 0;
            copy16(&sm.codes[to][strip][at][chunk / 4 * LINE<CODE> + chunk % 4 * 4], expert + w.codes + from, want);
        }
        if (tid < MT * 16) {
            const bool want = tid < count;
            const size_t at = (want ? size_t(sm.pick[tid] / p.per_row) : 0) * blocks + step * PARTS;
            if (PARTS == 4 && (w.columns & 127) == 0) {
                copy16(sm.x_scale[to][tid], p.in.scale + (want ? at : 0), want);
                if constexpr (ADDS == Adds::OFFSETS) { copy16(sm.x_sum[to][tid], p.in.sum + (want ? at : 0), want); }
            } else {
                UNROLL for (int s = 0; s < PARTS; ++s) {
                    const bool ok = want && step * PARTS + s < blocks;
                    copy4(&sm.x_scale[to][tid][s], p.in.scale + (ok ? at + s : 0), ok);
                    if constexpr (ADDS == Adds::OFFSETS) { copy4(&sm.x_sum[to][tid][s], p.in.sum + (ok ? at + s : 0), ok); }
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[MT][J][4] = {};
    copy(0);
    scales.load(w, expert, four_rows, 0, lane);
    for (int step = 0; step < steps; ++step) {
        const bool more = step + 1 < steps;
        if (more) {
            copy(step + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        scales.store(w, four_rows, step * COLUMNS, lane, table);
        if (more) scales.load(w, expert, four_rows, (step + 1) * COLUMNS, lane);
        __syncthreads();
        const int now = step & 1;
        UNROLL for (int part = 0; part < PARTS; ++part) {
            if (step * PARTS + part >= blocks) break;
            const int entry = wide ? 0 : part;
            uint32_t b[J][2];
            UNROLL for (int j = 0; j < J; ++j) {
                uint32_t less = uint32_t(w.less) * 0x01010101u;
                if constexpr (ADDS == Adds::ZEROS) { less = table.less[entry][j * 8 + g]; }
                eight_codes<CODE>(sm.codes[now][(warp * J + j) >> 1][part * 2 + (q >> 1)], ((warp * J + j) & 1) * 8 + g, q & 1, less, w.flip, b[j]);
            }
            float2 by[J][SCALES], offset[J];
            UNROLL for (int j = 0; j < J; ++j) {
                UNROLL for (int z = 0; z < SCALES; ++z) by[j][z] = *reinterpret_cast<const float2*>(&table.scale[entry * SCALES + z][j * 8 + q * 2]);
                if constexpr (ADDS == Adds::OFFSETS) { offset[j] = *reinterpret_cast<const float2*>(&table.offset[entry][j * 8 + q * 2]); }
            }
            UNROLL for (int t = 0; t < MT; ++t) {
                if (t * 16 >= count) break;
                uint32_t a[DIGITS][4];
                UNROLL for (int d = 0; d < DIGITS; ++d) load_4(a[d], &sm.x[now][d][t * 16 + (lane & 15)][part * 32 + (lane >> 4) * 16]);
                UNROLL for (int j = 0; j < J; ++j) {
                    UNROLL for (int z = 0; z < SCALES; ++z) {
                        const bool own = SCALES == 1 || z == q >> 1;  // a lane has codes of 16 columns that share a scale
                        uint32_t c[DIGITS][4];
                        UNROLL for (int d = 0; d < DIGITS; ++d) {
                            if (d == 0) multiply<true>(c[d], a[d], own ? b[j][0] : 0u, own ? b[j][1] : 0u);
                            else multiply<false>(c[d], a[d], own ? b[j][0] : 0u, own ? b[j][1] : 0u);
                        }
                        UNROLL for (int i = 0; i < 4; ++i) {
                            const float x_scale = sm.x_scale[now][t * 16 + g + (i >> 1) * 8][part], scale = i & 1 ? by[j][z].y : by[j][z].x;
                            if constexpr (DIGITS == 1) {
                                acc[t][j][i] = fmaf(__uint_as_float(c[0][i]) - BIAS, x_scale * scale, acc[t][j][i]);
                            } else {
                                // x_scale is a power of two, so all biases come off in the first step without rounding.
                                const float high = fmaf(__uint_as_float(c[0][i]), 65536.f * x_scale, -(BIAS * 65793.f * x_scale));
                                const float sum = fmaf(__uint_as_float(c[2][i]), x_scale, fmaf(__uint_as_float(c[1][i]), 256.f * x_scale, high));
                                acc[t][j][i] = fmaf(sum, scale, acc[t][j][i]);
                            }
                        }
                    }
                    if constexpr (ADDS == Adds::OFFSETS) {
                        UNROLL for (int i = 0; i < 4; ++i)
                            acc[t][j][i] = fmaf(sm.x_sum[now][t * 16 + g + (i >> 1) * 8][part], i & 1 ? offset[j].y : offset[j].x, acc[t][j][i]);
                    }
                }
            }
        }
        if (more) __syncthreads();
    }
    if constexpr (DIGITS == 3) {
        // What was taken out of the activations: the steps' weights once more, and a product at a time.
        __syncthreads();
        const uint32_t which = steps_taken<PARTS>(p, sm.pick, count, blocks, reinterpret_cast<uint32_t*>(sm.x));
        const int last = which ? steps : 0;
        _Pragma("unroll 1") for (int step = 0; step < last; ++step) {
            if (!(which >> step % 32 & 1)) continue;
            // Scales that several steps share are loaded with the first of these.
            const int first = step * COLUMNS, lead = CODE == SIXTEENS || w.scale == Scale::SIX ? first & ~255 : wide ? first - first % w.group : first;
            if (lead != first) scales.load(w, expert, four_rows, lead, lane), scales.store(w, four_rows, lead, lane, table);
            scales.load(w, expert, four_rows, first, lane);
            scales.store(w, four_rows, first, lane, table);
            copy(step);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            _Pragma("unroll 1") for (int part = 0; part < PARTS; ++part) {
                const int block = step * PARTS + part, entry = wide ? 0 : part;
                if (block >= blocks) break;
                uint32_t taken[2 * MT], left = 0;
                size_t from[2 * MT];
                UNROLL for (int e = 0; e < 2 * MT; ++e) {
                    const int token = e / 2 * 16 + g + e % 2 * 8;
                    from[e] = token < count ? size_t(sm.pick[token] / p.per_row) * blocks + block : 0;
                    taken[e] = token < count ? p.in.taken[from[e]] : 0;
                    left |= taken[e];
                }
                for (; left; left &= left - 1) {
                    const int c = __ffs(left) - 1;
                    float v[2 * MT];
                    UNROLL for (int e = 0; e < 2 * MT; ++e) v[e] = taken[e] >> c & 1 ? p.in.value(from[e] * 32 + c) : 0.f;
                    UNROLL for (int j = 0; j < J; ++j)
                        UNROLL for (int i = 0; i < 2; ++i) {
                            const int row = j * 8 + q * 2 + i;
                            uint32_t less = uint32_t(w.less) * 0x01010101u, code[2];
                            if constexpr (ADDS == Adds::ZEROS) { less = table.less[entry][row]; }
                            eight_codes<CODE>(sm.codes[step & 1][(warp * J + j) >> 1][part * 2 + c / 16], ((warp * J + j) & 1) * 8 + q * 2 + i, c / 8 & 1, less, w.flip, code);
                            float weight = float(int8_t(code[c / 4 & 1] >> (c % 4 * 8))) * table.scale[entry * SCALES + (SCALES == 2 ? c / 16 : 0)][row];
                            if constexpr (ADDS == Adds::OFFSETS) { weight += table.offset[entry][row]; }
                            UNROLL for (int e = 0; e < 2 * MT; ++e) acc[e / 2][j][e % 2 * 2 + i] = fmaf(weight, v[e], acc[e / 2][j][e % 2 * 2 + i]);
                        }
                }
            }
            __syncthreads();
        }
    }
    UNROLL for (int t = 0; t < MT; ++t)
        UNROLL for (int half = 0; half < 2; ++half) {
            const int token = t * 16 + g + half * 8;
            if (token >= count) continue;
            const size_t to = size_t(sm.pick[token]) * w.rows;
            UNROLL for (int j = 0; j < J; ++j) {
                const int row = row0 + warp * S::WARP_ROWS + j * 8 + q * 2;  // rows are even in number
                if (row < w.rows) *reinterpret_cast<float2*>(out + to + row) = make_float2(acc[t][j][half * 2], acc[t][j][half * 2 + 1]);
            }
        }
}

// out[pick][row] = one expert's matrix times the pick's activations. grid (tiles of rows, items, matrices).
template <class S, int CODE, Adds ADDS, int DIGITS>
__global__ void __launch_bounds__(THREADS, 2) multiply_items(const Product p) {
    WAIT_FOR_PREVIOUS();
    extern __shared__ __align__(128) unsigned char room[];
    auto& sm = *reinterpret_cast<Shared<S, CODE, ADDS, DIGITS>*>(room);
    if (int(blockIdx.y) >= *p.total) return;
    const Item it = p.items[blockIdx.y];
    if (threadIdx.x < TOKENS) sm.pick[threadIdx.x] = int(threadIdx.x) < it.count ? p.sorted[it.first + threadIdx.x] : -1;
    __syncthreads();
    const uint8_t* expert = (blockIdx.z ? p.second : p.w.data) + size_t(it.expert) * p.w.expert;
    float* out = blockIdx.z ? p.out_second : p.out;
    if (it.count <= 16) {
        tile<S, CODE, ADDS, DIGITS, 1>(sm, p, expert, it.count, out);
    } else if (it.count <= 32) {
        tile<S, CODE, ADDS, DIGITS, 2>(sm, p, expert, it.count, out);
    } else {
        tile<S, CODE, ADDS, DIGITS, 4>(sm, p, expert, it.count, out);
    }
}

template <int CODE, int DIGITS>
__host__ void multiply(const Card& c, const Product& p, int items, cudaStream_t stream) {
    const int matrices = p.second ? 2 : 1;
    const auto go = [&](auto shape, auto adds) {
        using S = decltype(shape);
        constexpr Adds ADDS = decltype(adds)::value;
        const auto kernel = multiply_items<S, CODE, ADDS, DIGITS>;
        check(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributePreferredSharedMemoryCarveout, 100), "cudaFuncSetAttribute");
        launch(c, kernel, dim3((p.w.rows + S::ROWS - 1) / S::ROWS, items, matrices), THREADS, sizeof(Shared<S, CODE, ADDS, DIGITS>), stream, p);
    };
    const auto shaped = [&](auto adds) {
        // Tiles of 128 rows read the activations half as often; those of 64 are for what would not fill the card twice. Longer steps
        // take fewer barriers but more shared memory, and so fewer tiles at a time. Three digits and 128 columns of 8 bits would be
        // more than a block can have. Of small tiles few are launched, and if they need more than 48 KB the card changes how it splits
        // its memory between kernels, which takes 20 microseconds a call.
        constexpr bool small = sizeof(Shared<Shape<2, 128>, CODE, decltype(adds)::value, DIGITS>) <= 48 * 1024;
        if (long((p.w.rows + 127) / 128) * items * matrices >= 2L * c.sms) go(Shape<4, DIGITS == 1 && BITS<CODE> <= 5 ? 128 : 64>(), adds);
        else go(Shape<2, small ? 128 : 64>(), adds);
    };
    const Offset offset = p.w.offset;
    if constexpr (CODE < TABLE) {
        if (offset == Offset::ZEROS && CODE < 8) return shaped(std::integral_constant<Adds, (CODE < 8 ? Adds::ZEROS : Adds::OFFSETS)>());
        if (offset != Offset::NONE) return shaped(std::integral_constant<Adds, Adds::OFFSETS>());
    }
    shaped(std::integral_constant<Adds, Adds::NOTHING>());
}

}  // namespace strip_tiles
