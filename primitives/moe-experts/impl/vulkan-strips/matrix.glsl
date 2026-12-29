// Reading matrices packed by strips.h, as words. A shader has these specialization constants first and the push constants p.
layout(constant_id = 0) const uint BITS = 4;
layout(constant_id = 1) const uint KIND = 0;     // what a code is, below
layout(constant_id = 2) const uint NUMBER = 0;   // the type of the scales, as in strips.h
layout(constant_id = 3) const uint OFFSET = 0;   // what a weight has beside its scaled code, as in strips.h
layout(constant_id = 4) const uint LARGE = 0;    // the second scale, as in strips.h
layout(constant_id = 5) const uint GROUP = 32;   // columns a scale
layout(constant_id = 6) const uint GROUPS = 1;   // scales a row
layout(constant_id = 7) const uint SHARING = 0;  // of FP8: 2^SHARING rows have their scales in common
layout(constant_id = 8) const uint ADD = 0;      // strips.h's `add`
layout(constant_id = 9) const bool SIGNED = false;
layout(constant_id = 10) const uint OP = 0;      // PAIR for `experts`, HALF for `experts_f16`
// A matrix of rows x columns for each expert. In words: from one expert to the next, and where an expert has what.
layout(push_constant) uniform Push {
    uint rows, columns, expert, scales, offsets, larges, large_minima, codes;
    uint n, k;            // experts, and those a token has
    uint stride, offset;  // a pick's results are `stride` numbers, this matrix's from `offset` on
    uint all;             // 0xffffffff, which a compiler does not know
} p;
layout(set = 0, binding = 0) readonly buffer Packed { uint words[]; };

const uint INTEGERS = 0, FP4 = 1, NL4 = 2, FP8 = 3;                         // KIND
const uint F16 = 0, BF16 = 1, F32 = 2, U4 = 3, U6 = 4, S6 = 5, I8 = 6, E4M3 = 7, E8M0 = 8;  // NUMBER
const uint CONSTANT = 1, ZEROS = 2, BIASES = 3, MINIMA = 4;                 // OFFSET
const uint OF_256 = 1, OF_EXPERT = 2;                                       // LARGE
const uint PAIR = 0, HALF = 1;                                              // OP
const bool HAS_BIAS = KIND == INTEGERS && OFFSET >= BIASES;
const uint PARTED = GROUP % 32 == 0 ? 1 : 2;  // so many scales belong to 32 columns of a row

float half_at(uint word, uint i) { return unpackHalf2x16(word)[i & 1]; }
float number_at(uint base, uint i) {
    if (NUMBER == F32) return uintBitsToFloat(words[base + i]);
    const uint v = words[base + i / 2];
    return NUMBER == F16 ? half_at(v, i) : uintBitsToFloat((i & 1) == 0 ? v << 16 : v & 0xffff0000u);
}
// Number i of those that lie densely from a word on, `bits` each
uint small_at(uint base, uint bits, uint i) {
    const uint bit = i * bits, shift = bit % 32;
    uint v = words[base + bit / 32] >> shift;
    if (32 % bits != 0 && shift + bits > 32) v |= words[base + bit / 32 + 1] << (32 - shift);
    return bitfieldExtract(v, 0, int(bits));
}
const uint SMALL_BITS = NUMBER == U4 ? 4 : NUMBER == U6 || NUMBER == S6 ? 6 : 8;

// A weight is scale * (u - zero) + bias, where u is what `number_of` gives: the code's integer, 0 to 255, or FP8's number times 2^7.
// With biases and minima, `zero` is the middle of the codes, which keeps both terms small; for PAIR the code nearest to a weight of 0, so that both
// terms are 0 where the weight is, and a huge activation leaves nothing behind there. With FROM_ZERO it is 0.
struct Group { float scale, zero, bias; };
Group group_of(uint from, uint r, uint c) {
    const uint row = r % 16;
    Group g;
    g.bias = 0.0;
    if (KIND == FP8) {
        g.scale = uintBitsToFloat(words[from + p.scales + (r >> SHARING) * GROUPS + c / GROUP]) * 0.0078125;
        g.zero = 0.0;
        return g;
    }
    const uint at = r / 16 * GROUPS + c / GROUP, large = (r / 16 * (p.columns / 256) + c / 256) * 16 + row;
    g.zero = KIND != INTEGERS || SIGNED ? 128.0 : float(ADD);
    if (NUMBER <= F32) {
        g.scale = number_at(from + p.scales, at * 16 + row);
    } else {
        const uint v = small_at(from + p.scales + at * (SMALL_BITS / 2), SMALL_BITS, row);
        if (NUMBER == E8M0) g.scale = 0.5 * uintBitsToFloat(max(v << 23, 0x00400000u));
        else if (NUMBER == E4M3) {  // no negative ones, and the largest has another meaning
            const uint e = v >> 3 & 15;
            g.scale = float(e == 0 ? v & 7 : 8 + (v & 7)) * uintBitsToFloat(max(e, 1) + 116 << 23) / uintBitsToFloat(words[from + p.larges]);
        } else {
            const float d = half_at(words[from + p.larges + large / 2], large);
            g.scale = d * float(NUMBER == I8 ? bitfieldExtract(int(v), 0, 8) : NUMBER == S6 ? int(v) - 32 : int(v));  // exact
        }
    }
    if (KIND != INTEGERS) return g;
    if (OFFSET == ZEROS) g.zero += float(small_at(from + p.offsets, BITS, at * 16 + row));
    if (OFFSET == BIASES) g.bias = number_at(from + p.offsets, at * 16 + row);
    if (OFFSET == MINIMA) {
        const float d = half_at(words[from + p.large_minima + large / 2], large);
        g.bias = -d * float(small_at(from + p.offsets + at * (SMALL_BITS / 2), SMALL_BITS, row));
    }
    if (HAS_BIAS) {
#ifdef FROM_ZERO
        g.zero = 0.0;
#else
        if (OP == PAIR && g.scale != 0.0) g.zero = clamp(roundEven(-g.bias / g.scale), 0.0, float(2 * ADD - 1));
        g.bias = fma(g.scale, g.zero, g.bias);
#endif
    }
    return g;
}

// The codes of row r in the 16 columns from c, as the strips have them: LINES words with four bytes each that hold one, two or four
// quads of columns, and for 3, 5 and 6 bits the higher bits.
const uint LOW = BITS == 8 ? 8 : BITS >= 4 ? 4 : 2, LINES = LOW / 2;
struct Raw { uint low[4], high; };
Raw load(uint from, uint r, uint c) {
    Raw raw;
    const uint row = r % 16, step = from + p.codes + (r / 16 * (p.columns / 16) + c / 16) * 8 * BITS;
    raw.high = 0;
    if (KIND == FP8) {
        const uint at = step - c / 16 % 2 * 64 + 8 * row + c / 16 % 2 * 4;
        [[unroll]] for (uint i = 0; i < 4; ++i) raw.low[i] = words[at + i];
        return raw;
    }
    [[unroll]] for (uint i = 0; i < LINES; ++i) raw.low[i] = words[step + 16 * i + row];
    if (BITS == 6) raw.high = words[step + 32 + row];
    if (BITS == 3 || BITS == 5) {  // four bits for each quad, from two words of 64 bits
        const uint at = step + 16 * LINES + row / 8, shift = row % 8 * 4;
        [[unroll]] for (uint quad = 0; quad < 4; ++quad) raw.high |= (words[at + 2 * quad] >> shift & 15) << 4 * quad;
    }
    return raw;
}

// Four codes of 4 bits, one a byte, as the integers they stand for plus 128
uint look_up(uint v) {
    if (KIND == FP4) {  // twice the number: 0 1 2 3 4 6 8 12, four bytes at a time
        const uint most = (v >> 2 & 0x01010101u) * 255, twice = (v >> 1 & 0x01010101u) * 255, less = (v >> 3 & 0x01010101u) * 255;
        const uint four = (v & 0x01010101u | 0x02020202u) << 1;  // 4 and 6
        const uint size = v & 0x03030303u & ~most | four + (four & twice) & most;
        return 0x80808080u + (size & ~less) - (size & less);
    }
    uint u = 0;  // -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113
    [[unroll]] for (uint i = 0; i < 4; ++i) {
        const uint c = v >> 8 * i & 15;
        u |= ((c < 8 ? c < 4 ? 0x3f2d1801u : 0x766a5d4fu : c < 12 ? 0xa6998d81u : 0xf1d9c5b5u) >> 8 * (c & 3) & 255) << 8 * i;
    }
    return u;
}

// The codes of columns 4 q to 4 q + 3 of the 16, a byte each.
uint bytes_of(const Raw raw, uint q) {
    if (BITS == 8) return raw.low[q] ^ (SIGNED ? 0x80808080u : 0);
    uint v = LOW == 4 ? raw.low[q / 2] >> 4 * (q % 2) & 0x0f0f0f0fu : raw.low[0] >> 2 * q & 0x03030303u;
    if (KIND != INTEGERS) return look_up(v);
    if (BITS == 6) v |= (raw.high >> 2 * q & 0x03030303u) << 4;
    if (BITS == 3 || BITS == 5) v |= ((raw.high >> 4 * q & 15) * 0x00204081u & 0x01010101u) << LOW;
    return v;
}
// An FP8 number times 2^7, so that a float16 holds it and none is a subnormal one
float fp8_number(uint v) {
    const uint e = v >> 3 & 15;
    const float size = e == 0 ? float(v & 7) * 0.25 : uintBitsToFloat((v & 0x7f) + (127 << 3) << 20);
    return (v & 0x80) != 0 ? -size : size;
}
