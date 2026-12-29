// Reading a matrix packed by strips.h, as words. A shader has these specialization constants first and the push constants p.
layout(constant_id = 0) const uint BITS = 4;
layout(constant_id = 1) const uint NUMBER = 0;  // of scales and biases: float16, bfloat16, float32
layout(constant_id = 2) const uint OFFSET = 0;  // what a weight has beside its scaled code, as in strips.h
layout(constant_id = 3) const uint GROUP = 32;  // columns a scale
layout(constant_id = 4) const uint ADD = 0;     // strips.h's `add`
layout(constant_id = 5) const bool SIGNED = false;
layout(constant_id = 6) const uint OP = 0;
layout(push_constant) uniform Push { uint n, k, m, scales, offsets, codes, sums; } p;  // the last four in words
layout(set = 0, binding = 0) readonly buffer Packed { uint words[]; };

const uint NONE = 0, CONSTANT = 1, ZEROS = 2, BIASES = 3;                         // OFFSET
const uint MUL = 0, Q8X1 = 1, Q8X1_OFFSET = 2, Q8X2 = 3, Q8X2_OWN = 4, HALF = 5, A8 = 6;  // OP

float number_at(uint base, uint i) {
    if (NUMBER == 2) return uintBitsToFloat(words[base + i]);
    const uint v = words[base + i / 2];
    return NUMBER == 0 ? unpackHalf2x16(v)[i & 1] : uintBitsToFloat((i & 1) == 0 ? v << 16 : v & 0xffff0000u);
}

// A weight is scale * (u - zero) + bias, where u is the code that `raw` gives: 0 to 2^BITS - 1, for signed codes with 128 added.
// With biases, `zero` is the middle of the codes, which keeps both terms small; for MUL the code nearest to a weight of 0, so that both terms are 0 where
// the weight is, and a huge activation leaves nothing behind there.
struct Group { float scale, zero, bias; };
Group group_of(uint r, uint c) {
    const uint at = r / 16 * (p.k / GROUP) + c / GROUP, i = at * 16 + r % 16;
    Group g;
    g.scale = number_at(p.scales, i);
    g.zero = float(ADD) + (SIGNED ? 128.0 : 0.0);
    g.bias = 0.0;
    if (OFFSET == ZEROS) {
        const uint bit = i * BITS, shift = bit % 32;
        uint z = words[p.offsets + bit / 32] >> shift;
        if (32 % BITS != 0 && shift + BITS > 32) z |= words[p.offsets + bit / 32 + 1] << (32 - shift);
        g.zero += float(z & (1u << BITS) - 1);
    } else if (OFFSET == BIASES) {
        const float bias = number_at(p.offsets, i);
        if (OP == MUL && g.scale != 0.0) g.zero = clamp(roundEven(-bias / g.scale), 0.0, float(2 * ADD - 1));
        g.bias = fma(g.scale, g.zero, bias);
    }
    return g;
}

// The codes of row r in the 32 columns from c, as the strips have them: LINES words with four bytes each that hold one, two or four
// quads of columns, and for 3, 5 and 6 bits the higher bits.
const uint LOW = BITS == 8 ? 8 : BITS >= 4 ? 4 : 2, LINES = LOW / 2;
struct Raw { uint low[8], high[2]; };
Raw load(uint r, uint c) {
    Raw raw;
    const uint row = r % 16, first = p.codes + (r / 16 * (p.k / 16) + c / 16) * 8 * BITS;
    [[unroll]] for (uint h = 0; h < 2; ++h) {
        const uint step = first + h * 8 * BITS;
        [[unroll]] for (uint i = 0; i < LINES; ++i) raw.low[h * LINES + i] = words[step + 16 * i + row];
        raw.high[h] = 0;
        if (BITS == 6) raw.high[h] = words[step + 32 + row];
        if (BITS == 3 || BITS == 5) {  // four bits for each quad, from two words of 64 bits
            const uint at = step + 16 * LINES + row / 8, shift = row % 8 * 4;
            [[unroll]] for (uint quad = 0; quad < 4; ++quad) raw.high[h] |= (words[at + 2 * quad] >> shift & 15) << 4 * quad;
        }
    }
    return raw;
}
// The codes of columns 4 quad to 4 quad + 3 of the 32, a byte each.
uint bytes_of(const Raw raw, uint quad) {
    const uint h = quad / 4, q = quad % 4;
    if (BITS == 8) return raw.low[quad] ^ (SIGNED ? 0x80808080u : 0);
    uint v = LOW == 4 ? raw.low[quad / 2] >> 4 * (q % 2) & 0x0f0f0f0fu : raw.low[h] >> 2 * q & 0x03030303u;
    if (BITS == 6) v |= (raw.high[h] >> 2 * q & 0x03030303u) << 4;
    if (BITS == 3 || BITS == 5) v |= ((raw.high[h] >> 4 * q & 15) * 0x00204081u & 0x01010101u) << LOW;
    return v;
}
