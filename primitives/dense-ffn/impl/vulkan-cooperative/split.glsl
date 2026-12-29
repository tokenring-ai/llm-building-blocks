// The activations of a batch as the tiles take them, by 256 columns of a token. FAMILY is that of the weights:
//
//   Q8_0, Q4_K  each 32 columns are 24-bit integers X with x = X * scale. The scale is a power of two, so the largest |X| is above 2^21.
//               X = 65536 a + 256 b + c, digits in -128 .. 127
//   else        x = (a + b / 2048) * scale, a and b float16. The scale is a power of two, which over 128 columns brings the largest a to 2^14
//               or more. With ROUNDED x is a bfloat16, and a alone holds it
//
// A number far larger than the others of its group would take their digits, which shows where it meets only zeros. While the largest is more than
// `times` times as large as more than half of those that are not 0, it is taken out with what is close to it (see common.glsl); taken.comp multiplies
// it in float32. But not if there are many like it, for where most numbers are almost nothing, that makes no outliers of the others:
//   x                    no more than 4 of 32 numbers, 8 of 128, may be at or above a 32nd of the largest
//   before `down`        no more than 4 of the workgroup's 8 times 32 columns may have such a number. In a token whose gates are nearly all below
//   (`times` above 32)   zero 32 columns have one or two ordinary ones, but so have their neighbours
//
// Needs subgroups of exactly 32.
layout(local_size_x = 256) in;
#ifdef ROUNDED
const uint NUMBERS = 1;
#else
const uint NUMBERS = 2;
#endif
shared uint tops[8], counts[8], others[8], all_[8];
#if FORMAT == 8 || FORMAT == 12
shared uint beside[8];
#endif
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer Marks { uint v[]; };

// Writes what was taken out: `bits` of this subgroup's columns, and v if its bit is set.
void write_taken(uint bits, float v, uint t, uint k, uint m, uvec2 taken, uint call) {
    const uint j = gl_GlobalInvocationID.x, lane = gl_SubgroupInvocationID, chunk = j / 256, marks = taken_marks(k, t / 16);
    if (lane == 0) ToWords(taken).v[taken_bits(k, m, t / 16) + (j / 32) * 16 + t % 16] = bits;
    if (bits == 0) return;
    if ((bits >> lane & 1) != 0) ToFloats(taken).v[taken_numbers(k, m, t / 16) + j * 16 + t % 16] = v;
    if (lane == 0) atomicExchange(Marks(taken).v[marks], call), atomicExchange(Marks(taken).v[marks + 1 + chunk], call);
}
uint size_of(float v) { return floatBitsToUint(v) & 0x7fffffffu; }

#if FORMAT == 8 || FORMAT == 12
// Is the largest of these 32 more than `ratio` times as large as more than half_ of them, and are no more than `most` at or above a 32nd of it?
bool far(float v, uint top, uint half_, float ratio, uint most) {
    const float peak = uintBitsToFloat(top);
    const uvec2 sizes = subgroupAdd(uvec2(v != 0.0 && abs(v) * ratio < peak, abs(v) >= peak * (1.0 / 32.0)));
    return top < 0x7f800000u && sizes.x > half_ && sizes.y <= most;
}
// Sets the largest to 0, with what is close to it, and returns which ones
uint take(inout float v, inout uint top) {
    const bool large = abs(v) >= uintBitsToFloat(top) * 0.125;
    const uint bits = subgroupOr(large ? 1u << gl_SubgroupInvocationID : 0u);
    if (large) v = 0.0;
    top = subgroupMax(size_of(v));
    return bits;
}
#endif

// v is column j = gl_GlobalInvocationID.x of token t, zero where there is none.
// `times` is of integers, see above; with 16 for x ordinary ones were taken out too, and a batch took up to twice as long. Once something was taken out it is 16.
void split(float v, uint t, uint k, uint m, uvec2 parts, uvec2 scales, uvec2 taken, uint call, float times) {
    const uint j = gl_GlobalInvocationID.x, lane = gl_SubgroupInvocationID;
#if FORMAT == 8 || FORMAT == 12
    // [m / 16][k / 32][3][16 tokens][32 columns], bytes; [m / 16][k / 32][2][16 tokens]: scale, and scale * sum of X
    uint top = subgroupMax(size_of(v)), bits = 0;
    const float before = v;
    const uint half_ = subgroupAdd(v != 0.0 ? 1u : 0u) / 2;
    if (times > 32.0) {  // before `down`: the workgroup's groups go on together, as long as one of them took something out
        bool want = far(v, top, half_, times, 32), went = want;
        while (true) {
            if (lane == 0) tops[gl_SubgroupID] = want ? top : 0, counts[gl_SubgroupID] = went ? 1 : 0;
            barrier();
            uint any_ = 0;
            [[unroll]] for (uint i = 0; i < 8; ++i) any_ |= counts[i];
            if (any_ == 0) break;
            // For which groups' largest is there a number at or above a 32nd of it among these 32?
            uint such = 0;
            [[unroll]] for (uint i = 0; i < 8; ++i) such |= tops[i] != 0 && abs(v) >= uintBitsToFloat(tops[i]) * (1.0 / 32.0) ? 1u << i : 0u;
            such = subgroupOr(such);
            if (lane == 0) beside[gl_SubgroupID] = such;
            barrier();
            uint groups = 0;
            [[unroll]] for (uint i = 0; i < 8; ++i) groups += beside[i] >> gl_SubgroupID & 1;
            went = want && groups <= 4;
            if (went) {
                bits |= take(v, top);
                want = far(v, top, half_, 16.0, 32);
            }
        }
    } else {
        for (float ratio = times; far(v, top, half_, ratio, 4); ratio = 16.0) bits |= take(v, top);
    }
    if (j >= k) return;  // whole subgroups
    write_taken(bits, before, t, k, m, taken, call);
    int e = min(126, 22 - (int(top >> 23) - 127));
    if (roundEven(uintBitsToFloat(top) * uintBitsToFloat(uint(e + 127) << 23)) > 8355711.0) --e;  // 0x7f7f7f, the most three digits hold
    int X = int(roundEven(v * uintBitsToFloat(uint(e + 127) << 23)));
    float scale = uintBitsToFloat(uint(127 - e) << 23);
    if (top >= 0x7f800000u) X = 0, scale = uintBitsToFloat(0x7fc00000u);
    const int sum = subgroupAdd(X);
    const uint at = t / 16 * (k / 32) + j / 32;
    [[unroll]] for (uint d = 3; d-- > 0;) {
        const int digit = bitfieldExtract(X, 0, 8);
        X = (X - digit) >> 8;
        uint word = (uint(digit) & 255u) << (lane % 4 * 8);
        word |= subgroupShuffleXor(word, 1);
        word |= subgroupShuffleXor(word, 2);
        if (lane % 4 == 0) ToWords(parts).v[(at * 3 + d) * 128 + t % 16 * 8 + lane / 4] = word;
    }
    if (lane == 0) ToFloats(scales).v[at * 32 + t % 16] = scale, ToFloats(scales).v[at * 32 + 16 + t % 16] = scale * float(sum);
#else
    // [m / 16][k / 128][4][NUMBERS][16 tokens][32 columns], float16; [m / 16][k / 128][16 tokens]
#ifdef ROUNDED
    v = to_bf16(v);
#endif
    const uint s = gl_SubgroupID / 4 * 4, c = j % 128, segments = (k + 127) / 128;
#ifdef ROUNDED
    const float below = uintBitsToFloat((127 - 15) << 23);  // one float16 loses up to 2^-40 of the largest
#else
    const float below = uintBitsToFloat((127 - 20) << 23);  // two float16 have all of a number 2^-27 times as large
#endif
    const float before = v;
    uint top, bits = 0, half_ = 0;
    for (bool begin = true;; begin = false) {
        top = subgroupMax(size_of(v));
        if (lane == 0) tops[gl_SubgroupID] = top;
        barrier();
        const uvec2 both = uvec2(max(max(tops[0], tops[1]), max(tops[2], tops[3])), max(max(tops[4], tops[5]), max(tops[6], tops[7])));
        top = both[s / 4];
        const float peak = uintBitsToFloat(top);
        const uint small = subgroupAdd(top < 0x7f800000u && v != 0.0 && abs(v) < peak * below ? 1u : 0u), some = subgroupAdd(v != 0.0 ? 1u : 0u);
        // Before `down`: which of the two segments' largest have a number at or above a 32nd of it among these 32?
        const uint near = times > 32.0 ? subgroupOr((abs(v) >= uintBitsToFloat(both.x) * (1.0 / 32.0) ? 1u : 0u) | (abs(v) >= uintBitsToFloat(both.y) * (1.0 / 32.0) ? 2u : 0u))
                                       : subgroupAdd(abs(v) >= peak * (1.0 / 32.0) ? 1u : 0u);
        if (lane == 0) counts[gl_SubgroupID] = small, others[gl_SubgroupID] = near, all_[gl_SubgroupID] = some;
        barrier();
        if (begin) half_ = (all_[s] + all_[s + 1] + all_[s + 2] + all_[s + 3]) / 2;
        uint like = 0;
        if (times > 32.0) {
            [[unroll]] for (uint i = 0; i < 8; ++i) like += others[i] >> s / 4 & 1;
        } else {
            like = others[s] + others[s + 1] + others[s + 2] + others[s + 3];
        }
        const bool more = counts[s] + counts[s + 1] + counts[s + 2] + counts[s + 3] > half_ && like <= (times > 32.0 ? 4 : 8);
        // The two segments of a workgroup go on together. (In `tops`: others may still be reading the counts.)
        if (lane == 0) tops[gl_SubgroupID] = more ? 1 : 0;
        barrier();
        const bool on = tops[0] + tops[4] != 0;
        barrier();
        if (!on) break;
        if (more) {
            const bool large = abs(v) >= peak * 0.125;
            bits |= subgroupOr(large ? 1u << lane : 0u);
            if (large) v = 0.0;
        }
    }
    if (j < (k + 31) / 32 * 32) write_taken(bits, before, t, k, m, taken, call);
    if (j / 128 >= segments) return;  // whole subgroups
    top >>= 23;
    const bool bad = top == 255;
    const int e = clamp(14 - (int(top) - 127), -126, 126);
    precise const float a = bad ? 0.0 : v * uintBitsToFloat(uint(e + 127) << 23);
    float part[NUMBERS];
#ifdef ROUNDED
    part[0] = a;
#else
    // The nearest number of 11 bits, no finer than 2^-24. The difference is exact.
    const int unit = max(int(floatBitsToUint(a) >> 23 & 255) - 127, -14) - 10;
    precise const float high = roundEven(a * uintBitsToFloat(uint(127 - unit) << 23)) * uintBitsToFloat(uint(127 + unit) << 23), low = a - high;
    part[0] = high;
    part[1] = low * 2048.0;
#endif
    const uint at = t / 16 * segments + j / 128;
    [[unroll]] for (uint d = 0; d < NUMBERS; ++d) {
#if FORMAT == 100
        // Columns in the order in which tile_fp4.comp decodes them: 0 4 1 5 2 6 3 7 of 8
        const float other = subgroupShuffleXor(part[d], 4);
        const uint to = lane / 8 * 4 + lane % 4;
        const bool first = (lane & 4) == 0;
#else
        const float other = subgroupShuffleXor(part[d], 1);
        const uint to = lane / 2;
        const bool first = (lane & 1) == 0;
#endif
        if (first) ToWords(parts).v[((at * 4 + c / 32) * NUMBERS + d) * 256 + t % 16 * 16 + to] = packHalf2x16(vec2(part[d], other));
    }
    if (c == 0) ToFloats(scales).v[at * 16 + t % 16] = bad ? uintBitsToFloat(0x7fc00000u) : uintBitsToFloat(uint(127 - e) << 23);
#endif
}

// Sums over a token that workgroups of split_x.comp left in parts [m][parts]
float row_sum(uvec2 sums, uint t, uint parts) {
    float s = 0.0;
    for (uint i = gl_SubgroupInvocationID; i < parts; i += 32) s += Floats(sums).v[t * parts + i];
    return subgroupAdd(s);
}
// Output r of n of token t, from the tiles' [splits][m][n]
float add_up(uvec2 sums, uint splits, uint m, uint n, uint t, uint r) {
    float s = 0.0;
    for (uint i = 0; i < splits; ++i) s += Floats(sums).v[(i * m + t) * n + r];
    return s;
}
