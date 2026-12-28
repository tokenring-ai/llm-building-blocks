// The activations of a batch as the tiles take them, by 256 columns of a token. FAMILY is that of the weights:
//
//   Q8_0, Q4_K  each 32 columns are 24-bit integers X with x = X * scale. The scale is a power of two, so the largest |X| is above 2^21.
//               X = 65536 a + 256 b + c, digits in -128 .. 127
//   else        x = (a + b / 2048) * scale, a and b float16. The scale is a power of two, which over 128 columns brings the largest a to 2^14
//               or more. With ROUNDED x is a bfloat16, and a alone holds it
//
// Needs subgroups of exactly 32.
layout(local_size_x = 256) in;
#ifdef ROUNDED
const uint NUMBERS = 1;
#else
const uint NUMBERS = 2;
#endif
shared uint tops[8];

// v is column j = gl_GlobalInvocationID.x of token t, zero where there is none.
void split(float v, uint t, uint k, uvec2 parts, uvec2 scales) {
    const uint j = gl_GlobalInvocationID.x, lane = gl_SubgroupInvocationID;
#if FORMAT == 8 || FORMAT == 12
    // [m / 16][k / 32][3][16 tokens][32 columns], bytes; [m / 16][k / 32][2][16 tokens]: scale, and scale * sum of X
    if (j >= k) return;  // whole subgroups
    const uint top = subgroupMax(floatBitsToUint(v) & 0x7fffffffu);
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
    uint top = subgroupMax(floatBitsToUint(v) & 0x7fffffffu);
    if (lane == 0) tops[gl_SubgroupID] = top;
    barrier();
    const uint s = gl_SubgroupID / 4 * 4, c = j % 128, segments = (k + 127) / 128;
    if (j / 128 >= segments) return;  // whole subgroups
    top = max(max(tops[s], tops[s + 1]), max(tops[s + 2], tops[s + 3])) >> 23;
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
