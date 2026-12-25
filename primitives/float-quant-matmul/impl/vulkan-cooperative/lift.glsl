// Tokens so small that parts of a sum could be subnormal numbers, which not every GPU keeps, are added up 2^39 times as large.
// With any weights and scales the sums stay finite: 2^-64 * 2^39 * 448 * 2^127 * 65536 columns is below 2^128.
float lift_of(float peak) { return peak < uintBitsToFloat((127 - 64) << 23) ? uintBitsToFloat((127 + 39) << 23) : 1.0; }
// The bits of s without the lift, also where that is subnormal
uint lowered(float s, float lift) {
    const float units = abs(s) * uintBitsToFloat((127 + 110) << 23);  // of 2^-149
    if (lift == 1.0) return floatBitsToUint(s);
    return units < 8388608.0 ? uint(roundEven(units)) | (floatBitsToUint(s) & 0x80000000u) : floatBitsToUint(s * uintBitsToFloat((127 - 39) << 23));
}
