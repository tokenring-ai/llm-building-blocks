float power(int e) { return uintBitsToFloat(uint(e + 127) << 23); }
int exponent(float v) { return int(floatBitsToUint(v) >> 23 & 255) - 127; }

// The exponential, good to about one unit in the last place; Vulkan's own may be off by more with every unit of x.
float reduced(float x, out int e) {  // e^r - 1, where x = e ln 2 + r
    const float n = roundEven(x * 1.44269504);
    precise float r = fma(n, -0.693145752, x);
    r = fma(n, -1.42860677e-6, r);
    float p = 1.0 / 5040.0;
    p = fma(p, r, 1.0 / 720.0);
    p = fma(p, r, 1.0 / 120.0);
    p = fma(p, r, 1.0 / 24.0);
    p = fma(p, r, 1.0 / 6.0);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    e = int(n);
    return p * r;
}
float exp_exact(float x) {
    int e;
    const float r = reduced(clamp(x, -104.0, 88.0), e);
    const int a = e / 2;  // in two steps: 2^e itself may be subnormal
    return (1.0 + r) * power(a) * power(e - a);
}
float silu(float x) { return x < -87.0 ? x * exp_exact(x) : x / (1.0 + exp_exact(-x)); }
// Of 0 to 20. By way of e^(-2 x) - 1, which keeps the digits of a small x.
float tanh_exact(float x) {
    int e;
    const float r = reduced(-2.0 * x, e), m = e == 0 ? r : fma(r, power(e), power(e) - 1.0);
    return -m / (2.0 + m);
}
